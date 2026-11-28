"""Measure HOG, logistic regression, and random forest at several CPU worker counts."""
import argparse
import base64
import ctypes
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from parallel_cpu_work import BINS, DEPTH, REGULARIZATION, SEED, TREES, hog_block, tree_seeds

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from course_data import TOTAL_IMAGES, save_json
from model_tools import evaluate
from prepare_parallel_cpu import blocks


METHODS = ("conventional", "hadoop", "spark")
WORKLOADS = ("hog", "logistic", "forest")
CODE = Path(__file__).resolve().parent


def pin_to(cpus):
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
    elif os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
        mask = sum(1 << core for core in cpus)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        raise RuntimeError("This host does not support CPU affinity in this runner.")


def java_tool(name):
    java_home = os.environ.get("JAVA_HOME")
    if not java_home:
        raise RuntimeError("Set JAVA_HOME to the Java 17 JDK.")
    command = Path(java_home) / "bin" / (name + ".exe" if os.name == "nt" else name)
    if not command.is_file():
        raise FileNotFoundError(command)
    return str(command)


class HadoopRunner:
    def __init__(self, work, slots, profile_training=False):
        self.work = work
        self.slots = slots
        self.jobs = 0
        self.inputs = {}
        self.profile_training = profile_training

    def __enter__(self):
        import pyspark

        jars = Path(pyspark.__file__).parent / "jars" / "*"
        compiled = self.work / "java"
        compiled.mkdir()
        subprocess.run([java_tool("javac"), "-encoding", "UTF-8", "-cp", str(jars), "-d", str(compiled),
                        str(CODE / "hadoop_cpu" / "LocalMapReduce.java")], check=True)
        classpath = os.pathsep.join((str(compiled), str(jars)))
        command = [java_tool("java"), "-Xmx2g", f"-XX:ActiveProcessorCount={self.slots}",
                   f"-Dmio.profile.training={str(self.profile_training).lower()}",
                   "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
                   "-Dfile.encoding=UTF-8", f"-Djava.io.tmpdir={self.work}", "-cp", classpath,
                   "LocalMapReduce", str(self.slots), str(self.work), sys.executable,
                   str(CODE / "parallel_cpu_work.py")]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8", bufsize=1)
        ready = self.process.stdout.readline().strip().split("\t")
        if len(ready) != 2 or ready[0] != "READY":
            self.__exit__(None, None, None)
            raise RuntimeError("The Hadoop job runner did not start.")
        self.version = ready[1]
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def submit(self, mode, jobs, source, models=None, beta=None):
        self.jobs += 1
        key = tuple(jobs)
        if key not in self.inputs:
            path = self.work / f"input-{self.jobs:05d}.txt"
            path.write_text("".join("\t".join(map(str, row)) + "\n" for row in key),
                            encoding="utf-8", newline="\n")
            self.inputs[key] = path
        state = self.work / "weights.txt"
        if beta is not None:
            state.write_bytes(base64.b64encode(np.asarray(beta, dtype="<f8")))
        output = self.work / f"output-{self.jobs:05d}"
        fields = (mode, self.inputs[key], source, output, models or self.work, state)
        command = "\t".join(map(str, fields))
        if command.count("\t") != len(fields) - 1 or "\n" in command:
            raise ValueError("Hadoop runner paths must use single-line text without tabs.")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline().strip().split("\t")
        counter_names = ("map_input_records", "reduce_input_records", "map_output_bytes",
                         "training_rows", "feature_bytes_scanned")
        if self.profile_training and mode in ("logistic", "forest"):
            counter_names += ("job_wall_ns", "mapper_body_wall_ns", "reducer_body_ns",
                              "one_mapper_active_ns", "multiple_mappers_active_ns")
        if len(response) != len(counter_names) + 1 or response[0] != "DONE":
            raise RuntimeError(f"Hadoop did not finish the {mode} MapReduce job. See the job log.")
        stats = dict(zip(counter_names, map(int, response[1:])))
        rows = [line.split("\t") for file in sorted(output.glob("part-*"))
                for line in file.read_text(encoding="utf-8").splitlines()]
        return rows, stats


def start_spark(slots, memory, work, event_log=None):
    import pyspark
    from pyspark.sql import SparkSession

    bundled = Path(pyspark.__file__).resolve().parent
    if (bundled / "jars").is_dir():
        os.environ.setdefault("SPARK_HOME", str(bundled))
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    os.environ["SPARK_LOCAL_DIRS"] = str(work)
    builder = (SparkSession.builder.master(f"local[{slots}]").appName("Vehicle and background CPU benchmark")
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.driver.memory", memory)
             .config("spark.driver.extraJavaOptions", f"-XX:ActiveProcessorCount={slots}")
             .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
             .config("spark.memory.fraction", "0.32")
             .config("spark.default.parallelism", "16").config("spark.sql.shuffle.partitions", "16")
             .config("spark.sql.adaptive.enabled", "false")
             .config("spark.sql.files.openCostInBytes", str(64 * 1024 ** 2))
             .config("spark.sql.files.maxPartitionNum", "16")
             .config("spark.sql.parquet.columnarReaderBatchSize", "256")
             .config("spark.sql.inMemoryColumnarStorage.batchSize", "1024")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false"))
    if event_log is not None:
        event_log.mkdir(parents=True, exist_ok=True)
        builder.config("spark.eventLog.enabled", "true").config("spark.eventLog.dir", event_log.as_uri())
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def reference_loss(beta, x, y, weights, gradient=False):
    z = x @ beta[:-1] + beta[-1]
    mass = weights.sum()
    loss = np.dot(weights, np.logaddexp(0, z) - y*z) / mass + .5*REGULARIZATION*np.dot(beta[:-1], beta[:-1])
    if not gradient:
        return float(loss)
    residual = weights * (expit(z) - y) / mass
    return loss, np.r_[x.T @ residual + REGULARIZATION*beta[:-1], residual.sum()]


def fit_hadoop_lr(runner, data, x, y, weights, jobs):
    job_times = []
    job_totals = {}
    job_profiles = []
    mass = weights.sum()

    def loss_and_gradient(beta):
        start = time.perf_counter()
        rows, stats = runner.submit("logistic", jobs, data / "hadoop_train.f64", beta=beta)
        values = reduce_gradient(rows, stats, len(y), x.shape[1], len(jobs))
        loss = values[-1]/mass + .5*REGULARIZATION*np.dot(beta[:-1], beta[:-1])
        gradient = values[:-1]/mass
        gradient[:-1] += REGULARIZATION*beta[:-1]
        job_times.append(time.perf_counter() - start)
        if runner.profile_training:
            job_profiles.append(dict(evaluation_seconds=job_times[-1], **stats))
        for key, value in stats.items():
            job_totals[key] = job_totals.get(key, 0) + value
        if len(job_times) % 10 == 0:
            print(f"Hadoop logistic regression completed {len(job_times)} gradient jobs.", flush=True)
        return loss, gradient

    fit = minimize(loss_and_gradient, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-6, "ftol": 64 * np.finfo(float).eps, "maxiter": 120})
    if not fit.success:
        raise RuntimeError(f"Hadoop logistic regression stopped: {fit.message}")
    stats = dict(iterations=fit.nit, gradient_jobs=len(job_times),
                 gradient_job_seconds=job_times, hadoop=job_totals)
    if runner.profile_training:
        stats["gradient_job_profiles"] = job_profiles
    return fit.x, stats


def reduce_gradient(rows, stats, count, features, partitions):
    if (stats["training_rows"] != count or stats["feature_bytes_scanned"] != count*(features+2)*8
            or stats["reduce_input_records"] != partitions or stats["map_input_records"] != partitions
            or len(rows) != 1 or rows[0][0] != "gradient"):
        raise ValueError("Hadoop did not aggregate the expected training input.")
    sums = np.frombuffer(base64.b64decode(rows[0][1], validate=True), dtype="<f8")
    if len(sums) != features + 2 or not np.isfinite(sums).all():
        raise ValueError("Hadoop returned an invalid loss or gradient.")
    return sums


def run_hog(args, info, pixels, spark, hadoop, record):
    from skimage import __version__ as skimage_version

    rank = blocks(info["images"], info["hog_partitions"])
    tiny = [(i, first, min(first + 1, last)) for i, first, last in rank[:args.slots]]
    compute = partial(hog_block, pixel_path=str(pixels))
    # Bring the source into the operating system cache before the timed work.
    np.load(pixels, mmap_mode="r").sum(dtype=np.uint64)

    def measure(run):
        run(tiny)
        for trial in args.trial_ids["hog"]:
            start = time.perf_counter()
            signatures, stats = run(rank)
            elapsed = time.perf_counter() - start
            signatures.sort()
            digest = hashlib.sha256("".join(row[2] for row in signatures).encode()).hexdigest()
            if digest != info["feature_checksum"] or sum(row[1] for row in signatures) != info["images"]:
                raise ValueError("The HOG checksums do not match the prepared features.")
            record("hog", trial, elapsed, dict(checksum=digest, skimage=skimage_version, **stats))

    if spark:
        ctx = spark.sparkContext
        ctx.addPyFile(str(CODE / "parallel_cpu_work.py"))
        measure(lambda jobs: (ctx.parallelize(jobs, len(jobs)).map(compute).collect(), {}))
    elif hadoop:
        def run(jobs):
            rows, stats = hadoop.submit("hog", jobs, pixels)
            return [(int(i), int(n), digest) for i, n, digest in rows], {"hadoop": stats}
        measure(run)
    elif args.slots == 1:
        measure(lambda jobs: (list(map(compute, jobs)), {}))
    else:
        with ProcessPoolExecutor(max_workers=args.slots) as pool:
            measure(lambda jobs: (list(pool.map(compute, jobs, chunksize=1)), {}))


def spark_training_frames(spark, data, info):
    from pyspark import StorageLevel
    from pyspark.ml.functions import array_to_vector

    def load(split, size):
        source = spark.read.parquet((data / f"spark_{split}").as_uri())
        frame = source.withColumn("features", array_to_vector("hog")).drop("hog")
        if split == "train":
            # Keep the full input on local disk so the learner can use the available heap.
            frame = frame.persist(StorageLevel.DISK_ONLY)
        if frame.count() != size:
            raise ValueError(f"Spark received the wrong number of {split} rows.")
        return frame

    train = load("train", info["train_rows"])
    valid = load("valid", info["validation_rows"])
    small = train.where("label = 0").limit(256).union(train.where("label = 1").limit(256)).cache()
    if small.count() == 0:
        raise ValueError("Spark did not receive warm-up rows.")
    return train, valid, small


def run_training(args, info, data, spark, hadoop, record):
    x = np.load(data / "train64.npy", mmap_mode="r")
    vx = np.load(data / "valid64.npy", mmap_mode="r")
    y = np.load(data / "train_labels.npy")
    vy = np.load(data / "valid_labels.npy")
    weights = np.load(data / "weights.npy")
    jobs = blocks(len(y), info["training_partitions"])
    small = np.r_[np.flatnonzero(y == 0)[:256], np.flatnonzero(y == 1)[:256]]
    mass = weights.sum()
    if spark:
        from pyspark.ml.classification import LogisticRegression as SparkLR, RandomForestClassifier as SparkRF
        from spark_models import validation

        heap = spark.sparkContext._jvm.java.lang.Runtime.getRuntime().maxMemory() / 2**30
        print(f"Preparing the Spark training cache with a {heap:.1f} GiB Java heap.", flush=True)
        train, valid, warm = spark_training_frames(spark, data, info)

    for stage in args.stages:
        if stage == "hog":
            continue
        if stage == "logistic":
            if spark:
                model = SparkLR(weightCol="weight", family="binomial", regParam=REGULARIZATION,
                                maxIter=120, tol=1e-6, standardization=False)
                model.copy({model.maxIter: 3}).fit(warm)
            elif hadoop:
                first = min(64, len(y))
                beta = np.random.default_rng(SEED).normal(0, .02, x.shape[1] + 1)
                terms, counts = hadoop.submit(stage, blocks(first, min(args.slots, 4)),
                                              data / "hadoop_train.f64", beta=beta)
                totals = reduce_gradient(terms, counts, first, x.shape[1], min(args.slots, 4)).copy()
                submass = weights[:first].sum()
                obj, grad = reference_loss(beta, x[:first], y[:first], weights[:first], True)
                totals[:-2] += submass * REGULARIZATION * beta[:-1]
                totals[-1] += submass * .5 * REGULARIZATION * np.dot(beta[:-1], beta[:-1])
                if not np.allclose(np.r_[grad, obj], totals / submass, rtol=1e-10, atol=1e-10):
                    raise ValueError("The Hadoop gradient did not match the NumPy reference.")
            else:
                model = LogisticRegression(solver="lbfgs", C=1/(REGULARIZATION*mass), max_iter=120, tol=1e-6)
                with threadpool_limits(limits=args.slots):
                    model.fit(x[small], y[small], sample_weight=weights[small])
        elif spark:
            model = SparkRF(weightCol="weight", numTrees=TREES, maxDepth=DEPTH, maxBins=BINS,
                            bootstrap=True, featureSubsetStrategy="sqrt", seed=SEED, maxMemoryInMB=256)
            model.copy({model.numTrees: 2, model.maxDepth: 2}).fit(warm)
        elif not hadoop:
            from sklearn.base import clone

            model = RandomForestClassifier(n_estimators=TREES, max_depth=DEPTH, max_features="sqrt",
                                           bootstrap=True, random_state=SEED, n_jobs=args.slots)
            warm = clone(model).set_params(n_estimators=2, max_depth=2)
            warm.fit(x[small], y[small], sample_weight=weights[small])
        for trial in args.trial_ids[stage]:
            stats = {}
            if spark:
                group = f"{stage}-{trial}"
                spark.sparkContext.setJobGroup(group, group)
                start = time.perf_counter()
                fitted = model.fit(train)
                elapsed = time.perf_counter() - start
                storage = spark.sparkContext._jsc.sc().getRDDStorageInfo()
                stats.update(spark_jobs=len(spark.sparkContext.statusTracker().getJobIdsForGroup(group)),
                             training_partitions=train.rdd.getNumPartitions(),
                             spark_cache_memory_bytes=sum(item.memSize() for item in storage),
                             spark_cache_disk_bytes=sum(item.diskSize() for item in storage))
                spark.sparkContext.setLocalProperty("spark.jobGroup.id", None)
                if stage == "logistic":
                    beta = np.r_[fitted.coefficients.toArray(), fitted.intercept]
                    stats["iterations"] = fitted.summary.totalIterations
                else:
                    scores = validation(fitted, valid, "prediction")
            elif hadoop and stage == "logistic":
                start = time.perf_counter()
                beta, stats = fit_hadoop_lr(hadoop, data, x, y, weights, jobs)
                elapsed = time.perf_counter() - start
            elif hadoop:
                forest = hadoop.work / f"forest-{trial:03d}"
                forest.mkdir()
                seeds = list(enumerate(map(int, tree_seeds())))
                start = time.perf_counter()
                results, counts = hadoop.submit(stage, seeds, data, models=forest)
                if {int(i) for i, _ in results} != set(range(TREES)) or len(results) != TREES:
                    raise ValueError("Hadoop did not return exactly one model for each tree.")
                trees = []
                collect_started = time.perf_counter()
                for _, path in sorted(results, key=lambda row: int(row[0])):
                    with (forest / path).open("rb") as stream:
                        trees.append(pickle.load(stream))
                fit_ended = time.perf_counter()
                elapsed = fit_ended - start
                stats["hadoop"] = counts
                if hadoop.profile_training:
                    stats["model_collection_seconds"] = fit_ended - collect_started
                    stats["tree_phase_traces"] = {
                        str(index): (forest / f"tree-{index}.trace").read_text(encoding="utf-8")
                        for index, _ in seeds
                    }
                valid32 = np.asarray(vx, dtype=np.float32)
                probability = sum(tree.predict_proba(valid32)[:, 1] for tree in trees) / TREES
                prediction = probability > .5
                scores = evaluate(vy, prediction)
                stats["prediction_checksum"] = hashlib.sha256(prediction).hexdigest()
            else:
                values = x if stage == "logistic" else np.load(data / "train32.npy", mmap_mode="r")
                with threadpool_limits(limits=args.slots if stage == "logistic" else 1):
                    start = time.perf_counter()
                    fitted = model.fit(values, y, sample_weight=weights)
                    elapsed = time.perf_counter() - start
                if stage == "logistic":
                    beta = np.r_[fitted.coef_[0], fitted.intercept_]
                    stats["iterations"] = int(fitted.n_iter_[0])
                else:
                    prediction = fitted.predict(vx).astype(bool)
                    scores = evaluate(vy, prediction)
                    stats["prediction_checksum"] = hashlib.sha256(prediction).hexdigest()
            if stage == "logistic":
                prediction = vx @ beta[:-1] + beta[-1] > 0
                scores = evaluate(vy, prediction)
                stats.update(objective=reference_loss(beta, x, y, weights),
                             prediction_checksum=hashlib.sha256(prediction).hexdigest())
            record(stage, trial, elapsed, dict(accuracy=scores["accuracy"], macro_f1=scores["macro_f1"],
                                               confusion=scores["confusion"], **stats))
    if spark:
        train.unpersist()
        warm.unpersist()


def machine():
    name = platform.processor()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    return dict(cpu=name, logical_processors=os.cpu_count(), system=platform.system(),
                release=platform.release(), python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__)


def run_cell(args):
    args.slots = args.cores[0]
    method = args.methods[0]
    selected = args.cpu_ids[:args.slots] if args.cpu_ids else []
    if selected:
        pin_to(selected)
    root = args.root / "work"
    data = root / "parallel_cpu"
    inputs = json.loads((data / "inputs.json").read_text(encoding="utf-8"))
    if inputs["images"] != TOTAL_IMAGES:
        raise ValueError("The scaling study requires the full dataset.")
    filename = args.output / f"{method}-{args.slots:02d}.json"
    host = machine()
    records = []
    if filename.is_file():
        previous = json.loads(filename.read_text(encoding="utf-8"))
        if previous["input"] != inputs or previous["host"] != host or previous["cpu_ids"] != selected:
            raise ValueError("Use a separate result directory for changed data or CPU settings.")
        records = previous["trials"] if args.resume else [
            row for row in previous["trials"] if row["workload"] not in args.stages]
    finished = {(row["workload"], row["trial"]) for row in records}
    args.trial_ids = {stage: [i for i in range(1, args.repeats + 1) if (stage, i) not in finished]
                      for stage in args.stages}
    args.stages = [stage for stage in args.stages if args.trial_ids[stage]]
    if not args.stages:
        print(f"Completed records found for {method} with {args.slots} workers.", flush=True)
        return
    print(f"Starting {method} with {args.slots} workers on {inputs['images']:,} images. "
          f"Tasks: {', '.join(args.stages)}", flush=True)
    engine = None

    def record(stage, trial, elapsed, stats):
        records.append(dict(workload=stage, trial=trial, seconds=elapsed, **stats))
        save_json(filename, dict(host=host, engine=engine, input=inputs, method=method, workers=args.slots,
                                 cpu_ids=selected, trials=records))
        print(f"{method} | {args.slots} workers | {stage} | trial {trial} | {elapsed:.3f} s", flush=True)

    def benchmark(spark=None, hadoop=None):
        if "hog" in args.stages:
            run_hog(args, inputs, root / "pixels.npy", spark, hadoop, record)
        if any(stage != "hog" for stage in args.stages):
            run_training(args, inputs, data, spark, hadoop, record)

    with tempfile.TemporaryDirectory(dir=args.scratch, prefix=f"{method}-{args.slots}-",
                                     ignore_cleanup_errors=(os.name == "nt")) as temp:
        work = Path(temp)
        if method == "hadoop":
            with HadoopRunner(work, args.slots, args.profile_hadoop_training) as hadoop:
                engine = {"name": "Apache Hadoop LocalJobRunner", "version": hadoop.version}
                benchmark(hadoop=hadoop)
        elif method == "spark":
            spark = start_spark(args.slots, args.spark_memory, work, args.spark_event_log)
            engine = {"name": "Apache Spark local", "version": spark.version}
            try:
                benchmark(spark=spark)
            finally:
                spark.stop()
        else:
            engine = {"name": "Python and scikit-learn"}
            benchmark()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--cores", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--stages", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Keep completed trials and run only missing trials.")
    parser.add_argument("--spark-memory", default="10g")
    parser.add_argument("--spark-event-log", type=lambda path: Path(path).resolve(),
                        help="Save Spark job and task timings for later analysis.")
    parser.add_argument("--profile-hadoop-training", action="store_true",
                        help="Measure mapper work and reduction inside Hadoop training jobs.")
    parser.add_argument("--cpu-ids", nargs="+", type=int,
                        help="CPU IDs, with one logical CPU per physical core. Each run uses the first N IDs.")
    parser.add_argument("--cell", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.cores):
        parser.error("Worker and repeat counts must be positive.")
    if args.cpu_ids and (min(args.cpu_ids) < 0 or len(set(args.cpu_ids)) != len(args.cpu_ids)
                         or len(args.cpu_ids) < max(args.cores)):
        parser.error("Supply distinct CPU IDs for the largest worker count.")
    args.root = args.root.resolve()
    args.output = args.output.resolve()
    args.scratch = (args.scratch or (args.root / "work" / "cpu_scratch")).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    if not args.cell:
        for index, n in enumerate(args.cores):
            # Rotate the method order to reduce systematic effects from temperature and caches.
            shift = index % len(args.methods)
            for method in args.methods[shift:] + args.methods[:shift]:
                subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:],
                                "--cores", str(n), "--methods", method, "--cell"], check=True)
    else:
        run_cell(args)


if __name__ == "__main__":
    main()
