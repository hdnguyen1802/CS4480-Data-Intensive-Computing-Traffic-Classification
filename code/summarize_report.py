"""Rebuild the computational tables in Sections 6.3 and 7."""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median

from summarize_model_overlap import fit
from summarize_parallel_cpu import METHODS, WORKLOADS
from summarize_phase_profile import two_stage_times
from summarize_training_profile import hadoop_parts, load_json, read_spark_log, write_csv


CORES = (1, 2, 4, 8)
SPARK = "Apache Spark"
MODEL_NAMES = {
    "hog": "HOG Feature Extraction",
    "logistic": "Logistic Regression Training",
    "forest": "Random Forest Training",
}
HADOOP_LABELS = {
    "logistic": (
        "Reading features and computing partial gradients",
        "Aggregating and writing partial gradients",
        "Other operations within MapReduce jobs",
        "Other training operations",
    ),
    "forest": (
        "Worker initialization, tree construction, and model saving",
        "Other operations within MapReduce jobs",
        "Loading and assembling trained trees",
        "Other training operations",
    ),
}


def read_cell(folder, method, cores):
    path = folder / f"{method}-{cores:02d}.json"
    record = load_json(path)
    if (record["method"], record["workers"]) != (method, cores):
        raise ValueError(f"Unexpected method or core count in {path}.")
    return record


def trial_seconds(record, workload):
    times = [trial["seconds"] for trial in record["trials"] if trial["workload"] == workload]
    if not times or any(not math.isfinite(value) or value <= 0 for value in times):
        raise ValueError(f"Missing or invalid fit times for {record['method']} {workload}.")
    if workload == "hog":
        checksums = {trial["checksum"] for trial in record["trials"] if trial["workload"] == workload}
        if checksums != {record["input"]["feature_checksum"]}:
            raise ValueError(f"HOG output differs for {record['method']} at {record['workers']} cores.")
    return median(times)


def scaling_rows(baseline, training, eight_core):
    reference = read_cell(baseline, "conventional", 1)
    rows = []
    for workload in WORKLOADS:
        for method, name in METHODS.items():
            times = []
            for cores in CORES:
                if workload == "hog" or method == "conventional":
                    record = read_cell(baseline, method, cores)
                elif cores == 8:
                    record = eight_core[method, workload]
                else:
                    record = read_cell(training / f"cores-{cores:02d}", method, cores)
                control = read_cell(baseline, "conventional", cores)
                if (record["input"], record["host"], record["cpu_ids"]) != (
                    reference["input"], reference["host"], control["cpu_ids"]
                ):
                    raise ValueError(f"Different data, host, or CPU IDs for {method} {workload} at {cores} cores.")
                times.append(trial_seconds(record, workload))
            rows.append({
                "workload": MODEL_NAMES[workload], "method": SPARK if method == "spark" else name,
                **{f"cores_{n}_seconds": value for n, value in zip(CORES, times)},
                "speedup": times[0] / times[-1],
            })
    return rows


def spark_operations(workload, run, all_jobs):
    jobs = [job for job in all_jobs if job["group"] == f"{workload}-1"]
    if len(jobs) != run["spark_jobs"]:
        raise ValueError(f"Missing Spark jobs for {workload}.")
    wall = Counter()
    for job in jobs:
        wall[job["phase"]] += job["job_seconds"]
    if workload == "logistic":
        gradients = [two_stage_times(job) for job in jobs if job["phase"] == "gradient"]
        if not gradients or not wall["training statistics"]:
            raise ValueError("Missing Spark gradient or training statistics jobs.")
        operations = [
            ("Computing and aggregating training statistics", wall["training statistics"]),
            ("Computing partial gradients", sum(job["upstream_ms"] for job in gradients) / 1000),
            ("Aggregating partial gradients", sum(job["combine_ms"] for job in gradients) / 1000),
        ]
    else:
        operations = [
            ("Input validation and tree metadata preparation", wall["input checks and tree metadata"]),
            ("Determining candidate split points", wall["candidate split points"]),
            ("Tree split selection", wall["tree split selection"]),
        ]
        if any(seconds <= 0 for _, seconds in operations):
            raise ValueError("Missing Spark random forest phases.")
    other = run["seconds"] - sum(seconds for _, seconds in operations)
    return operations + [("Other training operations", other)]


def breakdown_rows(eight_core, event_log):
    jobs = read_spark_log(event_log)
    rows = []
    for workload, labels in HADOOP_LABELS.items():
        hadoop = fit(eight_core["hadoop", workload], workload)
        spark = fit(eight_core["spark", workload], workload)
        hadoop_times = [part["seconds"] for part in hadoop_parts(workload, hadoop)]
        for framework, run, operations in (
            ("Hadoop", hadoop, list(zip(labels, hadoop_times, strict=True))),
            ("Spark", spark, spark_operations(workload, spark, jobs)),
        ):
            total = run["seconds"]
            if any(seconds < 0 for _, seconds in operations) or not math.isclose(
                sum(seconds for _, seconds in operations), total, abs_tol=1e-8
            ):
                raise ValueError(f"The phase times do not match the {framework} {workload} fit time.")
            rows.extend(dict(workload=MODEL_NAMES[workload], framework=framework,
                             operation=task, seconds=seconds)
                        for task, seconds in operations + [("Total", total)])
    return rows


def save_tables(output, scaling, breakdown):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "table4.csv", scaling)
    write_csv(output / "table5.csv", breakdown)
    comparison = [
        "# Table 4. Execution Time and Speedup",
        "",
        "| Workload | Approach | 1 core (s) | 2 cores (s) | 4 cores (s) | 8 cores (s) | 1 to 8 speedup |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for workload in MODEL_NAMES.values():
        group = [row for row in scaling if row["workload"] == workload]
        fastest = min(row["cores_8_seconds"] for row in group)
        for row in group:
            times = [f"{row[f'cores_{n}_seconds']:.2f}" for n in CORES]
            if row["cores_8_seconds"] == fastest:
                times[-1] = f"**{times[-1]}**"
            comparison.append(f"| {workload} | {row['method']} | " + " | ".join(times)
                              + f" | {row['speedup']:.2f}× |")
    detail = [
        "# Table 5. Training Time by Operation at Eight CPU Cores",
        "",
        "| Workload | Framework | Operation | Seconds |",
        "| --- | --- | --- | ---: |",
    ]
    for row in breakdown:
        detail.append(f"| {row['workload']} | {row['framework']} | {row['operation']} | {row['seconds']:.3f} |")
    for name, lines in (("table4.md", comparison), ("table5.md", detail)):
        (output / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="HOG runs and conventional training runs.")
    parser.add_argument("--profile-training", type=Path, required=True, help="Training runs in cores-01, cores-02, and cores-04.")
    parser.add_argument("--hadoop-logistic", type=Path, required=True, help="Eight-core Hadoop logistic regression run.")
    parser.add_argument("--hadoop-forest", type=Path, required=True, help="Eight-core Hadoop random forest run.")
    parser.add_argument("--spark-profile", type=Path, required=True, help="Eight-core Spark fits and spark-events directory.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spark = read_cell(args.spark_profile, "spark", 8)
    profiles = {
        ("hadoop", "logistic"): read_cell(args.hadoop_logistic, "hadoop", 8),
        ("hadoop", "forest"): read_cell(args.hadoop_forest, "hadoop", 8),
        ("spark", "logistic"): spark,
        ("spark", "forest"): spark,
    }
    events = [path for path in (args.spark_profile / "spark-events").glob("local-*")
              if path.is_file() and not path.name.endswith(".inprogress")]
    if len(events) != 1:
        raise ValueError("Use a Spark profile directory with one complete event log.")
    scaling = scaling_rows(args.baseline, args.profile_training, profiles)
    breakdown = breakdown_rows(profiles, events[0])
    save_tables(args.output, scaling, breakdown)


if __name__ == "__main__":
    main()
