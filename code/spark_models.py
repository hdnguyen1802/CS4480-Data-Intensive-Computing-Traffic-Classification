"""Publish CPU HOG features in Parquet and select the Spark models on validation data."""
import argparse
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
from pyspark import StorageLevel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.functions import array_to_vector,vector_to_array
from pyspark.sql import SparkSession,functions as F

from course_data import HOG_SIZE,SEED,TOTAL_IMAGES,save_json
from model_tools import evaluate_counts


def pack_shards(numbers,work,stage,nparts):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyspark import TaskContext
    rows=pq.read_table(Path(work)/"metadata.parquet",columns=["row","image_id","original_class","label","split","width","height","brightness","contrast"])
    features=np.load(Path(work)/"hog.npy",mmap_mode="r")
    for shard in numbers:
        indices=np.arange(shard,len(rows),nparts)
        final=Path(stage)/f"part-{shard:03d}.parquet"
        tmp=final.with_suffix(f".{TaskContext.get().taskAttemptId()}.tmp")
        writer=None
        try:
            for lo in range(0,len(indices),1024):
                idx=indices[lo:lo+1024]
                a=np.ascontiguousarray(features[idx]).reshape(-1)
                vec=pa.FixedSizeListArray.from_arrays(pa.array(a),HOG_SIZE)
                table=rows.take(pa.array(idx)).append_column("hog",vec)
                if writer is None:
                    writer=pq.ParquetWriter(tmp,table.schema,compression="snappy",use_dictionary=False)
                writer.write_table(table)
            writer.close();writer=None
            os.replace(tmp,final)
        finally:
            if writer is not None:
                writer.close()
            tmp.unlink(missing_ok=True)
        yield len(indices)


def initialize(slots,memory):
    os.environ["PYSPARK_PYTHON"]=sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP","127.0.0.1")
    code_dir=str(Path(__file__).resolve().parent)
    spark=(SparkSession.builder.master(f"local[{slots}]").appName("Vehicle and background classification")
           .config("spark.driver.memory",memory).config("spark.driver.maxResultSize","2g")
           .config("spark.driver.host","127.0.0.1").config("spark.driver.bindAddress","127.0.0.1")
           .config("spark.sql.shuffle.partitions","32").config("spark.default.parallelism","32")
           .config("spark.sql.adaptive.enabled","false").config("spark.sql.files.maxPartitionBytes",str(128*1024**2))
           .config("spark.executorEnv.PYTHONPATH",code_dir).config("spark.ui.enabled","false")
           .config("spark.ui.showConsoleProgress","false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    for name in ("course_data.py","model_tools.py"):
        spark.sparkContext.addPyFile(str(Path(code_dir)/name))
    return spark


def validation(model,valid,key):
    matrix=np.zeros((2,2),dtype=np.int64)
    for r in model.transform(valid).groupBy("label",key).count().collect():
        matrix[int(r["label"]),int(r[key])]=r["count"]
    return evaluate_counts(matrix)


def run(root,slots,memory):
    work,results=root/"work",root/"results"
    if not (work/"hog.npy").is_file():
        raise FileNotFoundError("Prepare HOG features before starting Spark.")
    spark=initialize(slots,memory)
    try:
        nparts=32
        folder=work/"feature_parquet"
        if not (folder/"_SUCCESS").is_file():
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                stage=Path(tmp)/"shards";stage.mkdir()
                write=partial(pack_shards,work=str(work),stage=str(stage),nparts=nparts)
                tic=time.perf_counter()
                count=spark.sparkContext.parallelize(list(range(nparts)),nparts).mapPartitions(write).sum()
                if count!=TOTAL_IMAGES:
                    raise ValueError("Incomplete Parquet store.")
                save_json(stage/"_SUCCESS",dict(rows=count,seconds=time.perf_counter()-tic,partitions=nparts))
                stage.rename(folder)
            print("Published 32 feature shards.",flush=True)
        raw=spark.read.parquet(folder.as_uri())
        df=raw.select("row","split",F.col("label").cast("double").alias("label"),array_to_vector("hog").alias("features"))
        df=df.persist(StorageLevel.MEMORY_AND_DISK)
        if df.count()!=TOTAL_IMAGES:
            raise ValueError("Unexpected feature count.")
        train=df.where(F.col("split")=="train")
        counts={int(r["label"]):r["count"] for r in train.groupBy("label").count().collect()}
        n=sum(counts.values())
        weight=F.create_map(*[v for k in range(2) for v in (F.lit(float(k)),F.lit((n/(2*counts[k]))**.5))])
        train=train.select("features","label",weight[F.col("label")].alias("sqrt_weight"),F.lit(1.).alias("uniform_weight"))
        valid=df.where(F.col("split")=="validation").select("features","label")
        fit_plan=[("spark_rf",5,.5),("spark_rf",9,.5),("spark_lr",.10,0.),("spark_lr",.10,.5)]
        candidates=[];best={};winners={}
        for key,setting,power in fit_plan:
            common=dict(labelCol="label",featuresCol="features",weightCol=("sqrt_weight" if power else "uniform_weight"),
                        predictionCol=key,rawPredictionCol=key+"_raw",probabilityCol=key+"_prob")
            if key=="spark_rf":
                est=RandomForestClassifier(**common,numTrees=24,maxDepth=int(setting),maxBins=16,
                                           seed=SEED,featureSubsetStrategy="sqrt",maxMemoryInMB=256)
            else:
                est=LogisticRegression(**common,family="binomial",standardization=True,regParam=setting,
                                       maxIter=70,tol=1e-5,elasticNetParam=0.)
            print(f"Starting {key}, setting {setting}, weight power {power}.",flush=True)
            tic=time.perf_counter();model=est.fit(train);seconds=time.perf_counter()-tic
            scores=validation(model,valid,key)
            row=dict(model=key,setting=setting,weight_power=power,fit_seconds=seconds,validation=scores)
            candidates.append(row)
            if key not in best or scores["macro_f1"]>best[key]["validation"]["macro_f1"]:
                best[key]=row;winners[key]=model
            save_json(work/"spark_progress.json",candidates)
            print(f"{key}: validation macro F1 {scores['macro_f1']:.5f} ({seconds:.1f} s)",flush=True)
        all_scores=df.select("row","features")
        (results/"models").mkdir(exist_ok=True)
        selected_lr = winners["spark_lr"]
        np.savez(results/"spark_logistic.npz", coef=selected_lr.coefficients.toArray(),
                 intercept=selected_lr.intercept)
        for key in ("spark_rf","spark_lr"):
            model=winners[key]
            model.write().overwrite().save(str(results/"models"/key))
            all_scores=model.transform(all_scores)
        cols=["row"]
        for key in ("spark_rf","spark_lr"):
            cols.append(F.col(key).cast("int").alias(key))
            probs=vector_to_array(F.col(key+"_prob"))
            cols.extend(probs[i].cast("float").alias(key+suffix) for i,suffix in enumerate(("_bg","_veh")))
        tic=time.perf_counter()
        all_scores.select(*cols).write.mode("overwrite").parquet(str(work/"spark_predictions"))
        scoring=time.perf_counter()-tic
        save_json(results/"spark_models.json",dict(candidates=candidates,winners=best,spark=spark.version,slots=slots,
                  training_rows=n,input_partitions=raw.rdd.getNumPartitions(),feature_shards=nparts,scoring_seconds=scoring))
        df.unpersist()
    finally:
        spark.stop()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--slots",type=int,default=8)
    p.add_argument("--memory",default="40g")
    args=p.parse_args();run(args.root.resolve(),args.slots,args.memory)
