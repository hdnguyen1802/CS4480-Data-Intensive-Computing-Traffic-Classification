"""Time complete CPU fits in scikit-learn and Spark ML on the same HOG features."""
import argparse
import os
import statistics
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import sklearn
from pyspark import StorageLevel
from pyspark.ml.classification import LogisticRegression as SparkLR, RandomForestClassifier as SparkRF
from pyspark.ml.feature import StandardScaler
from pyspark.ml.functions import array_to_vector
from pyspark.sql import functions as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from course_data import SEED, save_json
from model_tools import evaluate
from spark_models import initialize, validation


REG = 0.10
METHODS = ("scikit-learn", "Spark ML")


def normalized_rows(features, indices, mean, scale):
    data = np.empty((len(indices), len(mean)), dtype=np.float64)
    safe_scale = np.where(scale > 0, scale, 1)
    for lo in range(0, len(indices), 4096):
        hi = min(lo+4096, len(indices))
        block = data[lo:hi]
        np.subtract(features[indices[lo:hi]], mean, out=block)
        block /= safe_scale
        block[:, scale == 0] = 0
    return data


def run(root):
    results = root / "results"
    meta = pd.read_parquet(root/"work"/"metadata.parquet", columns=["row","split","label"])
    meta = meta.sort_values("row")
    it = meta.loc[meta.split == "train","row"].to_numpy()
    iv = meta.loc[meta.split == "validation","row"].to_numpy()
    labels = meta.label.to_numpy()
    y, vy = labels[it], labels[iv]
    weights = np.sqrt(len(y)/(2*np.bincount(y)))
    wt = weights[y]
    mass = float(wt.sum(dtype=np.float64))
    spark = initialize(8, "40g")
    raw = (spark.read.parquet(str(root/"work"/"feature_parquet"))
           .where(F.col("split").isin("train","validation"))
           .select("row","split",F.col("label").cast("double").alias("label"),
                   array_to_vector("hog").alias("raw")))
    scaler = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True).fit(
        raw.where(F.col("split") == "train"))
    weight = F.when(F.col("label") == 0, float(weights[0])).otherwise(float(weights[1]))
    data = scaler.transform(raw).select("row","split","label","features",weight.alias("weight"))
    train = data.where(F.col("split") == "train").select("row","label","weight","features").persist(StorageLevel.MEMORY_AND_DISK)
    valid = data.where(F.col("split") == "validation").select("label","weight","features").persist(StorageLevel.MEMORY_AND_DISK)
    if train.count() != len(it) or valid.count() != len(iv):
        raise ValueError("The two input paths contain different row counts.")
    features = np.load(root/"work"/"hog.npy", mmap_mode="r")
    mean, scale = scaler.mean.toArray(), scaler.std.toArray()
    x = normalized_rows(features, it, mean, scale)
    vx = normalized_rows(features, iv, mean, scale)
    for row in train.orderBy("row").limit(3).collect():
        pos = np.searchsorted(it, row.row)
        if not np.allclose(x[pos], row.features.toArray(), atol=1e-12, rtol=1e-12):
            raise ValueError("The two methods received different feature scales.")
    common = dict(featuresCol="features", labelCol="label", weightCol="weight", predictionCol="prediction")
    records = []
    pred_cache = {}
    with threadpool_limits(limits=1):
        try:
            # Warm each library before measuring fit. Data loading, common scaling, and scoring
            # are outside the timer. Every timed fit starts with a new estimator.
            tiny = train.where(F.pmod(F.col("row"), F.lit(503)) == 0).cache()
            tiny.count()
            SparkLR(**common, maxIter=3, regParam=REG, standardization=False).fit(tiny)
            SparkRF(**common, numTrees=2, maxDepth=2, seed=SEED).fit(tiny)
            # Select both classes even when the on-disk image order is grouped by type.
            warm_ids = np.r_[np.flatnonzero(y == 0)[:256], np.flatnonzero(y == 1)[:256]]
            LogisticRegression(C=.01, max_iter=120, solver="lbfgs").fit(x[warm_ids], y[warm_ids])
            RandomForestClassifier(n_estimators=2, max_depth=2, n_jobs=1, random_state=SEED).fit(x[warm_ids], y[warm_ids])
            tiny.unpersist()
            for kind, trials in (("Logistic regression", 3), ("Random forest", 1)):
                for trial in range(1, trials+1):
                    for method in (METHODS if trial % 2 else METHODS[::-1]):
                        if method == "scikit-learn":
                            est = (LogisticRegression(solver="lbfgs", C=1/(REG*mass), max_iter=120, tol=1e-6,
                                                      fit_intercept=True, n_jobs=1) if kind=="Logistic regression"
                                   else RandomForestClassifier(n_estimators=24, max_depth=9, max_features="sqrt",
                                                               bootstrap=True, n_jobs=1, random_state=SEED))
                            tic = time.perf_counter()
                            fitted = est.fit(x, y, sample_weight=wt)
                            elapsed = time.perf_counter() - tic
                            prediction = fitted.predict(vx)
                            metrics = evaluate(vy, prediction)
                            if kind == "Logistic regression":
                                coef, intercept, iterations = fitted.coef_[0], float(fitted.intercept_[0]), int(fitted.n_iter_[0])
                        else:
                            est = (SparkLR(**common, family="binomial", regParam=REG, elasticNetParam=0.0,
                                           standardization=False, fitIntercept=True, maxIter=120, tol=1e-6)
                                   if kind=="Logistic regression" else
                                   SparkRF(**common, numTrees=24, maxDepth=9, maxBins=16, bootstrap=True,
                                           featureSubsetStrategy="sqrt", maxMemoryInMB=256, seed=SEED))
                            tic = time.perf_counter()
                            fitted = est.fit(train)
                            elapsed = time.perf_counter() - tic
                            metrics = validation(fitted, valid, "prediction")
                            if kind == "Logistic regression":
                                coef, intercept = fitted.coefficients.toArray(), fitted.intercept
                                iterations = fitted.summary.totalIterations
                                prediction = (vx @ coef + intercept > 0).astype(int)
                                if metrics["confusion"] != evaluate(vy,prediction)["confusion"]:
                                    raise ValueError("Exported Spark coefficients give different validation decisions.")
                        row = dict(model=kind, trial=trial, method=method, seconds=elapsed,
                                   validation_macro_f1=metrics["macro_f1"], validation_accuracy=metrics["accuracy"])
                        if kind == "Logistic regression":
                            logits = x @ coef + intercept
                            loss = np.dot(wt, np.logaddexp(0., logits) - y*logits)/mass + .5*REG*np.dot(coef,coef)
                            row.update(objective=float(loss), iterations=iterations)
                            pred_cache[method] = prediction
                        records.append(row)
                        print(f"{kind} / {trial} / {method}: {elapsed:.3f} s, validation macro F1 {metrics['macro_f1']:.6f}", flush=True)
            comparisons = {}
            for kind in ("Logistic regression", "Random forest"):
                active = [r for r in records if r["model"] == kind]
                times = {m: statistics.median(r["seconds"] for r in active if r["method"] == m) for m in METHODS}
                comparisons[kind] = dict(serial_seconds=times[METHODS[0]], spark_seconds=times[METHODS[1]],
                                         speedup=times[METHODS[0]]/times[METHODS[1]],
                                         trials_per_method=len(active)//2,
                                         validation_f1={m: next(r["validation_macro_f1"] for r in active if r["method"]==m) for m in METHODS})
            lr = [r for r in records if r["model"] == "Logistic regression"]
            gap = max(r["objective"] for r in lr)-min(r["objective"] for r in lr)
            agreement = float(np.mean(pred_cache[METHODS[0]] == pred_cache[METHODS[1]]))
            if gap > 0.0001 or agreement < .995:
                raise ValueError(f"The logistic fits do not agree closely enough: loss spread={gap}, agreement={agreement}.")
            save_json(results/"spark_training_benchmark.json",
                      dict(comparisons=comparisons, trials=records, train_rows=len(y), validation_rows=len(vy),
                           features=x.shape[1], spark=spark.version, sklearn=sklearn.__version__,
                           slots=8, baseline_threads=1, class_weights=weights.tolist(), lr_penalty=REG,
                           sklearn_c=1/(REG*mass), lr_objective_spread=gap, lr_validation_agreement=agreement,
                           forest=dict(trees=24, max_depth=9, spark_bins=16, seed=SEED),
                           scope="Complete fit on prepared features. Common scaling, input loading, and scoring occur outside the timer."))
        finally:
            train.unpersist()
            valid.unpersist()
            spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    run(parser.parse_args().root.resolve())
