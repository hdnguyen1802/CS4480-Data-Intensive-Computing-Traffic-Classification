"""Repeat the comparisons with eight non-Spark CPU workers on the same host."""
import argparse
import hashlib
import json
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark_spark_hog import describe_part
from benchmark_spark_training import normalized_rows
from course_data import SEED, TOTAL_IMAGES, save_json
from model_tools import evaluate


def one_group(block, pixel_path):
    return next(describe_part(iter([block]), pixel_path))


def run(root):
    results = root/"results"
    hg = json.loads((results/"spark_hog_benchmark.json").read_text())["comparisons"]["All images"]
    mt = json.loads((results/"spark_training_benchmark.json").read_text())
    pixels = root/"work"/"pixels.npy"
    int(np.load(pixels, mmap_mode="r").sum(dtype=np.uint64))
    bounds = np.linspace(0,TOTAL_IMAGES,65,dtype=int)
    groups = [(i,range(int(bounds[i]),int(bounds[i+1]))) for i in range(64)]
    fn = partial(one_group,pixel_path=str(pixels))
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(fn,[(i,range(4*i,4*i+4)) for i in range(8)]))
        tic = time.perf_counter()
        signatures = list(pool.map(fn,groups,chunksize=1))
        hog_time = time.perf_counter()-tic
    checksum = hashlib.sha256("".join(r[2] for r in sorted(signatures)).encode("ascii")).hexdigest()
    if checksum != hg["checksum"] or sum(r[1] for r in signatures) != TOTAL_IMAGES:
        raise ValueError("The eight-process HOG control produced different features.")
    print(f"Plain Python, eight processes: {hog_time:.3f} s, all HOG checksums match.",flush=True)
    meta = pd.read_parquet(root/"work"/"metadata.parquet", columns=["row","label","split"]).sort_values("row")
    it = meta.loc[meta.split=="train","row"].to_numpy()
    iv = meta.loc[meta.split=="validation","row"].to_numpy()
    y = meta.label.to_numpy()[it]
    vy = meta.label.to_numpy()[iv]
    wt = np.array(mt["class_weights"])[y]
    features = np.load(root/"work"/"hog.npy", mmap_mode="r")
    scaler = StandardScaler()
    for start in range(0,len(it),4096):
        scaler.partial_fit(features[it[start:start+4096]])
    # Spark's common scaler uses the sample standard deviation.
    scale = np.sqrt(scaler.var_*(len(it)/(len(it)-1)))
    x = normalized_rows(features,it,scaler.mean_,scale)
    vx = normalized_rows(features,iv,scaler.mean_,scale)
    warm = np.r_[np.flatnonzero(y==0)[:256],np.flatnonzero(y==1)[:256]]
    rows = []
    for name,trials in (("Logistic regression",3),("Random forest",1)):
        logistic = name=="Logistic regression"
        with threadpool_limits(limits=8 if logistic else 1):
            if logistic:
                LogisticRegression(C=.01,max_iter=120).fit(x[warm],y[warm])
            else:
                RandomForestClassifier(n_estimators=8,max_depth=2,n_jobs=8,random_state=SEED).fit(x[warm],y[warm])
            for trial in range(1,trials+1):
                est = (LogisticRegression(solver="lbfgs",C=mt["sklearn_c"],max_iter=120,tol=1e-6,
                                          fit_intercept=True,n_jobs=1) if logistic else
                       RandomForestClassifier(n_estimators=24,max_depth=9,max_features="sqrt",bootstrap=True,
                                              n_jobs=8,random_state=SEED))
                tic = time.perf_counter()
                fitted = est.fit(x,y,sample_weight=wt)
                elapsed = time.perf_counter()-tic
                value = evaluate(vy,fitted.predict(vx))["macro_f1"]
                row = dict(model=name,trial=trial,seconds=elapsed,validation_macro_f1=value)
                if logistic:
                    coef=fitted.coef_[0]
                    z=x@coef+fitted.intercept_[0]
                    row["objective"]=float(np.dot(wt,np.logaddexp(0,z)-y*z)/wt.sum()+.5*mt["lr_penalty"]*np.dot(coef,coef))
                    reference=next(t["objective"] for t in mt["trials"] if t["model"]==name and t["method"]=="scikit-learn")
                    if abs(reference-row["objective"])>1e-4:
                        raise ValueError("The eight-thread logistic fit does not match the reference loss.")
                rows.append(row)
                print(f"scikit-learn, eight workers / {name} / {trial}: {elapsed:.3f} s. Validation F1 {value:.5f}.",flush=True)
    training = {m:statistics.median(r["seconds"] for r in rows if r["model"]==m) for m in mt["comparisons"]}
    save_json(results/"cpu_controls.json",dict(workers=8,hog_images=TOTAL_IMAGES,hog_seconds=hog_time,
              hog_checksum=checksum,train_rows=len(y),validation_rows=len(vy),training_seconds=training,training_trials=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    run(parser.parse_args().root.resolve())
