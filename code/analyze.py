"""Create the binary prediction files and the evidence used in each figure."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from course_data import LABELS, TOTAL_IMAGES, save_json
from model_tools import evaluate
from gallery import select_gallery, export_sources


MODEL_NAMES = {"spark_lr": "Spark logistic regression", "spark_rf": "Spark random forest"}
PRIMARY_MODEL = "spark_lr"

CUES = {"strength":"Mean edge strength", "contrast":"Contrast", "center":"Center edge share",
        "aspect":"Width / height", "bias":"Vertical edge bias", "brightness":"Mean brightness"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_model(root, meta):
    work, results = root/"work", root/"results"
    spark = read_json(results/"spark_models.json")
    settings = spark["winners"]
    primary = PRIMARY_MODEL
    predictions = pd.read_parquet(work/"spark_predictions")
    frame = meta.merge(predictions,on="row",validate="one_to_one").sort_values("row").reset_index(drop=True)
    if len(frame)!=TOTAL_IMAGES or not np.array_equal(frame.row,np.arange(TOTAL_IMAGES)):
        raise ValueError("Predictions do not cover the eligible images exactly once.")
    valid = frame[frame.split=="validation"]
    test = frame[frame.split=="test"]
    metrics = {}
    for k in MODEL_NAMES:
        sc = frame[k+"_veh"].to_numpy()
        if not np.isfinite(sc).all() or (sc<0).any() or (sc>1).any():
            raise ValueError(f"Invalid vehicle scores for {k}.")
        if abs(evaluate(valid.label,valid[k])["macro_f1"]-settings[k]["validation"]["macro_f1"])>1e-4:
            raise ValueError(f"The exported {k} model differs from validation.")
        metrics[k] = evaluate(test.label,test[k])
    metrics["always_vehicle"] = evaluate(test.label,np.ones(len(test),dtype=int))
    by_number = dict(enumerate(LABELS))
    output = frame[["image_id","original_class","split"]].copy()
    output["true_class"] = frame.label.map(by_number)
    output["prediction"] = frame[primary].map(by_number)
    output["vehicle_score"] = frame[primary+"_veh"]
    output.to_csv(results/"image_predictions.csv.gz",index=False,float_format="%.8g")
    test[["image_id","original_class","label",*MODEL_NAMES,*[k+"_veh" for k in MODEL_NAMES]]].to_csv(
        results/"test_model_comparison.csv.gz",index=False,float_format="%.8g")
    frame["prediction"] = frame[primary].astype(int)
    frame["vehicle_score"] = frame[primary+"_veh"]
    return frame, {"primary":primary,"names":MODEL_NAMES,"validation_settings":settings,"test":metrics}


def measure_cues(train,test,results):
    rows = []
    for key,name in CUES.items():
        orientation = 1 if roc_auc_score(train.label,train[key])>=.5 else -1
        auc = roc_auc_score(test.label,orientation*test[key])
        rows.append(dict(cue=key,name=name,auc=float(auc),higher_values_favor=LABELS[int(orientation>0)],
                         test_images=len(test)))
    rows.sort(key=lambda r:r["auc"], reverse=True)
    pd.DataFrame(rows).to_csv(results/"single_cue_auc.csv",index=False)
    return rows


def error_tables(test, results):
    threshold_rows=[]
    y=test.label.to_numpy()
    scores=test.vehicle_score.to_numpy()
    for t in np.arange(1,10)/10:
        pred = scores > t
        miss=int(((y==1)&~pred).sum()); false=int(((y==0)&pred).sum())
        threshold_rows.append(dict(threshold=float(t),missed_vehicle=miss,false_vehicle=false,
                                   vehicle_miss_rate=miss/int((y==1).sum()),background_false_rate=false/int((y==0).sum())))
        if t==.5 and not np.array_equal(pred,test.prediction):
            raise ValueError("The threshold figure does not match the exported decisions at 0.5.")
    pd.DataFrame(threshold_rows).to_csv(results/"thresholds.csv",index=False)
    vehicles=test[test.label==1]
    types=[]
    for name,g in vehicles.groupby("original_class"):
        missed=int((g.prediction==0).sum())
        types.append(dict(source_type=name,images=len(g),missed=missed,error_rate=missed/len(g)))
    types.sort(key=lambda x:x["error_rate"],reverse=True)
    pd.DataFrame(types).to_csv(results/"vehicle_types.csv",index=False)
    return threshold_rows,types


def measure_edges(pixels, meta, results):
    """Measure each image and average the cell shares for each training class."""
    strengths = np.empty(len(meta), dtype=np.float32)
    centers = np.empty_like(strengths)
    biases = np.empty_like(strengths)
    maps = np.zeros((2, 8, 8), dtype=np.float64)
    counts = np.zeros(2, dtype=int)
    training = meta.split.eq("train").to_numpy()
    labels = meta.label.to_numpy()

    for lo in range(0, len(meta), 1024):
        hi = min(lo + 1024, len(meta))
        gray = pixels[lo:hi].astype(np.float32)
        gx, gy = np.zeros_like(gray), np.zeros_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
        strength = np.sqrt(gx**2 + gy**2)
        mass = strength.reshape(-1, 8, 8, 8, 8).mean(axis=(2, 4))
        spatial = mass / np.maximum(mass.sum(axis=(1, 2), keepdims=True), 1e-12)
        horizontal = np.abs(gx).sum(axis=(1, 2))
        vertical = np.abs(gy).sum(axis=(1, 2))
        strengths[lo:hi] = mass.mean(axis=(1, 2))
        centers[lo:hi] = spatial[:, 2:6, 2:6].sum(axis=(1, 2))
        biases[lo:hi] = (horizontal - vertical) / np.maximum(horizontal + vertical, 1e-12)
        for label in range(2):
            mask = training[lo:hi] & (labels[lo:hi] == label)
            maps[label] += spatial[mask].sum(axis=0, dtype=np.float64)
            counts[label] += mask.sum()
    maps /= counts[:, None, None]
    meta["aspect"] = meta.width / meta.height
    meta["strength"], meta["center"], meta["bias"] = strengths, centers, biases
    np.savez_compressed(results / "spatial_maps.npz", maps=maps, train_counts=counts)
    return {label: float(maps[i, 2:6, 2:6].sum() * 100) for i, label in enumerate(LABELS)}


def analyze(root, archive):
    work, results = root / "work", root / "results"
    meta = pd.read_parquet(work / "metadata.parquet").sort_values("row")
    pixels = np.load(work / "pixels.npy", mmap_mode="r")
    center_percent = measure_edges(pixels, meta, results)
    frame, model = select_model(root, meta)
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    model["center_percent"] = center_percent
    model["split_counts"] = frame.split.value_counts().to_dict()
    model["single_cues"] = measure_cues(train, test, results)
    model["examples"] = select_gallery(frame)
    export_sources(root, archive, model["examples"], meta)
    model["thresholds"], model["types"] = error_tables(test, results)
    table = meta.drop(columns=["offset", "bytes"])
    table.to_parquet(results / "image_measurements.parquet", index=False, compression="zstd")
    save_json(results / "analysis.json", model)
    print(f"Scored {len(frame):,} images. Test: {len(test):,}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root.resolve(), args.archive.resolve())
