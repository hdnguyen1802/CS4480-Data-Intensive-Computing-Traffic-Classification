"""Check the saved report results and the data splits from the original run."""
import json
from pathlib import Path

import pandas as pd

from course_data import REFERENCE_SPLITS, SPLIT_COUNTS, TOTAL_IMAGES, VEHICLES, split_for
from gallery import DECISION_EXAMPLES
from model_tools import evaluate
from summarize_parallel_cpu import summarize


REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_record(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def check_splits():
    rows = pd.read_parquet(REFERENCE_SPLITS)
    require(len(rows) == TOTAL_IMAGES and rows.image_id.is_unique, "Unexpected image IDs.")
    require(rows.pixel_sha256.map(split_for).eq(rows.split).all(), "The split keys do not match.")
    require(rows.pixel_sha256.nunique() == 511854, "Unexpected number of exact image groups.")
    groups = rows.assign(label=rows.original_class.isin(VEHICLES).astype(int)).groupby("split")
    require({name: block.label.value_counts().to_dict() for name, block in groups} == SPLIT_COUNTS,
            "The class counts in the splits differ from the report.")
    return rows.loc[rows.split.eq("test"), ["image_id", "original_class"]]


def check_predictions(folder, test):
    scores = pd.read_csv(folder / "test_model_comparison.csv.gz", dtype={"image_id": str})
    merged = test.merge(scores, on=["image_id", "original_class"], validate="one_to_one")
    require(len(merged) == len(scores) == len(test) == 76459, "The test IDs or labels differ.")
    require(merged.original_class.isin(VEHICLES).eq(merged.label).all(), "The binary labels differ.")
    require(merged.spark_lr_veh.gt(0.50).eq(merged.spark_lr).all(), "The Spark score cutoff differs.")
    examples = merged.set_index("image_id").loc[list(DECISION_EXAMPLES), "spark_lr_veh"]
    require(round(examples["00055145"], 3) == 0.334 and round(examples["00607725"], 3) == 0.675,
            "The example scores differ from Figure 7.")
    logistic = evaluate(merged.label, merged.spark_lr)
    forest = evaluate(merged.label, merged.spark_rf)
    require(logistic["confusion"] == [[22183, 1695], [1896, 50685]], "Different logistic decisions.")
    require(round(forest["accuracy"] * 100, 2) == 92.80 and round(forest["macro_f1"], 3) == 0.913,
            "Different forest scores.")
    for limit, missed, false in ((0.30, 807, 3339), (0.70, 4016, 761)):
        vehicle = merged.spark_lr_veh.gt(limit)
        require((merged.label.eq(1) & ~vehicle).sum() == missed, "Different vehicle miss count.")
        require((merged.label.eq(0) & vehicle).sum() == false, "Different false alarm count.")
    print(f"Spark logistic test accuracy {logistic['accuracy']:.2%}, macro F1 {logistic['macro_f1']:.3f}.")


def check_server_timings(folder):
    hog = read_record(folder, "spark_hog_benchmark.json")["comparisons"]["All images"]
    control = read_record(folder, "cpu_controls.json")
    export = read_record(folder, "spark_feature_check.json")
    training = read_record(folder, "spark_training_benchmark.json")["comparisons"]
    require(hog["checksum"] == control["hog_checksum"] == export["checksum"], "HOG checksums differ.")
    require(export["rows"] == TOTAL_IMAGES and export["partitions"] == 64, "The HOG export is incomplete.")
    observed = [(hog["serial_seconds"], control["hog_seconds"], hog["spark_seconds"])]
    for name in ("Logistic regression", "Random forest"):
        observed.append((training[name]["serial_seconds"], control["training_seconds"][name],
                         training[name]["spark_seconds"]))
    require([[round(value, 2) for value in row] for row in observed] ==
            [[578.07, 75.20, 76.53], [32.00, 7.45, 23.50], [271.94, 51.30, 36.18]],
            "The server times differ from the report.")


def check_local_timings(folder):
    recorded = pd.read_csv(folder / "summary.csv")
    evidence = summarize(folder, [1, 2, 4, 8])
    pd.testing.assert_frame_equal(pd.DataFrame(evidence["rows"]), recorded, check_dtype=False)
    checks = evidence["checks"]
    require(len(recorded) == 36 and checks["hog_equal"] and checks["logistic_prediction_hashes"] == 1
            and checks["forest_hadoop_conventional_predictions_equal"], "The Windows records differ.")
    print("Verified the server comparison and all 36 Windows timing records.")


if __name__ == "__main__":
    check_predictions(REFERENCE / "server", check_splits())
    check_server_timings(REFERENCE / "server")
    check_local_timings(REFERENCE / "local")
