"""Check the data splits and results in the final course report."""
import argparse
import json
from pathlib import Path

import pandas as pd

from course_data import REFERENCE_SPLITS, SPLIT_COUNTS, TOTAL_IMAGES, VEHICLES, split_for
from model_tools import evaluate
from summarize_report import CORES, MODEL_NAMES, SPARK


SCALING = {
    ("hog", "Conventional"): (557.25, 281.59, 145.35, 77.21, 7.22),
    ("hog", "Hadoop MapReduce"): (484.83, 260.23, 144.06, 73.79, 6.57),
    ("hog", SPARK): (566.22, 285.77, 168.11, 88.14, 6.42),
    ("logistic", "Conventional"): (43.48, 29.51, 24.24, 22.65, 1.92),
    ("logistic", "Hadoop MapReduce"): (172.14, 169.20, 104.10, 63.42, 2.71),
    ("logistic", SPARK): (131.31, 117.25, 87.30, 46.42, 2.83),
    ("forest", "Conventional"): (530.27, 298.53, 165.71, 67.73, 7.83),
    ("forest", "Hadoop MapReduce"): (284.29, 235.42, 213.35, 103.21, 2.75),
    ("forest", SPARK): (127.63, 135.13, 76.96, 48.14, 2.65),
}
BREAKDOWN = {
    ("logistic", "Hadoop"): (41.636, 0.052, 21.125, 0.611, 63.424),
    ("logistic", "Spark"): (3.898, 37.819, 2.867, 1.832, 46.416),
    ("forest", "Hadoop"): (101.529, 1.338, 0.286, 0.053, 103.207),
    ("forest", "Spark"): (6.871, 9.365, 30.945, 0.956, 48.137),
}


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
    majority = evaluate(merged.label, [1] * len(merged))
    logistic = evaluate(merged.label, merged.spark_lr)
    forest = evaluate(merged.label, merged.spark_rf)
    for score, expected in ((majority, (68.77, 0.407)), (logistic, (95.30, 0.945)), (forest, (92.80, 0.913))):
        require((round(score["accuracy"] * 100, 2), round(score["macro_f1"], 3)) == expected,
                "Test scores differ from Table 3.")
    require(logistic["confusion"] == [[22183, 1695], [1896, 50685]], "Confusion matrix differs from Figure 5.")
    print("Verified the three test scores in Table 3 and the confusion matrix in Figure 5.")


def check_model_selection(folder):
    trials = read_record(folder, "spark_models.json")
    settings = {(row["model"], row["setting"], row["weight_power"]) for row in trials["candidates"]}
    require(settings == {("spark_lr", 0.10, 0), ("spark_lr", 0.10, 0.5),
                         ("spark_rf", 5, 0.5), ("spark_rf", 9, 0.5)},
            "Candidate settings differ from Table 2.")
    for model, setting, score in (("spark_lr", 0.10, 0.9449), ("spark_rf", 9, 0.9126)):
        winner = trials["winners"][model]
        observed = (winner["setting"], winner["weight_power"], round(winner["validation"]["macro_f1"], 4))
        require(observed == (setting, 0.5, score), "Selected settings or validation scores differ from Table 2.")
    print("Verified the model settings and validation scores in Table 2.")


def check_performance_tables(folder):
    scaling = pd.read_csv(folder / "table4.csv").set_index(["workload", "method"])
    require(len(scaling) == len(SCALING) and scaling.index.is_unique, "Unexpected or duplicate rows in Table 4.")
    columns = [f"cores_{n}_seconds" for n in CORES] + ["speedup"]
    for (workload, method), expected in SCALING.items():
        row = scaling.loc[(MODEL_NAMES[workload], method), columns]
        require(tuple(round(value, 2) for value in row) == expected,
                f"Table 4 differs for {workload} with {method}.")
    breakdown = pd.read_csv(folder / "table5.csv")
    require(len(breakdown) == sum(map(len, BREAKDOWN.values())), "Unexpected number of rows in Table 5.")
    for (workload, framework), expected in BREAKDOWN.items():
        group = breakdown[(breakdown.workload == MODEL_NAMES[workload]) & (breakdown.framework == framework)]
        require(tuple(round(value, 3) for value in group.seconds) == expected,
                f"Table 5 differs for {workload} with {framework}.")
    print("Verified all values in Tables 4 and 5.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, help="Saved results from Spark model selection and test analysis.")
    parser.add_argument("--tables", type=Path, help="Saved Table 4 and Table 5 CSV files from summarize_report.py.")
    args = parser.parse_args()
    test_split = check_splits()
    print("Verified all 512,902 image split records.")
    if args.evaluation:
        check_model_selection(args.evaluation)
        check_predictions(args.evaluation, test_split)
    if args.tables:
        check_performance_tables(args.tables)
