"""Check the CPU trial grid and plot times and speedup from the raw records."""
import argparse
import csv
import json
import statistics
from pathlib import Path

from course_data import save_json


METHODS = {"conventional": "Conventional", "hadoop": "Hadoop MapReduce", "spark": "Spark"}
WORKLOADS = {"hog": "HOG extraction", "logistic": "Logistic regression", "forest": "Random forest"}


def summarize(folder, cores):
    cells = {(method, n): json.loads((folder / f"{method}-{n:02d}.json").read_text(encoding="utf-8"))
             for method in METHODS for n in cores}
    first = cells["conventional", cores[0]]
    data, host = first["input"], first["host"]
    for (method, n), cell in cells.items():
        if (cell["input"], cell["host"], cell["method"], cell["workers"]) != (data, host, method, n):
            raise ValueError(f"Different data, host, or worker count for {method} at {n} workers.")
        if cell["cpu_ids"] != cells["conventional", n]["cpu_ids"]:
            raise ValueError(f"Different CPUs at {n} workers.")

    rows = []
    for stage in WORKLOADS:
        for method in METHODS:
            for n in cores:
                trials = [trial for trial in cells[method, n]["trials"] if trial["workload"] == stage]
                repeats = len(trials)
                if repeats == 0 or sorted(t["trial"] for t in trials) != list(range(1, repeats+1)):
                    raise ValueError(f"Missing or duplicate {stage} trials for {method} at {n} workers.")
                times = [t["seconds"] for t in trials]
                if min(times) <= 0:
                    raise ValueError("Times must be positive.")
                if stage == "hog" and {t["checksum"] for t in trials} != {data["feature_checksum"]}:
                    raise ValueError("HOG outputs differ.")
                median = statistics.median(times)
                if n == 1:
                    serial = median
                speedup = serial/median
                row = dict(workload=stage, method=method, workers=n, repeats=repeats, median_seconds=median,
                           min_seconds=min(times), max_seconds=max(times), speedup=speedup, efficiency=speedup/n)
                if stage == "hog":
                    row["images_per_second"] = data["images"]/median
                else:
                    row["valid_accuracy"] = statistics.median(t["accuracy"] for t in trials)
                    row["valid_macro_f1"] = statistics.median(t["macro_f1"] for t in trials)
                rows.append(row)

    scores = [t for cell in cells.values() for t in cell["trials"] if t["workload"] == "logistic"]
    loss_gap = max(t["objective"] for t in scores) - min(t["objective"] for t in scores)
    if loss_gap > 1e-4:
        raise ValueError(f"Logistic regression objective differs by {loss_gap:g}.")
    forest_hashes = {t["prediction_checksum"] for (method, _), cell in cells.items() if method != "spark"
                     for t in cell["trials"] if t["workload"] == "forest"}
    checks = dict(hog_equal=True, logistic_loss_spread=loss_gap,
                  logistic_prediction_hashes=len({t["prediction_checksum"] for t in scores}),
                  forest_hadoop_conventional_predictions_equal=len(forest_hashes) == 1)
    return dict(input=data, host=host, rows=rows, checks=checks)


def plot(folder, result, cores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 13, "axes.labelsize": 12, "axes.titlesize": 15, "legend.fontsize": 13})
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.9), sharex="col", layout="constrained")
    fields = ("median_seconds", "speedup")
    for column, (stage, label) in enumerate(WORKLOADS.items()):
        for method, color, marker in zip(METHODS, ("#1a587c", "#b4651e", "#1f7459"), ("o", "s", "^")):
            rows = [r for r in result["rows"] if r["workload"] == stage and r["method"] == method]
            for i, field in enumerate(fields):
                axes[i, column].plot(cores, [r[field] for r in rows], label=METHODS[method],
                                     color=color, marker=marker, linewidth=2, markersize=6)
        axes[0, column].set_title(label, loc="left", fontweight="bold")
        times = [r["median_seconds"] for r in result["rows"] if r["workload"] == stage]
        if max(times) / min(times) > 12:
            axes[0, column].set_yscale("log")
            axes[0, column].set_ylabel("Time (s, log scale)")
        else:
            axes[0, column].set_ylim(bottom=0)
            axes[0, column].set_ylabel("Time (s)")
        axes[1, column].plot(cores, cores, color="#70777b", linestyle="--", label="Ideal speedup")
        axes[1, column].set_xticks(cores)
        axes[1, column].set_xlabel("CPU workers")
    axes[1, 0].set_ylabel("Speedup over one worker")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(folder / "cpu_scaling.png", dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()
    if args.cores[0] != 1 or sorted(set(args.cores)) != args.cores:
        parser.error("Enter distinct worker counts in ascending order, starting at one.")
    outcome = summarize(args.folder, args.cores)
    save_json(args.folder / "summary.json", outcome)
    with (args.folder / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in outcome["rows"] for key in row))
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(outcome["rows"])
    plot(args.folder, outcome, args.cores)
