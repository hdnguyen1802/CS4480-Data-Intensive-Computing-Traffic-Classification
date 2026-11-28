"""Report parallel task time for Logistic Regression and Random Forest."""
import argparse
import math
from pathlib import Path

from summarize_phase_profile import one_or_many, task_overlap_rows
from summarize_training_profile import load_json, read_spark_log, write_csv


def timing(framework, work, one=0.0, many=0.0, outside=0.0):
    return dict(framework=framework, work=work, one_task_seconds=one,
                multiple_tasks_seconds=many, other_seconds=outside, seconds=one + many + outside)


def fit(record, workload):
    trial, = [row for row in record["trials"] if row["workload"] == workload]
    return trial


def hadoop_logistic(run):
    counters = run["hadoop"]
    one = counters["one_mapper_active_ns"]
    many = counters["multiple_mappers_active_ns"]
    maps = counters["mapper_body_wall_ns"]
    reduce = counters["reducer_body_ns"]
    wall = counters["job_wall_ns"]
    if one + many != maps:
        raise ValueError("The Hadoop mapper counters do not add up.")
    return [
        timing("Hadoop", f"Read features and calculate gradients in {run['gradient_jobs']} map phases",
               one / 1e9, many / 1e9),
        timing("Hadoop", "One reducer per job adds and writes the partial gradients", one=reduce / 1e9),
        timing("Hadoop", "Other time inside the MapReduce jobs", outside=(wall - maps - reduce) / 1e9),
        timing("Hadoop", "Other fit time outside the MapReduce jobs", outside=run["seconds"] - wall / 1e9),
    ]


def hadoop_forest(run, overlap):
    wall = run["hadoop"]["job_wall_ns"] / 1e9
    maps = run["hadoop"]["mapper_body_wall_ns"] / 1e9
    pull = run["model_collection_seconds"]
    return [
        timing("Hadoop", "24 map tasks start workers, train one tree each, and save the trees",
               overlap["one_task_seconds"], overlap["multiple_tasks_seconds"]),
        timing("Hadoop", "Other time inside the map-only job", outside=wall - maps),
        timing("Hadoop", "Driver loads the saved trees in order", outside=pull),
        timing("Hadoop", "Other fit time outside the map-only job", outside=run["seconds"] - wall - pull),
    ]


def spark_rows(workload, run, jobs, overlap):
    selected = [job for job in jobs if job["group"] == f"{workload}-1"]
    if len(selected) != run["spark_jobs"]:
        raise ValueError(f"The event log does not contain every Spark {workload} job.")
    groups = {
        "logistic": ("training statistics", "gradient"),
        "forest": ("input checks and tree metadata", "candidate split points", "tree split selection"),
    }
    rows = []
    for phase in groups[workload]:
        phase_jobs = [job for job in selected if job["phase"] == phase]
        wall = sum(job["job_seconds"] for job in phase_jobs)
        count = f"{len(phase_jobs)} {'job' if len(phase_jobs) == 1 else 'jobs'}"
        if workload == "logistic":
            active = 0.0
            for work in ("calculate partial results", "combine partial results"):
                row = overlap[f"Spark {phase}, {work}"]
                one, many = row["one_task_seconds"], row["multiple_tasks_seconds"]
                rows.append(timing("Spark", f"{phase.capitalize()} ({count}): {work}", one, many))
                active += one + many
            rows.append(timing("Spark", f"{phase.capitalize()}: time with no active task", outside=wall - active))
        else:
            counts = [one_or_many(job["task_spans"]) for job in phase_jobs]
            one, many = (sum(values) / 1000 for values in zip(*counts))
            rows.append(timing("Spark", f"{phase.capitalize()} ({count})", one, many, wall - one - many))
    rows.append(timing("Spark", "Other fit time outside Spark jobs",
                       outside=run["seconds"] - sum(job["job_seconds"] for job in selected)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hadoop_logistic", type=Path)
    parser.add_argument("hadoop_forest", type=Path)
    parser.add_argument("spark_profile", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Directory for the rebuilt tables.")
    args = parser.parse_args()
    logistic = load_json(args.hadoop_logistic / "hadoop-08.json")
    forest = load_json(args.hadoop_forest / "hadoop-08.json")
    spark = load_json(args.spark_profile / "spark-08.json")
    for record in (forest, spark):
        for key in ("input", "host", "workers", "cpu_ids"):
            if record[key] != logistic[key]:
                raise ValueError(f"The run records have different values for {key}.")
    hadoop_log = fit(logistic, "logistic")
    hadoop_rf = fit(forest, "forest")
    prior_hadoop = fit(load_json(args.spark_profile / "hadoop-08.json"), "logistic")
    if prior_hadoop["prediction_checksum"] != hadoop_log["prediction_checksum"]:
        raise ValueError("The Hadoop Logistic Regression predictions changed.")
    event_log, = [file for file in (args.spark_profile / "spark-events").iterdir()
                  if file.name.startswith("local-") and "." not in file.name]
    jobs = list(read_spark_log(event_log))
    overlap = {row["work"]: row for row in task_overlap_rows(hadoop_rf, jobs)}
    lines = [
        "# Task Overlap During Training",
        "",
        "Each fit used eight cores and 359,463 training images on the same Windows laptop. "
        "Hadoop Logistic Regression and Random Forest use their respective profiled reruns. "
        "Both Spark tables use the same previously saved event log.",
        "",
    ]
    data = []
    for workload, name, h_run, h_rows in [
        ("logistic", "Logistic Regression", hadoop_log, hadoop_logistic(hadoop_log)),
        ("forest", "Random Forest", hadoop_rf, hadoop_forest(hadoop_rf, overlap["Hadoop map workers"])),
    ]:
        lines.extend([f"## {name}", "",
                      "| Framework | Work | One task (s) | Two or more tasks (s) | Other time (s) | Total (s) |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        s_run = fit(spark, workload)
        for run, rows in ((h_run, h_rows), (s_run, spark_rows(workload, s_run, jobs, overlap))):
            if min(row["other_seconds"] for row in rows) < -1e-8:
                raise ValueError(f"Some time intervals overlap unexpectedly for {name}.")
            if not math.isclose(sum(row["seconds"] for row in rows), run["seconds"], abs_tol=1e-8):
                raise ValueError(f"Rows do not match the full fit time for {name}.")
            for row in rows:
                data.append(dict(model=name, **row))
                cells = [f"{row[key]:.3f}" if abs(row[key]) > 1e-8 else "—" for key in (
                    "one_task_seconds", "multiple_tasks_seconds", "other_seconds", "seconds")]
                lines.append(f"| {row['framework']} | {row['work']} | " + " | ".join(cells) + " |")
            totals = [sum(row[key] for row in rows) for key in
                      ("one_task_seconds", "multiple_tasks_seconds", "other_seconds")]
            lines.append(f"| **{rows[0]['framework']}** | **Total fit time** | "
                         + " | ".join(f"**{value:.3f}**" for value in (*totals, run["seconds"])) + " |")
        lines.append("")
    lines.extend([
        "The task columns show overlap in the measured task intervals. Hadoop times the mapper "
        "and reducer work shown in the table. Spark uses task launch and finish times from its "
        "event log. These spans can include data reads and waits.",
        "",
        "Other time includes gaps, work outside the timed parts of the jobs, and work on the "
        "driver. It does not give the time when exactly one CPU core did work.",
        "",
        "Hadoop ran up to eight map tasks at a time. Spark ran the 55 gradient jobs in order. "
        "Inside each gradient job, Spark ran 21 tasks to calculate partial gradients, followed by "
        "four tasks to combine them.",
        "",
        "Input preparation and validation ran outside the fit timer. Rounding can affect the sums.",
        "",
    ])
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "model_task_overlap.csv", data)
    (args.output / "model_task_overlap.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
