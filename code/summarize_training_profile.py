"""Build elapsed-time tables from the local Hadoop counters and Spark event log."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


MODELS = {"logistic": "Logistic Regression", "forest": "Random Forest"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_part(parts, label, seconds):
    if seconds < -0.005:
        raise ValueError(f"Negative elapsed time for {label}: {seconds:.6f} s")
    parts.append({"phase": label, "seconds": seconds})


def hadoop_parts(workload, run):
    counters = run["hadoop"]
    job_wall = counters["job_wall_ns"] / 1e9
    mapper = counters["mapper_body_wall_ns"] / 1e9
    reducer = counters["reducer_body_ns"] / 1e9
    parts = []
    if workload == "logistic":
        jobs = run["gradient_job_profiles"]
        if len(jobs) != run["gradient_jobs"]:
            raise ValueError("Hadoop did not record every gradient job.")
        if any(sum(job[key] for job in jobs) != counters[key]
               for key in ("job_wall_ns", "mapper_body_wall_ns", "reducer_body_ns")):
            raise ValueError("Hadoop per-job times do not match the totals.")
        add_part(parts, "Mapper feature reads and gradient calculations", mapper)
        add_part(parts, "Reducer sums and writes", reducer)
        add_part(parts, "Other time inside the MapReduce jobs", job_wall - mapper - reducer)
        add_part(parts, "Work outside the MapReduce jobs", run["seconds"] - job_wall)
    else:
        if reducer != 0 or counters["reduce_input_records"] != 0:
            raise ValueError("The Hadoop forest job should have no reducer.")
        collection = run["model_collection_seconds"]
        add_part(parts, "Tree workers active (startup, input, training, and model writes)", mapper)
        add_part(parts, "Other time inside the map-only job", job_wall - mapper)
        add_part(parts, "Load the fitted trees on the driver", collection)
        add_part(parts, "Other work outside the map-only job", run["seconds"] - job_wall - collection)
    return parts


def interval_ms(spans):
    elapsed = 0
    covered_until = 0
    for start, end in sorted(spans):
        elapsed += max(0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return elapsed


def spark_job_phase(group, stage):
    if group == "logistic-1":
        return "gradient" if "RDDLossFunction.scala" in stage["Stage Name"] else "training statistics"
    details = stage["Details"]
    if "RandomForest$.findBestSplits(" in details:
        return "tree split selection"
    if "RandomForest$.findSplitsBySorting(" in details:
        return "candidate split points"
    return "input checks and tree metadata"


def read_spark_log(path):
    jobs = {}
    stages = defaultdict(list)
    finished = False
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            name = event["Event"]
            if name == "SparkListenerJobStart":
                group = (event.get("Properties") or {}).get("spark.jobGroup.id")
                if group in {"logistic-1", "forest-1"}:
                    stages_in_job = event["Stage Infos"]
                    terminal = max(stages_in_job, key=lambda stage: stage["Stage ID"])
                    jobs[event["Job ID"]] = {
                        "job_id": event["Job ID"], "group": group,
                        "phase": spark_job_phase(group, terminal), "call_site": terminal["Stage Name"],
                        "stage_ids": event["Stage IDs"],
                        "start_unix_ms": event["Submission Time"],
                        "stage_plan": {stage["Stage ID"]: (stage["Parent IDs"], stage["Number of Tasks"])
                                       for stage in stages_in_job},
                    }
            elif name == "SparkListenerJobEnd" and event["Job ID"] in jobs:
                if event["Job Result"]["Result"] != "JobSucceeded":
                    raise ValueError(f"Spark job {event['Job ID']} failed.")
                jobs[event["Job ID"]]["end_unix_ms"] = event["Completion Time"]
            elif name == "SparkListenerTaskEnd":
                task = event["Task Info"]
                stages[event["Stage ID"]].append((task["Launch Time"], task["Finish Time"]))
            elif name == "SparkListenerApplicationEnd":
                finished = True
    if not finished:
        raise ValueError("The Spark event log does not include application shutdown.")
    for job in jobs.values():
        start, end = job["start_unix_ms"], job["end_unix_ms"]
        job["stage_spans"] = {
            stage: [(max(start, launch), min(end, finish)) for launch, finish in stages[stage]
                    if launch < end and finish > start] for stage in job["stage_ids"]
        }
        job["task_spans"] = [span for spans in job["stage_spans"].values() for span in spans]
        job["job_seconds"] = (end - start) / 1000
        job["task_active_seconds"] = interval_ms(job["task_spans"]) / 1000
    return jobs.values()


def spark_parts(workload, run, all_jobs):
    jobs = [job for job in all_jobs if job["group"] == f"{workload}-1"]
    if len(jobs) != run["spark_jobs"]:
        raise ValueError(f"The job count for Spark {workload} does not match its fit record.")
    name = "gradient" if workload == "logistic" else "tree split selection"
    primary = [job for job in jobs if job["phase"] == name]
    if not primary:
        raise ValueError(f"No {name} jobs found in the Spark event log.")

    job_seconds = sum(job["job_seconds"] for job in jobs)
    if abs(job_seconds - interval_ms((job["start_unix_ms"], job["end_unix_ms"]) for job in jobs) / 1000) > 1e-8:
        raise ValueError(f"Spark {workload} jobs overlap. Check the recorded intervals.")
    primary_seconds = sum(job["job_seconds"] for job in primary)
    active_seconds = interval_ms(span for job in primary for span in job["task_spans"]) / 1000
    parts = []
    add_part(parts, f"Active Spark tasks in {name} jobs", active_seconds)
    add_part(parts, f"Time with no active task in {name} jobs", primary_seconds - active_seconds)
    for phase in dict.fromkeys(job["phase"] for job in jobs if job["phase"] != name):
        seconds = sum(job["job_seconds"] for job in jobs if job["phase"] == phase)
        add_part(parts, phase.capitalize(), seconds)
    add_part(parts, "Fit time outside Spark jobs", run["seconds"] - job_seconds)
    return parts, len(primary)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("event_log", type=Path)
    args = parser.parse_args()
    work = args.run_dir
    raw = {engine: load_json(work / f"{engine}-08.json") for engine in ("hadoop", "spark")}
    for field in ("host", "input", "cpu_ids", "workers"):
        if raw["hadoop"][field] != raw["spark"][field]:
            raise ValueError(f"Expected matching {field} in the two run records.")

    all_jobs = list(read_spark_log(args.event_log))
    details = [{k: v for k, v in job.items() if k not in {"task_spans", "stage_spans", "stage_plan"}}
               for job in all_jobs]
    for detail in details:
        detail["stage_ids"] = " ".join(map(str, detail["stage_ids"]))
    write_csv(work / "spark_jobs.csv", details)

    source = raw["hadoop"]
    inputs = source["input"]
    heading = "# Hadoop and Spark Training Time on Windows"
    setting = (
        f"Eight CPU cores on the {source['host']['cpu'].strip()} Windows laptop. "
        f"Each fit used all {inputs['train_rows']:,} training images. "
        f"The full dataset contains {inputs['images']:,} images. "
        "We ran one fit per model and framework. We prepared the inputs before the timer "
        "and ran validation after it."
    )
    report = [heading, "", setting, ""]
    rows = []
    metrics = []
    for workload, title in MODELS.items():
        report.extend([f"## {title}", "", "| Framework | Work | Seconds |",
                       "| --- | --- | ---: |"])
        for engine, label in (("hadoop", "Hadoop"), ("spark", "Spark")):
            run, = [trial for trial in raw[engine]["trials"] if trial["workload"] == workload]
            if engine == "hadoop":
                parts = hadoop_parts(workload, run)
                active_jobs = run["gradient_jobs"] if workload == "logistic" else 1
            else:
                parts, active_jobs = spark_parts(workload, run, all_jobs)
            if abs(sum(part["seconds"] for part in parts) - run["seconds"]) > 1e-8:
                raise ValueError(f"Elapsed times do not add up for {engine} {workload}.")
            for part in parts + [{"phase": "Total fit time", "seconds": run["seconds"]}]:
                rows.append(dict(model=title, framework=label, **part))
                report.append(f"| {label} | {part['phase']} | {part['seconds']:.2f} |")
            metrics.append({
                "model": title, "framework": label, "fit_seconds": run["seconds"],
                "training_jobs": active_jobs, "accuracy": run["accuracy"],
                "macro_f1": run["macro_f1"], "prediction_checksum": run.get("prediction_checksum"),
            })
        report.append("")

    report.extend([
        "The Hadoop and Spark timers count overlapping work once. A Spark task can include "
        "data reads and writes as well as calculations. The two frameworks record different events.",
        "",
        "The Hadoop forest uses one map-only job with 24 map tasks, one per tree. "
        "For the Spark forest, findSplitsBySorting finds candidate split points. "
        "findBestSplits selects splits to build the trees. Spark assigns gradient jobs by "
        "the call site in RDDLossFunction.scala. See spark_jobs.csv for each job and its phase.",
        "",
        "Rounding can change the sum of the displayed rows.",
        "",
    ])
    (work / "timing_tables.md").write_text("\n".join(report), encoding="utf-8")
    write_csv(work / "timing_breakdown.csv", rows)
    (work / "timing_summary.json").write_text(json.dumps({
        "host": source["host"], "cpu_ids": source["cpu_ids"], "input": inputs,
        "raw_spark_event_log": args.event_log.name, "timing": rows, "metrics": metrics,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
