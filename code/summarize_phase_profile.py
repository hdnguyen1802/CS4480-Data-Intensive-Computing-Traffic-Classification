"""Split Hadoop tree-worker time and Spark gradient-job time into phases."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from summarize_training_profile import interval_ms, load_json, read_spark_log, write_csv


TREE_PHASES = {
    "fit_tree": "Fit a decision tree",
    "save_tree": "Save the fitted tree",
    "bootstrap": "Sample training rows and set their weights",
    "open_inputs": "Open the feature array and read labels and weights",
    "import": "Import scikit-learn",
    "process": "Start Python, import NumPy, and exit",
}
MARKERS = ("import", "open_inputs", "bootstrap", "fit_tree", "save_tree", "finish")


def tree_spans(trace):
    process, *markers = [line.split("\t") for line in trace.splitlines()]
    if process[0] != "process" or tuple(point[0] for point in markers) != MARKERS:
        raise ValueError("Incomplete Hadoop tree trace.")
    started, finished = map(int, process[1:])
    python = [int(point[1]) for point in markers]
    java = [int(point[2]) for point in markers]
    if java != sorted(java) or python != sorted(python) or not started <= java[0] <= java[-1] <= finished:
        raise ValueError("Unexpected clock order in Hadoop tree trace.")
    # Use the worker clock for phase lengths, anchored to the earliest pipe receipt.
    offset = min(received - emitted for received, emitted in zip(java, python))
    ticks = [max(started, min(emitted + offset, finished)) for emitted in python]
    spans = [("process", started, ticks[0]), ("process", ticks[-1], finished)]
    spans.extend((phase, start, end) for phase, start, end in zip(MARKERS, ticks, ticks[1:]))
    return spans


def forest_phases(run, output):
    tree_rows = []
    timeline = defaultdict(list)
    traces = run["tree_phase_traces"]
    if len(traces) != run["hadoop"]["map_input_records"]:
        raise ValueError("Missing tree-worker traces.")
    for tree, trace in sorted(traces.items(), key=lambda item: int(item[0])):
        duration = defaultdict(int)
        for phase, start, end in tree_spans(trace):
            timeline[start].append((phase, 1))
            timeline[end].append((phase, -1))
            duration[phase] += end - start
        tree_rows.append({"tree": int(tree), **{f"{phase}_seconds": duration[phase] / 1e9
                                               for phase in TREE_PHASES}})
    active = defaultdict(int)
    elapsed = defaultdict(int)
    last = min(timeline)
    for tick, changes in sorted(timeline.items()):
        for phase in TREE_PHASES:
            if active[phase]:
                elapsed[phase] += tick - last
                break
        for phase, delta in changes:
            active[phase] += delta
        last = tick
    if sum(elapsed.values()) != run["hadoop"]["mapper_body_wall_ns"]:
        raise ValueError("Hadoop worker intervals do not match the wall-time counter.")
    write_csv(output / "hadoop_tree_times.csv", tree_rows)
    return [(label, elapsed[phase] / 1e9, median(row[f"{phase}_seconds"] for row in tree_rows))
            for phase, label in TREE_PHASES.items()]


def two_stage_times(job):
    upstream, = [stage for stage, (parents, _) in job["stage_plan"].items() if not parents]
    aggregate, = [stage for stage, (parents, _) in job["stage_plan"].items() if parents == [upstream]]
    upstream_spans = job["stage_spans"][upstream]
    aggregate_spans = job["stage_spans"][aggregate]
    for stage, spans in ((upstream, upstream_spans), (aggregate, aggregate_spans)):
        if len(spans) != job["stage_plan"][stage][1]:
            raise ValueError(f"Unexpected task count in Spark stage {stage}.")
    before_shuffle = interval_ms(upstream_spans)
    after_shuffle = interval_ms(aggregate_spans)
    if before_shuffle + after_shuffle != interval_ms(job["task_spans"]):
        raise ValueError(f"Spark stages overlap in job {job['job_id']}.")
    wall_ms = job["end_unix_ms"] - job["start_unix_ms"]
    return dict(job_id=job["job_id"], upstream_stage=upstream, upstream_tasks=len(upstream_spans),
                upstream_ms=before_shuffle, combine_stage=aggregate, combine_tasks=len(aggregate_spans),
                combine_ms=after_shuffle, no_active_task_ms=wall_ms - before_shuffle - after_shuffle,
                wall_ms=wall_ms)


def gradient_phases(jobs, output):
    rows = [two_stage_times(job) for job in jobs if job["phase"] == "gradient"]
    if not rows:
        raise ValueError("The Spark event log has no gradient jobs.")
    write_csv(output / "spark_gradient_stages.csv", rows)
    return rows


def one_or_many(spans):
    events = defaultdict(int)
    for start, finish in spans:
        events[start] += 1
        events[finish] -= 1
    one = many = active = 0
    previous = min(events)
    for tick, delta in sorted(events.items()):
        if active == 1:
            one += tick - previous
        elif active >= 2:
            many += tick - previous
        active += delta
        previous = tick
    if one + many != interval_ms(spans):
        raise ValueError("Concurrent task intervals do not match active wall time.")
    return one, many


def task_overlap_rows(run, jobs):
    tree_spans_by_task = [tree_spans(trace) for trace in run["tree_phase_traces"].values()]
    worker_spans = [(spans[0][1], spans[1][2]) for spans in tree_spans_by_task]
    fit_spans = [(start, end) for spans in tree_spans_by_task for phase, start, end in spans
                 if phase == "fit_tree"]
    rows = []

    def append(label, times, unit):
        one, many = times
        rows.append(dict(work=label, one_task_seconds=one / unit, multiple_tasks_seconds=many / unit))

    append("Hadoop map workers", one_or_many(worker_spans), 1e9)
    append("Hadoop tree fits", one_or_many(fit_spans), 1e9)
    for phase in ("training statistics", "gradient"):
        selected = [job for job in jobs if job["phase"] == phase]
        for combine in (False, True):
            spans = [job["stage_spans"][stage] for job in selected
                     for stage, (parents, _) in job["stage_plan"].items() if bool(parents) == combine]
            counts = [one_or_many(part) for part in spans]
            label = "combine partial results" if combine else "calculate partial results"
            append(f"Spark {phase}, {label}", tuple(map(sum, zip(*counts))), 1000)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hadoop_rerun", type=Path)
    parser.add_argument("prior_profile", type=Path)
    args = parser.parse_args()
    dest = args.hadoop_rerun
    hadoop = load_json(dest / "hadoop-08.json")
    original = load_json(args.prior_profile / "hadoop-08.json")
    for key in ("input", "host", "workers", "cpu_ids"):
        if original[key] != hadoop[key]:
            raise ValueError(f"The Hadoop {key} changed between runs.")
    old, = [item for item in original["trials"] if item["workload"] == "forest"]
    run, = [item for item in hadoop["trials"] if item["workload"] == "forest"]
    if old["prediction_checksum"] != run["prediction_checksum"]:
        raise ValueError("The Hadoop forest predictions changed.")
    forest = forest_phases(run, dest)
    event_log, = [path for path in (args.prior_profile / "spark-events").iterdir()
                  if path.name.startswith("local-") and "." not in path.name]
    jobs = [job for job in read_spark_log(event_log) if job["group"] == "logistic-1"]
    spark = gradient_phases(jobs, dest)
    overlap = task_overlap_rows(run, jobs)
    write_csv(dest / "task_overlap.csv", overlap)
    statistics, = [two_stage_times(job) for job in jobs if job["phase"] == "training statistics"]
    write_csv(dest / "spark_training_statistics_stages.csv", [statistics])
    before_shuffle, after_shuffle, idle, spark_total = (
        sum(row[key] for row in spark) / 1000
        for key in ("upstream_ms", "combine_ms", "no_active_task_ms", "wall_ms")
    )
    spark_run, = [trial for trial in load_json(args.prior_profile / "spark-08.json")["trials"]
                  if trial["workload"] == "logistic"]
    if len(jobs) != spark_run["spark_jobs"]:
        raise ValueError("Some Spark fit jobs are missing from the phase table.")
    outside_spark_jobs = spark_run["seconds"] - spark_total - statistics["wall_ms"] / 1000
    mapper_wall = run["hadoop"]["mapper_body_wall_ns"] / 1e9
    prior_mapper_wall = old["hadoop"]["mapper_body_wall_ns"] / 1e9
    hadoop_job_wall = run["hadoop"]["job_wall_ns"] / 1e9
    collection = run["model_collection_seconds"]
    outside_hadoop_job = run["seconds"] - hadoop_job_wall - collection
    lines = [
        "# Hadoop Random Forest and Spark Logistic Regression Phase Timing",
        "",
        "The runs used eight cores on the same Windows laptop and all 359,463 training images.",
        "",
        "## Hadoop Random Forest",
        "",
        f"The earlier run recorded {prior_mapper_wall:.2f} s across the map workers. "
        "The worker phase times below come from a new run with timers for each tree. "
        f"The new fit took {run['seconds']:.2f} s and gave the same validation predictions.",
        "",
        "| Phase | Wall time allocated (s) | Median time per tree (s) |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(f"| {phase} | {wall:.3f} | {per_tree:.3f} |" for phase, wall, per_tree in forest)
    lines.extend([
        f"| **Subtotal with map workers active** | **{mapper_wall:.3f}** | |",
        f"| Other time inside the Hadoop job | {hadoop_job_wall - mapper_wall:.3f} | |",
        f"| Load the fitted trees on the driver | {collection:.3f} | |",
        f"| Other fit time outside the Hadoop job | {outside_hadoop_job:.3f} | |",
        f"| **Total fit time** | **{run['seconds']:.3f}** | |",
        "",
        "The wall-time column counts overlapping worker phases once. Each interval goes to the "
        "first active phase in the order shown. A tree fit can include feature reads from its mapped "
        "file. The per-tree column shows the median of 24 tasks for each phase.",
        "",
        "## Spark Logistic Regression",
        "",
        f"These stage times come from the prior event log ({event_log.name}). "
        f"The fit ran one job for the training statistics and {len(spark)} gradient jobs.",
        "",
        "| Job group | Phase | Wall time (s) |",
        "| --- | --- | ---: |",
        f"| Training statistics | Read the input and calculate partial statistics | {statistics['upstream_ms'] / 1000:.3f} |",
        f"| Training statistics | Combine the partial statistics | {statistics['combine_ms'] / 1000:.3f} |",
        f"| Training statistics | Time with no active task | {statistics['no_active_task_ms'] / 1000:.3f} |",
        f"| **Training statistics** | **Subtotal** | **{statistics['wall_ms'] / 1000:.3f}** |",
        f"| Gradients | Read data, calculate partial gradients, and write shuffle output | {before_shuffle:.3f} |",
        f"| Gradients | Read shuffle output and combine partial gradients | {after_shuffle:.3f} |",
        f"| Gradients | Time with no active task | {idle:.3f} |",
        f"| **Gradients** | **Subtotal** | **{spark_total:.3f}** |",
        f"| Outside Spark jobs | Other fit time | {outside_spark_jobs:.3f} |",
        f"| **Total fit time** | | **{spark_run['seconds']:.3f}** |",
        "",
        "The Spark task times include data access and calculations. The event log gives no "
        "separate elapsed time for those two operations within a task.",
        "",
        "Input preparation and validation ran outside the fit timer. Rounding can affect the sums.",
        "",
        "## When tasks overlap",
        "",
        "| Work | One task in progress (s) | Two or more tasks in progress (s) |",
        "| --- | ---: | ---: |",
    ])
    lines.extend(f"| {row['work']} | {row['one_task_seconds']:.3f} | "
                 f"{row['multiple_tasks_seconds']:.3f} |" for row in overlap)
    lines.extend([
        "",
        "The Hadoop worker row covers the whole lifetime of each Python worker. The tree-fit row "
        "covers only the fit calls within those workers. The rows overlap.",
        "",
        "The Spark event log marks task launch and finish. Overlap in those intervals shows tasks "
        "in progress. A task can wait or read data during that interval, so these values do not "
        "measure CPU use. The Spark executor had eight task slots.",
        "",
    ])
    (dest / "phase_tables.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
