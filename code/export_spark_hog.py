"""Save the 64 Spark HOG partitions and compare them with the server benchmark."""
import argparse
import hashlib
import json
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from course_data import HOG_SIZE, TOTAL_IMAGES, save_json
from parallel_cpu_work import hog_block
from prepare_parallel_cpu import HOG_PARTS, blocks
from spark_models import initialize


def export(root):
    work = root / "work"
    results = root / "results"
    target = work / "spark_hog_features"
    if target.exists():
        raise FileExistsError(f"Choose a fresh run directory for a new Spark export: {target}")
    benchmark = json.loads((results / "spark_hog_benchmark.json").read_text(encoding="utf-8"))
    expected = benchmark["comparisons"]["All images"]["checksum"]
    spark = initialize(8, "12g")
    try:
        ctx = spark.sparkContext
        ctx.addPyFile(str(Path(__file__).with_name("parallel_cpu_work.py")))
        jobs = blocks(TOTAL_IMAGES, HOG_PARTS)
        with tempfile.TemporaryDirectory(dir=work) as temporary:
            stage = Path(temporary) / "shards"
            stage.mkdir()
            compute = partial(hog_block, pixel_path=str(work / "pixels.npy"), feature_dir=str(stage))
            signatures = sorted(ctx.parallelize(jobs, HOG_PARTS).map(compute).collect())
            entries = []
            for (part, first, stop), (actual_part, count, checksum) in zip(jobs, signatures, strict=True):
                name = f"hog-{part:03d}.npy"
                matrix = np.load(stage / name, mmap_mode="r")
                if (actual_part != part or count != stop - first or matrix.shape != (count, HOG_SIZE)
                        or hashlib.sha256(matrix).hexdigest() != checksum):
                    raise ValueError(f"Saved partition {part} differs from the Spark task output.")
                del matrix
                entries.append(dict(partition=part, start=first, stop=stop, file=name, checksum=checksum))
            digest = hashlib.sha256("".join(entry["checksum"] for entry in entries).encode("ascii")).hexdigest()
            if digest != expected:
                raise ValueError("The saved Spark features differ from the timed features.")
            save_json(stage / "index.json", entries)
            stage.rename(target)
        save_json(results / "spark_feature_check.json",
                  dict(rows=TOTAL_IMAGES, values_per_image=HOG_SIZE, partitions=len(entries), checksum=digest))
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    export(parser.parse_args().root.resolve())
