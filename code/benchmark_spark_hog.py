"""Compare the same CPU HOG function in plain Python and in local Spark."""
import argparse
import hashlib
import os
import platform
import time
from functools import partial
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from skimage import __version__ as skimage_version
from skimage.feature import hog

from course_data import HOG_SIZE, TOTAL_IMAGES, save_json
from spark_models import initialize


def describe_part(blocks, pixel_path):
    pixels = np.load(pixel_path, mmap_mode="r")
    for part, rows in blocks:
        digest = hashlib.sha256()
        for row in rows:
            feature = hog(pixels[row], orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
            digest.update(np.asarray(feature, dtype="<f4").tobytes())
        yield part, len(rows), digest.hexdigest()


def run(root):
    pixels = root / "work" / "pixels.npy"
    image_data = np.load(pixels, mmap_mode="r")
    if image_data.shape != (TOTAL_IMAGES, 64, 64):
        raise ValueError("Unexpected pixel array.")
    # Read the same source into the operating system cache before either timed run.
    int(image_data.sum(dtype=np.uint64))
    spark = initialize(8, "12g")
    ctx = spark.sparkContext
    # Import the same function in each executor, including a fresh project checkout.
    ctx.addPyFile(str(Path(__file__).resolve()))
    ctx.addPyFile(str(Path(__file__).with_name("spark_models.py")))
    worker = partial(describe_part, pixel_path=str(pixels))
    records = []
    fingerprints = {}
    modes = ("Plain Python", "Spark 8")
    def timed(scope, trial, mode, blocks):
        start = time.perf_counter()
        if mode == modes[0]:
            answer = list(worker(iter(blocks)))
        else:
            answer = ctx.parallelize(blocks, len(blocks)).mapPartitions(worker).collect()
        seconds = time.perf_counter() - start
        answer.sort()
        total = sum(row[1] for row in answer)
        key = hashlib.sha256("".join(row[2] for row in answer).encode("ascii")).hexdigest()
        if scope in fingerprints and fingerprints[scope] != (total, key):
            raise ValueError("The two feature stores do not match.")
        fingerprints[scope] = (total, key)
        records.append(dict(scope=scope, trial=trial, method=mode, images=total,
                            seconds=seconds, images_per_second=total/seconds, checksum=key))
        print(f"{scope} / {trial} / {mode}: {total:,} images in {seconds:.3f} s", flush=True)

    try:
        warm = [(i, range(4*i, 4*i+4)) for i in range(8)]
        list(worker(iter(warm)))
        ctx.parallelize(warm, 8).mapPartitions(worker).collect()
        # Contiguous jobs give both programs the same row order within each partition.
        bounds = np.linspace(0, TOTAL_IMAGES, 65, dtype=int)
        full = [(i, range(int(bounds[i]), int(bounds[i+1]))) for i in range(64)]
        for mode in modes:
            timed("All images", 1, mode, full)
        serial, parallel = (record["seconds"] for record in records)
        images, checksum = fingerprints["All images"]
        comparisons = {"All images": dict(images=images, serial_seconds=serial, spark_seconds=parallel,
                                            speedup=serial / parallel, checksum=checksum)}
        save_json(root/"results"/"spark_hog_benchmark.json",
                  dict(comparisons=comparisons, trials=records, spark=spark.version, slots=8, partitions=64,
                       feature_values=HOG_SIZE, skimage=skimage_version, processor=platform.machine(),
                       scope="Decoded 64 by 64 images to HOG and per-partition feature checksums."))
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    run(parser.parse_args().root.resolve())
