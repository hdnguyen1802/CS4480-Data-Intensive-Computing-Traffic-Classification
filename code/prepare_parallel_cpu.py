"""Build CPU HOG features and prepare the inputs for the Windows benchmark."""
import argparse
import hashlib
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from parallel_cpu_work import DESCRIPTOR_SIZE, hog_block

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler

from course_data import REFERENCE_SPLITS, TOTAL_IMAGES, save_json


HOG_PARTS = 64
TRAIN_PARTS = 16


def blocks(rows, parts):
    bounds = np.linspace(0, rows, min(rows, parts) + 1, dtype=int)
    return [(i, int(first), int(last)) for i, (first, last) in enumerate(zip(bounds, bounds[1:]))]


def build_features(pixel_path, output, workers):
    pixels = np.load(pixel_path, mmap_mode="r")
    jobs = blocks(len(pixels), HOG_PARTS)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="hog-") as temp:
        compute = partial(hog_block, pixel_path=pixel_path, feature_dir=temp)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            signatures = list(pool.map(compute, jobs, chunksize=1))
        combined = np.lib.format.open_memmap(output, mode="w+", dtype="<f4", shape=(len(pixels), DESCRIPTOR_SIZE))
        for part, first, last in jobs:
            combined[first:last] = np.load(Path(temp) / f"hog-{part:03d}.npy")
        combined.flush()
        del combined
    return hashlib.sha256("".join(digest for _, _, digest in signatures).encode()).hexdigest()


def scale_and_stage(data, features, meta):
    train = meta.loc[meta.split.eq("train")]
    valid = meta.loc[meta.split.eq("validation")]
    train_ids, valid_ids = train.row.to_numpy(), valid.row.to_numpy()
    y, vy = train.label.to_numpy(), valid.label.to_numpy()
    np.save(data / "train_labels.npy", y)
    np.save(data / "valid_labels.npy", vy)
    weights = np.sqrt(len(y) / (2 * np.bincount(y)))[y]
    np.save(data / "weights.npy", weights)

    scaler = StandardScaler()
    for _, lo, hi in blocks(len(y), max(1, (len(y) + 4095) // 4096)):
        scaler.partial_fit(features[train_ids[lo:hi]])
    scale = np.sqrt(scaler.var_ * (len(y) / (len(y) - 1)))
    scale[scale == 0] = 1

    for name, ids, labels in (("train", train_ids, y), ("valid", valid_ids, vy)):
        directory = data / f"spark_{name}"
        directory.mkdir(exist_ok=True)
        shape = (len(ids), DESCRIPTOR_SIZE)
        values64 = np.lib.format.open_memmap(data / f"{name}64.npy", mode="w+", dtype="<f8", shape=shape)
        if name == "train":
            values32 = np.lib.format.open_memmap(data / "train32.npy", mode="w+", dtype="<f4", shape=shape)
            binary = (data / "hadoop_train.f64").open("wb")
        else:
            values32, binary = None, None
        try:
            for part, lo, hi in blocks(len(ids), TRAIN_PARTS):
                scaled = ((features[ids[lo:hi]] - scaler.mean_) / scale).astype("<f4")
                values64[lo:hi] = scaled
                if binary is not None:
                    values32[lo:hi] = scaled
                    record = np.empty((hi - lo, DESCRIPTOR_SIZE + 2), dtype="<f8")
                    record[:, 0], record[:, 1], record[:, 2:] = labels[lo:hi], weights[lo:hi], scaled
                    record.tofile(binary)
                vectors = pa.FixedSizeListArray.from_arrays(pa.array(scaled.reshape(-1)), DESCRIPTOR_SIZE)
                columns = {"label": pa.array(labels[lo:hi], type=pa.float64()), "hog": vectors}
                if name == "train":
                    columns["weight"] = pa.array(weights[lo:hi])
                pq.write_table(pa.table(columns), directory / f"part-{part:02d}.parquet",
                               compression="snappy", use_dictionary=False)
        finally:
            values64.flush()
            if binary is not None:
                values32.flush()
                binary.close()
    return len(y), len(vy)


def stage(root, workers, windows_training):
    work = root / "work"
    columns = ["row", "label", "split", "image_id"]
    meta = pd.read_parquet(work / "metadata.parquet", columns=columns).sort_values("row")
    source = work / "pixels.npy"
    pixels = np.load(source, mmap_mode="r")
    if pixels.shape != (TOTAL_IMAGES, 64, 64) or not np.array_equal(meta.row, np.arange(len(pixels))):
        raise ValueError("Pixel rows and labels do not match.")
    del pixels

    with tempfile.TemporaryDirectory(dir=work, prefix="features-") as scratch:
        temporary = Path(scratch) / "hog.npy"
        checksum = build_features(source, temporary, workers)
        os.replace(temporary, work / "hog.npy")
    print(f"Prepared HOG for {len(meta):,} images. Checksum {checksum}.", flush=True)
    if not windows_training:
        return

    data = work / "parallel_cpu"
    data.mkdir(exist_ok=True)
    ready = data / "inputs.json"
    ready.unlink(missing_ok=True)
    features = np.load(work / "hog.npy", mmap_mode="r")
    train_rows, validation_rows = scale_and_stage(data, features, meta)
    with REFERENCE_SPLITS.open("rb") as stream:
        manifest_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    info = dict(images=len(meta), train_rows=train_rows, validation_rows=validation_rows,
                test_rows=int(meta.split.eq("test").sum()), features=DESCRIPTOR_SIZE,
                feature_checksum=checksum, row_checksum=hashlib.sha256(meta.to_csv(index=False).encode()).hexdigest(),
                hog_partitions=HOG_PARTS, training_partitions=TRAIN_PARTS, split_manifest_sha256=manifest_hash)
    save_json(ready, info)
    print(f"Staged {train_rows:,} training and {validation_rows:,} validation rows.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--windows-training", action="store_true",
                        help="Also stage the data formats used in the Windows scaling study.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive.")
    stage(args.root.resolve(), args.workers, args.windows_training)
