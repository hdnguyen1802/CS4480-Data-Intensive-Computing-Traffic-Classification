"""Index, check, and resize every labeled vehicle or background image in MIO-TCD."""
import argparse
import csv
import hashlib
import io
import json
import os
import struct
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


LABELS = ("Background", "Vehicle")
VEHICLES = {"articulated_truck", "bicycle", "bus", "car", "motorcycle", "non-motorized_vehicle",
            "pickup_truck", "single_unit_truck", "work_van"}
ARCHIVE = "MIO-TCD-Classification.tar"
SOURCE = "https://tcd.miovision.com/static/dataset/" + ARCHIVE
ARCHIVE_SHA256 = "0cf70c660f399aef05d069d9c993e2e3f89e887c823c781d3064fee3b2e6979c"
REFERENCE_SPLITS = Path(__file__).resolve().parents[1] / "data" / "reference_splits.parquet"
EXPECTED = {"Background": 160000, "Vehicle": 352902}
SPLIT_COUNTS = {"train": {0: 111891, 1: 247572},
                "validation": {0: 24231, 1: 52749}, "test": {0: 23878, 1: 52581}}
TOTAL_IMAGES = sum(EXPECTED.values())
SEED = 20261110
HOG_SIZE = 1764


def save_json(path, value):
    target = Path(path)
    temporary = target.with_name(target.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def index_tar(archive):
    records = []
    official_labels = {}
    eligible = VEHICLES | {"background"}
    with tarfile.open(archive, mode="r:") as tar:
        for member in tar:
            parts = member.name.lstrip("./").split("/")
            if member.isfile() and parts[-1] == "gt_train.csv":
                data = tar.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != "b35aea96983f864182d9500c5b22e3467ec0ded5e50b8488ea190a0feceb2290":
                    raise ValueError("Unexpected source index.")
                official_labels = {key: label for key, label in csv.reader(io.StringIO(data.decode("utf-8-sig"))) if label in eligible}
            if (member.isfile() and len(parts) == 3 and parts[0] == "train"
                    and parts[1] in eligible and parts[2].lower().endswith(".jpg")):
                image_id = parts[2][:-4]
                label = int(parts[1] in VEHICLES)
                records.append((image_id, parts[1], label, member.offset_data, member.size))
            tar.members.clear()
    meta = pd.DataFrame(records, columns=["image_id", "original_class", "label", "offset", "bytes"])
    if len(meta) != TOTAL_IMAGES or meta.image_id.duplicated().any():
        raise ValueError("Unexpected image count or repeated image ID.")
    if dict(zip(meta.image_id, meta.original_class)) != official_labels:
        raise ValueError("Source labels disagree with the public index.")
    return meta


def open_image(archive, offset, size):
    archive.seek(offset)
    payload = archive.read(size)
    with Image.open(io.BytesIO(payload)) as im:
        return im.convert("RGB")


def worker_setup(tar_path, pixel_path):
    global SOURCE_FILE, PIXELS
    SOURCE_FILE = open(tar_path, "rb")
    PIXELS = np.lib.format.open_memmap(pixel_path, mode="r+")


def decode_block(job):
    start, locations = job
    output = []
    for row, (offset, size) in enumerate(locations, start):
        rgb = open_image(SOURCE_FILE, offset, size)
        gray = rgb.convert("L")
        a = np.asarray(gray)
        digest = hashlib.sha256(struct.pack(">II", *rgb.size) + rgb.tobytes()).digest()
        PIXELS[row] = np.asarray(gray.resize((64, 64), Image.Resampling.BILINEAR))
        output.append((rgb.width, rgb.height, float(a.mean()), float(a.std()), digest.hex()))
    return output


def split_for(digest):
    key = hashlib.blake2b(digest, key=b"mio-course-split-2026", digest_size=8).digest()
    bucket = int.from_bytes(key, "big") % 10000
    return "train" if bucket < 7000 else "validation" if bucket < 8500 else "test"


def prepare(root, archive, workers):
    work, results = root/"work", root/"results"
    for folder in (work, results):
        folder.mkdir(exist_ok=True, parents=True)
    if not archive.is_file():
        raise FileNotFoundError(f"Put the MIO-TCD archive at {archive}.")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The archive checksum differs from the copy used for the report.")
    reference = pd.read_parquet(REFERENCE_SPLITS)
    if not reference.pixel_sha256.map(split_for).eq(reference.split).all():
        raise ValueError("The recorded splits do not match the reference pixel fingerprints.")
    start = time.perf_counter()
    meta = index_tar(archive)
    print(f"Indexed {len(meta):,} images.", flush=True)
    pixel_temp = work/"pixels.partial.npy"
    arr = np.lib.format.open_memmap(pixel_temp, mode="w+", dtype=np.uint8, shape=(len(meta),64,64))
    del arr
    offsets = meta[["offset","bytes"]].to_numpy(dtype=np.int64)
    jobs = ((lo,offsets[lo:lo+1024]) for lo in range(0,len(meta),1024))
    observations = []
    with ProcessPoolExecutor(workers, initializer=worker_setup, initargs=(archive,pixel_temp)) as pool:
        for i, block in enumerate(pool.map(decode_block,jobs), 1):
            observations.extend(block)
            if i % 100 == 0:
                print(f"Decoded {len(observations):,} images.", flush=True)
    aux = pd.DataFrame(observations, columns=["width", "height", "brightness", "contrast", "pixel_sha256"])
    meta = pd.concat([meta, aux], axis=1)
    meta = meta.merge(reference[["image_id", "original_class", "split"]],
                      on=["image_id", "original_class"], how="left", validate="one_to_one", sort=False)
    if len(reference) != len(meta) or meta.split.isna().any():
        raise ValueError("The split manifest must match every eligible image and source label.")
    counts = {split: group.label.value_counts().to_dict() for split, group in meta.groupby("split")}
    if counts != SPLIT_COUNTS:
        raise ValueError("The split counts differ from the report.")
    meta.index.name = "row"
    meta.reset_index(inplace=True)
    groups = meta.groupby("pixel_sha256", sort=False)
    if groups.split.nunique().gt(1).any() or groups.label.nunique().gt(1).any():
        raise ValueError("The decoded images contain an exact group with different splits or labels.")
    facts = dict(source=SOURCE, total=len(meta), class_counts=EXPECTED,
                 original_counts=meta.original_class.value_counts().to_dict(),
                 split_counts=meta.split.value_counts().to_dict(),
                 by_class={s: {LABELS[int(k)]: int(v) for k, v in g.label.value_counts().items()}
                           for s, g in meta.groupby("split")},
                 unique_pixel_groups=int(meta.pixel_sha256.nunique()),
                 conflicting_groups=int((meta.groupby("pixel_sha256").label.nunique() > 1).sum()),
                 workers=workers,
                 prepare_seconds=time.perf_counter()-start)
    meta.to_parquet(work/"metadata.partial.parquet",index=False)
    os.replace(pixel_temp,work/"pixels.npy")
    os.replace(work/"metadata.partial.parquet",work/"metadata.parquet")
    save_json(results/"population.json",facts)
    print(json.dumps(facts),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args=parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive.")
    prepare(args.root.resolve(), args.archive.resolve(), args.workers)
