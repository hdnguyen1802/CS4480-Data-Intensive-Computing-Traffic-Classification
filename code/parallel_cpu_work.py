"""Compute the HOG shards and individual trees used by the CPU study."""
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


DESCRIPTOR_SIZE = 1764
TREES = 24
DEPTH = 9
BINS = 16
SEED = 20261110
REGULARIZATION = 0.10


def hog_block(job, pixel_path, feature_dir=None):
    from skimage.feature import hog

    part, first, stop = job
    pixels = np.load(pixel_path, mmap_mode="r")
    values = np.empty((stop - first, DESCRIPTOR_SIZE), dtype="<f4")
    for index, image in enumerate(pixels[first:stop]):
        values[index] = hog(image, orientations=9, pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    signature = hashlib.sha256(values).hexdigest()
    if feature_dir is not None:
        np.save(Path(feature_dir) / f"hog-{part:03d}.npy", values)
    return part, stop - first, signature


def tree_seeds():
    return np.random.RandomState(SEED).randint(np.iinfo(np.int32).max, size=TREES)


def train_tree(index, seed, data, output):
    trace = os.environ.get("MIO_FOREST_TRACE") == "1"

    def mark(phase):
        if trace:
            print(f"PROFILE\t{phase}\t{time.perf_counter_ns()}", flush=True)

    mark("import")
    from sklearn.tree import DecisionTreeClassifier

    mark("open_inputs")
    x = np.load(data / "train32.npy", mmap_mode="r")
    y = np.load(data / "train_labels.npy")
    weights = np.load(data / "weights.npy")
    mark("bootstrap")
    # This is the bootstrap used by the conventional scikit-learn forest.
    draws = np.random.RandomState(seed).randint(0, len(y), size=len(y))
    counts = np.bincount(draws, minlength=len(y))
    model = DecisionTreeClassifier(max_depth=DEPTH, max_features="sqrt", random_state=seed)
    sample_weight = weights * counts
    mark("fit_tree")
    model.fit(x, y, sample_weight=sample_weight)
    mark("save_tree")
    path = output / f"tree-{index:03d}.pkl"
    with path.open("wb") as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    mark("finish")
    return path


def worker():
    mode, source, output, *record = sys.argv[1:]
    if mode == "hog":
        part, count, signature = hog_block(tuple(map(int, record)), source)
        print(f"{part}\t{count}\t{signature}")
    elif mode == "forest":
        index, seed = map(int, record)
        path = train_tree(index, seed, Path(source), Path(output))
        print(f"{index}\t{path.name}")
    else:
        raise ValueError(f"Unknown workload {mode!r}")


if __name__ == "__main__":
    worker()
