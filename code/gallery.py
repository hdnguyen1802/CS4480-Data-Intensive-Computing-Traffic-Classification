"""Select real images for the two class galleries and the decision gallery."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit
from skimage.feature import hog

from course_data import LABELS, save_json


VEHICLE_SELECTION = (
    ("car",50), ("pickup_truck",50), ("bus",50),
    ("motorcycle",50), ("bicycle",50), ("work_van",50),
    ("articulated_truck",50), ("single_unit_truck",50), ("non-motorized_vehicle",50),
    ("car",10), ("car",90), ("motorcycle",10),
)
BACKGROUND_PERCENTILES = (5,10,15,25,35,45,55,65,75,85,90,95)
DECISION_EXAMPLES = (
    "00084309", "00386357", "00055145", "00196539",
    "00607725", "00749698", "00701469", "00597066",
)


def select_gallery(frame):
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    records = []
    used = set()

    def add_record(image, gallery, selection, count, percentile=None):
        records.append(dict(image_id=str(image.image_id), gallery=gallery, position=len(records)+1,
                            selection=selection, percentile=percentile, source_type=image.original_class,
                            true_class=LABELS[int(image.label)], prediction=LABELS[int(image.prediction)],
                            vehicle_score=float(image.vehicle_score), split=image.split, count=count,
                            strength=float(image.strength), contrast=float(image.contrast),
                            width=int(image.width), height=int(image.height)))

    def add_percentile(group, gallery, target, selection, percentile):
        values = group.strength.to_numpy(dtype=np.float32).astype(np.float64)
        distance = np.abs(values-target)
        # Only exact pixel groups outside earlier examples are eligible.
        distance[group.pixel_sha256.isin(used).to_numpy()] = np.inf
        best = group.iloc[np.flatnonzero(distance == distance.min())].sort_values("image_id").iloc[0]
        used.add(best.pixel_sha256)
        add_record(best, gallery, selection, len(group), percentile)

    for source, pct in VEHICLE_SELECTION:
        group = train[train.original_class == source]
        add_percentile(group, "Vehicle gallery", np.percentile(group.strength.astype("float32"), pct),
            "Edge strength percentile within the source type", pct)
    group = train[train.label == 0]
    for pct in BACKGROUND_PERCENTILES:
        add_percentile(group, "Background gallery", np.percentile(group.strength.astype("float32"), pct),
            "Edge strength percentile within background", pct)
    for image in test.set_index("image_id", drop=False).loc[list(DECISION_EXAMPLES)].itertuples(index=False):
        add_record(image, "Decision gallery", "Test image shown in Figure 7", len(test))
    return records


def export_sources(root, archive_path, records, metadata):
    folder = root/"results"/"example_images"
    folder.mkdir(exist_ok=True, parents=True)
    index = metadata.set_index("image_id")
    with archive_path.open("rb") as archive:
        for r in records:
            source = index.loc[r["image_id"]]
            archive.seek(int(source.offset))
            (folder/(r["image_id"]+".jpg")).write_bytes(archive.read(int(source["bytes"])))
    pd.DataFrame(records).to_csv(folder/"index.csv",index=False)
    weights = np.load(root/"results"/"spark_logistic.npz")
    feature_store = np.load(root/"work"/"hog.npy", mmap_mode="r")
    inputs, drawings, vector_errors, score_errors = [], [], [], []
    rgb_folder = root/"results"/"example_rgb"
    rgb_folder.mkdir(exist_ok=True)
    jpeg_hashes = {}
    for r in records:
        source_file = folder/(r["image_id"]+".jpg")
        jpeg_hashes[r["image_id"]] = hashlib.sha256(source_file.read_bytes()).hexdigest()
        with Image.open(source_file) as source:
            rgb = source.convert("RGB")
            rgb.save(rgb_folder/(r["image_id"]+".png"))
            gray = np.asarray(rgb.convert("L").resize((64,64),Image.Resampling.BILINEAR))
        vector, drawing = reference_view(gray)
        inputs.append(gray)
        saved = feature_store[int(index.at[r["image_id"],"row"])]
        vector_errors.append(float(np.max(np.abs(vector - saved))))
        score = expit(vector @ weights["coef"] + weights["intercept"])
        score_errors.append(abs(float(score)-r["vehicle_score"]))
        drawings.append(drawing.astype(np.float32))
    if max(vector_errors) > 2e-5 or max(score_errors) > 2e-5:
        raise ValueError("A gallery HOG view does not correspond to the scored image.")
    views = np.stack(drawings)
    save_json(rgb_folder/"jpeg_checksums.json",jpeg_hashes)
    np.savez_compressed(root/"results"/"hog_gallery.npz", image_ids=[r["image_id"] for r in records],
                        views=views, input_pixels=np.stack(inputs), ceiling=float(np.percentile(views,99)), vector_errors=vector_errors,
                        score_errors=score_errors)


def reference_view(gray):
    return hog(gray, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2),
               block_norm="L2-Hys", visualize=True, feature_vector=True)


def display_original(rgb):
    ratio = min(245/rgb.width, 190/rgb.height)
    size = (max(1,int(rgb.width*ratio+.5)), max(1,int(rgb.height*ratio+.5)))
    return rgb.resize(size,Image.Resampling.BILINEAR)
