"""Extract HOG feature vectors from preprocessed signature images and build the CEDAR dataset."""

import os
import glob
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

from preprocess import preprocess


def extract_hog(image):
    """Extract HOG features from a preprocessed image. Returns 1D numpy array."""
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(10, 10),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )


def _parse_user_id(filename):
    # Filenames: "original_<user>_<sample>.png" or "forgeries_<user>_<sample>.png".
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_")
    return int(parts[1])


def build_dataset(data_dir):
    """Scan CEDAR dataset and return (X, y, user_ids).
    X = feature vectors, y = 1 for genuine / 0 for forged, user_ids = for splitting."""
    classes = [("full_org", 1), ("full_forg", 0)]
    files = []
    for folder, label in classes:
        for path in glob.glob(os.path.join(data_dir, folder, "*.*")):
            files.append((path, label))

    X, y, user_ids = [], [], []
    for path, label in tqdm(files, desc="Extracting HOG"):
        try:
            img = preprocess(path)
            X.append(extract_hog(img))
            y.append(label)
            user_ids.append(_parse_user_id(path))
        except Exception as e:
            print(f"Skipping {path}: {e}")

    return np.asarray(X), np.asarray(y), np.asarray(user_ids)


if __name__ == "__main__":
    X, y, user_ids = build_dataset("data/CEDAR/")
    print(f"X shape        : {X.shape}")
    print(f"y shape        : {y.shape} (genuine={int((y==1).sum())}, forged={int((y==0).sum())})")
    print(f"user_ids shape : {user_ids.shape} (unique users={len(np.unique(user_ids))})")
