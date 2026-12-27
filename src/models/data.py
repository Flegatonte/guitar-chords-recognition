"""Shared feature-loading and source-video grouping for model evaluation."""

from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = PROJECT_ROOT / "data/extracted_features/chord_features_clean.csv"
FEATURE_COLUMNS = [f"{kind}_{i}" for i in range(18) for kind in ("skin", "edge")] + [
    "hand_center_y", "hand_center_x"
]
FRAME_NAME = re.compile(r"^[^_]+_(.+)_seg\d+(?:_[^.]*)?\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def source_video_id(filename):
    """The first token is the *frame label*, not part of the source-video ID."""
    match = FRAME_NAME.fullmatch(Path(str(filename)).name)
    if not match:
        raise ValueError(f"Unrecognized frame filename: {filename!r}")
    return match.group(1)


def load_features(path=FEATURES_PATH):
    df = pd.read_csv(path)
    required = {"filename", "label", *FEATURE_COLUMNS}
    if set(df.columns) != required:
        raise ValueError("Unexpected feature columns in the CSV")
    if df.empty or df[["filename", "label", *FEATURE_COLUMNS]].isna().any().any():
        raise ValueError("Empty feature table or missing values")
    return df[FEATURE_COLUMNS], df["label"], df["filename"].map(source_video_id)


def split_by_video(X, y, groups):
    splitter = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=15)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    if overlap:
        raise RuntimeError(f"Source video leakage: {sorted(overlap)}")
    if set(y.iloc[train_idx]) != set(y) or set(y.iloc[test_idx]) != set(y):
        raise ValueError("The fixed split does not include every class in both partitions")
    return train_idx, test_idx
