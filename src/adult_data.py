"""Download and load the UCI Adult income dataset."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ZIP_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

COLUMN_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

LABEL = "income"

NUMERIC_COLUMNS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

ZIP_MEMBERS = ("adult.data", "adult.test", "adult.names")


def fetch_and_extract(data_dir: Path) -> None:
    """Download the Adult zip and extract its data files.

    Skips the download when all three files are already present.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / name).is_file() for name in ZIP_MEMBERS):
        return
    zip_path = data_dir / "adult.zip"
    urllib.request.urlretrieve(ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        for name in ZIP_MEMBERS:
            target = data_dir / name
            if target.is_file():
                continue
            with archive.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())


def load_adult(data_dir: Path, split: str) -> pd.DataFrame:
    """Load the Adult train or test split as a cleaned DataFrame."""
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    fetch_and_extract(data_dir)
    file_name = "adult.data" if split == "train" else "adult.test"
    text = (Path(data_dir) / file_name).read_text(encoding="utf-8")
    lines = text.splitlines()[1:] if split == "test" else text.splitlines()
    rows = [[cell.strip() for cell in line.split(",")] for line in lines if line.strip()]
    df = pd.DataFrame(rows, columns=COLUMN_NAMES)
    for col in NUMERIC_COLUMNS:
        df[col] = df[col].astype("int64")
    if split == "test":
        df[LABEL] = df[LABEL].str.removesuffix(".")
    return df.reset_index(drop=True)
