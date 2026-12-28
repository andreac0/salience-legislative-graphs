"""Optional maintainer step. Export just the expert identifiers and raw ratings."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def export(source):
    raw = pd.read_excel(source, sheet_name="Expert scores", header=3, usecols="A:K", index_col=0)
    if list(raw) != [f"N{i}" for i in range(1, 11)] or len(raw) != 25:
        raise ValueError("Unexpected expert workbook format")
    raw.index = raw.index.str.replace("-", "#", n=1, regex=False)
    raw.columns = [f"C{i}" for i in range(1, 11)]
    dev = pd.read_csv(ROOT / "data/salience_1_to_6_dev.csv", usecols=["id"])
    if not raw.index.is_unique or not raw.index.isin(dev.id).all():
        raise ValueError("Expert identifiers must be unique development IDs")
    if not raw.isin(range(6)).all().all():
        raise ValueError("Expected complete integer expert ratings from 0 to 5")
    raw.astype(int).to_csv(ROOT / "data/expert_ratings.csv", index_label="id")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    export(parser.parse_args().workbook)
