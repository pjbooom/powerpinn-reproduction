"""Restore the archival script inputs from the bundled NumPy data."""
from pathlib import Path
import pickle
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    dataset = HERE / "data/SM_AVR_GOV/dataset_v1.pkl"
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "data/reference.npz") as data:
        time, states = data["time"], data["states"]
    trajectories = [[time, *case.T] for case in states]
    with dataset.open("wb") as f:
        pickle.dump(trajectories, f)
    split = HERE / "results/fair_comparison/split_indices.npz"
    split.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "data/split_indices.npz", split)


if __name__ == "__main__":
    main()
