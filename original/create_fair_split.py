#!/usr/bin/env python3
"""Create one deterministic trajectory split shared by PowerPINN and FNO."""
from pathlib import Path
import pickle
import numpy as np

ROOT = Path.cwd()
DATA_PATH = ROOT / "data/SM_AVR_GOV/dataset_v1.pkl"
OUT_PATH = ROOT / "results/fair_comparison/split_indices.npz"
SEED = 2026

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    with DATA_PATH.open("rb") as f:
        data = pickle.load(f)
    n = len(data)
    if n != 500:
        print(f"Warning: expected 500 trajectories based on the planned split; found {n}.")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_train = int(round(0.80 * n))
    n_val = int(round(0.10 * n))
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train+n_val]
    test_idx = perm[n_train+n_val:]
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("Dataset too small for train/validation/test split.")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
        seed=np.asarray(SEED), n_trajectories=np.asarray(n)
    )
    print(f"Saved shared split: {OUT_PATH}")
    print(f"Trajectories: train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")
    print("Dataset indices are stored in the split file; use this same file for both models.")

if __name__ == "__main__":
    main()
