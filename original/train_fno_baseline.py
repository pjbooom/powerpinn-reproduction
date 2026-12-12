#!/usr/bin/env python3
"""Train a trajectory-level 1D FNO baseline for the PowerPINN SM_AVR_GOV dataset.

The script aligns the FNO test trajectories with the saved PowerPINN evaluation
(results/powerpinn_evaluation/predictions.npz), then trains on the remaining
trajectories. This enables a paired preliminary comparison. Because the original
PowerPINN training split did not save trajectory IDs, this alignment alone does
NOT prove those trajectories were held out from PowerPINN training.
"""
from __future__ import annotations

import os
import time
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
DATA_PATH = ROOT / "data/SM_AVR_GOV/dataset_v1.pkl"
BASELINE_PATH = ROOT / "results/powerpinn_evaluation/predictions.npz"
SPLIT_PATH = ROOT / "results/fair_comparison/split_indices.npz"
OUT_DIR = ROOT / "results/fno_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATE_NAMES = ["theta", "omega", "E_d_dash", "E_q_dash", "R_F",
               "V_r", "E_fd", "P_sv", "P_m"]
SEED = 2026
WIDTH = 32
MODES = 32
LAYERS = 4
BATCH_SIZE = 8
MAX_EPOCHS = 150
PATIENCE = 20
LEARNING_RATE = 1e-3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpectralConv1d(nn.Module):
    """Fourier convolution for channel-last inputs shaped [batch, time, channels]."""
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,T,C] -> [B,C,T], then operate on positive-frequency Fourier modes.
        x = x.permute(0, 2, 1)
        x_ft = torch.fft.rfft(x, dim=-1)
        n_freq = x_ft.shape[-1]
        m = min(self.modes, n_freq)
        out_ft = torch.zeros(
            x.shape[0], self.out_channels, n_freq,
            dtype=torch.cfloat, device=x.device
        )
        out_ft[:, :, :m] = torch.einsum(
            "bim,iom->bom", x_ft[:, :, :m], self.weight[:, :, :m]
        )
        out = torch.fft.irfft(out_ft, n=x.shape[-1], dim=-1)
        return out.permute(0, 2, 1)


class FNO1d(nn.Module):
    def __init__(self, in_channels=10, out_channels=9, width=32, modes=32, layers=4):
        super().__init__()
        self.lift = nn.Linear(in_channels, width)
        self.spectral = nn.ModuleList(
            [SpectralConv1d(width, width, modes) for _ in range(layers)]
        )
        self.local = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])
        self.project = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for spectral, local in zip(self.spectral, self.local):
            x = F.gelu(spectral(x) + local(x))
        return self.project(x)


def calculate_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    error = pred - truth
    return {
        "mae": np.mean(np.abs(error), axis=(0, 1)),
        "rmse": np.sqrt(np.mean(error ** 2, axis=(0, 1))),
        "overall_mae": np.mean(np.abs(error)),
        "overall_rmse": np.sqrt(np.mean(error ** 2)),
    }


def match_baseline_test_set(y_all: np.ndarray, n_time: int):
    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {BASELINE_PATH}. Run the existing PowerPINN evaluation first."
        )
    baseline = np.load(BASELINE_PATH, allow_pickle=True)
    saved_truth = np.asarray(baseline["truth"], dtype=np.float32)
    saved_pred = np.asarray(baseline["prediction"], dtype=np.float32)
    n_states = y_all.shape[-1]
    if saved_truth.ndim != 2 or saved_truth.shape[1] != n_states:
        raise ValueError(f"Unexpected PowerPINN truth array shape: {saved_truth.shape}")
    if saved_truth.shape[0] % n_time != 0:
        raise ValueError(
            f"Saved PowerPINN output has {saved_truth.shape[0]} rows, not divisible by {n_time}."
        )
    truth_blocks = saved_truth.reshape(-1, n_time, n_states)
    pred_blocks = saved_pred.reshape(-1, n_time, n_states)
    indices, used = [], set()
    match_errors = []
    for block_no, block in enumerate(truth_blocks):
        err = np.max(np.abs(y_all - block[None, :, :]), axis=(1, 2))
        idx = int(np.argmin(err))
        if float(err[idx]) > 2e-5:
            raise ValueError(
                f"Cannot map saved PowerPINN test trajectory {block_no} back to dataset; "
                f"best max difference={err[idx]:.3g}. Do not proceed with an unpaired comparison."
            )
        if idx in used:
            raise ValueError(
                f"Two saved PowerPINN test trajectories mapped to dataset index {idx}. "
                "Cannot safely establish a paired test set."
            )
        indices.append(idx)
        used.add(idx)
        match_errors.append(float(err[idx]))
    print(f"Matched {len(indices)} saved PowerPINN test trajectories to source dataset indices.")
    print(f"Maximum truth-matching difference: {max(match_errors):.3g}")
    return np.asarray(indices, dtype=np.int64), truth_blocks, pred_blocks


def predict_in_batches(model, x, batch_size, device):
    model.eval()
    result = []
    start_t = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size]).to(device)
            result.append(model(batch).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_t
    return np.concatenate(result, axis=0), elapsed


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    with open(DATA_PATH, "rb") as f:
        raw_list = pickle.load(f)
    raw = np.asarray(raw_list, dtype=np.float32)  # [trajectory, 10 arrays, time]
    if raw.ndim != 3 or raw.shape[1] != 10:
        raise ValueError(f"Expected dataset shape [N,10,T], got {raw.shape}")
    n_traj, _, n_time = raw.shape
    if not np.allclose(raw[:, 0, :], raw[0:1, 0, :], atol=1e-7):
        raise ValueError("The trajectories do not share an identical time grid.")
    time_grid = raw[0, 0, :].copy()
    y_all = raw[:, 1:, :].transpose(0, 2, 1).copy()  # [N,T,9]
    initial = y_all[:, 0, :]
    time_channel = np.broadcast_to(time_grid[None, :, None], (n_traj, n_time, 1))
    initial_channels = np.broadcast_to(initial[:, None, :], (n_traj, n_time, 9))
    x_all = np.concatenate([time_channel, initial_channels], axis=-1).astype(np.float32)

    print("Dataset:", raw.shape, "-> FNO input", x_all.shape, "target", y_all.shape)
    print("Input = time + each trajectory's 9 initial state values broadcast over time")

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing shared split {SPLIT_PATH}. Run create_fair_split.py first."
        )
    split = np.load(SPLIT_PATH)
    train_idx = np.asarray(split["train_idx"], dtype=np.int64)
    val_idx = np.asarray(split["val_idx"], dtype=np.int64)
    test_idx = np.asarray(split["test_idx"], dtype=np.int64)
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    if len(all_idx) != n_traj or len(np.unique(all_idx)) != n_traj:
        raise ValueError("Shared split must partition every dataset trajectory exactly.")
    if all_idx.min() < 0 or all_idx.max() >= n_traj:
        raise ValueError("Shared split contains out-of-range trajectory indices.")

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {BASELINE_PATH}. Train PowerPINN with the shared split and run "
            "evaluate_trained_model.py before training FNO."
        )
    baseline = np.load(BASELINE_PATH, allow_pickle=True)
    n_states = y_all.shape[-1]
    baseline_truth = np.asarray(baseline["truth"], dtype=np.float32).reshape(-1, n_time, n_states)
    baseline_pred = np.asarray(baseline["prediction"], dtype=np.float32).reshape(-1, n_time, n_states)
    expected_truth = y_all[test_idx]
    if baseline_truth.shape != expected_truth.shape or not np.allclose(
        baseline_truth, expected_truth, atol=2e-5, rtol=1e-5
    ):
        raise ValueError(
            "PowerPINN evaluation truth does not match the shared test trajectories in split_indices.npz. "
            "Re-train PowerPINN using the updated dataset loader/config and re-run its evaluation."
        )
    if baseline_pred.shape != expected_truth.shape:
        raise ValueError(
            f"Expected PowerPINN predictions shaped {expected_truth.shape}, got {baseline_pred.shape}."
        )
    print(f"Shared trajectory split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print("Verified: PowerPINN predictions and FNO use exactly the same held-out test trajectories.")

    # Normalize using training trajectories only.
    x_mean = x_all[train_idx].mean(axis=(0, 1), keepdims=True)
    x_std = x_all[train_idx].std(axis=(0, 1), keepdims=True)
    x_std[x_std < 1e-6] = 1.0
    y_mean = y_all[train_idx].mean(axis=(0, 1), keepdims=True)
    y_std = y_all[train_idx].std(axis=(0, 1), keepdims=True)
    y_std[y_std < 1e-6] = 1.0
    x_norm = ((x_all - x_mean) / x_std).astype(np.float32)
    y_norm = ((y_all - y_mean) / y_std).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(x_norm[train_idx]), torch.from_numpy(y_norm[train_idx]))
    loader_gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=loader_gen,
        pin_memory=(device.type == "cuda"), num_workers=0
    )
    x_val = torch.from_numpy(x_norm[val_idx])
    y_val = torch.from_numpy(y_norm[val_idx])
    val_loader = DataLoader(
        TensorDataset(x_val, y_val), batch_size=BATCH_SIZE, shuffle=False,
        pin_memory=(device.type == "cuda"), num_workers=0
    )

    model = FNO1d(in_channels=10, out_channels=9, width=WIDTH, modes=MODES, layers=LAYERS).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )
    best_val, best_epoch, stale = float("inf"), 0, 0
    checkpoint_path = OUT_DIR / "fno1d_best.pt"
    history = []
    start_train = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum, seen = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        train_loss = train_loss_sum / max(seen, 1)

        model.eval()
        val_sum, val_seen = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                loss = F.mse_loss(model(xb), yb)
                val_sum += loss.item() * xb.shape[0]
                val_seen += xb.shape[0]
        val_loss = val_sum / max(val_seen, 1)
        scheduler.step(val_loss)
        history.append((epoch, train_loss, val_loss, optimizer.param_groups[0]["lr"]))

        if val_loss < best_val - 1e-6:
            best_val, best_epoch, stale = val_loss, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "x_mean": x_mean, "x_std": x_std,
                "y_mean": y_mean, "y_std": y_std,
                "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx,
                "seed": SEED, "width": WIDTH, "modes": MODES, "layers": LAYERS,
                "best_epoch": best_epoch, "best_val_loss_normalized": best_val,
                "state_names": STATE_NAMES,
            }, checkpoint_path)
        else:
            stale += 1

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{MAX_EPOCHS} | train={train_loss:.6f} "
                  f"val={val_loss:.6f} | best={best_val:.6f} @ {best_epoch} "
                  f"| lr={optimizer.param_groups[0]['lr']:.2g}", flush=True)
        if stale >= PATIENCE:
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}.")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start_train
    hist = np.asarray(history, dtype=np.float64)
    np.savetxt(OUT_DIR / "training_history.csv", hist, delimiter=",",
               header="epoch,train_mse_normalized,val_mse_normalized,learning_rate", comments="")

    saved = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(saved["model_state_dict"])
    test_x_norm = x_norm[test_idx]
    pred_norm, inference_seconds = predict_in_batches(model, test_x_norm, BATCH_SIZE, device)
    fno_pred = pred_norm * y_std + y_mean
    truth = y_all[test_idx]

    # Compare saved PowerPINN predictions and FNO predictions on paired test trajectories.
    pp_metrics = calculate_metrics(baseline_pred, truth)
    fno_metrics = calculate_metrics(fno_pred, truth)
    print("\nPAIRED TEST RESULTS (all state variables, native units)")
    print(f"{'Variable':12s} {'PowerPINN MAE':>15s} {'FNO MAE':>15s} {'PowerPINN RMSE':>17s} {'FNO RMSE':>15s}")
    rows = []
    for j, name in enumerate(STATE_NAMES):
        print(f"{name:12s} {pp_metrics['mae'][j]:15.7g} {fno_metrics['mae'][j]:15.7g} "
              f"{pp_metrics['rmse'][j]:17.7g} {fno_metrics['rmse'][j]:15.7g}")
        rows.append([name, pp_metrics["mae"][j], fno_metrics["mae"][j],
                     pp_metrics["rmse"][j], fno_metrics["rmse"][j]])
    print(f"{'OVERALL':12s} {pp_metrics['overall_mae']:15.7g} {fno_metrics['overall_mae']:15.7g} "
          f"{pp_metrics['overall_rmse']:17.7g} {fno_metrics['overall_rmse']:15.7g}")
    np.savetxt(OUT_DIR / "metrics_comparison.csv", np.asarray(rows, dtype=object), delimiter=",",
               fmt="%s", header="variable,powerpinn_mae,fno_mae,powerpinn_rmse,fno_rmse", comments="")

    with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
        f.write("PowerPINN vs FNO1d preliminary paired comparison\n")
        f.write(f"Dataset trajectories: {n_traj}; points per trajectory: {n_time}\n")
        f.write(f"Shared split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}\n")
        f.write(f"Shared split file: {SPLIT_PATH}\n")
        f.write(f"FNO architecture: width={WIDTH}, modes={MODES}, layers={LAYERS}, params={n_params}\n")
        f.write(f"Best epoch: {best_epoch}; best normalized val MSE: {best_val:.10g}\n")
        f.write(f"Training wall time (s): {train_seconds:.6f}\n")
        f.write(f"FNO inference wall time over test set (s): {inference_seconds:.6f}\n")
        f.write(f"FNO inference ms per trajectory: {inference_seconds * 1000 / len(test_idx):.6f}\n")
        f.write("Split integrity: verified against the shared split_indices.npz file; PowerPINN and FNO test trajectories are identical.\n\n")
        f.write(f"PowerPINN overall MAE: {pp_metrics['overall_mae']:.10g}\n")
        f.write(f"FNO overall MAE: {fno_metrics['overall_mae']:.10g}\n")
        f.write(f"PowerPINN overall RMSE: {pp_metrics['overall_rmse']:.10g}\n")
        f.write(f"FNO overall RMSE: {fno_metrics['overall_rmse']:.10g}\n\n")
        f.write("Per-variable metrics (MAE, RMSE):\n")
        for j, name in enumerate(STATE_NAMES):
            f.write(f"{name}: PowerPINN MAE={pp_metrics['mae'][j]:.10g}, RMSE={pp_metrics['rmse'][j]:.10g}; "
                    f"FNO MAE={fno_metrics['mae'][j]:.10g}, RMSE={fno_metrics['rmse'][j]:.10g}\n")

    np.savez_compressed(
        OUT_DIR / "paired_predictions.npz",
        time=time_grid,
        truth=truth,
        powerpinn_prediction=baseline_pred,
        fno_prediction=fno_pred,
        test_dataset_indices=test_idx,
        variable_names=np.asarray(STATE_NAMES),
    )

    # Plot the first three paired test trajectories for quick inspection.
    for tr in range(min(3, len(test_idx))):
        fig, axes = plt.subplots(9, 1, figsize=(12, 18), sharex=True)
        for j, ax in enumerate(axes):
            ax.plot(time_grid, truth[tr, :, j], label="Ground truth", linewidth=1.6)
            ax.plot(time_grid, baseline_pred[tr, :, j], label="PowerPINN", linestyle="--", linewidth=1.2)
            ax.plot(time_grid, fno_pred[tr, :, j], label="FNO", linestyle=":", linewidth=1.5)
            ax.set_ylabel(STATE_NAMES[j])
            ax.grid(True, alpha=0.25)
            if j == 0:
                ax.legend(ncol=3)
        axes[-1].set_xlabel("Time")
        fig.suptitle(f"Paired trajectory {tr} (dataset index {test_idx[tr]})")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"trajectory_{tr}_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"\nSaved FNO checkpoint and results to: {OUT_DIR}")
    print("Main files: summary.txt, metrics_comparison.csv, paired_predictions.npz, training_history.csv, trajectory_*_comparison.png")
    print("Do not treat this as paper-grade evidence until the PowerPINN training/test split is verified.")


if __name__ == "__main__":
    main()
