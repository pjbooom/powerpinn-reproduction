"""Recompute paper-style tables and figures from saved predictions."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from study import MODELS, ROOT, SEEDS, STATES, matched_grid, metrics, references

LABELS = (r"$\theta$", r"$\omega$", r"$E'_d$", r"$E'_q$", r"$R_F$", r"$V_r$", r"$E_{fd}$", r"$P_m$", r"$P_{sv}$")
ORIGINAL = ("PowerPINN", "FNO")
MATCHED = ("Normalized PINN", "FNO", "Padded FNO")
NORMALIZED = ("nmae", "nrmse", "endpoint_nmae", "interior_nmae")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.savefig(path, dpi=165)
    plt.close(fig)


def original_report(output):
    time, states, (train, _, test) = references()
    ranges = np.ptp(states[train], axis=(0, 1))
    with np.load(ROOT / "data/original_predictions.npz") as data:
        np.testing.assert_array_equal(data["test_dataset_indices"], test)
        np.testing.assert_allclose(data["time"], time, atol=3e-8)
        truth = data["truth"].astype(np.float64)
        np.testing.assert_array_equal(truth.astype(np.float32), states[test].astype(np.float32))
        predictions = (data["powerpinn_prediction"], data["fno_prediction"])
    write_rows(output / "table_ii.csv", [
        dict(model=label, **metrics(pred, truth, ranges)) for label, pred in zip(ORIGINAL, predictions)
    ])

    rows = []
    for label, pred in zip(ORIGINAL, predictions):
        error = pred - truth
        mae = np.abs(error).mean((0, 1))
        rmse = np.sqrt(np.mean(error**2, axis=(0, 1)))
        rows.extend(dict(model=label, state=state, train_range=ranges[j], mae=mae[j],
                         rmse=rmse[j], nmae=mae[j] / ranges[j], nrmse=rmse[j] / ranges[j])
                    for j, state in enumerate(STATES))
    write_rows(output / "table_iii.csv", rows)

    case = np.flatnonzero(test == 301).item()
    fig, axes = plt.subplots(3, 3, figsize=(10, 7), sharex=True, layout="constrained")
    for j, ax in enumerate(axes.flat):
        ax.plot(time, truth[case, :, j], "k", label="Numerical reference")
        for label, pred, style in zip(ORIGINAL, predictions, ("--", ":")):
            ax.plot(time, pred[case, :, j], style, label=label)
        ax.set_title(LABELS[j])
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("Time (s)")
    save(fig, output / "figure_1_trajectories.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, key in zip(axes, ("nmae", "nrmse")):
        for i, model in enumerate(ORIGINAL):
            values = [1e3 * row[key] for row in rows if row["model"] == model]
            ax.barh(np.arange(9) + (i - 0.5) * 0.35, values, height=0.35, label=model)
        ax.set_xlabel(f"{key.upper()} (×10⁻³)")
        ax.set_yticks(np.arange(9), LABELS)
    axes[0].invert_yaxis()
    axes[1].legend()
    save(fig, output / "figure_2_state_errors.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for label, pred, style in zip(ORIGINAL, predictions, ("-", "--")):
        error = np.abs(pred - truth)
        for ax, value in zip(axes, (error, error / ranges)):
            ax.plot(time, 1e3 * value.mean((0, 2)), style, label=label)
    for ax, title in zip(axes, ("Raw MAE", "Range-normalized MAE")):
        ax.set(xlabel="Time (s)", ylabel=f"{title} (×10⁻³)")
        ax.grid(alpha=0.2)
        ax.legend()
    save(fig, output / "figure_3_temporal_errors.png")


def matched_report(output, source):
    t_full, y_full, (train, _, test) = references()
    expected_time, expected_truth = matched_grid(t_full, y_full[test])
    expected_ranges = np.ptp(y_full[train], axis=(0, 1))
    rows, summary = [], []
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, label in zip(MODELS, MATCHED):
        curves, records = [], []
        for seed in SEEDS:
            with np.load(source / f"{name}_{seed}" / "predictions.npz") as data:
                t, truth, prediction = (data[key] for key in ("time", "truth", "prediction"))
                ranges = data["ranges"]
                np.testing.assert_array_equal(t, expected_time)
                np.testing.assert_array_equal(truth, expected_truth)
                np.testing.assert_array_equal(ranges, expected_ranges)
                np.testing.assert_array_equal(data["test_idx"], test)
                if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid predictions for {name}, seed {seed}")
                rows.append(dict(model=label, seed=seed, **metrics(prediction, truth, ranges)))
                records.append(rows[-1])
                curves.append(np.abs((prediction - truth) / ranges).mean((0, 2)))
        for key in NORMALIZED:
            values = [entry[key] for entry in records]
            summary.append(dict(model=label, metric=key, mean=np.mean(values), sd=np.std(values, ddof=1)))
        mean, sd = np.mean(curves, axis=0) * 1e3, np.std(curves, axis=0, ddof=1) * 1e3
        line, = ax.plot(t, mean, label=label)
        ax.fill_between(t, mean - sd, mean + sd, color=line.get_color(), alpha=0.15)
    ax.set(xlabel="Time (s)", ylabel="Range-normalized MAE (×10⁻³)")
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, output / "figure_4_matched_temporal_nmae.png")
    write_rows(output / "matched_per_seed.csv", rows)
    write_rows(output / "table_iv.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "original", "matched"), default="all")
    parser.add_argument("--matched-dir", type=Path, default=ROOT / "results/matched")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.section != "matched":
        original_report(args.output)
    if args.section != "original":
        matched_report(args.output, args.matched_dir)


if __name__ == "__main__":
    main()
