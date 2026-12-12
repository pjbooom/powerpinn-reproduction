"""Train the matched-data models and write reproducible numerical results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

from models import FNO1d, PINN, rhs

ROOT = Path(__file__).resolve().parent
STATES = ("theta", "omega", "Ed_prime", "Eq_prime", "Rf", "Vr", "Efd", "Pm", "Psv")
SEEDS = (2026, 2027, 2028)
MODELS = ("pinn", "fno", "padded_fno")


def references():
    with np.load(ROOT / "data/reference.npz") as data:
        t, y = data["time"], data["states"]
    with np.load(ROOT / "data/split_indices.npz") as split:
        groups = tuple(split[f"{name}_idx"] for name in ("train", "val", "test"))
    assert tuple(map(len, groups)) == (400, 50, 50)
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(y)))
    return t, y, groups


def metrics(prediction, truth, ranges):
    error = prediction.astype(np.float64) - truth
    n = error / ranges
    absolute = np.abs(n)
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                max_error=float(np.abs(error).max()), nmae=float(absolute.mean()),
                nrmse=float(np.sqrt(np.mean(n**2))), endpoint_nmae=float(absolute[:, [0, -1]].mean()),
                interior_nmae=float(absolute[:, 1:-1].mean()))


def normalize(truth, time, train):
    x = np.empty((*truth.shape[:2], 10), dtype=np.float64)
    x[..., 0] = time
    x[..., 1:] = truth[:, :1]
    xm, xs = x[train].mean((0, 1)), x[train].std((0, 1))
    ym, ys = truth[train].mean((0, 1)), truth[train].std((0, 1))
    xs[xs < 1e-6] = 1
    ys[ys < 1e-6] = 1
    return (x - xm) / xs, (truth - ym) / ys, (xm, xs, ym, ys)


def matched_grid(t_full, y_full):
    t = np.linspace(t_full[0], t_full[-1], 44)
    hi = np.searchsorted(t_full, t).clip(1, len(t_full) - 1)
    lo = hi - 1
    fraction = ((t - t_full[lo]) / (t_full[hi] - t_full[lo]))[:, None]
    y = y_full[:, lo] * (1 - fraction) + y_full[:, hi] * fraction
    return t, y


def train_one(name, seed, epochs, device, out):
    t_full, y_full, (train, val, test) = references()
    ranges = np.ptp(y_full[train], axis=(0, 1))
    t, y = matched_grid(t_full, y_full)
    xn, yn, stats = normalize(y, t, train)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    x, target = tensor(xn), tensor(yn)
    _, xs, ym, ys = map(tensor, stats)
    t_scale = xs[0]
    initial_target = (tensor(y[:, 0]) - ym) / ys
    torch.manual_seed(seed)
    model = PINN() if name == "pinn" else FNO1d(width=16, modes=8, layers=3, padding=5 if name == "padded_fno" else 0)
    real_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    assert real_params == (13769 if name == "pinn" else 13705)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    shuffle = torch.Generator().manual_seed(seed)
    best, best_epoch, best_weights = float("inf"), 0, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = train[torch.randperm(len(train), generator=shuffle).numpy()]
        total = 0.0
        for offset in range(0, len(order), 32):
            batch = order[offset:offset + 32]
            opt.zero_grad(set_to_none=True)
            if name == "pinn":
                z, dz = model(x[batch], derivative=True)
                # Divide the physical residual by the training output standard deviation.
                residual = dz / t_scale - rhs(z * ys + ym) / ys
                loss = (mse_loss(z, target[batch]) + 1e-3 * residual.square().mean()
                        + 0.1 * mse_loss(z[:, 0], initial_target[batch]))
            else:
                loss = mse_loss(model(x[batch]), target[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            total += float(loss.detach()) * len(batch)

        model.eval()
        with torch.no_grad():
            validation = float(mse_loss(model(x[val]), target[val]))
        if validation < best:
            best, best_epoch = validation, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append((epoch, total / len(train), validation))
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f"{name} {seed} epoch {epoch}/{epochs} val={validation:.6g}", flush=True)

    if best_weights is None:
        raise RuntimeError("Training never produced a finite validation loss")
    model.load_state_dict(best_weights)
    with torch.no_grad():
        prediction = (model(x[test]) * ys + ym).cpu().numpy()
    test_truth = y[test]
    row = dict(model=name, seed=seed, epochs=epochs, real_parameters=real_params,
               best_epoch=best_epoch, validation_mse=best, **metrics(prediction, test_truth, ranges))
    directory = out / f"{name}_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_weights, "model": name, "seed": seed,
                "normalization": [tensor(a).cpu() for a in stats]}, directory / "checkpoint.pt")
    np.savez_compressed(directory / "predictions.npz", time=t, truth=test_truth, prediction=prediction,
                        test_idx=test, ranges=ranges)
    with (directory / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("epoch", "train_loss", "validation_mse"))
        writer.writerows(history)
    (directory / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--seed", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "results/matched")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("epochs and threads must be positive")
    torch.set_num_threads(args.threads)
    for seed in args.seed:
        for name in args.model:
            train_one(name, seed, args.epochs, args.device, args.out)


if __name__ == "__main__":
    main()
