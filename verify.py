"""Verify the reference integration, original checkpoints and PINN derivative."""
import argparse

import numpy as np
from scipy.integrate import solve_ivp
import torch

from models import FNO1d, PINN, rhs
from study import ROOT, references


def verify_checkpoints(time, states, test):
    truth = states[test]
    x = np.empty((*truth.shape[:2], 10), dtype=np.float32)
    x[..., 0] = time
    x[..., 1:] = truth[:, :1]
    x = torch.from_numpy(x)
    path = ROOT / "original/model"
    pinn = PINN().eval()
    weights = torch.load(path / "pinn.pt", map_location="cpu", weights_only=True)
    # The historical module allocated a fifth hidden layer that its forward pass skips.
    pinn.load_state_dict({k: v for k, v in weights.items() if not k.startswith("hidden.4.")})
    fno_checkpoint = torch.load(path / "fno.pt", map_location="cpu", weights_only=True)
    fno = FNO1d(**{key: fno_checkpoint[key] for key in ("width", "modes", "layers")}).eval()
    fno.load_state_dict(fno_checkpoint["state_dict"])
    np.testing.assert_array_equal(fno_checkpoint["test_idx"], test)
    with torch.no_grad():
        pinn_predictions = pinn(x).numpy()
        fno_predictions = torch.cat([
            fno((batch - fno_checkpoint["x_mean"]) / fno_checkpoint["x_std"])
            * fno_checkpoint["y_std"] + fno_checkpoint["y_mean"]
            for batch in x.split(8)
        ]).numpy()
    with np.load(ROOT / "data/original_predictions.npz") as data:
        for model, prediction in (("powerpinn", pinn_predictions), ("fno", fno_predictions)):
            expected = data[f"{model}_prediction"]
            peak = np.max(np.abs(prediction - expected))
            print(f"{model} checkpoint max absolute difference from archived predictions = {peak:.3g}")
            np.testing.assert_allclose(prediction, expected, atol=2e-5, rtol=1e-5)


def verify_derivative():
    torch.manual_seed(1)
    model = PINN().double()
    x = torch.rand(8, 10, dtype=torch.double)
    direction = torch.zeros_like(x)
    direction[:, 0] = 1
    expected, expected_dt = torch.autograd.functional.jvp(model, x, direction)
    output, dt = model(x, derivative=True)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(dt, expected_dt)
    print("Analytic PINN time derivative agrees with autograd")


def verify_reference(time, states, cases):
    def ode(_, y):
        return rhs(torch.from_numpy(y), omega_base=100 * np.pi).numpy()

    max_error = 0.0
    for index in cases:
        solution = solve_ivp(ode, (time[0], time[-1]), states[index, 0], t_eval=time, method="RK45")
        if not solution.success:
            raise RuntimeError(solution.message)
        max_error = max(max_error, np.max(np.abs(solution.y.T - states[index])))
        np.testing.assert_allclose(solution.y.T, states[index], atol=2e-7, rtol=1e-7)
    print(f"RK45 replay for {len(cases)} trajectories, max absolute difference = {max_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-trajectories", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    time, states, (_, _, test) = references()
    verify_derivative()
    verify_reference(time, states, range(len(states)) if args.all_trajectories else (0, 301, 499))
    verify_checkpoints(time, states, test)


if __name__ == "__main__":
    main()
