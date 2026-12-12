import os
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from src.nn.nn_inference import variable_names

# Use the repository's training configuration
cfg = OmegaConf.load("src/conf/setup_dataset_nn.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description="Evaluate the historical PowerPINN model")
parser.add_argument("--checkpoint", default="model/pinn.pt")
args = parser.parse_args()
checkpoint = args.checkpoint
print("Checkpoint:", checkpoint)
print("Device:", device)

# Construct the model using the repository's own implementation
from src.nn.nn_actions import NeuralNetworkActions
from src.ode.sm_models_d import SynchronousMachineModels

physics_model = SynchronousMachineModels(cfg)
model = NeuralNetworkActions(cfg, physics_model)
model.load_model = lambda name=None: None
model_data = torch.load(checkpoint, map_location=device, weights_only=True)
model.model.load_state_dict(model_data.get('model_state_dict', model_data))
model.model.to(device)
model.model.eval()

# Obtain held-out test data through the repository's data loader
total = model.data_loader.total_test_trajectories
samples_per_traj = int(model.data_loader.sample_per_traj)
x_test, y_test = model.data_loader.define_test_data(
    0, samples_per_traj, total
)

with torch.no_grad():
    y_pred = model.forward_pass(x_test)

# Save outputs
out_dir = "results/powerpinn_evaluation"
os.makedirs(out_dir, exist_ok=True)

x = x_test.detach().cpu().numpy()
y = y_test.detach().cpu().numpy()
pred = y_pred.detach().cpu().numpy()

keys = variable_names(cfg)
if len(keys) != y.shape[1]:
    keys = [f"state_{i}" for i in range(y.shape[1])]

# Report aggregate metrics
mae = np.mean(np.abs(pred - y), axis=0)
rmse = np.sqrt(np.mean((pred - y) ** 2, axis=0))

print("\nTest metrics:")
for i, key in enumerate(keys):
    print(f"{key:15s} MAE={mae[i]:.8f}  RMSE={rmse[i]:.8f}")
print(f"{'Overall':15s} MAE={np.mean(np.abs(pred-y)):.8f}  "
      f"RMSE={np.sqrt(np.mean((pred-y)**2)):.8f}")

split_path = getattr(cfg.dataset, "fixed_split_path", None)
if not split_path or not os.path.exists(split_path):
    raise FileNotFoundError(
        "The shared comparison split is missing. Run create_fair_split.py and "
        "evaluate with the fair-comparison configuration."
    )
split = np.load(split_path)
test_indices = np.asarray(split["test_idx"], dtype=np.int64)
if len(test_indices) != total:
    raise ValueError(
        f"Split has {len(test_indices)} test trajectories but model loader returned {total}."
    )

np.savez(
    os.path.join(out_dir, "predictions.npz"),
    time=x[:, 0], truth=y, prediction=pred, variable_names=np.array(keys),
    test_dataset_indices=test_indices
)

with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
    f.write("Checkpoint: " + checkpoint + "\n")
    f.write(f"Test trajectories: {total}\n")
    f.write(f"Shared test dataset indices: {test_indices.tolist()}\n")
    f.write(f"Overall MAE: {np.mean(np.abs(pred-y)):.10g}\n")
    f.write(f"Overall RMSE: {np.sqrt(np.mean((pred-y)**2)):.10g}\n")
    for i, key in enumerate(keys):
        f.write(f"{key}: MAE={mae[i]:.10g}, RMSE={rmse[i]:.10g}\n")

# Plot each held-out trajectory separately
for traj in range(total):
    start = traj * samples_per_traj
    end = start + samples_per_traj
    t = x[start:end, 0]

    fig, axes = plt.subplots(
        y.shape[1], 1, figsize=(12, max(8, 2.3*y.shape[1])),
        sharex=True
    )
    axes = np.atleast_1d(axes)

    for j, ax in enumerate(axes):
        ax.plot(t, y[start:end, j], label="Ground truth", linewidth=1.8)
        ax.plot(t, pred[start:end, j], "--", label="PowerPINN prediction",
                linewidth=1.5)
        ax.set_ylabel(keys[j])
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend()

    axes[-1].set_xlabel("Time")
    fig.suptitle(f"PowerPINN: Test trajectory {traj}")
    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, f"trajectory_{traj}_comparison.png"),
        dpi=180, bbox_inches="tight"
    )
    plt.close(fig)

# Plot the absolute error for all variables on the first test trajectory
start, end = 0, samples_per_traj
t = x[start:end, 0]
fig, axes = plt.subplots(
    y.shape[1], 1, figsize=(12, max(8, 2.3*y.shape[1])), sharex=True
)
axes = np.atleast_1d(axes)

for j, ax in enumerate(axes):
    ax.plot(t, np.abs(pred[start:end, j] - y[start:end, j]))
    ax.set_ylabel(f"|error| {keys[j]}")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time")
fig.suptitle("PowerPINN absolute prediction error — test trajectory 0")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "trajectory_0_absolute_error.png"),
            dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved evaluation outputs to: {out_dir}/")
