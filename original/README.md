# Historical baseline training

The code in this directory is the archived training implementation used for the full-resolution results. The repository root provides a lighter checkpoint replay and reproduces the paper's original tables and figures directly from the archived predictions.

Run these commands from this directory with the repository's Python environment active.

```bash
python -m pip install -r requirements.txt
python prepare.py

# Run the original L-BFGS training configuration without external logging.
WANDB_MODE=disabled python -c 'from test_sweep import train; train({"seed": 1, "weight_data": 1, "weight_dt": 1e-3, "weight_pinn": 1e-4, "weight_pinn_ic": 1e-3})'

# Evaluate the archived paired PINN checkpoint, or pass --checkpoint with a retrained path.
python evaluate_trained_model.py
python train_fno_baseline.py
```

`prepare.py` rebuilds the historical local dataset and fixed split from the bundled arrays. The archived FNO used width 32, 32 Fourier modes, four spectral blocks, batches of eight, and a maximum of 150 epochs. The retained training history records a best checkpoint at epoch 146. Hardware and library differences can change retrained predictions.

The repository root replays the original checkpoints. Full retraining of the historical L-BFGS and 1,000-point FNO models was outside the measured run reported in the reproduction.
