# PowerPINN and Fourier neural operators for synchronous machine dynamics

Reproduction of *Range-Normalized and Matched-Data Evaluation of Physics-Informed Neural Networks and Fourier Neural Operators for Synchronous Machine Dynamics* by Pragneya Joshi and Sridhar S. The experiments compare surrogates for a ninth-order synchronous machine connected to an infinite bus with excitation and governor control.

## Results

All errors in these two tables are scaled by 10⁻³. The CSV files contain unscaled values. NMAE and NRMSE divide each channel's errors by its range across the 400 full-resolution training trajectories before pooling.

### Original baselines at 1,000 time points

The original predictions were replayed from the authors’ archived paired test predictions. The resulting Tables II and III agree with the manuscript at its displayed precision. The original FNO had lower pooled NMAE, while PowerPINN had lower regulator output RMSE (5.19 versus 9.13).

| Model | MAE | RMSE | Max absolute error | NMAE | NRMSE | Endpoint NMAE | Interior NMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PowerPINN | 2.69 | 3.82 | 92.7 | 4.87 | 8.56 | 8.44 | 4.87 |
| FNO | 1.87 | 3.84 | 213 | 0.989 | 1.35 | 5.27 | 0.980 |

[Table II](results/table_ii.csv) · [Table III](results/table_iii.csv) · [Figure 1](results/figure_1_trajectories.png) · [Figure 2](results/figure_2_state_errors.png) · [Figure 3](results/figure_3_temporal_errors.png)

### Three-seed matched experiment at 44 time points

All nine models were trained for 100 epochs on CPU. Values are the mean ± sample standard deviation over seeds 2026–2028. The normalized PINN had the lowest NMAE in each seed. Padding reduced mean FNO endpoint NMAE by 27.8%, with an improvement in all three paired seeds. The padded FNO had the lowest mean NRMSE.

| Model | NMAE | NRMSE | Endpoint NMAE | Interior NMAE |
| --- | ---: | ---: | ---: | ---: |
| Normalized PINN | 4.956 ± 0.044 | 7.942 ± 0.156 | 10.785 ± 0.627 | 4.679 ± 0.068 |
| FNO | 6.826 ± 0.704 | 9.312 ± 1.163 | 12.398 ± 2.782 | 6.560 ± 0.621 |
| Padded FNO | 5.765 ± 0.066 | 7.697 ± 0.046 | 8.946 ± 0.889 | 5.613 ± 0.086 |

The matched means agree with the manuscript at its displayed precision. Small differences remain in some sample standard deviations. The reconstructed training loop uses PyTorch default linear initialization for the PINN, the archived FNO initialization, a seeded random permutation per epoch, and five zero latent positions on each side of the padded FNO.

[Table IV](results/table_iv.csv) · [Per-seed results](results/matched_per_seed.csv) · [Checkpoints and predictions](results/matched)

![Matched time-dependent NMAE with one sample standard deviation](results/figure_4_matched_temporal_nmae.png)

## Reproduce the experiments

Tested with Python 3.11.18, NumPy 1.26.4, PyTorch 2.1.0, SciPy 1.17.1, and Matplotlib 3.11.2.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Recompute tables and figures from all archived predictions.
python report.py

# Verify the analytic time derivative, original checkpoints, and all ODE trajectories.
python verify.py --all-trajectories

# Retrain all nine matched models in a separate output directory.
python study.py --device cpu --out results/retrained
python report.py --section matched --matched-dir results/retrained --output results/retrained
```

Use `python study.py --model pinn --seed 2026 --epochs 1 --out results/smoke` for a quick execution check. Training saves the minimum-validation-MSE checkpoint, predictions, epoch history, and metrics for each seed and model. The matched variants use linear interpolation onto the same 44-point grid, training-only z-scores, AdamW at a learning rate of 10⁻³ with weight decay 10⁻⁶, batches of 32 trajectories, and gradient clipping at 1. The PINN loss weights the normalized physics residual by 10⁻³ and the initial-condition term by 0.1.

## Data and provenance

- [Reference trajectories](data/reference.npz) contain 500 RK45 trajectories over one second, converted losslessly from the authors’ simulation dataset. The reference verification uses the source value of 100π for the base angular frequency. The matched physics loss uses the manuscript's rounded 314.159.
- [Split indices](data/split_indices.npz) contain the archived seed-2026 partition of 400 training, 50 validation, and 50 test trajectories.
- [Original paired predictions](data/original_predictions.npz) retain the archived metadata. Its two governor names are reversed. The arrays are already in physical ODE order, with mechanical power `Pm` followed by valve position `Psv`. The reports apply those physical names without reordering the numerical channels.
- [Historical training code](original/) includes the authors’ original PowerPINN and FNO scripts, plus the original checkpoints. See [historical experiment instructions](original/README.md) for the legacy setup.
- The original PowerPINN implementation is based on [radiakos/PowerPINN](https://github.com/radiakos/PowerPINN) at commit `7d1b39c794d1f5919f12ebb70f7a25432f422f6d`, with its [MIT license](LICENSE) retained.

The test set covers one machine and one parameter set. The same ODE supplies reference data and the PINN residual. The 44-point and 1,000-point evaluations use different grids.
