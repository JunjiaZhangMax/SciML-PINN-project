# Cylinder Wake PINNs

This scientific machine learning project uses physics-informed neural networks (PINNs) to study two problems in the wake behind a cylinder. The **forward problem** uses known Navier–Stokes coefficients and prescribed initial and boundary velocities to predict the flow. The **inverse problem** uses scattered velocity observations to reconstruct velocity and pressure and estimate the convection and diffusion coefficients.

Start with the [English project guide](docs/PROJECT_GUIDE.en.md) or the [Chinese project guide](docs/PROJECT_GUIDE.md). To see a prediction alongside the reference flow, download the [comparison animation](output/forward_comparison.html) and open it in a browser.

## Experiments and report

- The [experiment checklist](docs/planning/EXPERIMENTS.md) records the configuration, status, and output location for each experiment.
- To run a single experiment, choose a JSON file from the [configuration guide](configs/README.md) and follow the [training instructions](docs/TRAINING.md).
- To compare inverse experiments across observation counts, noise levels, and random seeds, use [run_inverse.py](scripts/run_inverse.py). It previews the combinations by default. Add `--run` to train and save per-run results and a summary in the specified directory under `runs/`.
- The [data guide](data/README.md) describes the reference dataset. Training writes logs, checkpoints, and metrics to `runs/`. The [script index](scripts/README.md) shows how to generate snapshots and animations, and [output/](output/) contains example outputs.
- Compile the [final report](docs/deliverables/cylinder_wake_report.tex) from `docs/deliverables/`, or upload the LaTeX source and its `figures/` directory together to Overleaf.

## Run the inverse baseline

From the repository root, run the following in a Python environment with a PyTorch build that supports your hardware.

```powershell
python -m pip install -e .
python -m sciml download
python -m sciml train --config configs/inverse_baseline.json
python -m sciml plot --run runs/inverse_baseline
```

The baseline runs 50,000 Adam steps. It automatically evaluates the final checkpoint and writes metrics to `runs/inverse_baseline/metrics.json`. To evaluate an existing checkpoint again, run `python -m sciml evaluate --run runs/inverse_baseline`. To resume training, repeat the training command with the same configuration and add `--resume`.

## Code structure

1. [data.py](sciml/data.py) loads the reference data and prepares initial and boundary values or scattered observations, depending on the experiment.
2. [model.py](sciml/model.py) predicts the stream function and pressure from space-time coordinates. [physics.py](sciml/physics.py) uses automatic differentiation to recover velocity and compute equation residuals. [losses.py](sciml/losses.py) combines the data and physics terms.
3. [train.py](sciml/train.py) optimizes the model with Adam and can follow it with L-BFGS. It saves checkpoints for [evaluate.py](sciml/evaluate.py), which computes errors on held-out points.

Run the tests with `python -m unittest discover -s tests`.

The reference simulation data are available in the [original PINNs repository](https://github.com/maziarraissi/PINNs).
