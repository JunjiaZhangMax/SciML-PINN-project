"""Re-run this study's sparse clean inverse case with held-out error logging."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sciml.config import Config
from sciml.data import DEFAULT_DATA, coordinates_at, load_data, prepare_inverse_data, velocities_at
from sciml.evaluate import _predict
from sciml.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs/inverse_factorial"))
    parser.add_argument("--output", type=Path, default=Path("runs/inverse_learning_curve"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data()
    for seed in range(5):
        prefix = f"inverse_fixed_n100_noise00_seed{seed}"
        for stage in (2000, 5000):
            name = f"{prefix}_lb{stage}"
            config_path = args.configs / f"{name}.json"
            if not config_path.exists():
                config_path = args.configs / name / "config.json"
            cfg = Config.load(config_path)
            if cfg.log_every != 100:
                raise ValueError(f"Expected a 100-step logging interval: {name}")
            samples = prepare_inverse_data(data, cfg)
            # See coordinates_at: the flattened sample index is space * T + time.
            times = samples.test_indices % len(data.times)
            rng = np.random.default_rng(12345)
            subset = np.concatenate([
                rng.choice(samples.test_indices[times == i], 10, replace=False)
                for i in np.unique(times)
            ])
            indices_path = args.output / "test_indices.npy"
            if indices_path.exists():
                np.testing.assert_array_equal(np.load(indices_path), subset)
            else:
                np.save(indices_path, subset)
            assert not np.intersect1d(subset, samples.observation_indices).size
            assert not np.intersect1d(subset, samples.collocation_indices).size
            test_coordinates = coordinates_at(data, subset)
            test_velocity = velocities_at(data, subset)

            run = args.output / name
            measurements = run / "learning_curve.csv"
            offset = 0 if stage == 2000 else 7000
            statuses = run / "status.json"
            if statuses.exists() and json.loads(statuses.read_text(encoding="utf-8"))["state"] == "completed":
                continue

            def observe(model, row):
                step = row["step"]
                if step % 100 and row["stage"] != "lbfgs":
                    return
                was_training = model.training
                try:
                    prediction, _ = _predict(
                        model, test_coordinates, cfg.eval_batch_size, model.lower.device,
                    )
                finally:
                    model.train(was_training)
                mse = np.square(prediction - test_velocity).sum(axis=1).mean()
                new = not measurements.exists()
                with measurements.open("a", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    if new:
                        writer.writerow(["seed", "step", "optimizer", "train_mse", "test_mse"])
                    writer.writerow([seed, offset + step, row["stage"], row["observation"], mse])

            train(cfg, DEFAULT_DATA, args.output, resume=(run / "checkpoint.pt").exists(),
                  on_record=observe)


if __name__ == "__main__":
    main()
