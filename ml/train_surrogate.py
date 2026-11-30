"""Stage 2b: Train 5-model ResMLP ensemble for 2D boundary-state dispersion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import keras
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.model import DerivativeAwareLoss, build_resmlp_surrogate


DEFAULT_DATA_DIR = ROOT_DIR / "output" / "ml_data"
DEFAULT_CKPT_DIR = ROOT_DIR / "output" / "checkpoints"


def train_ensemble(
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    seeds: list[int] | None = None,
    batch_size: int = 64,
    max_epochs: int = 2000,
    patience: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    clipnorm: float = 5.0,
) -> dict:
    """Train 5 independent ResMLP models and save best checkpoints + histories."""
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    with (data_dir / "stats.json").open("r", encoding="utf-8") as f:
        stats = json.load(f)

    splits = np.load(data_dir / "dataset_splits.npz")
    s_train = splits["S_train_norm"]
    f_train = splits["F_train"]
    s_val = splits["S_val_norm"]
    f_val = splits["F_val"]

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    histories: dict[str, dict] = {}

    for seed in seeds:
        t0 = time.perf_counter()
        keras.utils.set_random_seed(seed)

        model = build_resmlp_surrogate(
            n_inputs=stats["n_params"],
            n_outputs=stats["n_m"],
            width=256,
            num_blocks=6,
            f_off=stats["f_off"],
            f_scale=stats["f_scale"],
            eps_f=1e-6,
            name=f"resmlp_seed_{seed}",
        )

        loss_fn = DerivativeAwareLoss(
            sigma_f=stats["sigma_f"],
            sigma_df=stats["sigma_df"],
            sigma_d2f=stats["sigma_d2f"],
        )

        optimizer = keras.optimizers.AdamW(
            learning_rate=lr,
            weight_decay=weight_decay,
            clipnorm=clipnorm,
        )
        model.compile(optimizer=optimizer, loss=loss_fn)

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=1e-6,
            restore_best_weights=True,
            verbose=0,
        )

        hist = model.fit(
            s_train,
            f_train,
            validation_data=(s_val, f_val),
            batch_size=batch_size,
            epochs=max_epochs,
            callbacks=[early_stop],
            verbose=0,
        )

        ckpt_path = ckpt_dir / f"model_{seed}.keras"
        model.save(ckpt_path)

        val_losses = [float(v) for v in hist.history["val_loss"]]
        train_losses = [float(v) for v in hist.history["loss"]]
        best_epoch = int(np.argmin(val_losses)) + 1
        best_val = float(min(val_losses))
        elapsed = time.perf_counter() - t0

        histories[f"model_{seed}"] = {
            "seed": seed,
            "epochs_ran": len(train_losses),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "final_train_loss": train_losses[best_epoch - 1],
            "elapsed_s": elapsed,
            "loss": train_losses,
            "val_loss": val_losses,
        }

        print(
            f"[Model {seed}] epochs={len(train_losses):4d} | best_epoch={best_epoch:4d} "
            f"| best_val_loss={best_val:.6f} | time={elapsed:.1f}s | saved={ckpt_path.name}"
        )

    hist_path = ckpt_dir / "history.json"
    with hist_path.open("w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)
    print(f"Saved training histories to {hist_path}")
    return histories


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-model ResMLP ensemble.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=100)
    args = parser.parse_args()

    train_ensemble(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
