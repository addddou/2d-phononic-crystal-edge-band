"""Stage 2c: Evaluate 5-model ensemble on independent test set and plot Fig. 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.dispersion_metrics import ChebyshevDispersionEvaluator
from ml.model import DerivativeAwareLoss, MonotonicReconstruction  # noqa: F401


DEFAULT_DATA_DIR = ROOT_DIR / "output" / "ml_data"
DEFAULT_CKPT_DIR = ROOT_DIR / "output" / "checkpoints"
DEFAULT_FIG_DIR = ROOT_DIR / "output" / "figures"


def load_ensemble(ckpt_dir: Path, seeds: list[int] | None = None) -> list[keras.Model]:
    """Load the 5 trained Keras models."""
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]
    models: list[keras.Model] = []
    for seed in seeds:
        path = ckpt_dir / f"model_{seed}.keras"
        models.append(keras.models.load_model(path))
    return models


def predict_ensemble(models: list[keras.Model], s_norm: np.ndarray) -> np.ndarray:
    """Compute ensemble mean prediction (Eq. 16)."""
    preds = [m.predict(s_norm, batch_size=256, verbose=0) for m in models]
    return np.mean(np.stack(preds, axis=0), axis=0)


def evaluate_surrogate(
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
) -> dict:
    """Compute test metrics and generate Fig. 3 style evaluation plot."""
    with (data_dir / "stats.json").open("r", encoding="utf-8") as f:
        stats = json.load(f)

    splits = np.load(data_dir / "dataset_splits.npz")
    s_test = splits["S_test_norm"]
    f_test = splits["F_test"].astype(np.float64)  # kHz

    models = load_ensemble(ckpt_dir)
    f_pred = predict_ensemble(models, s_test).astype(np.float64)  # kHz

    # Strict monotonicity check on predictions
    mono_ok = bool(np.all(np.diff(f_pred, axis=1) > 0))

    # Pointwise frequency metrics (convert kHz -> Hz for MAE/RMSE/intervals)
    err_hz = (f_pred - f_test) * 1000.0
    ss_res = np.sum((f_test - f_pred) ** 2)
    ss_tot = np.sum((f_test - np.mean(f_test)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot)
    f_mae_hz = float(np.mean(np.abs(err_hz)))
    f_rmse_hz = float(np.sqrt(np.mean(err_hz ** 2)))
    f_ci95 = [float(np.percentile(err_hz, 2.5)), float(np.percentile(err_hz, 97.5))]

    # First- and second-difference metrics (Hz)
    df_test_hz = np.diff(f_test, axis=1) * 1000.0
    df_pred_hz = np.diff(f_pred, axis=1) * 1000.0
    df_mae_hz = float(np.mean(np.abs(df_pred_hz - df_test_hz)))
    df_rmse_hz = float(np.sqrt(np.mean((df_pred_hz - df_test_hz) ** 2)))

    d2f_test_hz = np.diff(f_test, n=2, axis=1) * 1000.0
    d2f_pred_hz = np.diff(f_pred, n=2, axis=1) * 1000.0
    d2f_mae_hz = float(np.mean(np.abs(d2f_pred_hz - d2f_test_hz)))
    d2f_rmse_hz = float(np.sqrt(np.mean((d2f_pred_hz - d2f_test_hz) ** 2)))

    # Group velocity metrics via identical 7th-order Chebyshev fitting
    evaluator = ChebyshevDispersionEvaluator(lattice_a_m=stats["lattice_a_m"])
    _, _, vg_test = evaluator.fit_and_eval(f_test)
    _, _, vg_pred = evaluator.fit_and_eval(f_pred)
    vg_err = vg_pred - vg_test  # m/s
    vg_mae = float(np.mean(np.abs(vg_err)))
    vg_rmse = float(np.sqrt(np.mean(vg_err ** 2)))
    vg_ci95 = [float(np.percentile(vg_err, 2.5)), float(np.percentile(vg_err, 97.5))]

    metrics = {
        "n_test": int(f_test.shape[0]),
        "strictly_monotonic": mono_ok,
        "r2": r2,
        "freq_mae_hz": f_mae_hz,
        "freq_rmse_hz": f_rmse_hz,
        "freq_ci95_hz": f_ci95,
        "df_mae_hz": df_mae_hz,
        "df_rmse_hz": df_rmse_hz,
        "d2f_mae_hz": d2f_mae_hz,
        "d2f_rmse_hz": d2f_rmse_hz,
        "vg_mae_ms": vg_mae,
        "vg_rmse_ms": vg_rmse,
        "vg_ci95_ms": vg_ci95,
    }

    print("=== Independent Test Set Evaluation (5-Model Ensemble) ===")
    print(f"Test samples      : {metrics['n_test']} (monotonic={mono_ok})")
    print(f"Frequency R^2     : {r2:.6f}")
    print(f"Frequency MAE/RMSE: {f_mae_hz:.3f} Hz / {f_rmse_hz:.3f} Hz | 95% CI: [{f_ci95[0]:.2f}, {f_ci95[1]:.2f}] Hz")
    print(f"Delta f   MAE/RMSE: {df_mae_hz:.3f} Hz / {df_rmse_hz:.3f} Hz")
    print(f"Delta^2 f MAE/RMSE: {d2f_mae_hz:.3f} Hz / {d2f_rmse_hz:.3f} Hz")
    print(f"Group vel MAE/RMSE: {vg_mae:.3f} m/s / {vg_rmse:.3f} m/s | 95% CI: [{vg_ci95[0]:.2f}, {vg_ci95[1]:.2f}] m/s")

    fig_dir.mkdir(parents=True, exist_ok=True)
    with (ckpt_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Plot Fig. 3 style 2x2 figure
    with (ckpt_dir / "history.json").open("r", encoding="utf-8") as f:
        histories = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=180)

    # (a) Training and validation loss
    ax = axes[0, 0]
    for k, h in histories.items():
        epochs = np.arange(1, len(h["loss"]) + 1)
        ax.plot(epochs, h["loss"], color="#1f77b4", alpha=0.35, linewidth=0.9)
        ax.plot(epochs, h["val_loss"], color="#ff7f0e", alpha=0.35, linewidth=0.9)
    # Thick mean trend over common prefix
    min_ep = min(len(h["loss"]) for h in histories.values())
    mean_tr = np.mean([h["loss"][:min_ep] for h in histories.values()], axis=0)
    mean_va = np.mean([h["val_loss"][:min_ep] for h in histories.values()], axis=0)
    ep_common = np.arange(1, min_ep + 1)
    ax.plot(ep_common, mean_tr, color="#1f77b4", linewidth=2.0, label="Train")
    ax.plot(ep_common, mean_va, color="#ff7f0e", linewidth=2.0, label="Validation")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Composite loss")
    ax.set_title("(a) Training & Validation Loss (5 Models)")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    # (b) Predicted vs FEM parity
    ax = axes[0, 1]
    f_min = min(float(f_test.min()), float(f_pred.min()))
    f_max = max(float(f_test.max()), float(f_pred.max()))
    ax.scatter(f_test.ravel(), f_pred.ravel(), s=3, alpha=0.35, color="#1f77b4", edgecolors="none")
    ax.plot([f_min, f_max], [f_min, f_max], "k-", linewidth=1.2)
    ax.set_xlim(f_min, f_max)
    ax.set_ylim(f_min, f_max)
    ax.set_xlabel("FEM frequency (kHz)")
    ax.set_ylabel("Predicted frequency (kHz)")
    ax.set_title("(b) Ensemble Prediction vs FEM")
    ax.text(
        0.06,
        0.88,
        f"$R^2 = {r2:.6f}$",
        transform=ax.transAxes,
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9),
    )
    ax.grid(alpha=0.25)

    # (c) Frequency error histogram
    ax = axes[1, 0]
    err_flat = err_hz.ravel()
    ax.hist(err_flat, bins=60, density=True, color="#4c78a8", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvspan(f_ci95[0], f_ci95[1], color="#4c78a8", alpha=0.12)
    ax.axvline(float(np.median(err_flat)), color="#ff7f0e", linestyle="--", linewidth=1.3)
    ax.set_xlabel("Frequency error (Hz)")
    ax.set_ylabel("Probability density")
    ax.set_title(f"(c) Frequency Error (95% CI: [{f_ci95[0]:.1f}, {f_ci95[1]:.1f}] Hz)")
    ax.grid(alpha=0.25)

    # (d) Group velocity error histogram
    ax = axes[1, 1]
    vg_flat = vg_err.ravel()
    ax.hist(vg_flat, bins=60, density=True, color="#f2b880", alpha=0.9, edgecolor="white", linewidth=0.3)
    ax.axvspan(vg_ci95[0], vg_ci95[1], color="#f2b880", alpha=0.2)
    ax.axvline(float(np.median(vg_flat)), color="#1f77b4", linestyle="--", linewidth=1.3)
    ax.set_xlabel("Group-velocity error (m/s)")
    ax.set_ylabel("Probability density")
    ax.set_title(f"(d) Group-Velocity Error (95% CI: [{vg_ci95[0]:.2f}, {vg_ci95[1]:.2f}] m/s)")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig_path = fig_dir / "surrogate_eval.png"
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"Saved evaluation plot to {fig_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 5-model ResMLP ensemble.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()
    evaluate_surrogate(data_dir=args.data_dir, ckpt_dir=args.ckpt_dir, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
