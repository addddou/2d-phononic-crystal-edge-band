"""Stage 1: Data cleaning, splitting (8:1:1), and leakage-free normalization."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np


DEFAULT_CSV = Path(__file__).resolve().parent.parent / "output" / "dataset_2D.csv"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "output" / "ml_data"
DEFAULT_SEED = 20261128
N_PARAMS = 21
N_M = 25
M_MIN = -0.74
M_MAX = -0.62
SD_MIN = -0.10
SD_MAX = 0.10
LATTICE_A_M = 0.01  # 10 mm


def load_valid_dataset(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load dataset CSV, keep rows with is_valid == 1, and verify monotonicity."""
    sd_cols = [f"sd{i:02d}" for i in range(1, N_PARAMS + 1)]
    f_cols = [f"f_m{i:02d}" for i in range(1, N_M + 1)]

    s_rows: list[list[float]] = []
    f_rows: list[list[float]] = []
    orig_indices: list[int] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            try:
                is_valid = int(round(float(row["is_valid"])))
            except (KeyError, ValueError):
                continue
            if is_valid != 1:
                continue

            s_vals = [float(row[c]) for c in sd_cols]
            f_vals = [float(row[c]) for c in f_cols]
            if not (np.all(np.isfinite(s_vals)) and np.all(np.isfinite(f_vals))):
                continue

            s_rows.append(s_vals)
            f_rows.append(f_vals)
            orig_indices.append(row_idx)

    if not s_rows:
        raise ValueError(f"No valid finite samples found in {csv_path}")

    S = np.asarray(s_rows, dtype=np.float64)
    F = np.asarray(f_rows, dtype=np.float64)
    idx_arr = np.asarray(orig_indices, dtype=np.int64)

    if not np.all(np.diff(F, axis=1) > 0):
        raise ValueError("Filtered valid dataset violates strict monotonicity (diff(F, axis=1) > 0).")

    return S, F, idx_arr


def prepare_splits(
    csv_path: Path = DEFAULT_CSV,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Filter, split 8:1:1, compute train-only stats, and save arrays + stats.json."""
    S, F, orig_indices = load_valid_dataset(csv_path)
    n_valid = S.shape[0]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_valid)

    n_train = int(round(0.8 * n_valid))
    n_val = int(round(0.1 * n_valid))
    n_test = n_valid - n_train - n_val
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError(f"Invalid split sizes for n_valid={n_valid}: {n_train}, {n_val}, {n_test}")

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    S_train, S_val, S_test = S[train_idx], S[val_idx], S[test_idx]
    F_train, F_val, F_test = F[train_idx], F[val_idx], F[test_idx]

    # Compute normalization statistics exclusively on the training set (no leakage)
    s_mean = S_train.mean(axis=0)
    s_std = np.maximum(S_train.std(axis=0), 1e-12)

    S_train_norm = (S_train - s_mean) / s_std
    S_val_norm = (S_val - s_mean) / s_std
    S_test_norm = (S_test - s_mean) / s_std

    # Output monotonic reconstruction offset & scale (Eq. 9-10)
    f_off = float(F_train[:, 0].mean())
    f_scale = float(max(F_train.std(), 1e-12))

    # Derivative-aware loss standard deviations (Eq. 14)
    dF_train = np.diff(F_train, axis=1)
    d2F_train = np.diff(F_train, n=2, axis=1)
    sigma_f = float(max(F_train.std(), 1e-12))
    sigma_df = float(max(dF_train.std(), 1e-12))
    sigma_d2f = float(max(d2F_train.std(), 1e-12))

    m_grid = np.linspace(M_MIN, M_MAX, N_M, dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "dataset_splits.npz"
    np.savez(
        npz_path,
        S_train=S_train.astype(np.float32),
        S_val=S_val.astype(np.float32),
        S_test=S_test.astype(np.float32),
        S_train_norm=S_train_norm.astype(np.float32),
        S_val_norm=S_val_norm.astype(np.float32),
        S_test_norm=S_test_norm.astype(np.float32),
        F_train=F_train.astype(np.float32),
        F_val=F_val.astype(np.float32),
        F_test=F_test.astype(np.float32),
        m_grid=m_grid.astype(np.float64),
        train_idx=orig_indices[train_idx],
        val_idx=orig_indices[val_idx],
        test_idx=orig_indices[test_idx],
    )

    stats = {
        "source_csv": str(csv_path),
        "seed": int(seed),
        "n_valid": int(n_valid),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "n_test": int(n_test),
        "n_params": N_PARAMS,
        "n_m": N_M,
        "m_min": M_MIN,
        "m_max": M_MAX,
        "m_grid": m_grid.tolist(),
        "sd_min": SD_MIN,
        "sd_max": SD_MAX,
        "lattice_a_m": LATTICE_A_M,
        "freq_unit": "kHz",
        "s_mean": s_mean.tolist(),
        "s_std": s_std.tolist(),
        "z_min": ((SD_MIN - s_mean) / s_std).tolist(),
        "z_max": ((SD_MAX - s_mean) / s_std).tolist(),
        "f_off": f_off,
        "f_scale": f_scale,
        "sigma_f": sigma_f,
        "sigma_df": sigma_df,
        "sigma_d2f": sigma_d2f,
        "f_train_min": float(F_train.min()),
        "f_train_max": float(F_train.max()),
    }

    stats_path = out_dir / "stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Loaded {n_valid} valid strictly-monotonic samples from {csv_path}")
    print(f"Split 8:1:1 -> train={n_train}, val={n_val}, test={n_test} (seed={seed})")
    print(f"Train stats: f_off={f_off:.4f} kHz, f_scale={f_scale:.4f} kHz")
    print(f"Loss stds  : sigma_f={sigma_f:.4f}, sigma_df={sigma_df:.5f}, sigma_d2f={sigma_d2f:.6f} kHz")
    print(f"Saved: {npz_path}")
    print(f"Saved: {stats_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 2D phononic crystal dispersion dataset for ML.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to merged dataset_2D.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for ml_data")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for 8:1:1 split")
    args = parser.parse_args()
    prepare_splits(csv_path=args.csv, out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
