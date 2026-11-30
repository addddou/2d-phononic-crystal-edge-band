"""Stage 3b: Vectorized Genetic Algorithm for 2D boundary-state dispersion inverse design."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.dispersion_metrics import ChebyshevDispersionEvaluator, WindowResult
from ml.eval_surrogate import load_ensemble


DEFAULT_DATA_DIR = ROOT_DIR / "output" / "ml_data"
DEFAULT_CKPT_DIR = ROOT_DIR / "output" / "checkpoints"
DEFAULT_CAND_DIR = ROOT_DIR / "output" / "candidates"


def write_simple_mat_v5(mat_path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write 2D float64 arrays to an uncompressed MATLAB v5 .mat file without scipy."""
    header_text = b"MATLAB 5.0 MAT-file, Platform: PCWIN64, Created by 2Dband Python"
    header = header_text.ljust(116, b" ") + b"\x00" * 8 + struct.pack("<HH", 0x0100, 0x4D49)

    chunks = [header]
    for name, arr in arrays.items():
        arr_f = np.asfortranarray(np.atleast_2d(np.asarray(arr, dtype=np.float64)))
        rows, cols = arr_f.shape
        name_bytes = name.encode("ascii")
        name_pad = (8 - (len(name_bytes) % 8)) % 8

        # Array flags (mxDOUBLE_CLASS = 6), dimensions, name, real data
        sub_flags = struct.pack("<II", 6, 8) + struct.pack("<II", 6, 0)
        sub_dims = struct.pack("<II", 5, 8) + struct.pack("<ii", rows, cols)
        sub_name = struct.pack("<II", 1, len(name_bytes)) + name_bytes + (b"\x00" * name_pad)

        raw_data = arr_f.tobytes(order="F")
        data_pad = (8 - (len(raw_data) % 8)) % 8
        sub_data = struct.pack("<II", 9, len(raw_data)) + raw_data + (b"\x00" * data_pad)

        matrix_body = sub_flags + sub_dims + sub_name + sub_data
        chunks.append(struct.pack("<II", 14, len(matrix_body)) + matrix_body)

    mat_path.write_bytes(b"".join(chunks))


class EnsemblePredictor:
    """Fast tf.function wrapper around the 5-model ResMLP ensemble."""

    def __init__(self, ckpt_dir: Path, seeds: list[int] | None = None) -> None:
        self.models = load_ensemble(ckpt_dir, seeds=seeds)
        self.n_models = float(len(self.models))

        @tf.function(reduce_retracing=True)
        def _forward(s_norm: tf.Tensor) -> tf.Tensor:
            preds = [m(s_norm, training=False) for m in self.models]
            return tf.add_n(preds) / self.n_models

        self._forward = _forward

    def predict(self, s_norm: np.ndarray) -> np.ndarray:
        t = tf.convert_to_tensor(s_norm, dtype=tf.float32)
        return self._forward(t).numpy().astype(np.float64)


def run_ga_single(
    predictor: EnsemblePredictor,
    evaluator: ChebyshevDispersionEvaluator,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    z_min: np.ndarray,
    z_max: np.ndarray,
    beta0: float,
    objective: str,
    pop_size: int = 128,
    n_elites: int = 8,
    max_gens: int = 5000,
    patience: int = 300,
    mut_sigma: float = 0.05,
    mut_prob: float = 0.5,
    cross_prob: float = 0.85,
    tournament_k: int = 3,
    rv_limit: float = 0.05,
    seed: int = 42,
) -> dict:
    """Run vectorized GA for one (objective, beta0) design task."""
    rng = np.random.default_rng(seed)
    n_dim = s_mean.shape[0]

    # Initialize population uniformly in raw [-0.1, 0.1]^21, then normalize
    s_init = rng.uniform(-0.1, 0.1, size=(pop_size, n_dim))
    pop = np.clip((s_init - s_mean) / s_std, z_min, z_max)

    best_obj = np.inf
    best_z = pop[0].copy()
    best_f = None
    best_detail: WindowResult | None = None
    no_improve = 0
    t0 = time.perf_counter()

    for gen in range(1, max_gens + 1):
        f_pred = predictor.predict(pop)
        fitness, details = evaluator.evaluate_windows_batch(
            f_pred, beta0=beta0, objective=objective, rv_limit=rv_limit
        )

        order = np.argsort(fitness)
        gen_best_idx = int(order[0])
        gen_best_obj = float(fitness[gen_best_idx])

        if gen_best_obj < best_obj - 1e-7:
            best_obj = gen_best_obj
            best_z = pop[gen_best_idx].copy()
            best_f = f_pred[gen_best_idx].copy()
            best_detail = details[gen_best_idx]
            no_improve = 0
        else:
            no_improve += 1

        if gen == 1 or gen % 200 == 0 or no_improve >= patience or gen == max_gens:
            d = best_detail
            assert d is not None
            print(
                f"  [{objective} beta={beta0*100:.1f}%] gen={gen:4d} | "
                f"feas={d.feasible} | Rv={d.rv*100:.3f}% | vg_mean={d.vg_mean:.2f} m/s | "
                f"no_imp={no_improve}"
            )

        if no_improve >= patience:
            break

        # Elitism
        next_pop = np.empty_like(pop)
        next_pop[:n_elites] = pop[order[:n_elites]]

        # Tournament selection + uniform/arithmetic crossover + Gaussian mutation
        n_offspring = pop_size - n_elites
        t_idx = rng.integers(0, pop_size, size=(n_offspring, 2, tournament_k))
        t_fit = fitness[t_idx]
        winners = np.argmin(t_fit, axis=2)
        p1 = pop[t_idx[np.arange(n_offspring), 0, winners[:, 0]]]
        p2 = pop[t_idx[np.arange(n_offspring), 1, winners[:, 1]]]

        do_cross = rng.random(n_offspring) < cross_prob
        alpha = rng.random((n_offspring, n_dim))
        children = np.where(do_cross[:, None], alpha * p1 + (1.0 - alpha) * p2, p1)

        # Gaussian mutation in normalized space (sigma=0.05), clamped to s_i in [-0.1, 0.1]
        mut_mask = rng.random((n_offspring, n_dim)) < mut_prob
        noise = rng.normal(0.0, mut_sigma, size=(n_offspring, n_dim))
        children = np.clip(children + mut_mask * noise, z_min, z_max)

        next_pop[n_elites:] = children
        pop = next_pop

    elapsed = time.perf_counter() - t0
    s_best = np.clip(best_z * s_std + s_mean, -0.1, 0.1)
    assert best_f is not None and best_detail is not None

    return {
        "objective": objective,
        "beta0": float(beta0),
        "gens_ran": gen,
        "elapsed_s": float(elapsed),
        "s_opt": s_best,
        "f_pred_khz": best_f,
        "detail": best_detail,
    }


def run_all_designs(
    data_dir: Path = DEFAULT_DATA_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    cand_dir: Path = DEFAULT_CAND_DIR,
    lin_betas: list[float] | None = None,
    sw_betas: list[float] | None = None,
    max_gens: int = 5000,
    patience: int = 300,
    pop_size: int = 128,
) -> list[dict]:
    """Run GA for both linearity and slow-wave tasks and save candidates."""
    if lin_betas is None:
        lin_betas = [0.04, 0.05, 0.06]
    if sw_betas is None:
        sw_betas = [0.002, 0.004, 0.006, 0.008, 0.010]

    with (data_dir / "stats.json").open("r", encoding="utf-8") as f:
        stats = json.load(f)

    s_mean = np.asarray(stats["s_mean"], dtype=np.float64)
    s_std = np.asarray(stats["s_std"], dtype=np.float64)
    z_min = np.asarray(stats["z_min"], dtype=np.float64)
    z_max = np.asarray(stats["z_max"], dtype=np.float64)

    predictor = EnsemblePredictor(ckpt_dir)
    evaluator = ChebyshevDispersionEvaluator(lattice_a_m=stats["lattice_a_m"])

    tasks: list[tuple[str, float, int]] = []
    for idx, b in enumerate(lin_betas):
        tasks.append(("linearity", b, 100 + idx))
    for idx, b in enumerate(sw_betas):
        tasks.append(("slow_wave", b, 200 + idx))

    results: list[dict] = []
    for obj, b, seed in tasks:
        print(f"\n--- Running GA: objective={obj}, beta0={b*100:.2f}% (seed={seed}) ---")
        res = run_ga_single(
            predictor=predictor,
            evaluator=evaluator,
            s_mean=s_mean,
            s_std=s_std,
            z_min=z_min,
            z_max=z_max,
            beta0=b,
            objective=obj,
            pop_size=pop_size,
            max_gens=max_gens,
            patience=patience,
            seed=seed,
        )
        res["task_id"] = f"{obj}_beta{b*100:.1f}pct".replace(".", "p")
        results.append(res)

    cand_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cand_dir / "ga_candidates.csv"
    sd_cols = [f"sd{i:02d}" for i in range(1, 22)]
    f_cols = [f"f_m{i:02d}" for i in range(1, 26)]
    fieldnames = [
        "task_id",
        "objective_type",
        "beta0_pct",
        "feasible",
        "rv_pct",
        "vg_mean_ms",
        "vg_min_ms",
        "vg_max_ms",
        "f_left_khz",
        "f_right_khz",
        "m_left",
        "m_right",
        "beta_actual_pct",
        "gens_ran",
        "elapsed_s",
        *sd_cols,
        *f_cols,
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            d: WindowResult = r["detail"]
            row = {
                "task_id": r["task_id"],
                "objective_type": r["objective"],
                "beta0_pct": f"{r['beta0'] * 100:.4f}",
                "feasible": int(d.feasible),
                "rv_pct": f"{d.rv * 100:.6f}",
                "vg_mean_ms": f"{d.vg_mean:.6f}",
                "vg_min_ms": f"{d.vg_min:.6f}",
                "vg_max_ms": f"{d.vg_max:.6f}",
                "f_left_khz": f"{d.f_left_khz:.6f}",
                "f_right_khz": f"{d.f_right_khz:.6f}",
                "m_left": f"{d.m_left:.6f}",
                "m_right": f"{d.m_right:.6f}",
                "beta_actual_pct": f"{d.beta_actual * 100:.6f}",
                "gens_ran": r["gens_ran"],
                "elapsed_s": f"{r['elapsed_s']:.3f}",
            }
            for i, val in enumerate(r["s_opt"], start=1):
                row[f"sd{i:02d}"] = f"{val:.8g}"
            for i, val in enumerate(r["f_pred_khz"], start=1):
                row[f"f_m{i:02d}"] = f"{val:.8f}"
            writer.writerow(row)

    mat_path = cand_dir / "ga_candidates.mat"
    write_simple_mat_v5(
        mat_path,
        {
            "SD_candidates": np.vstack([r["s_opt"] for r in results]),
            "F_pred_kHz": np.vstack([r["f_pred_khz"] for r in results]),
            "beta0_pct": np.array([[r["beta0"] * 100.0] for r in results]),
            "obj_type_id": np.array([[1.0 if r["objective"] == "linearity" else 2.0] for r in results]),
            "rv_pct_pred": np.array([[r["detail"].rv * 100.0] for r in results]),
            "vg_mean_pred": np.array([[r["detail"].vg_mean] for r in results]),
        },
    )

    print(f"\nSaved GA candidates CSV: {csv_path}")
    print(f"Saved GA candidates MAT: {mat_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GA inverse design for 2D phononic crystal dispersion.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--cand-dir", type=Path, default=DEFAULT_CAND_DIR)
    parser.add_argument("--lin-betas", type=float, nargs="+", default=[0.04, 0.05, 0.06])
    parser.add_argument("--sw-betas", type=float, nargs="+", default=[0.002, 0.004, 0.006, 0.008, 0.010])
    parser.add_argument("--pop-size", type=int, default=128)
    parser.add_argument("--max-gens", type=int, default=5000)
    parser.add_argument("--patience", type=int, default=300)
    args = parser.parse_args()

    run_all_designs(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        cand_dir=args.cand_dir,
        lin_betas=args.lin_betas,
        sw_betas=args.sw_betas,
        max_gens=args.max_gens,
        patience=args.patience,
        pop_size=args.pop_size,
    )


if __name__ == "__main__":
    main()
