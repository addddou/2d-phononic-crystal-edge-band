"""Stage 4: Compare surrogate vs FEM-verified dispersions and generate Fig. 5 & Fig. 6."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.dispersion_metrics import ChebyshevDispersionEvaluator


DEFAULT_DATA_DIR = ROOT_DIR / "output" / "ml_data"
DEFAULT_CAND_DIR = ROOT_DIR / "output" / "candidates"
DEFAULT_FIG_DIR = ROOT_DIR / "output" / "figures"

ROW_COLORS = ["#1f77b4", "#2ca02c", "#9b3a4d", "#ff7f0e", "#6a3d9a"]


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _plot_task_group(
    records: list[dict],
    evaluator: ChebyshevDispersionEvaluator,
    title_prefix: str,
    out_path: Path,
) -> None:
    """Plot Fig. 5 / Fig. 6 style 3-column comparison for a group of tasks."""
    n_rows = len(records)
    if n_rows == 0:
        return

    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 3.3 * n_rows), dpi=180)
    if n_rows == 1:
        axes = axes[None, :]

    param_idx = np.arange(1, 22)
    m25 = evaluator.m25

    for r_idx, rec in enumerate(records):
        color = ROW_COLORS[r_idx % len(ROW_COLORS)]
        s_vec = rec["s"]
        f_pred25 = rec["f_pred25"]
        f_fem25 = rec["f_fem25"]
        _, f_pred_d, vg_pred_d = evaluator.fit_and_eval(f_pred25)
        _, f_fem_d, vg_fem_d = evaluator.fit_and_eval(f_fem25)

        # Column 1: 21-D deformation profile bars
        ax = axes[r_idx, 0]
        bar_colors = ["#d95f02" if v >= 0 else "#2b6cb0" for v in s_vec]
        ax.bar(param_idx, s_vec, color=bar_colors, edgecolor="black", linewidth=0.5, width=0.75)
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_ylim(-0.11, 0.11)
        ax.set_xlim(0.3, 21.7)
        ax.set_xticks([1, 6, 11, 16, 21])
        ax.set_ylabel("Parameter $s_i$")
        if r_idx == n_rows - 1:
            ax.set_xlabel("Parameter index")
        ax.set_title(f"{title_prefix}: $\\beta_0 = {rec['beta0_pct']:.1f}\\%$")
        ax.grid(axis="y", alpha=0.25)

        # Column 2: Dispersion relation (FEM line vs Surrogate markers)
        ax = axes[r_idx, 1]
        ax.plot(m25, f_fem25, color=color, linewidth=2.0, label="FEM")
        ax.plot(
            m25,
            f_pred25,
            "o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.9,
            label="Predicted",
        )
        ax.set_ylabel("Frequency (kHz)")
        if r_idx == n_rows - 1:
            ax.set_xlabel("Wavevector $k_y$ ($\\pi/a$)")
        ax.set_title(f"Dispersion (RMSE = {rec['freq_rmse_hz']:.2f} Hz)")
        ax.legend(loc="upper left", frameon=True, fontsize=8)
        ax.grid(alpha=0.25)

        # Column 3: Group velocity vs Frequency with shaded target window
        ax = axes[r_idx, 2]
        # Subsample predicted markers for clean readability
        sub = np.linspace(0, len(f_pred_d) - 1, 25, dtype=int)
        ax.plot(f_fem_d, vg_fem_d, color=color, linewidth=2.0, label="FEM")
        ax.plot(
            f_pred_d[sub],
            vg_pred_d[sub],
            "s",
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.9,
            label="Predicted",
        )
        ax.axvspan(rec["fem_f_left_khz"], rec["fem_f_right_khz"], color="gray", alpha=0.2)

        if rec["objective_type"] == "linearity":
            ann = f"$R_v = {rec['fem_rv_pct']:.3f}\\%$\n$\\bar{{v}}_g = {rec['fem_vg_mean_ms']:.1f}$ m/s"
        else:
            ann = f"$\\bar{{v}}_g = {rec['fem_vg_mean_ms']:.1f}$ m/s\n$R_v = {rec['fem_rv_pct']:.3f}\\%$"
        ax.text(
            0.05,
            0.78,
            ann,
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9),
        )
        ax.set_ylabel("Group velocity (m/s)")
        if r_idx == n_rows - 1:
            ax.set_xlabel("Frequency (kHz)")
        ax.set_title(f"Group Velocity ($\\beta_0 = {rec['beta0_pct']:.1f}\\%$)")
        ax.legend(loc="upper right", frameon=True, fontsize=8)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def analyze_and_plot(
    data_dir: Path = DEFAULT_DATA_DIR,
    cand_dir: Path = DEFAULT_CAND_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
) -> list[dict]:
    """Evaluate FEM-verified candidates and generate comparison plots."""
    with (data_dir / "stats.json").open("r", encoding="utf-8") as f:
        stats = json.load(f)

    pred_rows = {r["task_id"]: r for r in _load_csv_rows(cand_dir / "ga_candidates.csv")}
    fem_rows = _load_csv_rows(cand_dir / "fem_verified.csv")

    evaluator = ChebyshevDispersionEvaluator(lattice_a_m=stats["lattice_a_m"])
    sd_cols = [f"sd{i:02d}" for i in range(1, 22)]
    f_cols = [f"f_m{i:02d}" for i in range(1, 26)]

    summary_records: list[dict] = []
    print("\n=== Surrogate vs FEM Verification Summary ===")
    for fr in fem_rows:
        tid = fr["task_id"]
        pr = pred_rows[tid]
        is_valid = int(round(float(fr["is_valid"]))) == 1
        if not is_valid:
            print(f"[WARN] {tid}: FEM extraction invalid ({fr.get('status_msg', '')}); skipping.")
            continue

        s_vec = np.array([float(fr[c]) for c in sd_cols], dtype=np.float64)
        f_pred25 = np.array([float(pr[c]) for c in f_cols], dtype=np.float64)
        f_fem25 = np.array([float(fr[c]) for c in f_cols], dtype=np.float64)

        freq_rmse_hz = float(np.sqrt(np.mean(((f_pred25 - f_fem25) * 1000.0) ** 2)))
        beta0 = float(fr["beta0_pct"]) / 100.0
        obj = fr["objective_type"]

        _, details = evaluator.evaluate_windows_batch(
            f_fem25[None, :], beta0=beta0, objective=obj, rv_limit=0.05
        )
        d = details[0]

        rec = {
            "task_id": tid,
            "objective_type": obj,
            "beta0_pct": float(fr["beta0_pct"]),
            "pred_rv_pct": float(pr["rv_pct"]),
            "pred_vg_mean_ms": float(pr["vg_mean_ms"]),
            "fem_feasible": bool(d.feasible),
            "fem_rv_pct": float(d.rv * 100.0),
            "fem_vg_mean_ms": float(d.vg_mean),
            "fem_f_left_khz": float(d.f_left_khz),
            "fem_f_right_khz": float(d.f_right_khz),
            "freq_rmse_hz": freq_rmse_hz,
            "s": s_vec,
            "f_pred25": f_pred25,
            "f_fem25": f_fem25,
        }
        summary_records.append(rec)
        print(
            f"  {tid:24s} | RMSE={freq_rmse_hz:6.2f} Hz | "
            f"Pred: vg={rec['pred_vg_mean_ms']:6.1f} m/s, Rv={rec['pred_rv_pct']:5.3f}% | "
            f"FEM: vg={rec['fem_vg_mean_ms']:6.1f} m/s, Rv={rec['fem_rv_pct']:5.3f}% (feas={d.feasible})"
        )

    # Save summary CSV
    sum_csv = cand_dir / "verification_summary.csv"
    sum_cols = [
        "task_id",
        "objective_type",
        "beta0_pct",
        "pred_vg_mean_ms",
        "pred_rv_pct",
        "fem_feasible",
        "fem_vg_mean_ms",
        "fem_rv_pct",
        "fem_f_left_khz",
        "fem_f_right_khz",
        "freq_rmse_hz",
    ]
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sum_cols)
        writer.writeheader()
        for rec in summary_records:
            writer.writerow({k: rec[k] for k in sum_cols})
    print(f"Saved summary CSV: {sum_csv}")

    lin_recs = [r for r in summary_records if r["objective_type"] == "linearity"]
    sw_recs = [r for r in summary_records if r["objective_type"] == "slow_wave"]

    _plot_task_group(
        lin_recs,
        evaluator,
        "Linearity",
        fig_dir / "linearity_inverse_design.png",
    )
    _plot_task_group(
        sw_recs,
        evaluator,
        "Slow-Wave",
        fig_dir / "slow_wave_inverse_design.png",
    )
    return summary_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze FEM verification and plot Fig. 5 & Fig. 6.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--cand-dir", type=Path, default=DEFAULT_CAND_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()
    analyze_and_plot(data_dir=args.data_dir, cand_dir=args.cand_dir, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
