"""Stage 3a: 7th-order Chebyshev dispersion fitting, group velocity, and bandwidth window metrics."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


M_MIN = -0.74
M_MAX = -0.62
N_M = 25
N_DENSE = 801
CHEB_DEG = 7
LATTICE_A_M = 0.01


@dataclass
class WindowResult:
    """Best bandwidth-window metrics for a single dispersion curve."""

    feasible: bool
    objective: float
    rv: float
    vg_mean: float
    vg_min: float
    vg_max: float
    f_left_khz: float
    f_right_khz: float
    m_left: float
    m_right: float
    beta_actual: float
    i_left: int
    i_right: int


class ChebyshevDispersionEvaluator:
    """Vectorized 7th-order Chebyshev fitter and group-velocity window scanner."""

    def __init__(
        self,
        m_min: float = M_MIN,
        m_max: float = M_MAX,
        n_m: int = N_M,
        n_dense: int = N_DENSE,
        deg: int = CHEB_DEG,
        lattice_a_m: float = LATTICE_A_M,
    ) -> None:
        self.m_min = float(m_min)
        self.m_max = float(m_max)
        self.n_m = int(n_m)
        self.n_dense = int(n_dense)
        self.deg = int(deg)
        self.lattice_a_m = float(lattice_a_m)

        self.m25 = np.linspace(self.m_min, self.m_max, self.n_m, dtype=np.float64)
        xi25 = 2.0 * (self.m25 - self.m_min) / (self.m_max - self.m_min) - 1.0
        v25 = np.polynomial.chebyshev.chebvander(xi25, self.deg)
        self.pinv_v25 = np.linalg.pinv(v25)  # (deg+1, n_m)

        self.m_dense = np.linspace(self.m_min, self.m_max, self.n_dense, dtype=np.float64)
        xi_dense = np.linspace(-1.0, 1.0, self.n_dense, dtype=np.float64)
        self.v_dense = np.polynomial.chebyshev.chebvander(xi_dense, self.deg)  # (n_dense, deg+1)

        # Derivative matrix for Chebyshev basis T_k(xi) -> dT_k/dxi
        d_mat = np.zeros((self.deg + 1, self.deg + 1), dtype=np.float64)
        for k in range(self.deg + 1):
            e = np.zeros(self.deg + 1, dtype=np.float64)
            e[k] = 1.0
            dk = np.polynomial.chebyshev.chebder(e)
            d_mat[k, : len(dk)] = dk

        dxi_dm = 2.0 / (self.m_max - self.m_min)
        self.dv_dm = (self.v_dense @ d_mat.T) * dxi_dm  # (n_dense, deg+1)

        # Precompute log2 table for O(1) sparse-table range min/max queries
        self._max_k = int(np.floor(np.log2(self.n_dense))) + 1
        lengths = np.arange(1, self.n_dense + 1, dtype=np.int64)
        self._log2_floor = np.floor(np.log2(lengths)).astype(np.int64)

    def fit_and_eval(self, f_khz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit 7th-order Chebyshev to (B, 25) kHz curves and evaluate on 801-pt grid.

        Returns:
            coeffs: (B, 8) Chebyshev coefficients (kHz)
            f_dense: (B, 801) fitted frequencies (kHz)
            vg_dense: (B, 801) group velocity (m/s), using v_g = 2a * df_Hz / dm
        """
        f_arr = np.asarray(f_khz, dtype=np.float64)
        was_1d = f_arr.ndim == 1
        if was_1d:
            f_arr = f_arr[None, :]

        coeffs = f_arr @ self.pinv_v25.T
        f_dense = coeffs @ self.v_dense.T
        df_dm_khz = coeffs @ self.dv_dm.T
        vg_dense = 2.0 * self.lattice_a_m * 1000.0 * df_dm_khz

        if was_1d:
            return coeffs[0], f_dense[0], vg_dense[0]
        return coeffs, f_dense, vg_dense

    def _build_sparse_tables(self, vg_dense: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Build range max/min sparse tables of shape (max_k, B, n_dense)."""
        bsz, n_pts = vg_dense.shape
        st_max = np.empty((self._max_k, bsz, n_pts), dtype=np.float64)
        st_min = np.empty((self._max_k, bsz, n_pts), dtype=np.float64)
        st_max[0] = vg_dense
        st_min[0] = vg_dense
        for k in range(1, self._max_k):
            half = 1 << (k - 1)
            limit = n_pts - (1 << k) + 1
            if limit <= 0:
                break
            st_max[k, :, :limit] = np.maximum(
                st_max[k - 1, :, :limit],
                st_max[k - 1, :, half : half + limit],
            )
            st_min[k, :, :limit] = np.minimum(
                st_min[k - 1, :, :limit],
                st_min[k - 1, :, half : half + limit],
            )
        return st_max, st_min

    def evaluate_windows_batch(
        self,
        f_khz: np.ndarray,
        beta0: float,
        objective: str = "linearity",
        rv_limit: float = 0.05,
    ) -> tuple[np.ndarray, list[WindowResult]]:
        """Evaluate all contiguous windows with relative bandwidth beta0 for a batch.

        Args:
            f_khz: (B, 25) frequencies in kHz.
            beta0: Target relative bandwidth (e.g., 0.04 for 4%).
            objective: 'linearity' (min R_v) or 'slow_wave' (min v_g_mean s.t. R_v <= rv_limit).
            rv_limit: Maximum allowed R_v for slow-wave feasibility (default 0.05 = 5%).

        Returns:
            fitness: (B,) scalar objective to minimize (penalized if infeasible).
            details: list of WindowResult for each sample in the batch.
        """
        if objective not in ("linearity", "slow_wave"):
            raise ValueError(f"Unknown objective: {objective}")

        _, f_dense, vg_dense = self.fit_and_eval(f_khz)
        bsz, n_pts = f_dense.shape
        st_max, st_min = self._build_sparse_tables(vg_dense)

        ratio = (1.0 + 0.5 * beta0) / (1.0 - 0.5 * beta0)
        f_r_targets = f_dense * ratio

        fitness = np.full(bsz, 1e9, dtype=np.float64)
        results: list[WindowResult] = []
        vg_scale = 2.0 * self.lattice_a_m * 1000.0

        for b in range(bsz):
            fb = f_dense[b]
            vb = vg_dense[b]

            # Must be monotonic on dense grid for clean contiguous windows
            if not np.all(np.diff(fb) > 0):
                results.append(
                    WindowResult(False, 1e9, np.inf, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
                )
                continue

            i_r_all = np.searchsorted(fb, f_r_targets[b], side="left")
            valid_mask = (i_r_all < n_pts) & (i_r_all > np.arange(n_pts))
            i_l_arr = np.flatnonzero(valid_mask)
            if i_l_arr.size == 0:
                results.append(
                    WindowResult(False, 1e9, np.inf, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
                )
                continue

            i_r_arr = i_r_all[i_l_arr]
            lengths = i_r_arr - i_l_arr + 1
            ks = self._log2_floor[lengths - 1]
            spans = 1 << ks

            vmax = np.maximum(st_max[ks, b, i_l_arr], st_max[ks, b, i_r_arr - spans + 1])
            vmin = np.minimum(st_min[ks, b, i_l_arr], st_min[ks, b, i_r_arr - spans + 1])

            f_l = fb[i_l_arr]
            f_r = fb[i_r_arr]
            m_l = self.m_dense[i_l_arr]
            m_r = self.m_dense[i_r_arr]
            v_bar = vg_scale * (f_r - f_l) / (m_r - m_l)

            pos_mask = (vmin > 0.0) & (v_bar > 0.0)
            if not np.any(pos_mask):
                results.append(
                    WindowResult(False, 1e9, np.inf, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
                )
                continue

            i_l_arr = i_l_arr[pos_mask]
            i_r_arr = i_r_arr[pos_mask]
            vmax = vmax[pos_mask]
            vmin = vmin[pos_mask]
            v_bar = v_bar[pos_mask]
            f_l = f_l[pos_mask]
            f_r = f_r[pos_mask]
            m_l = m_l[pos_mask]
            m_r = m_r[pos_mask]

            rv_arr = (vmax - vmin) / v_bar

            if objective == "linearity":
                best_idx = int(np.argmin(rv_arr))
                best_obj = float(rv_arr[best_idx])
                feasible = True
            else:
                feas_mask = rv_arr <= rv_limit
                if np.any(feas_mask):
                    feas_indices = np.flatnonzero(feas_mask)
                    best_local = int(np.argmin(v_bar[feas_indices]))
                    best_idx = int(feas_indices[best_local])
                    best_obj = float(v_bar[best_idx])
                    feasible = True
                else:
                    # Rank infeasible solutions below all feasible ones (Eq. 23)
                    # Penalize by R_v excess so GA is smoothly guided toward R_v <= rv_limit
                    penalty = 1e5 + 1e5 * (rv_arr - rv_limit) + v_bar
                    best_idx = int(np.argmin(penalty))
                    best_obj = float(penalty[best_idx])
                    feasible = False

            fitness[b] = best_obj
            f_l_b = float(f_l[best_idx])
            f_r_b = float(f_r[best_idx])
            beta_act = 2.0 * (f_r_b - f_l_b) / (f_r_b + f_l_b)
            results.append(
                WindowResult(
                    feasible=feasible,
                    objective=best_obj,
                    rv=float(rv_arr[best_idx]),
                    vg_mean=float(v_bar[best_idx]),
                    vg_min=float(vmin[best_idx]),
                    vg_max=float(vmax[best_idx]),
                    f_left_khz=f_l_b,
                    f_right_khz=f_r_b,
                    m_left=float(m_l[best_idx]),
                    m_right=float(m_r[best_idx]),
                    beta_actual=float(beta_act),
                    i_left=int(i_l_arr[best_idx]),
                    i_right=int(i_r_arr[best_idx]),
                )
            )

        return fitness, results
