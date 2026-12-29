import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.resist import cd_subcell


def _field(nx=41, nz=10, x0=15.3, x1=25.7, kappa=0.35, t_dev=0.5, dx=2.0):
    idx = np.arange(nx, dtype=float)
    dist = np.minimum(idx - x0, x1 - idx)   # >0 внутри линии, <0 снаружи
    Trow = t_dev * np.exp(kappa * np.clip(dist, -6.0, 6.0))
    T = np.tile(Trow, (nz, 1)).T            # (nx, nz)
    Rrow = dx / (kappa * Trow)              # s = dT/dx = (kappa/dx) * T
    R = np.tile(Rrow, (nz, 1)).T
    return T, R, (x1 - x0) * dx


def test_cd_subcell_log_and_slowness_exact_on_exponential():
    # Логарифмическая интерполяция точна на экспоненциальном T,
    # интеграл медленности точен на согласованном s=dT/dx;
    # линейная по T интерполяция на этом поле завышает ширину ~на dx.
    T, R, expected = _field()
    assert abs(cd_subcell(T, 0.5, 2.0) - expected) < 0.01 * 2.0
    assert abs(cd_subcell(T, 0.5, 2.0, R=R) - expected) < 0.01 * 2.0


def test_cd_subcell_inf_tentative_is_finite():
    # Первый узел внутри линии недостигнут маршем при t_max=t_dev (T=inf):
    # запасной вариант обязан вернуть конечную ширину в пределах клетки.
    T, _R, expected = _field()
    T = T.copy()
    T[16, :] = np.inf
    cd = cd_subcell(T, 0.5, 2.0)
    assert np.isfinite(cd) and abs(cd - expected) < 2.0


def test_refined_fmm_matches_flat_front():
    from core.resist import clear_time_map
    R = np.full((6, 120), 2.0)
    T1 = clear_time_map(R, 10.0, 1.0, 200.0)
    T3 = clear_time_map(R, 10.0, 1.0, 200.0, refine=3)
    assert np.allclose(T3, T1, atol=1e-9)  # const R: T = z / R на любой сетке