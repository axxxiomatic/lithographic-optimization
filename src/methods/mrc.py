"""Коридоры MRC по Кухаренко.
Систематика S_X = a·D + b, случайная составляющая R_X; композиция
N(m_R + a·m_D + b, σ_R² + a²·σ_D²). Проверка MRC дважды: на увеличенном
(дилатация — замыкания/пробои зазора) и уменьшенном (эрозия — укорачивание
линий) контурах; дефекты видны только в коридоре, на номинале их нет."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from core.resist import count_runs


@dataclass
class CorridorParams:
    a: float
    b: float
    m_D: float
    sigma_D: float
    m_R: float
    sigma_R: float


def composed_moments(p: CorridorParams):
    mu = p.m_R + p.a * p.m_D + p.b
    var = p.sigma_R ** 2 + (p.a * p.sigma_D) ** 2
    return float(mu), float(var)


def corridor_interval(p: CorridorParams, nsigma: float = 3.0):
    mu, var = composed_moments(p)
    sd = float(np.sqrt(var))
    return mu - nsigma * sd, mu + nsigma * sd


def fit_sensitivity(D, S):
    """Калибровка S_X = a·D + b по контрольным фигурам (МНК)."""
    a, b = np.polyfit(np.asarray(D, float), np.asarray(S, float), 1)
    return float(a), float(b)


def _runs(x):
    x = np.asarray(x, bool)
    d = np.diff(np.concatenate(([0], x.view(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _min_line_nm(x, dx):
    r = _runs(x)
    return float(min((e - s) * dx for s, e in r)) if r else 0.0


def _min_internal_gap_nm(x, dx):
    r = _runs(x)
    if len(r) < 2:
        return float("inf")
    return float(min((r[i + 1][0] - r[i][1]) * dx for i in range(len(r) - 1)))


def find_hidden_defects(line_1d, dx_nm, bias_nm, min_line_nm, min_space_nm):
    """Скрытые дефекты коридора ±bias на одномерном сечении контура."""
    x = np.asarray(line_1d, bool)
    it = max(1, int(round(float(bias_nm) / float(dx_nm))))
    grown = ndimage.binary_dilation(x, iterations=it)
    shrunk = ndimage.binary_erosion(x, iterations=it)
    defects = []
    if count_runs(grown) < count_runs(x):
        defects.append("bridging_under_enlargement")
    if _min_internal_gap_nm(grown, dx_nm) < float(min_space_nm):
        defects.append("space_violation_under_enlargement")
    if count_runs(shrunk) < count_runs(x) or _min_line_nm(shrunk, dx_nm) < float(min_line_nm):
        defects.append("shortening_under_reduction")
    return dict(defects=defects, bias_px=it,
                n_lines_orig=count_runs(x), n_lines_grown=count_runs(grown),
                n_lines_shrunk=count_runs(shrunk),
                min_line_shrunk_nm=_min_line_nm(shrunk, dx_nm),
                min_gap_grown_nm=_min_internal_gap_nm(grown, dx_nm))