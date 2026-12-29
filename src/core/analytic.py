"""
analytic.py — замкнутые эталоны для уровня L1 (точные тождества, без эксперимента).

Каждая функция — либо аналитическое решение, либо неявное уравнение, относительно
которого проверяется замкнутая формула. Ничего здесь не калибруется.
"""
from __future__ import annotations

import math
import numpy as np
from constants import MACK_PARAMS

__all__ = [
    "C_DLW", "delta_abbe", "z_rayleigh", "dlw_surface",
    "dlw_W_closed", "dlw_H_closed", "dlw_W_source_form", "dlw_AR",
    "beer_lambert", "dill_ABC_from_T", "mack_rate",
    "two_beam_contrast", "raster_sawtooth", "raster_bias_limit",
    "nyquist_N_min", "triangle_eroded",
]

# --------------------------------------------------------------------------- #
#  DLW / двухфотонная пороговая модель (Колымагин, ф-лы 2.8–2.14)
# --------------------------------------------------------------------------- #
C_DLW = 4.0 * math.sqrt(math.log(2.0)) / (math.pi * math.sqrt(2.0))   # ~0.75


def delta_abbe(lam_nm: float, NA: float) -> float:
    """δ_Abbe = 1.22 λ / (2 NA), нм."""
    return 1.22 * lam_nm / (2.0 * NA)


def z_rayleigh(lam_nm: float, n: float, d_abbe_nm: float) -> float:
    """z_R = π n δ_Abbe² / λ, нм."""
    return math.pi * n * d_abbe_nm ** 2 / lam_nm


def dlw_surface(y, z, D_N, D_th, N, d_abbe, z_R):
    """Левая часть неявного уравнения (2.11): контур там, где значение == 1.

    D_N (δ_Abbe/δ(z))^(2N-1) exp(-2N y²/δ(z)²) / D_th = 1,
    δ(z) = δ_Abbe sqrt(1+(z/z_R)²).
    """
    dz = d_abbe * np.sqrt(1.0 + (np.asarray(z, float) / z_R) ** 2)
    return (D_N * (d_abbe / dz) ** (2 * N - 1)
            * np.exp(-2.0 * N * np.asarray(y, float) ** 2 / dz ** 2) / D_th)


def dlw_W_closed(D_N, D_th, N, d_abbe):
    """Латеральный размер W = 2y при z=0, точное решение (2.11)."""
    r = np.asarray(D_N, float) / D_th
    return d_abbe * np.sqrt(2.0 / N * np.log(np.maximum(r, 1.0)))


def dlw_H_closed(D_N, D_th, N, d_abbe, z_R):
    """Аксиальный размер H = 2z при y=0, точное решение (2.11)."""
    r = np.asarray(D_N, float) / D_th
    return 2.0 * z_R * np.sqrt(np.maximum(r ** (2.0 / (2 * N - 1)) - 1.0, 0.0))


def dlw_W_source_form(D_N, D_th, N, d_abbe):
    """Форма W из текста источника: C δ_Abbe sqrt(log2(D/D_th)/N).

    Отличается от точного решения постоянным множителем (пересчёт Airy↔Gauss).
    Приведена для сопоставления, НЕ используется как эталон тождества.
    """
    r = np.asarray(D_N, float) / D_th
    return C_DLW * d_abbe * np.sqrt(np.log2(np.maximum(r, 1.0)) / N)


def dlw_AR(N, n, NA):
    """AR_N по (2.14): sqrt(2N (2^(2/(2N-1))-1)/ln2) · n/NA."""
    p = 2.0 / (2 * N - 1)
    return math.sqrt(2.0 * N * (2.0 ** p - 1.0) / math.log(2.0)) * n / NA


# --------------------------------------------------------------------------- #
#  Фотохимия
# --------------------------------------------------------------------------- #
def beer_lambert(z_nm, I0, B_um):
    """I(z) = I0 exp(-B z) при A=0 (невыбеливаемый поглотитель). B в 1/мкм."""
    return I0 * np.exp(-(B_um * 1e-3) * np.asarray(z_nm, float))


def dill_ABC_from_T(d_nm, T0, Tinf, dTdt0, I0):
    """A = ln(Tinf/T0)/d, B = -ln(Tinf)/d, C = (A+B)dT/dt / (A I0 T0 (1-T0)).
    Возвращает A,B в 1/мкм, C в см²/мДж."""
    d_um = d_nm * 1e-3
    A = math.log(Tinf / T0) / d_um
    B = -math.log(Tinf) / d_um
    C = (A + B) * dTdt0 / (A * I0 * T0 * (1.0 - T0))
    return A, B, C


def mack_rate(M, Rmax=MACK_PARAMS["Rmax"], Rmin=MACK_PARAMS["Rmin"], Mth=MACK_PARAMS["Mth"], n=MACK_PARAMS["n"]):
    a = (n + 1.0) / (n - 1.0) * (1.0 - Mth) ** n
    q = (1.0 - np.clip(np.asarray(M, float), 0, 1)) ** n
    return Rmax * (a + 1.0) * q / (a + q) + Rmin


# --------------------------------------------------------------------------- #
#  Оптика: приближённый аналитический эталон (НЕ тождество)
# --------------------------------------------------------------------------- #
def two_beam_contrast(duty: float, t: float = 0.06):
    """Контраст двухпучкового изображения EAPSM.

    a0 = (1-duty)·1 + duty·(-sqrt t);  a1 = (1+sqrt t)·duty·sinc(duty)
    k = 2 a0 a1 / (a0² + a1²).
    Приближение: бесконечная решётка, ровно два порядка, осевое освещение.
    """
    st = math.sqrt(max(t, 0.0))
    a0 = (1.0 - duty) - duty * st
    a1 = (1.0 + st) * duty * float(np.sinc(duty))
    den = a0 ** 2 + a1 ** 2
    return 0.0 if den <= 0 else 2.0 * a0 * a1 / den


# --------------------------------------------------------------------------- #
#  Растеризация: детерминированная пила
# --------------------------------------------------------------------------- #
def raster_sawtooth(w_d, n_lines, pix, pitch=None):
    """Средний сдвиг и дисперсия от независимого округления двух рёбер."""
    pitch = 2.0 * w_d if pitch is None else pitch
    k = np.arange(n_lines, dtype=float)
    L = k * pitch
    r = (np.round((L + w_d) / pix) - np.round(L / pix)) * pix
    return dict(mean=float(r.mean()), bias=float(r.mean() - w_d),
                var=float(r.var(ddof=1)) if n_lines > 1 else 0.0,
                n_values=int(np.unique(np.round(r, 6)).size))


def raster_bias_limit(n_lines_max=200000, pix=25400.0 / 1200.0):
    """При n→∞ фазы усредняются: |bias| → 0. При конечном n — до ±pix/2."""
    ws = np.linspace(100.0, 1500.0, 60)
    b_small = [abs(raster_sawtooth(w, 18, pix)["bias"]) for w in ws]
    b_large = [abs(raster_sawtooth(w, n_lines_max, pix)["bias"]) for w in ws]
    return dict(max_bias_finite=max(b_small), max_bias_large=max(b_large),
                half_pixel=pix / 2.0)


# --------------------------------------------------------------------------- #
#  Прочие эталоны
# --------------------------------------------------------------------------- #
def nyquist_N_min(d_rho=0.1, d_eta=0.25):
    """Домненко: N = 1/(Δρ Δη) ≥ 40 при Δρ≤0.1, Δη≤0.25."""
    return 1.0 / (d_rho * d_eta)


def triangle_eroded(side_nm=2500.0, erosion_per_side_nm=300.0):
    """Аваков: эрозия по 300 нм с каждой стороны равностороннего треугольника."""
    return side_nm - 2.0 * erosion_per_side_nm