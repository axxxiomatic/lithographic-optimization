"""Векторная чувствительность: поляризационное вытягивание фокуса.
Интегралы Ричардса-Вольфа по зрачку апланатической системы (фокальная
плоскость): компоненты поля для линейной поляризации через I0/I1/I2.
Сравнение со скалярным PSF с той же аподизацией sqrt(cos) — измеряет
именно поляризационный вклад, а не полную векторную модель маски."""
from __future__ import annotations

import numpy as np
from scipy.special import j0, jv


def _integrals(rho, phi, NA, lam_nm, n_theta=48):
    k = 2.0 * np.pi / float(lam_nm)
    alpha = float(np.arcsin(min(float(NA), 0.999)))
    th = np.linspace(0.0, alpha, int(n_theta) + 1)
    st, ct = np.sin(th), np.cos(th)
    arg = k * rho[..., None] * st
    w = np.sqrt(ct) * st
    I0 = np.trapezoid(w * (1.0 + ct) * j0(arg), th, axis=-1)
    I1 = np.trapezoid(np.sqrt(ct) * st ** 2 * jv(1, arg), th, axis=-1)
    I2 = np.trapezoid(w * (1.0 - ct) * jv(2, arg), th, axis=-1)
    return I0, I1, I2


def _fwhm(ax, prof):
    p = np.asarray(prof, float)
    i0 = int(np.argmax(p))
    half = 0.5 * p[i0]

    def cross(i_from, step):
        i = i_from
        while 0 < i < len(p) - 1 and p[i] > half:
            i += step
        j = i - step
        if p[i] == p[j]:
            return float(ax[j])
        t = (half - p[j]) / (p[i] - p[j])
        return float(ax[j] + t * (ax[i] - ax[j]))

    if i0 == 0 or i0 == len(p) - 1:
        return float(ax[-1] - ax[0])
    return cross(i0, 1) - cross(i0, -1)


def _widths(ax, I):
    c = len(ax) // 2
    return _fwhm(ax, I[:, c]), _fwhm(ax, I[c, :])


def _grid(size_nm, n_grid):
    ax = np.linspace(-size_nm / 2, size_nm / 2, int(n_grid))
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    return ax, np.hypot(X, Y), np.arctan2(Y, X)


def scalar_psf(NA=0.65, lam_nm=193.0, size_nm=1200.0, n_grid=81):
    ax, rho, _phi = _grid(size_nm, n_grid)
    I0, _I1, _I2 = _integrals(rho, _phi, NA, lam_nm)
    I = np.abs(I0) ** 2
    wx, wy = _widths(ax, I)
    return dict(I=I, x_nm=ax, fwhm_x_nm=wx, fwhm_y_nm=wy,
                elongation=float(wx / wy) if wy > 0 else float("nan"))


def vector_psf(NA=0.65, lam_nm=193.0, pol="x", size_nm=1200.0, n_grid=81):
    ax, rho, phi = _grid(size_nm, n_grid)
    I0, I1, I2 = _integrals(rho, phi, NA, lam_nm)
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    if pol == "x":
        Ex, Ey, Ez = I0 + I2 * c2, I2 * s2, 2j * I1 * np.cos(phi)
    elif pol == "y":
        Ex, Ey, Ez = I2 * s2, I0 - I2 * c2, 2j * I1 * np.sin(phi)
    else:
        raise ValueError(f"pol: 'x' | 'y', не {pol!r}")
    Ix, Iy, Iz = np.abs(Ex) ** 2, np.abs(Ey) ** 2, np.abs(Ez) ** 2
    I = Ix + Iy + Iz
    wx, wy = _widths(ax, I)
    return dict(I=I, x_nm=ax, fwhm_x_nm=wx, fwhm_y_nm=wy,
                elongation=float(wx / wy) if wy > 0 else float("nan"),
                z_fraction=float(Iz.sum() / I.sum()) if I.sum() > 0 else 0.0)


def sensitivity_report(NA=0.65, lam_nm=193.0, size_nm=1200.0, n_grid=81):
    xs = vector_psf(NA, lam_nm, "x", size_nm, n_grid)
    ys = vector_psf(NA, lam_nm, "y", size_nm, n_grid)
    sc = scalar_psf(NA, lam_nm, size_nm, n_grid)
    ax = xs["x_nm"]
    Ic = 0.5 * (xs["I"] + ys["I"])
    wx, wy = _widths(ax, Ic)
    return dict(
        scalar=dict(fwhm_x_nm=sc["fwhm_x_nm"], fwhm_y_nm=sc["fwhm_y_nm"],
                    elongation=sc["elongation"]),
        pol_x=dict(fwhm_x_nm=xs["fwhm_x_nm"], fwhm_y_nm=xs["fwhm_y_nm"],
                   elongation=xs["elongation"], z_fraction=xs["z_fraction"]),
        pol_y=dict(fwhm_x_nm=ys["fwhm_x_nm"], fwhm_y_nm=ys["fwhm_y_nm"],
                   elongation=ys["elongation"], z_fraction=ys["z_fraction"]),
        circular=dict(fwhm_x_nm=wx, fwhm_y_nm=wy,
                      elongation=float(wx / wy) if wy > 0 else float("nan")))