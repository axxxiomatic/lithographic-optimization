"""Многослойный Френель при нормальном падении и поле внутри слоя.
Тонкие слои — характеристические матрицы; поле в рабочем слое — прямая и
обратная волны, амплитуды из граничных условий: на входе падающая волна
единичной амплитуды, на выходе — входной адмиттанс нижележащего стека."""
from __future__ import annotations

import numpy as np


def layer_matrix(n_complex, d_nm, lam_nm):
    delta = 2.0 * np.pi * n_complex * float(d_nm) / float(lam_nm)
    c, s = np.cos(delta), np.sin(delta)
    return np.array([[c, 1j * s / n_complex],
                     [1j * n_complex * s, c]], dtype=complex)


def stack_matrix(layers, lam_nm):
    """layers: [(n, d_nm), ...] от падающей среды к подложке."""
    M = np.eye(2, dtype=complex)
    for n, d in layers:
        M = M @ layer_matrix(complex(n), float(d), float(lam_nm))
    return M


def reflectance(layers, n_incident, n_substrate, lam_nm):
    M = stack_matrix(layers, lam_nm)
    e0, es = complex(n_incident), complex(n_substrate)
    num = e0 * M[0, 0] + e0 * es * M[0, 1] - M[1, 0] - es * M[1, 1]
    den = e0 * M[0, 0] + e0 * es * M[0, 1] + M[1, 0] + es * M[1, 1]
    return complex(num / den)


def input_admittance(layers_below, n_substrate, lam_nm):
    if not layers_below:
        return complex(n_substrate)
    M = stack_matrix(layers_below, lam_nm)
    es = complex(n_substrate)
    return complex((M[1, 0] + M[1, 1] * es) / (M[0, 0] + M[0, 1] * es))


def intensity_in_layer(z_nm, n_layer, d_layer_nm, layers_below,
                       n_incident, n_substrate, lam_nm):
    """|E(z)|^2 в рабочем слое; z от верхней границы слоя, нм."""
    z = np.asarray(z_nm, float)
    n_layer = complex(n_layer)
    n_incident = complex(n_incident)
    Y = input_admittance(layers_below, n_substrate, lam_nm)
    k = 2.0 * np.pi * n_layer / float(lam_nm)
    rb = (n_layer - Y) / (n_layer + Y)
    c = rb * np.exp(2j * k * float(d_layer_nm))
    mat = np.array([[1.0 + c, -1.0],
                    [n_layer * (1.0 - c), n_incident]], dtype=complex)
    A, _r = np.linalg.solve(mat, np.array([1.0, n_incident], dtype=complex))
    B = c * A
    E = A * np.exp(1j * k * z) + B * np.exp(-1j * k * z)
    return np.abs(E) ** 2


def standing_contrast(intensity):
    I = np.asarray(intensity, float)
    mx = float(I.max()) if I.size else 0.0
    return float((mx - float(I.min())) / mx) if mx > 0 else 0.0