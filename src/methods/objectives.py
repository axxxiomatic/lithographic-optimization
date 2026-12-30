"""Литографические цели NSGA-II вместо суррогата ZDT1.
Переменные: x = [доза, мДж/см2; t_dev, с] при фиксированном профиле I(x).
Цели (минимизация): f1 = |CD_sub − номинал|, нм;
f2 = −доля точек сетки дозы с исходом OK (широта окна по дозе);
f3 = потеря по высоте B, % (profile_metrics, конвенция B).
Бюджет: fitness-вызов = несколько внутренних _develop; при сравнении
методов считать именно их."""
from __future__ import annotations

import numpy as np

from core.resist import cd_subcell, profile_metrics
from process.presets import MACK, _develop, classify


class LithoObjectives:
    def __init__(self, I_profile, dx, pitch_px, line_px, dev=None,
                 d_nm=185.0, nz=24, ipc_class=3,
                 latitude_grid=(0.7, 0.85, 1.0, 1.15, 1.3)):
        self.I_profile = np.asarray(I_profile, float)
        self.dx = float(dx)
        self.pitch_px, self.line_px = int(pitch_px), int(line_px)
        self.dev = MACK if dev is None else dev
        self.d_nm, self.nz = float(d_nm), int(nz)
        self.ipc_class = int(ipc_class)
        self.latitude_grid = tuple(float(m) for m in latitude_grid)
        self.nominal_nm = self.line_px * self.dx
        self.n_eval = 0

    def _row(self, dose, t_dev):
        M, R, T = _develop(self.I_profile, float(dose), self.dx, self.dev,
                           [float(t_dev)], self.d_nm, self.nz)
        rem = T <= float(t_dev)
        cl = classify(rem, self.dx, self.pitch_px, self.line_px,
                      ipc_class=self.ipc_class)
        cd = cd_subcell(T, float(t_dev), self.dx, R=R)
        pm = profile_metrics(rem, self.d_nm, self.d_nm / self.nz, self.dx)
        return cl, cd, pm

    def evaluate(self, x):
        dose, t_dev = float(x[0]), float(x[1])
        self.n_eval += 1
        cl, cd, pm = self._row(dose, t_dev)
        f1 = abs(cd - self.nominal_nm)
        ok = 0
        for m in self.latitude_grid:
            if m == 1.0:
                ok += int(cl["outcome"] == "OK")
            else:
                clm, _, _ = self._row(dose * m, t_dev)
                ok += int(clm["outcome"] == "OK")
        f2 = -(ok / len(self.latitude_grid))
        f3 = float(pm["top_loss_excl_surface"]) * 100.0
        return (float(f1), float(f2), float(f3))

    def __call__(self, x):
        return self.evaluate(x)


def budgeted_compare(factory, lo, hi, budget=7200, seed=0):
    """NSGA-II vs случайный поиск при равном числе fitness-вызовов (budget/2 на метод)."""
    from methods.optimize import nsga2, pareto_front_indices
    n_pop = 60
    n_gen = max(1, int(budget // (2 * n_pop)) - 1)
    X, F = nsga2(factory, lo, hi, n_pop=n_pop, n_gen=n_gen, seed=seed)
    rng = np.random.default_rng(seed)
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    Xs = rng.uniform(lo_a, hi_a, (budget // 2, len(lo_a)))
    Fs = np.array([factory(x) for x in Xs])
    fron = pareto_front_indices(Fs)
    return dict(nsga_front=(X, F), random_front=(Xs[fron], Fs[fron]),
                nsga_evals=n_pop * (n_gen + 1), random_evals=len(Xs))