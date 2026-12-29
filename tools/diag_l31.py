#!/usr/bin/env python3
"""Диагностика FAIL L3.1 v2: интерполяция + измельчение сетки FMM.
Запуск: python tools/diag_l31.py [--dose 10.453] [--nz-scan]
slowR3/slowR4 — slowness-CD на сетке, измельчённой в 3/4 раза
(log R билинейно); ожидается |Delta| << 1 нм при той же дозе."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

from constants import DILL_A, DILL_B, DILL_C
from core.resist import clear_time_map, dill_expose
from experiment.profile import profile_at_level
from process.presets import MACK, classify, rate_field

D_NM, T_DEV = 185.0, 0.5
LEVELS = [(0.05, 512), (0.025, 1024), (0.0125, 2048)]


def _fmt(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{x:.4g}" if math.isfinite(x) else str(x)


def _clip01(x):
    x = float(x)
    return float(min(1.0, max(0.0, x))) if math.isfinite(x) else float("nan")


def _slow_frac(dt, dx, s_from, s_to):
    if dt <= 0:
        return 0.0
    if not (s_from > 0 and s_to > 0 and math.isfinite(s_from) and math.isfinite(s_to)):
        return float("nan")
    ls = math.log(s_to / s_from)
    if abs(ls) < 1e-12:
        return _clip01(dt / (dx * s_from))
    arg = 1.0 + dt * ls / (dx * s_from)
    return 1.0 if arg <= 0 else _clip01(math.log(arg) / ls)


def _foot(row, t_dev):
    f = np.asarray(row, float) - t_dev
    nx = f.size
    c = nx // 2
    if f[c] <= 0.0:
        idx = np.flatnonzero(f > 0.0)
        c = int(idx[np.argmin(np.abs(idx - c))])
    l = c
    while l > 0 and f[l - 1] > 0.0:
        l -= 1
    r = c
    while r < nx - 1 and f[r + 1] > 0.0:
        r += 1
    return l, r


def _variants(Trow, Rrow, t_dev, dx, l, r):
    Tl1, Tl = float(Trow[l - 1]), float(Trow[l])
    Tr, Tr1 = float(Trow[r]), float(Trow[r + 1])

    def lg(x):
        return math.log(x) if (x > 0 and math.isfinite(x)) else float("nan")

    a_lin = _clip01((t_dev - Tl1) / (Tl - Tl1)) if Tl != Tl1 else float("nan")
    b_lin = _clip01((Tr - t_dev) / (Tr - Tr1)) if Tr != Tr1 else float("nan")
    a_log = _clip01((lg(t_dev) - lg(Tl1)) / (lg(Tl) - lg(Tl1)))
    b_log = _clip01((lg(Tr) - lg(t_dev)) / (lg(Tr) - lg(Tr1)))

    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(Rrow > 0, 1.0 / np.where(Rrow > 0, Rrow, 1.0), np.nan)
    a_s = _slow_frac(t_dev - Tl1, dx, float(s[l - 1]), float(s[l]))
    a_rs = _slow_frac(t_dev - Tr1, dx, float(s[r + 1]), float(s[r]))
    b_s = 1.0 - a_rs if math.isfinite(a_rs) else float("nan")

    def width(xl, xr):
        return dx * (xr - xl)

    return {
        "linear": width((l - 1) + a_lin, r + b_lin),
        "logT": width((l - 1) + a_log, r + b_log),
        "slowness": width((l - 1) + a_s, (r + 1) - a_rs),
    }, (a_lin, b_lin, a_log, b_log, a_s, b_s), (Tl1, Tl, Tr, Tr1), (float(s[l - 1]), float(s[l]))


def _interp_axis(A, k, axis):
    A = np.moveaxis(np.asarray(A, float), axis, 0)
    n = A.shape[0]
    if n < 2 or k <= 1:
        return np.moveaxis(A, 0, axis)
    idx = np.arange((n - 1) * k + 1)
    lo = idx // k
    hi = np.minimum(lo + 1, n - 1)
    w = ((idx - lo * k) / float(k)).reshape((-1,) + (1,) * (A.ndim - 1))
    B = A[lo] * (1.0 - w) + A[hi] * w
    return np.moveaxis(B, 0, axis)


def _refine_log(R, k):
    R = np.maximum(np.asarray(R, float), np.finfo(float).tiny)
    L = np.log(R)
    L = _interp_axis(L, k, 0)
    L = _interp_axis(L, k, 1)
    return np.exp(L)


def _fields(prof, dx, dose, nz):
    M = dill_expose(dose * prof, D_NM, DILL_A, DILL_B, DILL_C, 1.0, nz=nz, nt=400)
    R = rate_field(M, MACK).T
    T = clear_time_map(R, dx, D_NM / nz, T_DEV)
    return T, R


def _slow_cd(T, R, dx, dz):
    nz = T.shape[1]
    iz = min(nz - 1, max(0, int(round(0.9 * (nz - 1)))))
    l, r = _foot(T[:, iz], T_DEV)
    w, _fr, _tt, _ss = _variants(T[:, iz], R[:, iz], T_DEV, dx, l, r)
    return w["slowness"]


def main():
    ap = argparse.ArgumentParser(description="Диагностика L3.1: интерполяция + refine")
    ap.add_argument("--dose", type=float, default=10.453)
    ap.add_argument("--nz-scan", action="store_true",
                    help="дополнительно nz=12/24/48/96 на тонкой сетке (slow)")
    a = ap.parse_args()

    widths = {"linear": [], "logT": [], "slowness": [], "slowR3": [], "slowR4": [], "cells": []}
    last = None
    print(f"# diag_l31 v2: доза={a.dose} мДж/см2, t_dev={T_DEV} с, nz=24")
    for dr, Nl in LEVELS:
        opt, _I, prof, g = profile_at_level(dr, Nl)
        dx = opt.dx_nm
        dz = D_NM / 24.0
        T, R = _fields(prof, dx, a.dose, 24)
        nz = T.shape[1]
        iz = min(nz - 1, max(0, int(round(0.9 * (nz - 1)))))
        l, r = _foot(T[:, iz], T_DEV)
        w, fr, tt, ss = _variants(T[:, iz], R[:, iz], T_DEV, dx, l, r)
        cells = float(classify(T <= T_DEV, dx, g["pitch_px"], g["line_px"])["line_nm"])
        got = {}
        for k in (3, 4):
            Rr = _refine_log(R, k)
            Tr = clear_time_map(Rr, dx / k, dz / k, T_DEV)
            got[k] = _slow_cd(Tr, Rr, dx / k, dz / k)
            widths[f"slowR{k}"].append(got[k])
        for kk in ("linear", "logT", "slowness"):
            widths[kk].append(w[kk])
        widths["cells"].append(cells)
        last = (prof, dx, g)
        print(f"dx={dx:8.3f}  lin={_fmt(w['linear']):>8} logT={_fmt(w['logT']):>8} "
              f"slow={_fmt(w['slowness']):>8} slowR3={got[3]:8.3f} slowR4={got[4]:8.3f} "
              f"cells={cells:7.2f}")
        print(f"   foot T/t = {_fmt(tt[0]/T_DEV)}, {_fmt(tt[1]/T_DEV)}, "
              f"{_fmt(tt[2]/T_DEV)}, {_fmt(tt[3]/T_DEV)}; s[l]/s[l-1]="
              f"{_fmt(ss[1]/ss[0]) if ss[0] > 0 else 'nan'}; "
              f"fractions lin=({_fmt(fr[0])},{_fmt(fr[1])}) slow=({_fmt(fr[4])},{_fmt(fr[5])})")

    print("# |Delta| между двумя тонкими сетками (критерий L3.1: <= 1 нм):")
    for k, v in widths.items():
        if len(v) >= 2 and all(math.isfinite(x) for x in v[-2:]):
            print(f"#   {k:8s} |Delta| = {abs(v[-1]-v[-2]):.3f} нм   "
                  f"значения={[round(x, 3) for x in v]}")

    if a.nz_scan and last is not None:
        prof, dx, g = last
        print("# nz-скан на тонкой сетке (та же доза, slowness на исходной сетке):")
        for nz in (12, 24, 48, 96):
            T, R = _fields(prof, dx, a.dose, nz)
            print(f"#   nz={nz:3d} dz={D_NM/nz:6.2f} нм  CD_slow={_slow_cd(T, R, dx, D_NM/nz):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())