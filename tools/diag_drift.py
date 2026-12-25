#!/usr/bin/env python3
"""Локализация дрейфа I_max по уровням сетки.

Гипотезы различаются однозначно:
  H1 нормировка : open_frame уплывает -> I_max/open_frame сходится
  H2 маска      : a0 или |a1| меняются -> дискретизация маски
  H3 окно       : максимум на краю области -> усечение нецелого периода

Запуск: python tools/diag_drift.py [--fast]
  --fast пропускает численный open-frame на самом мелком уровне (дорогой).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

LEVELS = ((0.05, 512), (0.025, 1024), (0.0125, 2048))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()

    import validation as V
    from optics import grating_mask

    rows = []
    for dr, N in LEVELS:
        opt, I, prof, g = V._profile(dr, N)
        dx = opt.dx_nm
        m = grating_mask(N, g["pitch_px"], g["line_px"],
                         guard_px=g["guard"], t=0.06, phase_deg=180.0)
        row = np.asarray(m[g["guard"]:N - g["guard"], N // 2])
        P = g["pitch_px"]
        nper = row.size / P
        a0 = complex(row.mean())
        k1 = int(round(row.size / P))
        a1 = 2.0 * abs(np.fft.fft(row)[k1]) / row.size

        of_a = float(getattr(opt, "open_frame_analytic", float("nan")))
        if a.fast and dr == LEVELS[-1][0]:
            of_n = float("nan")
        else:
            of_n = float(opt.aerial(
                torch.ones(N, N, dtype=torch.complex128), "abbe").max())

        imax = float(prof.max())
        imin = float(prof.min())
        xpos = int(prof.argmax()) * dx
        c = prof.size // 2
        half = 5 * P
        inner = prof[max(0, c - half):min(prof.size, c + half)]

        rows.append(dict(dr=dr, N=N, dx=dx, nper=nper,
                         a0=abs(a0), a1=a1, of_a=of_a, of_n=of_n,
                         imax=imax, imin=imin, xpos=xpos,
                         imax_inner=float(inner.max()),
                         imax_norm=imax / of_a if of_a else float("nan")))
        print("уровень N={0} dx={1:.3f} готов".format(N, dx), flush=True)

    print("\n{0:>6} {1:>8} {2:>8} {3:>9} {4:>9} {5:>9} {6:>9}".format(
        "N", "dx", "периодов", "a0", "|a1|", "of_анал", "of_БПФ"))
    for r in rows:
        print("{0:6d} {1:8.3f} {2:8.2f} {3:9.6f} {4:9.6f} "
              "{5:9.6f} {6:9.6f}".format(
                  r["N"], r["dx"], r["nper"], r["a0"], r["a1"],
                  r["of_a"], r["of_n"]))

    print("\n{0:>6} {1:>9} {2:>9} {3:>10} {4:>11} {5:>11}".format(
        "N", "I_max", "I_min", "x(max),нм", "I_max внутр", "I_max/of"))
    for r in rows:
        print("{0:6d} {1:9.4f} {2:9.4f} {3:10.1f} {4:11.4f} {5:11.4f}".format(
            r["N"], r["imax"], r["imin"], r["xpos"],
            r["imax_inner"], r["imax_norm"]))

    def order(key):
        v = [r[key] for r in rows]
        inc = [abs(v[i + 1] - v[i]) for i in range(len(v) - 1)]
        if inc[-1] > 1e-15 and inc[0] > 1e-15:
            return inc, float(np.log2(inc[0] / inc[-1]))
        return inc, float("inf")

    print("\nпорядки сходимости:")
    for key in ("imax", "imax_inner", "imax_norm", "a1", "of_a"):
        inc, p = order(key)
        print("  {0:12s} приросты {1}  p={2:.2f}".format(
            key, [round(v, 6) for v in inc], p))

    print("\nВЫВОД:")
    _, p_raw = order("imax")
    _, p_nrm = order("imax_norm")
    _, p_inn = order("imax_inner")
    if p_nrm >= 0.7 > p_raw:
        print("  H1 ПОДТВЕРЖДЕНА: дрейф нормировки. I_max/open_frame сходится.")
    elif p_inn >= 0.7 > p_raw:
        print("  H3 ПОДТВЕРЖДЕНА: краевой всплеск. Внутреннее окно сходится;")
        print("  область содержит нецелое число периодов - брать внутреннее окно")
        print("  или подобрать guard так, чтобы (N-2*guard) делилось на pitch.")
    elif abs(rows[0]["a1"] - rows[-1]["a1"]) / rows[0]["a1"] > 0.01:
        print("  H2 ПОДТВЕРЖДЕНА: амплитуда гармоники маски меняется.")
    else:
        print("  ни одна из трёх не подтверждена: нужен 4-й уровень")
        print("  (d_rho=0.00625, N=4096), только оптика.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())