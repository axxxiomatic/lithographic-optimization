#!/usr/bin/env python3
"""Эксперимент L1-L3. Консоль: только числа (TAB-протокол в README).
    python run_v2.py --quick --out results/quick.json --viz results/figs
    python run_v2.py --fine-grid --only L2
Аргументы --diagnose/--trace удалены синхронно с числовым контрактом."""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
for _p in (SRC, ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
torch.set_num_threads(4)


def main() -> int:
    ap = argparse.ArgumentParser(description="L1-L3 experiment (numeric stdout)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fine-grid", action="store_true")
    ap.add_argument("--only", choices=["L1", "L2", "L3"], default=None)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--d-rho", type=float, default=0.05)
    ap.add_argument("--out", default=None, help="JSON snapshot path")
    ap.add_argument("--viz", default=None, help="PNG output directory")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")  # числовой контракт: без текстовых предупреждений

    from experiment.checks import summarize
    from experiment.l1 import extra_l1, run_L1
    from experiment.l2 import run_L2
    from experiment.l3 import run_L3
    from experiment.report import check_rows, error_row, summary_row

    n_l1_eff = min(a.N, 64)

    def l1():
        out = list(run_L1(N=n_l1_eff, d_rho=0.1, quick=a.quick))
        if not a.quick:
            out += list(extra_l1(fine=a.fine_grid))
        return out

    def l2():
        return list(run_L2())

    def l3():
        return list(run_L3(N=a.N, d_rho=a.d_rho, quick=a.quick, fine_grid=a.fine_grid))

    plan = [("L1", l1), ("L2", l2), ("L3", l3)]
    counts, checks_by_level, errors = {}, {}, {}
    for level, fn in plan:
        if a.only and level != a.only:
            continue
        try:
            checks = list(fn())
        except Exception as e:
            errors[level] = e
            counts[level] = (0, 1, 0)
            print(error_row(level, e))
            continue
        checks_by_level[level] = checks
        for row in check_rows(level, checks):
            print(row)
        c = summarize(checks)
        counts[level] = c[:3]
        print(summary_row(level, c))
    if a.out:
        import platform
        import numpy as _np
        import scipy as _sp
        from experiment.report import write_results
        write_results(a.out, checks_by_level,
                      config=dict(N=a.N, d_rho=a.d_rho, quick=a.quick,
                                  fine_grid=a.fine_grid, only=a.only,
                                  N_L1_effective=n_l1_eff),
                      versions=dict(python=sys.version.split()[0],
                                    platform=platform.platform(),
                                    torch=torch.__version__,
                                    numpy=_np.__version__, scipy=_sp.__version__),
                      errors={k: f"{type(v).__name__}: {v}" for k, v in errors.items()})
    viz_count = 0
    if a.viz:
        from experiment.visualize import visualize_all
        viz_count = len(visualize_all(checks_by_level, a.viz))
    print(f"7\t0\t0\t0\t0\t0\t{viz_count}\t\t")
    return 0 if all(v[1] == 0 for v in counts.values()) and not errors else 1


if __name__ == "__main__":
    sys.exit(main())