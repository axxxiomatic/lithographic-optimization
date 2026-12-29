#!/usr/bin/env python3
"""Эксперимент L1-L3. Консоль: TAB-матрица + научный лог (строки с '#').

    python run_v2.py --fine-grid
    python run_v2.py --quick --out results/quick.json --viz results/figs
    python run_v2.py --only L2 --no-log        # только матрица, как раньше
Аргументы --diagnose/--trace удалены синхронно с числовым контрактом:
диагностика — отдельный модуль experiment.diagnose.
"""
from __future__ import annotations

import argparse
import sys
import traceback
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
    ap = argparse.ArgumentParser(
        description="L1-L3 experiment (numeric matrix + scientific log)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fine-grid", action="store_true")
    ap.add_argument("--only", choices=["L1", "L2", "L3"], default=None)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--d-rho", type=float, default=0.05)
    ap.add_argument("--out", default="results/run_v2.json",
                    help="JSON snapshot path (по умолчанию results/run_v2.json)")
    ap.add_argument("--no-out", action="store_true", help="не писать snapshot")
    ap.add_argument("--viz", default=None, help="PNG output directory")
    ap.add_argument("--no-log", action="store_true",
                    help="только матрица, без текстового лога")
    ap.add_argument("--log-file", default=None,
                    help="дополнительно записать текстовый лог в файл")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.no_out:
        a.out = None

    from experiment.checks import summarize
    from experiment.report import (check_rows, error_lines, error_row,
                                   final_lines, header_lines, interpret_level,
                                   summary_row, write_results)

    log_lines: list = []

    def emit(lines):
        log_lines.extend(lines)
        if not a.no_log:
            for ln in lines:
                print(ln)

    emit(header_lines())
    n_l1_eff = min(a.N, 64)

    def l1():
        from experiment.l1 import extra_l1, run_L1
        out = list(run_L1(N=n_l1_eff, d_rho=0.1, quick=a.quick))
        if not a.quick:
            out += list(extra_l1(fine=a.fine_grid))
        return out

    def l2():
        from experiment.l2 import run_L2
        return list(run_L2())

    def l3():
        from experiment.l3 import run_L3
        return list(run_L3(N=a.N, d_rho=a.d_rho, quick=a.quick,
                           fine_grid=a.fine_grid))

    plan = [("L1", l1), ("L2", l2), ("L3", l3)]
    counts, checks_by_level, errors, traces = {}, {}, {}, {}
    for level, fn in plan:
        if a.only and level != a.only:
            continue
        try:
            checks = list(fn())
        except Exception as e:
            errors[level] = e
            traces[level] = traceback.format_exc()
            counts[level] = (0, 1, 0)
            print(error_row(level, e))
            emit(error_lines(level, e))
            continue
        checks_by_level[level] = checks
        for row in check_rows(level, checks):
            print(row)
        c = summarize(checks)
        counts[level] = c[:3]
        print(summary_row(level, c))
        emit(interpret_level(level, checks))

    emit(final_lines(checks_by_level, errors, counts))

    viz_count = 0
    if a.viz:
        try:
            from experiment.visualize import visualize_all
            viz_count = len(visualize_all(checks_by_level, a.viz))
            emit([f"# Визуализация: создано файлов {viz_count} в {a.viz}"])
        except Exception as e:
            emit([f"# Визуализация не выполнена: {type(e).__name__}: {e}"])
    print(f"7\t0\t0\t0\t0\t0\t{viz_count}\t\t")

    if a.out:
        import platform
        import numpy as _np
        import scipy as _sp
        write_results(
            a.out, checks_by_level,
            config=dict(N=a.N, d_rho=a.d_rho, quick=a.quick,
                        fine_grid=a.fine_grid, only=a.only,
                        N_L1_effective=n_l1_eff),
            versions=dict(python=sys.version.split()[0],
                          platform=platform.platform(),
                          torch=torch.__version__,
                          numpy=_np.__version__, scipy=_sp.__version__),
            errors={k: f"{type(v).__name__}: {v}\n{traces.get(k, '')}"
                    for k, v in errors.items()},
            log=log_lines)
        emit([f"# Snapshot: {a.out}"])
    if a.log_file:
        Path(a.log_file).parent.mkdir(parents=True, exist_ok=True)
        Path(a.log_file).write_text("\n".join(log_lines) + "\n",
                                    encoding="utf-8")
    return 0 if all(v[1] == 0 for v in counts.values()) and not errors else 1


if __name__ == "__main__":
    sys.exit(main())