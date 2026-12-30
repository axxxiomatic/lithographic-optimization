#!/usr/bin/env python3
"""NSGA-II на литографических целях vs случайный поиск при равном бюджете.

    python tools/run_nsga_litho.py --quick
    python tools/run_nsga_litho.py --budget 3600 --seed 0
    python tools/run_nsga_litho.py --budget 3600 --seed 1 --d-rho 0.025

Переменные: x=[доза, мДж/см2; t_dev, с] при фиксированном профиле I(x).
Цели (минимизация):
  f1 = |CD_sub(E, t_dev) - номинал| на номинальной дозе;
  f2 = max_m |CD_sub(m*E, t_dev) - номинал| по широтному ряду доз
       (непрерывная робастность; m пробегает latitude_grid);
  f3 = потеря высоты B, % (диагностическая; почти тождественно 0
       вне полного очищения поля, в архив пишется как фильтр f3=0).
Фронт и стратифицированная выборка из архива дополнительно перемеряются
refined CD (refine=4) — только постобработка. Разрешение уточнённой
метрики в прижатом режиме — dx/4.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np

from core.resist import cd_at_depth_refined
from experiment.profile import profile_at_level
from methods.objectives import LithoObjectives, budgeted_compare
from process.presets import _develop


class RobustObjectives(LithoObjectives):
    """Непрерывная робастность вместо дискретной доли OK.

    evaluate(x) -> (f1, f2, f3):
      f1 = |CD(E) - номинал|;
      f2 = max по latitude_grid |CD(m*E) - номинал| (m=1 даёт f1);
      f3 = top_loss_excl_surface * 100 (конвенция B).
    CD на каждой широтной дозе берётся из того же _row, что и раньше,
    поэтому стоимость fitness-вызова не меняется.
    """

    def evaluate(self, x):
        dose, t_dev = float(x[0]), float(x[1])
        self.n_eval += 1
        _cl, cd, pm = self._row(dose, t_dev)
        f1 = abs(cd - self.nominal_nm)
        devs = [f1]
        for m in self.latitude_grid:
            if m == 1.0:
                continue
            _clm, cdm, _pm = self._row(dose * m, t_dev)
            devs.append(abs(cdm - self.nominal_nm))
        f2 = float(max(devs))
        f3 = float(pm["top_loss_excl_surface"]) * 100.0
        return (float(f1), f2, f3)


class RecordingObjectives(RobustObjectives):
    """Тот же фитнес, но пишет каждый вызов в архив (x, F)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.archive = []

    def evaluate(self, x):
        f = super().evaluate(x)
        self.archive.append((np.asarray(x, float).copy(), tuple(f)))
        return f


def _refined_f1(obj, dose, t_dev):
    _M, R, _T = _develop(obj.I_profile, float(dose), obj.dx, obj.dev,
                         [float(t_dev)], obj.d_nm, obj.nz)
    cd, _ = cd_at_depth_refined(R, obj.dx, obj.d_nm / obj.nz, float(t_dev),
                                refine=4)
    return float(abs(cd - obj.nominal_nm)), float(cd)


def _dominated_share(F_front, F_all):
    """Доля точек F_all, строго доминируемых хотя бы одной точкой фронта."""
    F_front = np.asarray(F_front, float)
    F_all = np.asarray(F_all, float)
    if len(F_front) == 0 or len(F_all) == 0:
        return float("nan")
    dom = np.zeros(len(F_all), bool)
    for f in F_front:
        dom |= np.all(F_all >= f, axis=1) & np.any(F_all > f, axis=1)
    return float(dom.mean())


def _enrich_front(obj, X, F, cap=80):
    """Refined-перемерение точек фронта (не более cap равномерно взятых)."""
    n = len(X)
    step = max(1, int(math.ceil(n / cap))) if n else 1
    rows = []
    for idx in range(0, n, step):
        x, f = X[idx], F[idx]
        f1r, cdr = _refined_f1(obj, x[0], x[1])
        rows.append(dict(dose=float(x[0]), t_dev=float(x[1]),
                         f1=float(f[0]), f2=float(f[1]), f3=float(f[2]),
                         f1_refined=f1r, cd_refined=cdr))
    return rows


def _shortlist(archive, bins=12):
    """По одной лучшей по score=f1+f2 точке архива на бин log(t_dev).

    Сначала только точки с f3=0; если таких нет — весь архив.
    Всегда добавляются глобальные минимумы score и f1.
    """
    pts = [(x, f) for x, f in archive if f[2] <= 1e-12]
    if not pts:
        pts = list(archive)
    if not pts:
        return []

    def score(xf):
        return xf[1][0] + xf[1][1]

    best_score_i = int(min(range(len(pts)), key=lambda i: score(pts[i])))
    best_f1_i = int(min(range(len(pts)), key=lambda i: pts[i][1][0]))
    if len(pts) == 1:
        return pts
    lt = np.log(np.array([x[1] for x, f in pts], float))
    if not np.isfinite(lt).all() or float(np.max(lt) - np.min(lt)) <= 0.0:
        if best_score_i != best_f1_i:
            return [pts[best_score_i], pts[best_f1_i]]
        return [pts[best_score_i]]
    edges = np.quantile(lt, np.linspace(0, 1, bins + 1))
    bid = np.digitize(lt, edges[1:-1])
    chosen_idx = []
    for b in range(bins):
        cand = [i for i, bb in enumerate(bid) if bb == b]
        if cand:
            chosen_idx.append(int(min(cand, key=lambda i: score(pts[i]))))
    for i in (best_score_i, best_f1_i):
        if i not in chosen_idx:
            chosen_idx.append(i)
    return [pts[i] for i in chosen_idx]


def _enrich_archive(obj, archive, bins=12):
    rows = []
    for x, f in _shortlist(archive, bins=bins):
        f1r, cdr = _refined_f1(obj, x[0], x[1])
        rows.append(dict(dose=float(x[0]), t_dev=float(x[1]),
                         f1_work=float(f[0]), f2_worst=float(f[1]),
                         f3=float(f[2]),
                         f1_refined=f1r, cd_refined=cdr))
    return rows


def _saturation(archive):
    if not archive:
        return dict(share_f3_eq_0=None, share_f1_lt_1nm=None,
                    median_f2worst=None)
    return dict(
        share_f3_eq_0=float(np.mean([f[2] <= 1e-12 for _, f in archive])),
        share_f1_lt_1nm=float(np.mean([f[0] < 1.0 for _, f in archive])),
        median_f2worst=float(np.median([f[1] for _, f in archive])))


def main():
    ap = argparse.ArgumentParser(description="NSGA-II на литографических целях")
    ap.add_argument("--budget", type=int, default=3600,
                    help="суммарный бюджет fitness-вызовов (пополам на метод)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d-rho", type=float, default=0.05, choices=[0.05, 0.025])
    ap.add_argument("--quick", action="store_true",
                    help="smoke: budget=240, latitude=(1.0,)")
    ap.add_argument("--out", default="results/nsga_litho.json")
    a = ap.parse_args()
    if a.quick:
        a.budget = 240
    N = 512 if a.d_rho == 0.05 else 1024          # N*d_rho = 25.6 const
    lat = (1.0,) if a.quick else (0.85, 1.0, 1.15)

    t0 = time.time()
    _opt, _I, prof, g = profile_at_level(a.d_rho, N)
    dx = _opt.dx_nm
    obj = RecordingObjectives(prof, dx, g["pitch_px"], g["line_px"],
                              latitude_grid=lat)
    print(f"# профиль: dx={dx:.3f} нм, окно {len(prof)} px, "
          f"номинал {obj.nominal_nm:.1f} нм; latitude={lat}")
    print(f"# NSGA-II vs random: budget={a.budget}, seed={a.seed} ...")
    res = budgeted_compare(obj, lo=[4.0, 0.05], hi=[20.0, 2.0],
                           budget=a.budget, seed=a.seed)
    Xn, Fn = res["nsga_front"]
    Xr, Fr = res["random_front"]
    elapsed = time.time() - t0
    print(f"# готово за {elapsed:.0f} с; fitness-вызовов: {obj.n_eval} "
          f"(nsga {res['nsga_evals']}, random {res['random_evals']})")
    print(f"# фронты: nsga {len(Xn)} точек, random {len(Xr)} точек")

    front_nsga_rows = _enrich_front(obj, Xn, Fn)
    front_rand_rows = _enrich_front(obj, Xr, Fr)
    knee_front = (min(front_nsga_rows, key=lambda r: r["f1_refined"])
                  if front_nsga_rows else None)

    # Архив: budgeted_compare сначала вызывает NSGA-II, затем random,
    # поэтому первые res["nsga_evals"] записей — архив NSGA-II.
    arch = obj.archive
    nsga_arch = arch[:res["nsga_evals"]]
    rand_arch = arch[res["nsga_evals"]:]
    rows_nsga = _enrich_archive(obj, nsga_arch)
    rows_rand = _enrich_archive(obj, rand_arch)

    summary = dict(
        n_nsga_front=int(len(Xn)), n_random_front=int(len(Xr)),
        best_f1_nsga=float(np.min(Fn[:, 0])) if len(Fn) else None,
        best_f1_random=float(np.min(Fr[:, 0])) if len(Fr) else None,
        best_f2_nsga=float(np.min(Fn[:, 1])) if len(Fn) else None,
        best_f2_random=float(np.min(Fr[:, 1])) if len(Fr) else None,
        best_f3_nsga=float(np.min(Fn[:, 2])) if len(Fn) else None,
        best_f3_random=float(np.min(Fr[:, 2])) if len(Fr) else None,
        share_random_front_dominated_by_nsga=_dominated_share(Fn, Fr),
        share_nsga_front_dominated_by_random=_dominated_share(Fr, Fn),
        knee_refined=knee_front,
        refined_nsga=rows_nsga,
        refined_random=rows_rand,
        knee_refined_nsga=(min(rows_nsga, key=lambda r: r["f1_refined"])
                           if rows_nsga else None),
        knee_refined_random=(min(rows_rand, key=lambda r: r["f1_refined"])
                             if rows_rand else None),
        sat_nsga=_saturation(nsga_arch),
        sat_random=_saturation(rand_arch),
    )

    payload = dict(
        config=dict(d_rho=a.d_rho, N=N, dx_nm=float(dx),
                    bounds=dict(dose=[4.0, 20.0], t_dev=[0.05, 2.0]),
                    budget=a.budget, seed=a.seed, latitude_grid=list(lat),
                    elapsed_s=elapsed, n_eval=int(obj.n_eval)),
        evals=dict(nsga=int(res["nsga_evals"]), random=int(res["random_evals"])),
        summary=summary, nsga_front=front_nsga_rows,
        random_front=front_rand_rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"# сводка: {json.dumps(summary, ensure_ascii=False)}")
    print(f"# JSON: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())