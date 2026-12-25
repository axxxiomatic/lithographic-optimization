#!/usr/bin/env python3
"""
run.py — эксперимент на уровнях доказательности L1–L3.

  python run.py --quick --trace
  python run.py --fine-grid
  python run.py --only L1

B-06: утверждения и запреты УСЛОВНЫ и адресуют конкретные проверки.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
for p in (SRC, ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

torch.set_num_threads(4)

CLAIMS = {
    "L1": "реализация воспроизводит аналитические тождества и физический масштаб",
    "L2": "модель воспроизводит опубликованные агрегаты чужой линии",
    "L3": "численная схема самосогласована, выводы робастны на интервалах",
}


def _passed(by, lid):
    c = by.get(lid)
    return c is not None and c.passed is True


def _note(by, lid):
    c = by.get(lid)
    return str(c.note) if c is not None else ""


def _has(by, lid, token):
    return token in _note(by, lid)


def _val(by, lid, key):
    c = by.get(lid)
    if c is None or not isinstance(c.value, dict):
        return None
    return c.value.get(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--d-rho", type=float, default=0.05)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fine-grid", action="store_true")
    ap.add_argument("--only", choices=["L1", "L2", "L3"], default=None)
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()

    import validation as V

    print("=" * 78)
    print("ЭКСПЕРИМЕНТ: уровни L1–L3")
    print("=" * 78)
    print(f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}, "
          f"N={a.N}, d_rho={a.d_rho} (N*d_rho={a.N*a.d_rho:.2f}), "
          f"quick={a.quick}, fine_grid={a.fine_grid}")
    print("\n" + V.L4_ABSENT)

    summaries, errors, all_checks = [], {}, []
    plan = [("L1", lambda: V.run_L1(N=64, d_rho=0.1, quick=a.quick)),
            ("L2", V.run_L2),
            ("L3", lambda: V.run_L3(N=a.N, d_rho=a.d_rho,
                                    quick=a.quick, fine_grid=a.fine_grid))]
    for level, fn in plan:
        if a.only and level != a.only:
            continue
        print(f"\n[{level}] выполнение...")
        t0 = time.perf_counter()
        try:
            checks = fn()
        except Exception as e:
            print(f"[{level}] ОШИБКА ВЫПОЛНЕНИЯ: {type(e).__name__}: {e}")
            if a.trace:
                traceback.print_exc()
            errors[level] = f"{type(e).__name__}: {e}"
            summaries.append(V.LevelSummary(level, n_fail=1, failed=["<runtime>"]))
            continue
        V.report(checks, f"{level}  ({time.perf_counter()-t0:.1f} с)")
        summaries.append(V.summarize(checks, level))
        all_checks += checks

    by = {c.lid: c for c in all_checks}

    print("\n" + "=" * 78)
    print("СВОДКА ПО УРОВНЯМ")
    print("=" * 78)
    for s in summaries:
        print(f"  {s.level}: PASS {s.n_pass}, FAIL {s.n_fail}, INFO {s.n_info}"
              + (f"   провалены: {s.failed}" if s.failed else ""))
    n_pass = sum(s.n_pass for s in summaries)
    n_fail = sum(s.n_fail for s in summaries)
    n_info = sum(s.n_info for s in summaries)
    print(f"\n  всего: PASS {n_pass}, FAIL {n_fail}, INFO {n_info}")

    print("\n  ЧТО МОЖНО УТВЕРЖДАТЬ (по фактическим результатам):")
    for s in summaries:
        if s.level in errors:
            print(f"    {s.level} — НЕ ВЫПОЛНЕН: {errors[s.level]}")
        elif s.ok and s.n_pass > 0:
            print(f"    {s.level} — {CLAIMS[s.level]} "
                  f"({s.n_pass} жёстких, {s.n_info} информационных)")
        elif s.ok:
            print(f"    {s.level} — только наблюдения ({s.n_info})")
        else:
            print(f"    {s.level} — НЕ подтверждено: {s.failed}")
    for lv in ("L1", "L2", "L3"):
        if a.only and lv != a.only:
            print(f"    {lv} — не выполнялся (--only {a.only})")

    scale_ok = _passed(by, "L1.14")
    if scale_ok:
        print("    физический масштаб (отсечка ≡ NA/λ) — ПОДТВЕРЖДЁН (L1.14)")
    if _passed(by, "L1.15"):
        print("    инвариантность изображения при измельчении — "
              "ПОДТВЕРЖДЕНА (L1.15)")
    if _passed(by, "L3.0c"):
        print(f"    якорная калибровка дозы — попадание в номинал "
              f"({_val(by,'L3.0b','dose')} мДж/см², L3.0b/c)")
    if scale_ok and _passed(by, "L3.1a") and _passed(by, "L3.1"):
        print("    ширина линии — РАЗБЛОКИРОВАНА (сошлись и изображение, и ширина)")
    if _passed(by, "L3.1b"):
        print("    угол стенки ≥ 85° на ВСЕХ уровнях сетки (L3.1b)")
    if _passed(by, "L3.14"):
        print("    потеря по высоте (физическая) ≤ 10 % (L3.14)")
    if _passed(by, "L3.6"):
        print("    контраст не превышает двухпучковый предел (L3.6)")
    if _has(by, "L3.9b.с misspec", "ВОСПРОИЗВЕДЁН"):
        t_r = _val(by, "L3.9e.с misspec", "t_like")
        t_v = _val(by, "L3.9d.с misspec", "t_like")
        print(f"    внутренний согласованный оптимум RRMS_pred/valid — "
              f"ВОСПРОИЗВЕДЁН (парный t: RRMS {t_r}, valid {t_v})")
    if _passed(by, "L3.11"):
        print("    знак эффекта травления робастен на EF∈[2.8,4.5] (L3.11)")
    if _passed(by, "L3.10"):
        print("    предел компенсации полпиксела подтверждён (L3.10)")

    print("\n  ЧЕГО НЕЛЬЗЯ УТВЕРЖДАТЬ:")
    print("    — привязку к нашей линии (L4 отсутствует);")
    print("    — точные значения ell и EF (интервалы, не измерены; L3.15);")
    if not scale_ok:
        print("    — ЛЮБЫЕ численные результаты оптики: масштаб не "
              "подтверждён (L1.14);")
    if not (_passed(by, "L3.1a") and _passed(by, "L3.1")):
        print("    — ширину линии: изображение или ширина не сошлись;")
    else:
        print("    — эрозию меньше одной клетки finest-сетки;")
    print("    — точное значение tgA (разрешение по углу ограничено dx);")
    print("    — физическую потерю по высоте по конвенции A (+1/nz);")
    if not _has(by, "L3.9b.с misspec", "ВОСПРОИЗВЕДЁН"):
        print("    — воспроизведение минимума RRMS_pred Иванова;")
    else:
        print("    — численные значения Иванова (K=1e-4, 12/17, 0.8 нм);")
    tv = _val(by, "L3.9d.с misspec", "t_like")
    if tv is not None and abs(tv) <= 2:
        print(f"    — остроту минимума valid: парный t={tv} (плоский);")
    if not _has(by, "L3.2", "гипотеза подтверждена"):
        print("    — гипотезу kernsym (L3.2 не подтверждена тестом);")
    print("    — снятие вырождения (пила, o=65) vs (сглаженная, o=75) (L3.12);")
    if not a.fine_grid:
        print("    — границы окна по времени на сошедшейся сетке: "
              "нужен --fine-grid (L3.13b/c/d).")
    elif _has(by, "L3.13d", "МАСШТАБ I_norm ИЗМЕНИЛСЯ"):
        print("    — что сдвиг границ окна вызван только квантованием "
              "измерения: L3.13d показывает изменение масштаба I_norm.")
    print("\n  ОТЛОЖЕНО (многодневные/данные): E-03 векторная модель, "
          "E-04 стек Френеля, E-07 2D-растеризация, E-08 цепочка Оцу, "
          "E-15 реальные цели NSGA, E-16 коридоры MRC, E-17…E-20 данные.")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())