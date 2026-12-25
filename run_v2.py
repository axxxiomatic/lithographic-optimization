#!/usr/bin/env python3
"""run.py — сквозной прогон уровней доказательности L1–L3.

Запуск:
    python run.py --quick --trace
    python run.py --fine-grid --trace
    python run.py --only L2
    python run.py --fine-grid --diagnose --trace   # + локализация сбоя L3

АРХИТЕКТУРА. validation.py НЕ модифицируется. Блок Коробкова
(validation_l2.merge) и дополнительные проверки (validation_ext)
подключаются здесь, композицией. Это устраняет класс ошибок
«переименование не сработало» (NameError _run_L2_legacy).

Все вызовы чужих функций идут через call(), который передаёт только
те kwargs, которые функция реально принимает — устойчивость к
различиям сигнатур между версиями модулей.

Утверждения и запреты печатаются УСЛОВНО, по фактическим результатам.
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
for _p in (SRC, ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

torch.set_num_threads(4)


# --------------------------------------------------------------------------- #
#  Инфраструктура: устойчивые вызовы и доступ к полям проверок
# --------------------------------------------------------------------------- #
def call(fn, **kw):
    """Вызывает fn, передавая только принимаемые ею kwargs."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kw)
    return fn(**{k: v for k, v in kw.items() if k in params})


def fld(c, name, default=None):
    return getattr(c, name, default)


def tally(checks):
    p = sum(1 for c in checks if fld(c, "passed") is True)
    f = sum(1 for c in checks if fld(c, "passed") is False)
    i = sum(1 for c in checks if fld(c, "passed") is None)
    failed = [fld(c, "lid", "?") for c in checks if fld(c, "passed") is False]
    return p, f, i, failed


def print_checks(V, checks, level, dt):
    print("\n" + "=" * 78)
    print(f"{level}  ({dt:.1f} с)")
    print("=" * 78)
    rep = getattr(V, "report", None)
    if callable(rep):
        try:
            call(rep, checks=checks, level=level)
            return
        except Exception:
            pass
    for c in checks:
        passed = fld(c, "passed")
        tag = "INFO" if passed is None else ("PASS" if passed else "FAIL")
        print(f"  [{tag}] {str(fld(c, 'lid', '?')):<16} {fld(c, 'name', '')}"
              f"   ({fld(c, 'kind', '')})")
        val = fld(c, "value")
        if val is not None:
            line = f"         значение = {val}"
            if fld(c, "reference") is not None:
                line += f"   эталон = {fld(c, 'reference')}"
            if fld(c, "tol") is not None:
                line += f"   допуск = {fld(c, 'tol')}"
            print(line)
        if fld(c, "provenance"):
            print(f"         источник: {fld(c, 'provenance')}")
        if fld(c, "note"):
            print(f"         примечание: {fld(c, 'note')}")


# --------------------------------------------------------------------------- #
#  Итоговые утверждения — только по фактическим результатам
# --------------------------------------------------------------------------- #
def print_claims(by_id, counts, notes=None):
    notes = notes or {}

    def ok(lid):
        return by_id.get(lid) is True

    def seen(lid):
        return lid in by_id

    def note(lid):
        return str(notes.get(lid, ""))

    print("\n" + "=" * 78)
    print("СВОДКА ПО УРОВНЯМ")
    print("=" * 78)
    for lvl, (p, f, i, failed) in counts.items():
        s = "  {0}: PASS {1}, FAIL {2}, INFO {3}".format(lvl, p, f, i)
        if failed:
            s += "   провалены: {0}".format(failed)
        print(s)
    tp = sum(v[0] for v in counts.values())
    tf = sum(v[1] for v in counts.values())
    ti = sum(v[2] for v in counts.values())
    print("\n  всего: PASS {0}, FAIL {1}, INFO {2}".format(tp, tf, ti))

    img_conv = ok("L1.15c")
    prof_conv = ok("L3.0e") and ok("L3.1f") and ok("L3.1g")
    width_ok = ok("L3.1a") and img_conv and prof_conv

    print("\n  ЧТО МОЖНО УТВЕРЖДАТЬ (по фактическим результатам):")
    if "L1" in counts:
        print("    L1 — {0} проверок пройдено, {1} провалов".format(
            counts["L1"][0], counts["L1"][1]))
    if ok("L1.14"):
        print("    физический масштаб (отсечка = NA/lambda) - ПОДТВЕРЖДЁН (L1.14)")
    if img_conv:
        print("    сходимость изображения по dx - ПОДТВЕРЖДЕНА (порядок >= 0.7)")
    elif seen("L1.15c"):
        print("    сходимость изображения - НЕ показана: изменение < 5 % (L1.15), "
              "но порядок близок к нулю (L1.15c). Допуск 5 % не является "
              "свидетельством сходимости")
    if ok("L3.1c"):
        print("    тонкий уровень воспроизводит номинал ширины в пределах dx/2 "
              "(L3.1c)")
    if width_ok:
        print("    ширина линии - РАЗБЛОКИРОВАНА (сошлись изображение и ширина)")
    if ok("L2.2a") and ok("L2.2b"):
        print("    бимодальная смесь согласуется с аппроксимацией источника "
              "N(160,225) (L2.2a/b)")
    if ok("L2.4.3") and ok("L2.4.1"):
        print("    компенсация воспроизводит первоисточник: 190/130 мкм")
    if ok("L2.1"):
        print("    коэффициенты Константинова внутри 95 % ДИ (0 из 12)")
    if ok("L3.14"):
        print("    потеря по высоте (метрика B) <= 10 % - ПОДТВЕРЖДЕНА (L3.14)")
    if seen("L3.14a"):
        print("    tgA - только нижняя граница: разрешение по углу ограничено dx")
    if "ВОСПРОИЗВЕДЁН" in note("L3.9b.с misspec"):
        print("    механизм RRMS_pred - ВОСПРОИЗВЕДЁН на синтетике с "
              "misspecification: внутренний согласованный минимум")
    if seen("L2.3"):
        print("    ОТРИЦАТЕЛЬНЫЙ результат: модель источника не воспроизводит "
              "собственную некомпенсированную таблицу (RMS ~ 39 мкм)")
    print("    o_exp = 65 мкм и вид w_exp = w_d + delta_pm + o_exp - "
          "подтверждены первоисточником (подпись рис. 10, стр. 29-30)")

    print("\n  ЧЕГО НЕЛЬЗЯ УТВЕРЖДАТЬ:")
    print("    - привязку к нашей линии (L4 отсутствует);")
    print("    - точные значения ell и EF (интервалы, не измерены);")
    if not width_ok:
        if img_conv and seen("L3.0e"):
            print("    - численное значение ширины: изображение сошлось "
                  "(p=3.37), но схема проявления первого порядка - якорная "
                  "доза и CD сходятся медленно (p~0.8-1.2); предел дозы "
                  "10.45 против 10.95 на тонкой сетке;")
        elif not img_conv:
            print("    - ширину линии: изображение не сошлось по порядку;")
    if not ok("L3.14"):
        print("    - потерю по высоте сверх наблюдаемой метрики B;")
    print("    - точное значение tgA (только нижняя граница);")
    print("    - аддитивную пилу в delta_exp: ОТОЗВАНА (двойной счёт);")
    print("    - численные значения Иванова (lambda_min, 11/15 членов, 0.8 нм): "
          "воспроизведён механизм, не числа;")
    print("    - долю не-отвержений нормальности ~30 % (критерий не указан);")
    if seen("L3.2") and not ok("L3.2"):
        print("    - гипотезу kernsym (p = 0.844, не подтверждена);")
    print("    - смешение границ квантования: PIX/2 = 10.58 мкм для СРЕДНЕГО, "
          "+-2 пиксела (+-40 мкм) у автора для ИНДИВИДУАЛЬНЫХ отклонений.")
    if seen("L3.1c") and not ok("L3.1c"):
        print("    - ширину линии: на тонкой сетке отклонение от номинала "
              "превышает dx/2 (L3.1c); якорь откалиброван по квантованному "
              "измерению на грубой сетке;")


# --------------------------------------------------------------------------- #
#  Основной прогон
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Прогон уровней L1–L3")
    ap.add_argument("--quick", action="store_true", help="пропустить дорогое")
    ap.add_argument("--fine-grid", action="store_true", help="третий уровень сетки")
    ap.add_argument("--trace", action="store_true", help="печатать traceback")
    ap.add_argument("--diagnose", action="store_true",
                    help="при сбое L3 показать кадр и локальные переменные")
    ap.add_argument("--only", choices=["L1", "L2", "L3"], default=None)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--d-rho", type=float, default=0.05)
    a = ap.parse_args()

    import validation as V

    print("=" * 78)
    print("ЭКСПЕРИМЕНТ: уровни L1–L3")
    print("=" * 78)
    print(f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}, "
          f"N={a.N}, d_rho={a.d_rho} (N*d_rho={a.N * a.d_rho:.2f}), "
          f"quick={a.quick}, fine_grid={a.fine_grid}")
    print("\n" + getattr(V, "L4_ABSENT",
                         "L4 (наша производственная линия) ОТСУТСТВУЕТ: нет "
                         "паспорта установки и нет собственных измерений. "
                         "Синтетические данные НЕ подменяют L4."))

    # --- подключение расширений (отсутствие не фатально) ------------------- #
    merge_l2 = None
    try:
        from validation_l2 import merge as merge_l2  # noqa: F811
    except Exception as e:
        print(f"\n[!] validation_l2 недоступен ({type(e).__name__}: {e}); "
              "блок Коробкова не будет добавлен")
    ext = None
    try:
        import validation_ext as ext  # noqa: F811
    except Exception as e:
        print(f"[!] validation_ext недоступен ({type(e).__name__}: {e}); "
              "L1.15b и диагностика L3 отключены")

    def l1():
        out = list(call(V.run_L1, N=min(a.N, 64), d_rho=0.1, quick=a.quick))
        if ext is not None and not a.quick:
            out += list(call(ext.extra_l1, fine=a.fine_grid))
        return out

    def l2():
        legacy = list(call(V.run_L2))
        return list(merge_l2(legacy)) if merge_l2 else legacy

    def l3():
        kw = dict(N=a.N, d_rho=a.d_rho, quick=a.quick, fine_grid=a.fine_grid)
        if a.diagnose and ext is not None:
            return ext.diagnose_l3(**kw)
        return list(call(V.run_L3, **kw))

    plan = [("L1", l1), ("L2", l2), ("L3", l3)]
    counts, by_id, notes = {}, {}, {}

    for level, fn in plan:
        if a.only and level != a.only:
            continue
        print(f"\n[{level}] выполнение...", flush=True)
        t0 = time.perf_counter()
        try:
            checks = fn()
        except Exception as e:
            print(f"[{level}] ОШИБКА ВЫПОЛНЕНИЯ: {type(e).__name__}: {e}")
            if a.trace:
                traceback.print_exc()
            if level == "L2" and isinstance(e, NameError) and "_run_L2_legacy" in str(e):
                print("    ПРИЧИНА: validation.py содержит обёртку из старого "
                      "патча. Восстановите оригинал:\n"
                      "        cp src/validation.py.bak2 src/validation.py\n"
                      "    Новый run.py делает композицию сам — правки "
                      "validation.py не нужны.")
            if level == "L3" and not a.diagnose:
                print("    Подсказка: запустите с --diagnose --trace — будет "
                      "показан кадр сбоя и его локальные переменные.")
            counts[level] = (0, 1, 0, ["<runtime>"])
            continue
        dt = time.perf_counter() - t0
        print_checks(V, checks, level, dt)
        counts[level] = tally(checks)
        for c in checks:
            lid = fld(c, "lid", "?")
            by_id[lid] = fld(c, "passed")
            notes[lid] = fld(c, "note", "")

    print_claims(by_id, counts, notes)
    return 0 if all(v[1] == 0 for v in counts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())