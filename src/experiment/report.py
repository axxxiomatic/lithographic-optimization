"""Снимок прогона в JSON, числовые строки консоли и научный лог.

Консоль: TAB-матрица остаётся машинно-читаемой; поясняющие и
интерпретирующие строки начинаются с '#'. Текст интерпретации строится из
значений Check (value/reference/tol/passed/note), а не из литералов.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from experiment.checks import summarize

L4_ABSENT = (
    "L4 (наша производственная линия) ОТСУТСТВУЕТ: нет паспорта установки и "
    "нет собственных измерений. Синтетические данные НЕ подменяют L4. "
    "Все утверждения о привязке к нашему процессу заблокированы."
)

KIND_CODE = {"identity": 0, "reference": 1, "convergence": 2,
             "hypothesis": 3, "observation": 4, "info": 5}
LEVEL_TITLES = {
    1: "L1 — аналитические тождества и замкнутые эталоны",
    2: "L2 — воспроизведение опубликованных агрегатов (чужие данные)",
    3: "L3 — самосогласованность, сходимость, робастность на интервалах",
}
# Код выбирается по MRO типа исключения: подклассы (например
# ModuleNotFoundError) получают код своего базового класса.
_ERROR_BY_TYPE = [(ValueError, 1), (RuntimeError, 2), (KeyError, 3),
                  (TypeError, 4), (IndexError, 5), (ImportError, 6),
                  (NameError, 7), (AttributeError, 8), (AssertionError, 9)]


def error_code(exc) -> int:
    for cls in type(exc).__mro__:
        for base, code in _ERROR_BY_TYPE:
            if cls is base:
                return code
    return 99


def error_type_name(exc) -> str:
    for cls in type(exc).__mro__:
        for base, _code in _ERROR_BY_TYPE:
            if cls is base:
                return cls.__name__
    return type(exc).__name__


def header_lines() -> list:
    return [
        "# lithographic-optimization: эксперимент L1-L3, числовая матрица + научный лог",
        "# столбцы TAB-матрицы: row_type, level, check_seq, leaf_seq, kind, passed, value, reference, tol",
        "# row_type: 0=проверка (лист), 7=число файлов визуализации, 8=ошибка уровня, 9=сводка уровня",
        "# level: 1=L1 тождества, 2=L2 опубликованные данные, 3=L3 самосогласованность",
        "# kind: 0=identity, 1=reference, 2=convergence, 3=hypothesis, 4=observation, 5=info",
        "# passed: 1=PASS, 0=FAIL, -1=без вердикта (info/observation/hypothesis)",
        "# коды ошибок уровня: 1=ValueError, 2=RuntimeError, 3=KeyError, 4=TypeError, "
        "5=IndexError, 6=ImportError, 7=NameError, 8=AttributeError, 9=AssertionError, 99=прочее",
        "# ниже после каждого уровня — интерпретация, вычисленная из значений проверок",
    ]


def error_lines(level, exc) -> list:
    return [
        f"# ERROR {level}: code={error_code(exc)} ({error_type_name(exc)}): "
        f"{type(exc).__name__}: {exc}",
        f"# Уровень {level} не выполнен: научных выводов по нему нет. "
        "Полный traceback — в JSON-снапшоте (--out), локализацияframe — "
        "python -m experiment.diagnose",
    ]


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return _jsonable(x.item())
        except Exception:
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def write_results(path, checks_by_level, config, versions, errors=None,
                  log=None):
    payload = dict(
        config=config, versions=versions, log=list(log or []),
        errors={str(k): _jsonable(v) for k, v in (errors or {}).items()},
        levels={lvl: dict(counts=list(summarize(cs)),
                          checks=[c.to_dict() for c in cs])
                for lvl, cs in checks_by_level.items()})
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=1),
                 encoding="utf-8")
    return p


def _fmt(v) -> str:
    f = float(v)
    if f == float("inf"):
        return "1e300"
    if f == float("-inf"):
        return "-1e300"
    return f"{f:.10g}"


def _fmt_opt(v) -> str:
    return _fmt(v) if _is_num(v) else ""


def _leaves(value, path=""):
    if _is_num(value):
        if isinstance(value, float) and math.isnan(value):
            return
        yield path, float(value)
    elif isinstance(value, dict):
        for k in sorted(value, key=str):
            yield from _leaves(value[k], f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _leaves(v, f"{path}[{i}]")


def _level_num(level) -> int:
    s = str(level)
    return int(s[1:]) if s[:1] in ("L", "l") and s[1:].isdigit() else 0


def check_rows(level, checks):
    ln = _level_num(level)
    for seq, c in enumerate(checks, start=1):
        kind_code = KIND_CODE.get(getattr(c.kind, "value", str(c.kind)), 5)
        passed_code = 1 if c.passed is True else (0 if c.passed is False else -1)
        head = f"0\t{ln}\t{seq}"
        leaves = list(_leaves(c.value))
        if not leaves:
            yield (f"{head}\t0\t{kind_code}\t{passed_code}"
                   f"\t\t{_fmt_opt(c.reference)}\t{_fmt_opt(c.tol)}")
        for leaf_seq, (_path, v) in enumerate(leaves):
            yield (f"{head}\t{leaf_seq}\t{kind_code}\t{passed_code}\t{_fmt(v)}"
                   f"\t{_fmt_opt(c.reference)}\t{_fmt_opt(c.tol)}")


def summary_row(level, counts):
    n_pass, n_fail, n_info = counts[:3]
    return f"9\t{_level_num(level)}\t0\t0\t0\t0\t{n_pass}\t{n_fail}\t{n_info}"


def error_row(level, exc):
    return f"8\t{_level_num(level)}\t0\t0\t0\t0\t{error_code(exc)}\t0\t0"


# --------------------------------------------------------------------------- #
#  Научный лог интерпретации (строится только из значений Check)
# --------------------------------------------------------------------------- #
def _fmt_value(v, limit=160) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf (заблокировано)"
        return f"{v:.6g}"
    if isinstance(v, (dict, list, tuple)):
        s = json.dumps(_jsonable(v), ensure_ascii=False)
        return s if len(s) <= limit else s[:limit - 1] + "…"
    s = str(v)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _mark(c) -> str:
    return "PASS" if c.passed is True else ("FAIL" if c.passed is False else "INFO")


def _one_line(s, limit=240) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= limit else s[:limit - 1] + "…"


def check_line(c) -> str:
    kind = getattr(c.kind, "value", str(c.kind))
    line = f"# {c.lid} [{_mark(c)}] {c.name} ({kind}): value={_fmt_value(c.value)}"
    if _is_num(c.reference):
        line += f", reference={_fmt_value(c.reference)}"
    if _is_num(c.tol):
        line += f", tol={_fmt_value(c.tol)}"
    note = _one_line(getattr(c, "note", ""))
    if note:
        line += f" — {note}"
    return line


def interpret_level(level, checks) -> list:
    n = _level_num(level)
    lines = [f"# --- {LEVEL_TITLES.get(n, str(level))} ---"]
    lines += [check_line(c) for c in checks]
    p, f, i, failed = summarize(checks)
    tail = (f"; провалены жёсткие проверки: {', '.join(failed)}" if failed
            else "; провалов жёстких проверок нет")
    lines.append(f"# Итого {level}: PASS {p}, FAIL {f}, INFO {i}{tail}")
    return lines


def _by_id(checks_by_level) -> dict:
    return {c.lid: c for cs in checks_by_level.values() for c in cs}


def final_lines(checks_by_level, errors, counts) -> list:
    lines = ["# === ИТОГ ==="]
    for lvl in ("L1", "L2", "L3"):
        if lvl in (errors or {}):
            e = errors[lvl]
            lines.append(f"# {lvl}: НЕ ВЫПОЛНЕН — {type(e).__name__}: {e} "
                         f"(код {error_code(e)}); выводов нет")
        elif lvl in (counts or {}):
            p, f, i = counts[lvl][:3]
            lines.append(f"# {lvl}: PASS {p}, FAIL {f}, INFO {i}")
    by = _by_id(checks_by_level)

    def val(lid):
        c = by.get(lid)
        return c.value if c is not None else None

    def fin(x):
        return isinstance(x, (int, float)) and math.isfinite(float(x))

    v = val("L1.15")
    if fin(v):
        c = by["L1.15"]
        lines.append(f"# L1.15: относительное изменение изображения при "
                     f"измельчении сетки = {float(v):.4g} (допуск {c.tol}) — "
                     f"{'в пределах допуска' if c.passed else 'выше допуска'}")
    v = val("L1.15c")
    if v is not None:
        lines.append(f"# L1.15c: порядок сходимости I_max по трём уровням "
                     f"{'не ниже 0.7' if v else 'ниже 0.7'}")
    v = val("L2.1")
    if fin(v):
        lines.append(f"# L2.1: значимых расхождений с опубликованными "
                     f"коэффициентами Константинова: {int(v)} "
                     "(с учётом округления публикации)")
    v = val("L2.3")
    if fin(v):
        lines.append(f"# L2.3: RMS буквальной модели источника по его "
                     f"собственной таблице = {float(v):.1f} мкм; расхождение "
                     "локализовано в источнике, не в реализации")
    v = val("L3.0b")
    if isinstance(v, dict) and "dose" in v:
        lines.append(f"# L3.0b: якорная доза скалярной модели = {v['dose']} "
                     f"мДж/см2 (номинал {v.get('nominal')} нм, ошибка "
                     f"{v.get('abs_err')} нм)")
    v = val("L3.1")
    if isinstance(v, float) and math.isinf(v):
        lines.append("# L3.1: ЗАБЛОКИРОВАНО — воздушное изображение не "
                     "сошлось, сходимость ширины не утверждается")
    elif fin(v):
        c = by["L3.1"]
        lines.append(f"# L3.1: изменение субклеточного CD между сетками при "
                     f"фиксированной дозе = {float(v):.3f} нм (допуск {c.tol}) — "
                     f"{'PASS' if c.passed else 'FAIL'}")
    v = val("L3.1k")
    if isinstance(v, float) and math.isnan(v):
        lines.append("# L3.1k: порядок сходимости по двум сеткам не определён "
                     "— нужен --fine-grid (третий уровень)")
    v = val("L3.2")
    if fin(v):
        lines.append(f"# L3.2: гипотеза kernsym, p={float(v):.3f} — "
                     f"{'подтверждена на уровне 0.05' if float(v) < 0.05 else 'НЕ подтверждена на уровне 0.05'}")
    for lid, c in sorted(by.items()):
        if (lid.startswith("L3.9d") or lid.startswith("L3.9e")) \
                and isinstance(c.value, dict) and "holm_significant" in c.value:
            lines.append(f"# {lid}: минимум VT5 отделён от второго по Холму: "
                         f"{bool(c.value['holm_significant'])} "
                         f"(p_holm={c.value.get('p_holm')})")
    failed = [c.lid for cs in checks_by_level.values() for c in cs
              if c.passed is False]
    lines.append("# Жёсткие провалы: " + (", ".join(failed) if failed else "нет"))
    lines.append(f"# {L4_ABSENT}")
    return lines