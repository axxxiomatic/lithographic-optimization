"""Снимок прогона в JSON и числовые строки консоли (протокол в README)."""
from __future__ import annotations

import json
import math
from pathlib import Path

from experiment.checks import summarize

L4_ABSENT = (
    "L4 (наша производственная линия) ОТСУТСТВУЕТ: нет паспорта установки и "
    "нет собственных измерений. Синтетические данные НЕ подменяют L4."
)

KIND_CODE = {"identity": 0, "reference": 1, "convergence": 2,
             "hypothesis": 3, "observation": 4, "info": 5}
ERROR_CODE = {"ValueError": 1, "RuntimeError": 2, "KeyError": 3,
              "TypeError": 4, "IndexError": 5, "ImportError": 6}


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


def write_results(path, checks_by_level, config, versions, errors=None):
    payload = dict(
        config=config, versions=versions,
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
    code = ERROR_CODE.get(type(exc).__name__, 99)
    return f"8\t{_level_num(level)}\t0\t0\t0\t0\t{code}\t0\t0"