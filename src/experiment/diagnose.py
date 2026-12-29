"""Диагностика сбоя L3: кадр, строка, локальные переменные.

Диагностика — инструмент оператора, а не часть числового протокола:
отчёт печатается в stderr, вызывающему коду возвращается словарь.
Исключение по умолчанию НЕ пробрасывается; reraise=True сохраняет
прежнее поведение для отладки под отладчиком.
"""
from __future__ import annotations

import inspect
import sys
import traceback

__all__ = ["diagnose_l3", "brief_value", "format_report"]


def _call(fn, **kw):
    """Вызов с фильтрацией аргументов по сигнатуре вызываемой функции."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD
           for p in params.values()):
        return fn(**kw)
    return fn(**{k: v for k, v in kw.items() if k in params})


def brief_value(v, limit=160):
    """Короткое описание значения, включая shape/dtype для массивов."""
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            head = np.array2string(v.ravel()[:6], precision=4,
                                   separator=",")
            tail = "…" if v.size > 6 else ""
            return (f"ndarray shape={v.shape} dtype={v.dtype} "
                    f"head={head}{tail}")
    except Exception:
        pass
    shape = getattr(v, "shape", None)
    dtype = getattr(getattr(v, "dtype", None), "__name__", None)
    if shape is not None and dtype is not None and not callable(v):
        try:
            head = str(v.detach().cpu().numpy().ravel()[:6])
            return f"{type(v).__name__} shape={shape} dtype={dtype} head={head}"
        except Exception:
            pass
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__} len={len(v)} head={str(v[:6])[:limit]}"
    if isinstance(v, dict):
        return f"dict keys={list(v)[:8]}"
    if callable(v):
        return f"callable {getattr(v, '__name__', '?')}"
    return str(v)[:limit]


_brief = brief_value   # совместимость со старым именем


def format_report(info: dict) -> str:
    if info.get("ok"):
        return f"L3 выполнена: {len(info.get('checks') or [])} проверок"
    lines = ["!" * 78,
             f"ДИАГНОСТИКА L3: {info.get('error_type')}: {info.get('message')}",
             "!" * 78,
             info.get("traceback_text", ""),
             "",
             "  КАДР СБОЯ:",
             f"    файл   : {info.get('file')}",
             f"    строка : {info.get('line')}",
             f"    функция: {info.get('function')}",
             "    локальные переменные:"]
    for k, v in sorted((info.get("locals") or {}).items()):
        lines.append(f"      {k:<22} = {v}")
    lines.append("")
    lines.append("  Подсказка: 'only integer scalar arrays can be converted "
                 "to a scalar index' означает индексирование массива "
                 "нецелым индексом. Ищите выше переменную с dtype float, "
                 "используемую как индекс (round()/int() либо .astype(int)).")
    return "\n".join(lines)


def diagnose_l3(N=512, d_rho=0.05, quick=False, fine_grid=False,
                reraise=False) -> dict:
    """Прогон L3 с локализацией сбоя.

    Успех: {"ok": True, "checks": [...], "error": None}.
    Сбой: {"ok": False, "checks": [], "error_type", "message", "file",
    "line", "function", "locals", "traceback_text"}; отчёт уходит в stderr.
    """
    from src.experiment.l3 import run_L3
    try:
        checks = list(_call(run_L3, N=N, d_rho=d_rho,
                            quick=quick, fine_grid=fine_grid))
        return {"ok": True, "checks": checks, "error": None}
    except Exception:
        et, ev, tb = sys.exc_info()
        last = tb
        while last is not None and last.tb_next is not None:
            last = last.tb_next
        fr = last.tb_frame if last is not None else None
        info = {
            "ok": False,
            "checks": [],
            "error_type": et.__name__ if et else "None",
            "message": str(ev),
            "file": fr.f_code.co_filename if fr else None,
            "line": last.tb_lineno if last is not None else None,
            "function": fr.f_code.co_name if fr else None,
            "locals": ({k: _brief(v) for k, v in fr.f_locals.items()
                        if not k.startswith("__")}
                       if fr else {}),
            "traceback_text": "".join(
                traceback.format_exception(et, ev, tb)),
        }
        print(format_report(info), file=sys.stderr)
        if reraise:
            raise
        return info


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Диагностика L3 с локализацией кадра сбоя")
    p.add_argument("--N", type=int, default=512)
    p.add_argument("--d-rho", type=float, default=0.05)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--fine-grid", action="store_true")
    p.add_argument("--reraise", action="store_true",
                   help="пробросить исключение после отчёта")
    a = p.parse_args(argv)
    info = diagnose_l3(N=a.N, d_rho=a.d_rho, quick=a.quick,
                       fine_grid=a.fine_grid, reraise=a.reraise)
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())