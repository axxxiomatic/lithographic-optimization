#!/usr/bin/env python3
"""Исправляет обвязку L2: переименовывает исходную run_L2 в _run_L2_legacy.

Устойчив к аннотациям возврата (`-> list:`), пробелам и порядку определений.
Запуск из корня: python tools/fix_l2_rename.py
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "src" / "validation.py"

WRAPPER = '''

def run_L2():
    """L2: прежние источники + блок Коробкова по верифицированному первоисточнику."""
    from validation_l2 import merge
    return merge(_run_L2_legacy())
'''


def blocks(text: str):
    """(start, end, name, body) для всех def верхнего уровня."""
    heads = list(re.finditer(r"^def\s+(\w+)\s*\(", text, re.M))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        yield m.start(), end, m.group(1), text[m.start():end]


def main() -> int:
    t = P.read_text(encoding="utf-8")

    if re.search(r"^def\s+_run_L2_legacy\s*\(", t, re.M):
        print("уже исправлено: _run_L2_legacy присутствует")
        return 0

    shutil.copy2(P, P.with_suffix(".py.bak2"))
    print(f"резервная копия: {P.name}.bak2")

    target = None
    for s, e, name, body in blocks(t):
        if name == "run_L2":
            is_wrapper = "validation_l2" in body
            print(f"  def run_L2 на строке {t[:s].count(chr(10)) + 1}, "
                  f"обёртка={is_wrapper}")
            if not is_wrapper and target is None:
                target = (s, e, body)

    if target is None:
        sys.exit("ОШИБКА: исходная def run_L2 не найдена — правьте вручную")

    s, e, body = target
    new_body = re.sub(r"^def\s+run_L2\s*\(", "def _run_L2_legacy(",
                      body, count=1, flags=re.M)
    t = t[:s] + new_body + t[e:]

    # убрать все дубликаты-обёртки, оставить ровно одну в конце файла
    for s2, e2, name, body2 in sorted(blocks(t), reverse=True):
        if name == "run_L2" and "validation_l2" in body2:
            t = t[:s2] + t[e2:]

    P.write_text(t.rstrip() + "\n" + WRAPPER, encoding="utf-8")
    print("готово: _run_L2_legacy + одна обёртка run_L2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())