#!/usr/bin/env python3
"""Применяет правку двойного счёта к stand.py и validation.py.

Запуск из корня проекта:  python tools/apply_source_fix.py
Создаёт .bak-копии. Идемпотентен: повторный запуск ничего не ломает.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

NEW_STAND_FUNCS = '''def delta_exp(w, o="vertical", ripple=False):
    """delta_exp = delta_pm + o_exp (Коробков, стр. 30).

    delta_pm измерена на фотошаблоне и УЖЕ содержит растеризацию.
    Прежняя ветвь A добавляла raster_bias поверх — двойной счёт; отозвана.
    """
    if ripple:
        warnings.warn(
            "ripple=True отозван: двойной счёт растеризации "
            "(delta_pm уже измерена на фотошаблоне). Игнорируется.",
            DeprecationWarning, stacklevel=2)
    return delta_pm(w, o) + O_EXP


def min_width_robust(o="vertical", cls=3, target=0.97, **kw):
    """Минимальная воспроизводимая ширина по модели первоисточника.

    Ветвь A («пила + последний переход», дававшая 540.5) удалена.
    """
    from source_model import min_width
    return min_width(o=o, cls=cls, target=target, **kw)
'''

L2_WRAPPER = '''

def run_L2():
    """L2: прежние источники + блок Коробкова по верифицированному первоисточнику."""
    from validation_l2 import merge
    return merge(_run_L2_legacy())
'''


def backup(p: Path) -> None:
    b = p.with_suffix(p.suffix + ".bak")
    if not b.exists():
        shutil.copy2(p, b)
        print(f"  резервная копия: {b.name}")


def replace_func(text: str, name: str, new: str) -> tuple[str, bool]:
    """Вырезает функцию верхнего уровня по имени, вставляет new на её место."""
    pat = re.compile(rf"^def {name}\(.*?(?=^\S|\Z)", re.M | re.S)
    m = pat.search(text)
    if not m:
        return text, False
    return text[:m.start()] + new + "\n\n" + text[m.end():], True


def patch_stand() -> None:
    p = SRC / "stand.py"
    t = p.read_text(encoding="utf-8")
    if "from source_model import delta_pm" in t:
        print("stand.py: уже пропатчен")
        return
    backup(p)
    t, ok1 = replace_func(t, "delta_exp", NEW_STAND_FUNCS)
    t, ok2 = replace_func(t, "min_width_robust", "")
    if not ok1:
        sys.exit("ОШИБКА: не найдена def delta_exp в stand.py — правьте вручную")
    if not ok2:
        print("  ВНИМАНИЕ: min_width_robust не найдена — добавьте её вручную")
    if "import warnings" not in t:
        t = "import warnings\n" + t
    lines = t.split("\n")
    last = max(i for i, l in enumerate(lines)
               if l.startswith(("import ", "from ")) and "source_model" not in l)
    lines.insert(last + 1, "from source_model import delta_pm, O_EXP")
    p.write_text("\n".join(lines), encoding="utf-8")
    print("stand.py: OK")


def patch_validation() -> None:
    p = SRC / "validation.py"
    t = p.read_text(encoding="utf-8")
    if "_run_L2_legacy" in t:
        print("validation.py: уже пропатчен")
        return
    if "def run_L2():" not in t:
        sys.exit("ОШИБКА: не найдена def run_L2() — правьте вручную")
    backup(p)
    t = t.replace("def run_L2():", "def _run_L2_legacy():", 1)
    t = t.rstrip() + "\n" + L2_WRAPPER
    p.write_text(t, encoding="utf-8")
    print("validation.py: OK")


def main() -> int:
    for f in ("source_model.py", "validation_l2.py"):
        if not (SRC / f).exists():
            sys.exit(f"ОШИБКА: сначала сохраните src/{f}")
    patch_stand()
    patch_validation()
    print("\nГотово. Проверка:")
    print("  python src/source_model.py")
    print("  python -m pytest -q tests/test_source_model.py")
    print("  python run.py --quick --trace")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())