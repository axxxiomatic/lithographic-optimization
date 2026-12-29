"""Генерация requirements.lock.txt из фактически установленного окружения.

Берутся имена пакетов из requirements.txt, версии — из `pip freeze`.
Сетевой доступ не нужен при передаче готового freeze:

    python tools/make_lock.py                 # pip freeze сам
    python tools/make_lock.py --freeze-file freeze.txt
    python tools/make_lock.py --out requirements.lock.txt
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(text: str) -> list:
    names = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        m = re.match(r"([A-Za-z0-9_.\-]+)", line)
        if m:
            names.append(normalize(m.group(1)))
    return names


def pins_from_freeze(freeze_text: str, wanted=None) -> dict:
    pins = {}
    for line in freeze_text.splitlines():
        line = line.strip()
        if "==" not in line:
            continue
        name, ver = line.split("==", 1)
        key = normalize(name.strip())
        if wanted is None or key in wanted:
            pins[key] = ver.strip()
    return pins


def build_lock(requirements_text: str, freeze_text: str) -> str:
    wanted = parse_requirements(requirements_text)
    pins = pins_from_freeze(freeze_text, set(wanted))
    missing = [n for n in wanted if n not in pins]
    if missing:
        raise SystemExit(f"нет пинов в окружении для: {', '.join(missing)}")
    lines = ["# Сгенерировано tools/make_lock.py из pip freeze.",
             "# Не править вручную: перегенерировать после изменения окружения."]
    lines += [f"{n}=={pins[n]}" for n in sorted(wanted)]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="requirements.lock.txt из pip freeze")
    p.add_argument("--requirements", type=Path,
                   default=ROOT / "requirements.txt")
    p.add_argument("--out", type=Path, default=ROOT / "requirements.lock.txt")
    p.add_argument("--freeze-file", type=Path, default=None,
                   help="готовый вывод pip freeze (иначе выполнить pip freeze)")
    a = p.parse_args(argv)
    if a.freeze_file:
        freeze = a.freeze_file.read_text(encoding="utf-8")
    else:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=True, capture_output=True, text=True).stdout
    lock = build_lock(a.requirements.read_text(encoding="utf-8"), freeze)
    a.out.write_text(lock, encoding="utf-8")
    print(f"записан {a.out} ({lock.count(chr(10)) - 2} пакетов)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())