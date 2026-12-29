"""Построение графиков по JSON-снапшоту прогона.

Использование:
    python tools/visualize.py results/run_v2.json --out results/figs
    python tools/visualize.py results/run_v2.json --out results/figs --keep-raw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment.visualize import visualize_json  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Графики по JSON-снапшоту прогона")
    p.add_argument("snapshot", type=Path, help="JSON-файл снапшота прогона")
    p.add_argument("--out", type=Path, default=Path("results/figs"))
    a = p.parse_args(argv)
    with open(a.snapshot, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    created = visualize_json(snapshot, a.out)
    items = created.items() if isinstance(created, dict) else \
        ((str(i), v) for i, v in enumerate(created or []))
    n = 0
    for name, path in items:
        print(f"{name}\t{path}")
        n += 1
    print(f"создано графиков: {n}", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())