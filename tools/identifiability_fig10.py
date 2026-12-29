"""Идентифицируемость оцифровки кривой источника (рисунок 10 в источнике).

Сканирует o_exp при фиксированной sigma, строит RMS по шести ячейкам
таблицы и измеряет ширину резонанса — интервал o_exp, где RMS близка
к минимальной. Если ширина сравнима с погрешностью чтения рисунка,
минимум по оцифрованным точкам не локализуется: параметр по этой
оцифровке не идентифицируем.

    python tools/identifiability_fig10.py --out-png results/fig10_id.png
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.process.source_model import SIGMA_EXP, table_report  # noqa: E402


def rms_at(o_exp: float, sigma: float = SIGMA_EXP) -> float:
    rows, rms = table_report(o_exp=float(o_exp), sigma=float(sigma))
    if any(r["model"] is None for r in rows):
        return float("inf")
    return float(rms)


def scan(o_lo=55.0, o_hi=85.0, step=0.25, sigma=SIGMA_EXP) -> list:
    rows, o = [], o_lo
    while o <= o_hi + 1e-9:
        rows.append(dict(o_exp=round(o, 4), rms=rms_at(o, sigma)))
        o += step
    return rows


def resonance_width_um(rows, frac=0.10) -> tuple:
    """Ширина окрестности минимума: RMS <= min*(1+frac) вокруг argmin."""
    finite = [r for r in rows if math.isfinite(r["rms"])]
    best = min(finite, key=lambda r: r["rms"])
    thr = best["rms"] * (1.0 + frac)
    i0 = rows.index(best)
    lo = i0
    while lo > 0 and rows[lo - 1]["rms"] <= thr:
        lo -= 1
    hi = i0
    while hi < len(rows) - 1 and rows[hi + 1]["rms"] <= thr:
        hi += 1
    return rows[hi]["o_exp"] - rows[lo]["o_exp"], best


def verdict(width_um: float, reading_error_um: float) -> bool:
    """Идентифицируем минимум, только если его ширина уверенно шире
    погрешности чтения (критерий: ширина не менее 4x погрешности)."""
    return width_um >= 4.0 * reading_error_um


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Идентифицируемость o_exp по оцифровке рисунка источника")
    p.add_argument("--sigma", type=float, default=SIGMA_EXP)
    p.add_argument("--reading-error-um", type=float, default=0.25,
                   help="полуширина погрешности чтения рисунка, мкм")
    p.add_argument("--o-lo", type=float, default=55.0)
    p.add_argument("--o-hi", type=float, default=85.0)
    p.add_argument("--step", type=float, default=0.25)
    p.add_argument("--out-png", type=Path, default=None)
    a = p.parse_args(argv)

    rows = scan(a.o_lo, a.o_hi, a.step, a.sigma)
    width, best = resonance_width_um(rows)
    identifiable = verdict(width, a.reading_error_um)
    print(f"sigma={a.sigma:.1f} мкм; скан o_exp [{a.o_lo}, {a.o_hi}] "
          f"шаг {a.step} мкм")
    print(f"минимум RMS={best['rms']:.2f} мкм при o_exp={best['o_exp']:.2f} мкм")
    print(f"ширина резонанса (RMS в пределах +10 % от минимума): "
          f"{width:.2f} мкм")
    print(f"погрешность чтения рисунка: +- {a.reading_error_um:.2f} мкм")
    print("вердикт: o_exp ИДЕНТИФИЦИРУЕМ по оцифровке" if identifiable else
          "вердикт: o_exp НЕ идентифицируем по оцифровке — ширина "
          "резонанса сравнима с погрешностью чтения; вывод опирается "
          "на текст источника (подпись рисунка), а не на оцифровку")

    if a.out_png:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib недоступен: PNG пропущен", file=sys.stderr)
            return 0
        xs = [r["o_exp"] for r in rows]
        ys = [r["rms"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(xs, ys, marker="o", ms=3)
        ax.axvline(best["o_exp"], color="r", lw=1,
                   label=f"min {best['rms']:.1f} мкм")
        ax.axhline(best["rms"] * 1.10, color="r", lw=1, ls="--",
                   label="+10 % от минимума")
        ax.set_xlabel("o_exp, мкм")
        ax.set_ylabel("RMS по 6 ячейкам, мкм")
        ax.set_title("Идентифицируемость o_exp по таблице источника")
        ax.legend()
        fig.tight_layout()
        a.out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out_png, dpi=150)
        print(f"PNG: {a.out_png}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())