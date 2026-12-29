"""Визуализация результатов эксперимента (PNG, backend Agg, без дисплея).
Вход: checks_by_level в памяти (run_v2 --viz) или JSON-снимок
(tools/visualize.py, visualize_json)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTCOME_CODE = {"NO_OPEN": 0, "OK": 1, "MERGED": 2}


def _as_checks(checks_by_level):
    out = {}
    for lvl, cs in (checks_by_level or {}).items():
        conv = []
        for c in cs:
            if isinstance(c, dict):
                conv.append(SimpleNamespace(
                    lid=c.get("lid"), value=c.get("value"), passed=c.get("passed"),
                    kind=c.get("kind"), reference=c.get("reference"), tol=c.get("tol")))
            else:
                conv.append(c)
        out[str(lvl)] = conv
    return out


def _by_id(checks_by_level):
    return {c.lid: c.value for cs in checks_by_level.values() for c in cs}


def _level_key(lvl):
    s = str(lvl)
    return int(s[1:]) if s[:1] in ("L", "l") and s[1:].isdigit() else 999


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def plot_level_counts(checks_by_level, out_path):
    levels = sorted(checks_by_level, key=_level_key)
    counts = []
    for lvl in levels:
        cs = checks_by_level[lvl]
        counts.append([sum(1 for c in cs if c.passed is True),
                       sum(1 for c in cs if c.passed is False),
                       sum(1 for c in cs if c.passed is None)])
    counts = np.array(counts, float)
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, lab in enumerate(("pass", "fail", "info")):
        ax.bar(x + (j - 1) * 0.25, counts[:, j], width=0.25, label=lab)
    ax.set_xticks(x, levels)
    ax.set_ylabel("count")
    ax.legend()
    ax.set_title("checks per level")
    return _save(fig, out_path)


def plot_tolerance_margins(checks_by_level, out_path):
    vals = []
    for cs in checks_by_level.values():
        for c in cs:
            if c.passed is None:
                continue
            if _is_num(c.value) and _is_num(c.reference) and _is_num(c.tol) and c.tol > 0:
                vals.append((float(c.tol) - abs(float(c.value) - float(c.reference))) / float(c.tol))
    if not vals:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.scatter(np.arange(len(vals)), vals, s=18)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("hard check index")
    ax.set_ylabel("(tol - |value-ref|) / tol")
    ax.set_title("tolerance margin")
    return _save(fig, out_path)


def plot_imax_convergence(by_id, out_path):
    v = by_id.get("L1.15d")
    if not isinstance(v, dict):
        return None
    vals = v.get("vals")
    if not isinstance(vals, list) or len(vals) < 2 or not all(_is_num(x) for x in vals):
        return None
    vals = np.array([float(x) for x in vals])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(vals)), vals, "o-")
    ax.set_xlabel("level index")
    ax.set_ylabel("I_max")
    ax.set_title("image maximum vs level")
    if len(vals) >= 3:
        inc = np.abs(np.diff(vals))
        ax2 = ax.twinx()
        ax2.plot(range(1, len(vals)), inc, "s--", color="tab:red")
        ax2.set_yscale("log")
        ax2.set_ylabel("|increment|", color="tab:red")
    return _save(fig, out_path)


def plot_dose_convergence(by_id, out_path):
    v = by_id.get("L3.0d")
    if not isinstance(v, list) or len(v) < 2:
        return None
    pts = [(float(d["dx"]), float(d["dose"])) for d in v
           if isinstance(d, dict) and _is_num(d.get("dx")) and _is_num(d.get("dose"))]
    if len(pts) < 2:
        return None
    pts.sort(reverse=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-")
    ax.set_xscale("log")
    lim = by_id.get("L3.0f")
    if _is_num(lim):
        ax.axhline(float(lim), color="tab:red", linestyle="--", label="richardson limit")
        ax.legend()
    ax.set_xlabel("dx, nm")
    ax.set_ylabel("dose, mJ/cm2")
    ax.set_title("anchor dose vs level")
    return _save(fig, out_path)


def plot_window_map(by_id, out_path, check_id="L3.13a"):
    v = by_id.get(check_id)
    if not isinstance(v, dict) or not v:
        return None
    rows = list(v.items())
    try:
        mat = np.array([[OUTCOME_CODE.get(str(o), -1) for o in row] for _k, row in rows], float)
    except TypeError:
        return None
    if mat.ndim != 2 or mat.size == 0:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=2)
    ax.set_yticks(range(len(rows)), [str(k) for k, _r in rows])
    ax.set_xlabel("time index")
    ax.set_ylabel("preset label")
    ax.set_title(f"process window outcomes ({check_id})")
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cb.ax.set_yticklabels(["NO_OPEN", "OK", "MERGED"])
    return _save(fig, out_path)


def visualize_all(checks_by_level, out_dir):
    cb = _as_checks(checks_by_level)
    by_id = _by_id(cb)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_level_counts(cb, out / "level_counts.png")]
    for fn, name, args in (
            (plot_tolerance_margins, "tolerance_margins.png", (cb,)),
            (plot_imax_convergence, "imax_convergence.png", (by_id,)),
            (plot_dose_convergence, "dose_convergence.png", (by_id,)),
            (plot_window_map, "window_map_a.png", (by_id,)),
    ):
        p = fn(*args, out / name)
        if p:
            paths.append(p)
    p = plot_window_map(by_id, out / "window_map_b.png", "L3.13b")
    if p:
        paths.append(p)
    return paths


def visualize_json(json_path, out_dir):
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    levels = {lvl: data.get("levels", {}).get(lvl, {}).get("checks", [])
              for lvl in data.get("levels", {})}
    return visualize_all(levels, out_dir)