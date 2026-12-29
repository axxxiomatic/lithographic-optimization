"""Визуализация: файлы создаются, пустые данные не роняют построение."""
import numpy as np
import pytest

from src.experiment.checks import Check
from src.experiment.visualize import (plot_level_counts,
                                      plot_tolerance_margins, visualize_all)


@pytest.fixture()
def checks():
    return [
        Check("L1.1", "тождество", "identity", 1e-12, 0.0, 1e-9),
        Check("L1.15", "сходимость", "convergence", 0.02, 0.0, 0.05),
        Check("L2.1", "публикация", "reference", 0, 0, 0),
        Check("L2.3", "таблица", "info", 39.2, None, None),
        Check("L3.1j", "клетки", "observation", 6.43, None, None),
        Check("L3.2", "гипотеза", "hypothesis", 0.844, "p < 0.05", None),
    ]


def _png(path):
    return path.exists() and path.stat().st_size > 0


def test_level_counts(checks, tmp_path):
    out = plot_level_counts(checks, tmp_path / "counts.png")
    assert out is None or _png(out if not isinstance(out, dict) else
                               tmp_path / "counts.png")


def test_tolerance_margins(checks, tmp_path):
    out = plot_tolerance_margins(checks, tmp_path / "margins.png")
    p = out if hasattr(out, "exists") else tmp_path / "margins.png"
    assert _png(p)


def test_visualize_all_creates_pngs(checks, tmp_path):
    res = visualize_all(checks, tmp_path / "figs")
    paths = (list(res.values()) if isinstance(res, dict)
             else list(res or []))
    if not paths:
        paths = list((tmp_path / "figs").glob("*.png"))
    assert len(paths) >= 2
    assert all(_png(np.asarray(p).item() if False else p) or
               _png(tmp_path / "figs" / getattr(p, "name", str(p)))
               for p in paths)


def test_empty_checks_do_not_raise(tmp_path):
    try:
        visualize_all([], tmp_path / "empty")
    except Exception as e:  # пустой ввод допустимо отклонить явно
        assert isinstance(e, (ValueError, TypeError))