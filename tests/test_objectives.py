"""Целевые функции литографии: форма, диапазоны, равный бюджет."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from methods.objectives import LithoObjectives, budgeted_compare

PITCH_PX, LINE_PX, DX = 15, 6, 12.8667


@pytest.fixture(scope="module")
def profile():
    x = np.arange(4 * PITCH_PX)
    return np.clip(0.55 + 0.45 * np.cos(2 * np.pi * x / PITCH_PX), 0.02, 1.0)


@pytest.fixture(scope="module")
def objectives(profile):
    # latitude_grid=(1.0,) — ускорение теста: f2 вырождается в индикатор OK
    return LithoObjectives(profile, DX, PITCH_PX, LINE_PX,
                           latitude_grid=(1.0,))


def test_evaluate_shape_and_ranges(objectives):
    f = np.asarray(objectives.evaluate([9.0, 0.5]), float)
    assert f.shape == (3,)
    assert f[0] >= 0.0                 # |CD_sub - номинал|, нм
    assert -1.0 <= f[1] <= 0.0         # минус доля OK по сетке доз
    assert f[2] >= 0.0                 # потеря по высоте B, %


def test_nominal_dose_beats_far_dose(objectives):
    f_best = objectives.evaluate([9.0, 0.5])[0]
    f_far = objectives.evaluate([2.0, 0.5])[0]   # глубокий недоэкспонированный край
    assert f_best <= f_far


def test_budgeted_compare_equal_evals(objectives):
    res = budgeted_compare(objectives, lo=[2.0, 0.05], hi=[30.0, 2.0],
                           budget=240, seed=0)
    assert res["nsga_evals"] == res["random_evals"] == 120
    assert np.asarray(res["nsga_front"][1]).shape[1] == 3
    assert np.asarray(res["random_front"][1]).shape[1] == 3