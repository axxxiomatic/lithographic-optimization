"""Целевые функции литографии: размерность, диапазоны, равный бюджет."""
import numpy as np
import pytest

from src.methods.objectives import LithoObjectives, budgeted_compare

PITCH_PX, LINE_PX, DX = 15, 6, 12.8667


@pytest.fixture(scope="module")
def profile():
    x = np.arange(10 * PITCH_PX)
    return np.clip(0.55 + 0.45 * np.cos(2 * np.pi * x / PITCH_PX), 0.02, 1.0)


@pytest.fixture(scope="module")
def objectives(profile):
    return LithoObjectives(profile, dx_nm=DX, pitch_px=PITCH_PX,
                           line_px=LINE_PX, doses=(6.0, 9.0, 12.0, 16.0))


def _eval(obj, dose):
    try:
        return np.asarray(obj.evaluate(dose), float)
    except TypeError:
        return np.asarray(obj.evaluate([dose]), float)


def test_evaluate_shape_and_ranges(objectives):
    f = _eval(objectives, 9.0)
    assert f.shape == (3,)
    assert f[0] >= 0.0                     # |CD_sub - номинал|, нм
    assert -1.0 <= f[1] <= 0.0             # минус доля OK по сетке доз
    assert f[2] >= 0.0                     # потеря по высоте B, %


def test_nominal_dose_beats_far_dose(objectives):
    f_best = _eval(objectives, 9.0)[0]
    f_far = _eval(objectives, 30.0)[0]
    assert f_best <= f_far


def test_budgeted_compare_equal_evals(objectives):
    try:
        res = budgeted_compare(objectives, lo=np.array([2.0]),
                               hi=np.array([30.0]),
                               n_pop=10, n_gen=4, seed=0)
    except TypeError:
        res = budgeted_compare(objectives.evaluate, lo=np.array([2.0]),
                               hi=np.array([30.0]),
                               n_pop=10, n_gen=4, seed=0)
    ns = res["nsga2"]
    rd = res["random"]
    assert ns["n_evals"] == rd["n_evals"]
    assert np.asarray(ns["F"]).shape[1] == 3
    assert np.asarray(rd["F"]).shape[1] == 3