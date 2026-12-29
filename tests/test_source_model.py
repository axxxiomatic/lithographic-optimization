"""Регрессия на верифицированные значения первоисточника."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from process import source_model as S


def test_theta_matches_source():
    assert S.THETA["vertical"] == (-5497.0, 13.0, -1.0)
    assert S.THETA["diagonal"] == (-9957.0, -7.0, -33.0)
    assert S.THETA["horizontal"] == (-9341.0, -14.0, -38.0)


def test_piecewise_threshold():
    assert S.delta_pm(400.0) == pytest.approx(-5497.0 / 400.0 + 13.0)
    assert S.delta_pm(400.01) == pytest.approx(-1.0)


def test_no_double_counting():
    """delta_exp не содержит аддитивной пилы."""
    for w in (176.0, 300.0, 476.0, 540.0):
        assert S.delta_exp(w) == pytest.approx(S.delta_pm(w) + S.O_EXP)


def test_bimodal_moments():
    mu, sd, vb = S.bimodal_moments()
    assert mu == pytest.approx(161.667, abs=0.01)
    assert sd == pytest.approx(14.75, abs=0.01)
    assert vb == pytest.approx(117.56, abs=0.05)
    assert sd == pytest.approx(math.sqrt(S.UNIMODAL_APPROX["var"]), abs=0.5)


def test_mode_spacing_is_pixel():
    ms = S.mode_spacing()
    assert ms["spacing"] == pytest.approx(23.0)
    assert ms["rel_dev"] < 0.10          # 8.6 %


@pytest.mark.parametrize("cls,ref", [(3, 190.0), (1, 130.0)])
def test_compensated(cls, ref):
    assert abs(S.min_width(cls=cls, compensated=True) - ref) < 8.0


def test_source_table_not_reproduced():
    rows, rms = S.table_report()
    assert len(rows) == 6
    assert rms == pytest.approx(39.2, abs=0.3)
    vert3 = next(r for r in rows if r["orientation"] == "vertical" and r["cls"] == 3)
    assert vert3["model"] == pytest.approx(489.5, abs=0.5)


def test_no_parameter_set_closes_all_cells():
    assert min(r["rms"] for r in S.identify()) > 30.0


def test_o75_fixes_vertical_but_breaks_rest():
    assert S.min_width(cls=3, o_exp=75.0) == pytest.approx(539.5, abs=0.5)
    _, rms = S.table_report(o_exp=75.0)
    assert rms > 80.0