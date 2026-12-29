"""Реестр параметров: формула значимости, классификация, разбиение."""
import pytest

from src.process.params import (LINE_OF, REGISTRY, SCENARIOS, Kind, Param,
                                Status, explain, split)


def _by_pid(pid):
    return next(p for p in REGISTRY if p.pid == pid)


def test_significance_formula():
    p = _by_pid("4.3")   # b(St-Sf)=7.1, допуск 10 мкм
    s = p.significance(("St-Sf", "Sb-Sf", "tgA"))
    assert s["St-Sf"] == pytest.approx(0.71)
    assert s["Sb-Sf"] == pytest.approx(0.38)


def test_insignificant_param_is_B():
    # 7.2: max S = 0.5/10, 0.5/10, 0.4/5 = 0.08 < tau=0.1
    out = split("PCB", verbose=False)
    assert "7.2" in out[Status.B]


def test_dominant_param_is_A():
    out = split("PCB", verbose=False)
    assert "4.3" in out[Status.A]


def test_kind_precedence():
    p_param = Param("x", "Физика", "A", Kind.P,
                    sensitivity={"CD": 100.0})
    assert p_param.classify(("CD",)) is Status.D
    p_wild = Param("y", "Дрейф", "A", Kind.W, sensitivity={"CD": 100.0})
    assert p_wild.classify(("CD",)) is Status.E
    p_const = Param("z", "Лямбда", "A", Kind.C)
    assert p_const.classify(("CD",)) is Status.C


def test_fixed_by_is_C():
    p = Param("w", "Маршрут", "A", Kind.D, fixed_by="маршрут",
              sensitivity={"CD": 100.0})
    assert p.classify(("CD",)) is Status.C


def test_split_partitions_registry():
    for sc in SCENARIOS:
        out = split(sc, verbose=False)
        seen = [pid for v in out.values() for pid in v]
        assert len(seen) == len(set(seen))
        skipped = [p for p in REGISTRY
                   if p.line not in (LINE_OF[sc], "both")]
        assert len(seen) + len(skipped) == len(REGISTRY)


def test_unknown_scenario_raises():
    with pytest.raises(KeyError):
        split("NOPE", verbose=False)


def test_explain_returns_status(capsys):
    assert explain("4.4", "PCB") is Status.A
    txt = capsys.readouterr().out
    assert "мкм" in txt          # эффекты — в единицах отклика
    assert "C" not in txt.splitlines()[2]  # не единица параметра