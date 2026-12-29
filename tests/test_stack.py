"""Многослойная среда: Френель, интенсивность в слое, стоячая волна."""
import numpy as np
import pytest

from src.process.stack import (Layer, intensity_in_layer, reflectance,
                               standing_contrast)

LAM = 193.0


def _layer(n, d):
    try:
        return Layer(n=n, d_nm=d)
    except TypeError:
        return Layer(n, d)


def test_no_interface_no_reflection():
    r = reflectance([], LAM)
    assert r == pytest.approx(0.0, abs=1e-12)


def test_single_interface_fresnel_normal():
    # Граница вакуум / стекло n=1.5 на полубесконечной подложке
    stack = [_layer(1.5, 1e9)]
    expected = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2   # 0.04
    assert reflectance(stack, LAM) == pytest.approx(expected, rel=0.05)


def test_matched_layers_no_standing_wave():
    stack = [_layer(1.46, 120.0), _layer(1.46, 80.0)]
    c = standing_contrast(stack, LAM, layer_index=0)
    assert c[0] if isinstance(c, tuple) else c < 0.05 \
        if isinstance(c, tuple) else c < 0.05


def test_reflective_substrate_standing_wave():
    stack = [_layer(1.46, 185.0), _layer(3.5 + 0.1j, 1e9)]
    c = standing_contrast(stack, LAM, layer_index=0)
    value = c[0] if isinstance(c, (tuple, list)) else c
    assert value > 0.2


def test_intensity_bounds_in_layer():
    stack = [_layer(1.46, 185.0), _layer(3.5 + 0.1j, 1e9)]
    zs = np.linspace(0.0, 185.0, 9)
    vals = [intensity_in_layer(stack, LAM, z_nm=float(z), layer_index=0)
            for z in zs]
    assert all(np.isfinite(vals))
    assert all(v >= 0.0 for v in vals)
    assert max(vals) > min(vals)      # стоячая волна не вырождена