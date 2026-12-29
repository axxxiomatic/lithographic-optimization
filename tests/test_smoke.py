import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core import analytic as an
from core.optics import (ProjectionOptics, aerial_abbe, aerial_coherent,
                         aerial_incoherent, aerial_socs, canonical_step,
                         eigen_groups, error_curve, grating_mask,
                         kernsym_test, open_frame_abbe_analytic, select_Q_symmetric,
                         socs_kernels, two_beam_fraction, optical_diameter_nm)
from core.resist import (clear_time_map, develop_slice, dill_expose,
                         dill_from_transmittance, profile_metrics)
from experiment.profile import profile_at_level
from methods.compact import (fit_vt5, make_vt5_data, paired_delta,
                             rrms_pred_repeated, vt5_features_scaled)
from methods.doe import KONSTANTINOV_X, Y1, free_interaction_pairs
from methods.stats_tests import (block_bootstrap, curvature_f_test,
                                 fit_correlation_length, variogram)
from process.presets import (HOOD_NM, LAM_REF, NA_REF, REF_D_RHO,
                             REF_GUARD_PX, REF_N, calibrate_anchor, classify)
from process.stand import (PIX_PRINT, SIGMA_EXP, TwinConfig, compensate_quantized,
                           delta_exp, edge_roughness, ell_admissible, line_level_modes,
                           measure, measure_panel, min_width_robust, raster_stats)


# ---------- B-01/B-02: масштаб, рамка, валидация ---------- #
def test_canonical_step_and_cutoff_identity():
    for N, d in ((64, 0.1), (128, 0.05), (512, 0.05), (1024, 0.025)):
        o = ProjectionOptics(N=N, d_rho=d, NA=0.75, lam_nm=193.0,
                             kind="conventional", s_out=0.8)
        assert abs(canonical_step(N, d) - 1.0 / (N * d)) < 1e-15
        assert abs(o.pupil_radius_px - N * d) < 1e-12
        assert abs(o.cutoff_nm_inv - 0.75 / 193) < 1e-15
        assert o.check_scaling()


def test_guard_from_optical_diameter():
    """B-02: рамка >= оптического диаметра, а не 1/d_rho."""
    hood = optical_diameter_nm(193.0, 0.75, 0.85)
    assert abs(hood - HOOD_NM) < 1e-9 and hood > 1300
    dx_ref = REF_D_RHO * LAM_REF / NA_REF
    assert REF_GUARD_PX * dx_ref >= hood
    assert REF_GUARD_PX >= 100


def test_profile_rejects_bad_scale():
    """B-01: round(0.5)==0 больше не приводит к range(...,0)."""
    _profile = profile_at_level
    with pytest.raises(ValueError, match="scale"):
        _profile(0.1, 512)
    with pytest.raises(ValueError, match="N\\*d_rho"):
        _profile(0.05, 256)


def test_profile_rejects_varying_canonical_optics():
    with pytest.raises(ValueError, match="N\\*d_rho"):
        profile_at_level(0.05, 256)
    with pytest.raises(ValueError, match="scale"):
        profile_at_level(0.1, 512)


def test_grating_mask_rejects_zero_pitch():
    with pytest.raises(ValueError):
        grating_mask(64, 0, 0, guard_px=0)


# ---------- E-02: выбор Q ---------- #
def test_select_Q_symmetric():
    P = ProjectionOptics(N=128, d_rho=0.1, kernel_method="gram")
    kf, _, _ = P.kernels(Q=None, return_info=True)
    closures = [q for q, _ in eigen_groups(kf)]
    q = select_Q_symmetric(kf, Qmax=max(11, kf.numel() // 4))
    assert q in closures and 1 <= q <= kf.numel()


def test_two_beam_fraction_bounds():
    P = ProjectionOptics(N=256, d_rho=0.05, kind="quasar",
                         s_in=0.6, s_out=0.85, alpha_deg=30.0)
    f = two_beam_fraction(P.J, 256, 0.05, 1.3333)
    assert 0.0 <= f <= 1.0


# ---------- L1: тождества ---------- #
def test_abbe_socs_and_gram():
    P = ProjectionOptics(N=64, d_rho=0.1, defocus_nm=50.0, kernel_method="gram")
    kf, pf, inf = P.kernels(Q=None, return_info=True)
    m = torch.zeros(64, 64, dtype=torch.complex128); m[24:40, 24:40] = 1
    assert float((P.aerial(m, "abbe") - aerial_socs(m, kf, pf)).abs().max()) < 1e-9
    ks, ps = socs_kernels(P.J, P.P, Q=inf["rank"])
    assert float((aerial_socs(m, kf, pf) - aerial_socs(m, ks, ps)).abs().max()) < 1e-9


def test_coherent_and_openframe():
    P = ProjectionOptics(N=64, d_rho=0.1, defocus_nm=50.0)
    m = torch.zeros(64, 64, dtype=torch.complex128); m[24:40, 24:40] = 1
    J1 = torch.zeros(64, 64); J1[32, 32] = 1.0
    assert float((aerial_abbe(m, J1, P.P) - aerial_coherent(m, P.P)).abs().max()) < 1e-12
    fft = float(P.aerial(torch.ones(64, 64, dtype=torch.complex128), "abbe").max())
    assert abs(open_frame_abbe_analytic(P.J, 64, 0.1) - fft) < 1e-9


def test_dlw_and_pi_half():
    dab = an.delta_abbe(780.0, 1.44); zR = an.z_rayleigh(780.0, 1.5, dab)
    for r in (1.05, 1.5, 3.0, 10.0):
        W = float(an.dlw_W_closed(r, 1.0, 2, dab))
        H = float(an.dlw_H_closed(r, 1.0, 2, dab, zR))
        assert abs(float(an.dlw_surface(W / 2, 0, r, 1.0, 2, dab, zR)) - 1) < 1e-10
        assert abs(float(an.dlw_surface(0, H / 2, r, 1.0, 2, dab, zR)) - 1) < 1e-10
        assert abs(W / float(an.dlw_W_source_form(r, 1.0, 2, dab)) - math.pi / 2) < 1e-12


def test_dill_and_mack():
    A_r, B_r, C_r, d, I0 = 0.0292, 1.3859, 0.2008, 185.0, 19.0
    du = d * 1e-3
    T0 = math.exp(-(A_r + B_r) * du); Tinf = math.exp(-B_r * du)
    dT = T0 * A_r * C_r * I0 * (1 - T0) / (A_r + B_r)
    A, B, C = dill_from_transmittance(d, T0, Tinf, dT, I0)
    assert max(abs(A - A_r), abs(B - B_r), abs(C - C_r)) < 1e-9
    M = dill_expose(np.full((3, 3), 10.0), 200.0, 0.0, 1.0, 0.0, 1.0, nz=32, nt=8)
    assert np.allclose(M, 1.0, atol=1e-12)


# ---------- FMM и B-05 ---------- #
def test_fmm_flat_front_and_tmax():
    R = np.full((6, 120), 2.0)
    T = clear_time_map(R, 10.0, 1.0, 200.0)
    assert np.allclose(T, np.arange(120)[None, :] / 2.0, atol=1e-9)
    assert np.array_equal(clear_time_map(R, 10.0, 1.0, 20.0) <= 20.0, T <= 20.0)


def test_top_loss_two_conventions():
    nz = 24; d = 185.0; dz = d / nz
    rem = np.zeros((20, nz), bool); rem[:, 0] = True; rem[::3, :] = True
    pm = profile_metrics(rem, d, dz, 12.87)
    assert abs(pm["top_loss_frac"] - 1.0 / nz) < 1e-9
    assert pm["top_loss_excl_surface"] < 1e-9
    assert "top_loss_note" in pm and "tgA_resolution_limit" in pm


# ---------- E-09: корреляция ---------- #
def test_variogram_and_ell_estimator():
    rng = np.random.default_rng(0)
    n, ell_true, step = 4000, 100.0, 25400.0 / 4800.0
    rho = math.exp(-step / ell_true)
    x = np.empty(n); x[0] = rng.normal(0, 15.0)
    e = rng.normal(0, 15.0 * math.sqrt(1 - rho ** 2), n)
    for j in range(1, n):
        x[j] = rho * x[j - 1] + e[j]
    h, g = variogram(x)
    assert len(h) == len(g) and np.all(g >= 0)
    fit = fit_correlation_length(x, scan_step_um=step)
    assert fit["ell_um"] is not None
    assert 0.5 * ell_true < fit["ell_um"] < 2.0 * ell_true
    assert fit["admissible"]


def test_block_bootstrap():
    p = measure_panel(300.0, TwinConfig(use_geometry=True, ell_um=100.0))
    bb = block_bootstrap(p, n_boot=200)
    assert bb["block"] >= 2 and bb["ci_lo"] <= bb["estimate"] <= bb["ci_hi"]


# ---------- E-13: парное сравнение ---------- #
def test_vt5_paired_reps():
    Q, T = make_vt5_data(n=261, noise=1.0, misspec=0.3, seed=0)
    r1 = rrms_pred_repeated(Q, T, K=1e-2, n_folds=5, n_rep=8, seed=0)
    r2 = rrms_pred_repeated(Q, T, K=1e-1, n_folds=5, n_rep=8, seed=0)
    assert r1["train_mean"] < r1["valid_mean"]
    assert len(r1["valid_reps"]) == len(r2["valid_reps"]) == 8
    d = paired_delta(r2["valid_reps"], r1["valid_reps"])
    assert d["n"] == 8 and np.isfinite(d["delta"])


# ---------- L2 / стенд ---------- #
def test_reper_and_compensation():
    assert abs(min_width_robust(delta_exp, SIGMA_EXP, mode="last") - 540.0) < 5.0
    assert abs(min_width_robust(lambda w: 0.0, SIGMA_EXP, k=0.30) - 130.0) < 8.0
    cq = compensate_quantized(540.0)
    assert cq["abs_err"] <= cq["half_pixel"] + 0.5 and cq["abs_err"] > 5.0


def test_twin_sigma_means_modes():
    for wd, ref in ((175.0, 221.66), (300.0, 360.37), (540.0, 614.33)):
        x = measure(wd, TwinConfig(use_geometry=True, seed=0))
        assert abs(x.mean() - ref) < 2.0
        assert abs(x.std(ddof=1) - SIGMA_EXP) < 1.0
    assert abs(raster_stats(540.0)["bias"] - 10.333) < 0.01
    lm = line_level_modes(measure_panel(300.0, TwinConfig(use_geometry=True)))
    assert lm["n_modes"] <= 3 and abs(lm["spacing"] - PIX_PRINT) < 0.5
    assert not ell_admissible(None)["admissible"]


def test_curvature_f_test():
    r = curvature_f_test(KONSTANTINOV_X, Y1, [7.0])
    assert r["decomposition_ok"] and abs(r["F"] - 48.0095) < 1e-3 and r["p"] < 0.01
    assert free_interaction_pairs(KONSTANTINOV_X) == [(0, 1), (0, 2), (0, 3)]


def test_classifier_and_shape():
    rem = np.zeros((60, 10), bool)
    for x0 in range(0, 60, 15):
        rem[x0:x0 + 9, :] = True
    assert classify(rem, 10.0, 15, 6)["outcome"] == "OK"
    rng = np.random.default_rng(0)
    for shape in [(10,), (59, 1), (59, 50)]:
        assert edge_roughness(np.zeros(shape), 12.7, rng).shape == shape


def test_incoherent_convergence():
    mb = grating_mask(256, 32, 12, guard_px=12, t=0.0)
    rel = []
    for s in (1.0, 1.5, 2.0, 3.0):
        o = ProjectionOptics(N=256, d_rho=0.1, kind="conventional", s_out=s)
        Iab = o.aerial(mb, "abbe") / o.open_frame_analytic
        rel.append(float((Iab - aerial_incoherent(mb, o.P)).abs().max())
                   / float(Iab.max()))
    assert rel[-1] < rel[0], rel