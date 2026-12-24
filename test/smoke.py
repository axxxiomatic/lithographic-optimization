import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analytic as an
from optics import (ProjectionOptics, grating_mask, aerial_abbe, aerial_socs,
                    aerial_coherent, aerial_incoherent, socs_kernels,
                    open_frame_abbe_analytic, error_curve, kernsym_test,
                    eigen_groups, canonical_step)
from resist import (dill_expose, clear_time_map, develop_slice,
                    dill_from_transmittance, profile_metrics)
from compact import vt5_features_scaled, fit_vt5, make_vt5_data, rrms_pred_repeated
from stand import (raster_stats, PIX_PRINT, edge_roughness, line_level_modes,
                   measure, measure_panel, TwinConfig, compensate_quantized,
                   delta_exp, min_width_robust, SIGMA_EXP, ell_admissible)
from doe import KONSTANTINOV_X, Y1, free_interaction_pairs
from stats_tests import curvature_f_test
from presets import classify, grid_sensitivity_study


# ------------------- масштаб и пересипрокность ------------------- #
def test_canonical_step_and_cutoff_identity():
    """Отсечка ≡ NA/lambda при любых N, d_rho. Ловит ошибку канон. шага."""
    for N, d in ((64, 0.1), (128, 0.05), (256, 0.05), (512, 0.025), (100, 0.3)):
        o = ProjectionOptics(N=N, d_rho=d, NA=0.75, lam_nm=193.0,
                             kind="conventional", s_out=0.8)
        assert abs(canonical_step(N, d) - 1.0 / (N * d)) < 1e-15
        assert abs(o.pupil_radius_px - N * d) < 1e-12
        assert abs(o.cutoff_nm_inv - 0.75 / 193) < 1e-15
        assert o.check_scaling()


def test_image_invariant_under_refinement():
    """N*d_rho=const + масштабирование геометрии -> изображение инвариантно."""
    peaks = []
    for d, N, pitch, line, guard in ((0.1, 64, 8, 3, 8),
                                     (0.05, 128, 16, 6, 16)):
        o = ProjectionOptics(N=N, d_rho=d, NA=0.75, lam_nm=193.0,
                             kind="quasar", s_in=0.5, s_out=0.8, alpha_deg=30.0)
        m = grating_mask(N, pitch, line, guard_px=guard, t=0.06)
        pr = o.aerial(m, "abbe")[:, N // 2].detach().numpy()[guard:N - guard]
        peaks.append(float(pr.max()))
        assert abs(pitch * o.dx_nm - 205.87) < 0.1
    assert abs(peaks[1] - peaks[0]) / peaks[0] < 0.05, peaks


def test_grid_study_rejects_varying_canonical_optics():
    with pytest.raises(ValueError, match="N\\*d_rho"):
        grid_sensitivity_study(levels=((0.05, 512), (0.05, 1024)))


# ------------------- L1: тождества ------------------- #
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


# ------------------- FMM ------------------- #
def test_fmm_flat_front_and_tmax():
    R = np.full((6, 120), 2.0)
    T = clear_time_map(R, 10.0, 1.0, 200.0)
    assert np.allclose(T, np.arange(120)[None, :] / 2.0, atol=1e-9)
    assert np.array_equal(clear_time_map(R, 10.0, 1.0, 20.0) <= 20.0, T <= 20.0)


def test_no_drift_high_contrast():
    R = np.full((20, 24), 0.001); R[::3, :] = 2704.1
    f = [develop_slice(R, 24 * 7.7, t, 12.87, 7.7).sum(axis=1).mean()
         for t in (0.1, 0.5, 2.0)]
    assert abs(f[0] - f[1]) < 1e-9 and abs(f[1] - f[2]) < 1e-9


def test_top_loss_two_conventions():
    nz = 24; d = 185.0; dz = d / nz
    rem = np.zeros((20, nz), bool); rem[:, 0] = True; rem[::3, :] = True
    pm = profile_metrics(rem, d, dz, 12.87)
    assert abs(pm["top_loss_frac"] - 1.0 / nz) < 1e-9
    assert pm["top_loss_excl_surface"] < 1e-9


# ------------------- L2 / статистика ------------------- #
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


# ------------------- L3 ------------------- #
def test_error_curve_and_kernsym():
    P = ProjectionOptics(N=128, d_rho=0.1, kernel_method="gram")
    m = grating_mask(128, 16, 6, guard_px=12, t=0.06)
    Ia = P.aerial(m, "abbe")
    kf, pf, _ = P.kernels(Q=None, return_info=True)
    errs = error_curve(Ia, m, kf, pf)
    assert errs[-1] < 1e-9
    ks = kernsym_test(errs, [q for q, _ in eigen_groups(kf)])
    assert 0.0 <= ks["p"] <= 1.0 or math.isnan(ks["p"])


def test_incoherent_convergence():
    mb = grating_mask(256, 32, 12, guard_px=12, t=0.0)
    rel = []
    for s in (1.0, 1.5, 2.0, 3.0):
        o = ProjectionOptics(N=256, d_rho=0.1, kind="conventional", s_out=s)
        Iab = o.aerial(mb, "abbe") / o.open_frame_analytic
        rel.append(float((Iab - aerial_incoherent(mb, o.P)).abs().max())
                   / float(Iab.max()))
    assert rel[-1] < rel[0], rel


def test_vt5_train_valid():
    Q, T = make_vt5_data(n=261, noise=1.0, misspec=0.3, seed=0)
    for K in (1e-4, 1e-2, 1e-1):
        r = rrms_pred_repeated(Q, T, K=K, n_folds=5, n_rep=3, seed=0)
        assert r["train_mean"] < r["valid_mean"]


def test_classifier_and_shape():
    rem = np.zeros((60, 10), bool)
    for x0 in range(0, 60, 15):
        rem[x0:x0 + 9, :] = True
    assert classify(rem, 10.0, 15, 6)["outcome"] == "OK"
    rng = np.random.default_rng(0)
    for shape in [(10,), (59, 1), (59, 50)]:
        assert edge_roughness(np.zeros(shape), 12.7, rng).shape == shape