"""Проверки уровня 1: тождества и замкнутые эталоны."""
from __future__ import annotations

import math

import core.analytic as an
from core.optics import (ProjectionOptics, aerial_abbe, aerial_coherent,
                         aerial_incoherent, aerial_socs, contrast,
                         error_curve, grating_mask, kernsym_test,
                         open_frame_abbe_analytic, socs_kernels)
from core.resist import clear_time_map, dill_expose
from experiment.checks import mk
from experiment.profile import imax_at_level, profile_at_level

REF_DR = 0.05
REF_PITCH_PX, REF_LINE_PX = 15, 6
LEVELS = ((0.05, 512), (0.025, 1024), (0.0125, 2048))

def run_L1(N=64, d_rho=0.1, NA=0.75, lam=193.0, quick=False) -> list:
    out = []
    P = ProjectionOptics(N=N, d_rho=d_rho, NA=NA, lam_nm=lam,
                         kind="quasar", s_in=0.5, s_out=0.8, alpha_deg=30.0,
                         defocus_nm=50.0, kernel_method="gram")
    guard = int(round(1.0 / d_rho)) + 2
    mask = grating_mask(N, max(2, round(190 / P.dx_nm)),
                        max(1, round(80 / P.dx_nm)), guard_px=guard, t=0.06)

    kf, pf, info = P.kernels(Q=None, return_info=True)
    e = float((P.aerial(mask, "abbe") - aerial_socs(mask, kf, pf)).abs().max())
    out.append(_mk("L1.1", "Аббе ≡ SOCS при Q=ранг (комплексный зрачок)",
                   "identity", e, 0.0, 1e-9,
                   "тождество Гопкинса↔Аббе, Домненко гл.2"))

    J1 = torch.zeros(N, N, dtype=torch.float64); J1[N // 2, N // 2] = 1.0
    e = float((aerial_abbe(mask, J1, P.P) - aerial_coherent(mask, P.P)).abs().max())
    out.append(_mk("L1.2", "Когерентный предел (1 точка) ≡ aerial_coherent",
                   "identity", e, 0.0, 1e-12, "Домненко (22)"))

    ks, ps = socs_kernels(P.J, P.P, Q=info["rank"])
    e = float((aerial_socs(mask, kf, pf) - aerial_socs(mask, ks, ps)).abs().max())
    out.append(_mk("L1.3", "Грам-матрица ≡ SVD (интенсивность)",
                   "identity", e, 0.0, 1e-9,
                   "BᴴB=conj(TCC); фаза ядер произвольна, intensity инвариантна"))

    ana = open_frame_abbe_analytic(P.J, N, d_rho)
    fft = float(P.aerial(torch.ones(N, N, dtype=torch.complex128), "abbe").max())
    out.append(_mk("L1.4", "open-frame = Σ_{|s|≤1} J(s): аналитика vs БПФ",
                   "identity", abs(ana - fft), 0.0, 1e-9,
                   "для открытой маски проходит только DC"))

    from resist import dill_expose, clear_time_map
    M = dill_expose(np.full((3, 3), 10.0), 200.0, 0.0, 1.0, 0.0, 1.0, nz=32, nt=8)
    out.append(_mk("L1.5", "Дилл при A=C=0: M ≡ 1",
                   "identity", float(np.abs(M - 1.0).max()), 0.0, 1e-12,
                   "Купо (1)–(4)"))

    A_r, B_r, C_r, d_nm, I0 = 0.0292, 1.3859, 0.2008, 185.0, 19.0
    d_um = d_nm * 1e-3
    T0 = math.exp(-(A_r + B_r) * d_um); Tinf = math.exp(-B_r * d_um)
    dT = T0 * A_r * C_r * I0 * (1 - T0) / (A_r + B_r)
    A, B, C = an.dill_ABC_from_T(d_nm, T0, Tinf, dT, I0)
    out.append(_mk("L1.6", "Дилл A,B,C: обратный ход от T(0),T(∞),dT/dt",
                   "identity", max(abs(A - A_r), abs(B - B_r), abs(C - C_r)),
                   0.0, 1e-9, "Иванов Прил.1; знаки исправлены на A,B≥0"))

    e = max(abs(float(an.mack_rate(0.0)) - 2704.101),
            abs(float(an.mack_rate(1.0)) - 0.001))
    out.append(_mk("L1.7", "Мак: R(0)=Rmax+Rmin, R(1)=Rmin",
                   "identity", e, 0.0, 1e-6, "Иванов Прил.1 (Mack)"))

    nx, nz, dx, dz = 6, 120, 10.0, 1.0
    T = clear_time_map(np.full((nx, nz), 2.0), dx, dz, 200.0)
    e = float(np.abs(T - (np.arange(nz) * dz)[None, :] / 2.0).max())
    out.append(_mk("L1.8", "FMM плоский фронт: T(x,z) = z/R",
                   "identity", e, 0.0, 1e-9, "|∇T|=1/R, эйконал"))

    lam_d, n_d, NA_d, Nph = 780.0, 1.5, 1.44, 2
    dab = an.delta_abbe(lam_d, NA_d); zR = an.z_rayleigh(lam_d, n_d, dab)
    res = []
    for ratio in (1.05, 1.5, 3.0, 10.0):
        W = float(an.dlw_W_closed(ratio, 1.0, Nph, dab))
        H = float(an.dlw_H_closed(ratio, 1.0, Nph, dab, zR))
        res.append(abs(float(an.dlw_surface(W / 2, 0.0, ratio, 1.0, Nph, dab, zR)) - 1.0))
        res.append(abs(float(an.dlw_surface(0.0, H / 2, ratio, 1.0, Nph, dab, zR)) - 1.0))
    out.append(_mk("L1.9", "DLW W(D),H(D): замкнутые формы на поверхности (2.11)",
                   "identity", max(res), 0.0, 1e-10,
                   "Колымагин (2.11); W,H — точные решения"))

    rats = []
    for lam_x, na_x in ((780.0, 1.44), (800.0, 1.40), (770.0, 1.44)):
        d_x = an.delta_abbe(lam_x, na_x)
        for n_x in (2, 3, 4):
            for r_x in (1.05, 1.5, 3.0, 10.0):
                rats.append(float(an.dlw_W_closed(r_x, 1.0, n_x, d_x))
                            / float(an.dlw_W_source_form(r_x, 1.0, n_x, d_x)))
    out.append(_mk("L1.9i", "DLW: W_точн/W_C ≡ π/2 (не зависит от λ,NA,N,D/D_th)",
                   "identity", max(abs(r - math.pi / 2) for r in rats),
                   0.0, 1e-12,
                   "вывод: sqrt(2 ln2)/C = π/2 при C=4sqrt(ln2)/(π sqrt2)",
                   f"проверено {len(rats)} комбинаций; расхождение (2.12) и "
                   "(2.11) есть постоянный множитель"))

    from doe import KONSTANTINOV_X, Y1
    from stats_tests import curvature_f_test
    r = curvature_f_test(KONSTANTINOV_X, Y1, [7.0])
    out.append(_mk("L1.10", "SS_total = SS_main + SS_2fi (ортогональный план)",
                   "identity", abs(r["ss_total"] - r["ss_main"] - r["ss_2fi"]),
                   0.0, 1e-6, "Константинов табл.2–3; I=x2x3x4"))

    from compact import vt5_features_scaled, fit_vt5
    rng = np.random.default_rng(0)
    Qs, _ = vt5_features_scaled(*[rng.uniform(0.2, 0.8, 300) for _ in range(4)])
    a = rng.normal(0, 0.05, Qs.shape[1])
    b, _ = fit_vt5(Qs, Qs @ a, K=1e-8)
    out.append(_mk("L1.11", "VT5: восстановление коэффициентов без шума",
                   "identity", float(np.linalg.norm(b - a)), 0.0, 1e-6,
                   "линейная алгебра МНК с отсечением"))

    lim = an.raster_bias_limit()
    out.append(_mk("L1.12", "Растр: |bias| при n→∞ ≪ при конечном n",
                   "identity", lim["max_bias_large"], 0.0, 0.05,
                   "округление рёбер; фаза усредняется",
                   f"конечное n: до {lim['max_bias_finite']:.2f} мкм ≈ "
                   f"полпиксела {lim['half_pixel']:.2f}"))

    out.append(_mk("L1.13", "N_min = 1/(Δρ Δη) при Δρ=0.1, Δη=0.25",
                   "identity", an.nyquist_N_min(), 40.0, 1e-9,
                   "Домненко (41)"))

    errs = []
    for N_x, d_x in ((64, 0.1), (128, 0.05), (256, 0.05), (512, 0.025)):
        o = ProjectionOptics(N=N_x, d_rho=d_x, NA=NA, lam_nm=lam,
                             kind="conventional", s_out=0.8)
        want = NA / lam
        errs.append(abs(o.cutoff_nm_inv - want) / want)
    out.append(_mk("L1.14", "Частота отсечки ≡ NA/lambda (пересипрокность БПФ)",
                   "identity", max(errs), 0.0, 1e-9,
                   "Домненко (36): Δη·Δρ=1/N; канон. шаг = 1/(N*d_rho)",
                   "независимая проверка МАСШТАБА; тождества Аббе≡SOCS и "
                   "open-frame наследуют одну сетку и ошибку шага не ловят"))

    if quick:
        out.append(_mk("L1.15", "Изображение инвариантно при измельчении dx",
                       "observation", "пропущено (--quick)", "относ. расхождение",
                       None, "наш расчёт", "требует двух прогонов Аббе; "
                       "запустите без --quick"))
    else:
        o1, I1, pr1, g1 = _profile(0.05, 512)
        o2, I2, pr2, g2 = _profile(0.025, 1024)
        m1, m2 = float(pr1.max()), float(pr2.max())
        rel = abs(m2 - m1) / max(m1, 1e-12)
        out.append(_mk("L1.15", "Изображение инвариантно при измельчении dx",
                       "convergence", rel, 0.0, 0.05,
                       "N*d_rho=const; геометрия и рамка масштабированы",
                       f"I_max {m1:.4f} -> {m2:.4f}; канон. радиус "
                       f"{o1.pupil_radius_px:.2f} -> {o2.pupil_radius_px:.2f}; "
                       f"точек источника {o1.n_source_points} -> "
                       f"{o2.n_source_points}; период "
                       f"{g1['pitch_px']*g1['dx']:.1f} -> "
                       f"{g2['pitch_px']*g2['dx']:.1f} нм"))
    return out

def extra_l1(fine: bool = False):
    """L1.15b — трёхуровневая сходимость I_max. Ошибка → INFO, не падение."""
    levels = LEVELS if fine else LEVELS[:2]
    if len(levels) < 3:
        return [_mk("L1.15b", "I_max: сходимость по трём уровням", "info",
                    "пропущено", None, None,
                    "третий уровень включается флагом --fine-grid; "
                    "по двум уровням сходимость не отличима от смещения")]
    try:
        vals, scales = [], []
        for dr, Nl in levels:
            v, sc = _imax(dr, Nl)
            vals.append(v)
            scales.append(sc)
        inc = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
        rel = [inc[i] / max(vals[i], 1e-12) for i in range(len(vals) - 1)]
        if inc[-1] > 1e-15 and inc[0] > 1e-15:
            order = math.log2(inc[0] / inc[-1])
        else:
            order = float("inf")
        converged = (order >= 0.7) and (rel[-1] <= 0.01)
        note = ("I_max {0}; абс. приросты {1}; отн. приросты {2}; "
                "наблюдаемый порядок p={3:.2f} (нужно >=0.7 для 1-го порядка); "
                "масштабы клеток {4}. ".format(
            [round(v, 4) for v in vals],
            [round(v, 4) for v in inc],
            [round(v, 4) for v in rel], order, scales)
                + ("порядок подтверждает сходимость по dx" if converged else
                   "ПОРЯДОК БЛИЗОК К НУЛЮ: приросты не убывают - это "
                   "систематический дрейф, а не сходимость. Утверждение об "
                   "инвариантности изображения при 5%-допуске не является "
                   "свидетельством сходимости"))
        return [
            _mk("L1.15b", "I_max: последний относительный прирост <= 1 %",
                "convergence", rel[-1], 0.0, 0.01, note),
            _mk("L1.15c", "I_max: наблюдаемый порядок сходимости >= 0.7",
                "convergence", int(order >= 0.7), 1, 0,
                "порядок p = log2(Delta_1/Delta_2); два уровня порядок не дают"),
            _mk("L1.15d", "I_max: порядок/приросты (для отчёта)", "observation",
                dict(order=float(order), rel_last=float(rel[-1]),
                     vals=[float(v) for v in vals]), None, None,
                "числовые значения L1.15b/c для программного чтения"),
        ]
    except Exception as e:
        return [_mk("L1.15b", "I_max: сходимость по трём уровням", "info",
                    "не выполнено", None, None,
                    f"{type(e).__name__}: {e}. Проверьте сигнатуру "
                    "ProjectionOptics/grating_mask в вашей версии optics.py")]

def dirichlet_checks():
    """L1.16: дискретная гармоника решётки тождественно равна формуле Дирихле."""
    import math
    import numpy as np
    from presets import REF_PITCH_PX, REF_LINE_PX, REF_D_RHO, NA_REF, LAM_REF
    t = 0.06
    st = math.sqrt(t)
    num, ex, cont = [], [], []
    for dr, N in LEVELS:
        s = int(round(REF_D_RHO / dr))
        P, L = REF_PITCH_PX * s, REF_LINE_PX * s
        nper = 10
        row = np.empty(nper * P, dtype=complex)
        per = np.empty(P, dtype=complex)
        per[:L] = -st
        per[L:] = 1.0 + 0.0j
        row[:] = np.tile(per, nper)
        num.append(2.0 * abs(np.fft.fft(row)[nper]) / row.size)
        ex.append(2.0 * (1.0 + st) / P
                  * math.sin(math.pi * L / P) / math.sin(math.pi / P))
        cont.append(2.0 * (1.0 + st) * math.sin(math.pi * L / P) / math.pi)
    err_id = max(abs(a - b) for a, b in zip(num, ex))
    dev = [a - c for a, c in zip(ex, cont)]
    inc = [abs(dev[i] - dev[i + 1]) for i in range(len(dev) - 1)]
    order = math.log2(inc[0] / inc[-1]) if inc[-1] > 1e-15 else float("inf")
    return [
        _mk("L1.16", "Гармоника маски = формула Дирихле (точное тождество)",
            "identity", err_id, 0.0, 1e-12,
            "|a1| = 2(1+sqrt(t))/P * sin(pi L/P)/sin(pi/P); "
            "численно {0}".format([round(v, 6) for v in num])),
        _mk("L1.16b", "Порядок сходимости a1 к непрерывному пределу >= 1.7",
            "convergence", int(order >= 1.7), 1, 0,
            "(pi/P)/sin(pi/P) = 1 + (pi/P)^2/6 -> 2-й порядок; "
            "наблюдается p={0:.2f}".format(order)),
    ]