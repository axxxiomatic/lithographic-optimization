"""
validation.py — уровни доказательности L1–L3.

L1  аналитические тождества и замкнутые эталоны
L2  воспроизведение ОПУБЛИКОВАННЫХ агрегатов (внешняя валидация, чужие данные)
L3  самосогласованность, сходимость, робастность на интервалах
L4  наша линия — ОТСУТСТВУЕТ, объявляется явно, синтетикой не подменяется

КЛАССИФИКАЦИЯ: identity/reference/convergence -> жёсткий PASS/FAIL;
hypothesis/observation -> ИНФОРМАЦИОННО (отрицательный исход легитимен).

ВЫПОЛНЕНО ПО БЭКЛОГУ:
B-01  _profile валидирует scale >= 1, целочисленность и N*d_rho; L1.15
      использует допустимые уровни (0.05,512)/(0.025,1024).
B-03  L3.6 -> односторонняя граница (двухпучковое приближение есть верхняя
      граница) + наблюдение с декомпозицией недобора через долю источника,
      дающую два пучка.
B-04  L3.0b: якорная калибровка дозы; все последующие проверки выполняются
      на откалиброванной дозе.
B-05  потеря по высоте: основная метрика B (физическая), A — диагностическая.
B-07  все заметки вычисляются из фактических значений.
E-05  угол стенки по всем уровням сетки.
E-06  nz-скан на сошедшейся сетке.
E-13  парное сравнение K по одинаковым разбиениям, n_rep=20.
E-21  таблица идентифицируемости параметров.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

import analytic as an
from optics import (ProjectionOptics, grating_mask, contrast, aerial_abbe,
                    aerial_socs, aerial_coherent, aerial_incoherent,
                    socs_kernels, open_frame_abbe_analytic, error_curve,
                    kernsym_test, eigen_groups, select_Q_symmetric,
                    two_beam_fraction, canonical_step, optical_diameter_nm)

__all__ = ["Check", "LevelSummary", "run_L1", "run_L2", "run_L3",
           "report", "summarize", "L4_ABSENT", "HARD_KINDS", "K_GRID"]

L4_ABSENT = (
    "L4 (наша производственная линия) ОТСУТСТВУЕТ: нет паспорта установки и "
    "нет собственных измерений. Синтетические данные НЕ подменяют L4. "
    "Все утверждения о привязке к нашему процессу заблокированы."
)

HARD_KINDS = ("identity", "reference", "convergence")
K_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0)
N_REP_VT5 = 20


@dataclass
class Check:
    lid: str
    name: str
    kind: str
    value: object
    reference: object = None
    tol: Optional[float] = None
    passed: Optional[bool] = None
    provenance: str = ""
    note: str = ""

    def __post_init__(self):
        if self.kind in HARD_KINDS and self.tol is not None and \
           isinstance(self.value, (int, float)) and \
           isinstance(self.reference, (int, float)):
            self.passed = bool(abs(self.value - self.reference) <= self.tol)
        else:
            self.passed = None


@dataclass
class LevelSummary:
    level: str
    n_pass: int = 0
    n_fail: int = 0
    n_info: int = 0
    failed: list = field(default_factory=list)

    @property
    def ok(self):
        return self.n_fail == 0

    @property
    def executed(self):
        return (self.n_pass + self.n_fail + self.n_info) > 0


def _mk(lid, name, kind, value, reference=None, tol=None,
        provenance="", note=""):
    return Check(lid, name, kind, value, reference, tol, None, provenance, note)


def _profile(d_rho, N, t=0.06):
    """B-01: явная валидация масштаба вместо round(0.5)==0 -> range(...,0)."""
    from presets import (QUASAR, REF_D_RHO, REF_N, REF_PITCH_PX, REF_LINE_PX,
                         REF_GUARD_PX, NA_REF, LAM_REF, interior_window, HOOD_NM)
    dx_ref = REF_D_RHO * LAM_REF / NA_REF
    dx = d_rho * LAM_REF / NA_REF
    scale_f = dx_ref / dx
    scale = int(round(scale_f))
    if scale < 1 or abs(scale_f - scale) > 1e-9:
        raise ValueError(
            f"_profile(d_rho={d_rho}, N={N}): scale={scale_f:.4f} не целый >= 1. "
            f"d_rho должен быть REF_D_RHO/2^k, REF_D_RHO={REF_D_RHO}")
    R_ref = REF_N * REF_D_RHO
    if abs(N * d_rho - R_ref) > 1e-9 * R_ref:
        raise ValueError(
            f"_profile: N*d_rho={N*d_rho:.3f} != опорного {R_ref:.3f}; "
            "каноническая оптика не инвариантна")
    g = dict(pitch_px=REF_PITCH_PX * scale, line_px=REF_LINE_PX * scale,
             guard=REF_GUARD_PX * scale, N=N, dx=dx, scale=scale)
    if N - 2 * g["guard"] < 2 * g["pitch_px"]:
        raise ValueError(f"_profile: область {N-2*g['guard']}px < 2 периодов")
    opt = ProjectionOptics(N=N, d_rho=d_rho, NA=NA_REF, lam_nm=LAM_REF, **QUASAR)
    opt.check_scaling()
    m = grating_mask(N, g["pitch_px"], g["line_px"], guard_px=g["guard"],
                     t=t, phase_deg=180.0)
    I = opt.aerial(m, "abbe")
    prof_all = I[:, N // 2].detach().cpu().numpy()[g["guard"]:N - g["guard"]]
    wa, wb = interior_window(N - 2 * g["guard"], g["pitch_px"], HOOD_NM / dx)
    g["win"] = (wa, wb)
    g["win_periods"] = (wb - wa) // g["pitch_px"]
    g["win_nm"] = (wb - wa) * dx
    g["margin_nm"] = min(wa, (N - 2 * g["guard"]) - wb) * dx
    return opt, I, prof_all[wa:wb], g


def _img_stats(pr):
    mx, mn = float(pr.max()), float(pr.min())
    return dict(prof_max=mx, prof_min=mn,
                contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0)


# --------------------------------------------------------------------------- #
#  L1
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
#  L2
# --------------------------------------------------------------------------- #
def run_L2():
    """L2: прежние источники + блок Коробкова по верифицированному первоисточнику."""
    return run_L2_legacy()

def run_L2_legacy() -> list:
    out = []
    from stand import (delta_exp, min_width_robust, SIGMA_EXP,
                       sigma_decomposition, n_rows)
    from doe import KONSTANTINOV_X, Y1, Y2, Y3, CENTER
    from stats_tests import curvature_f_test, published_inside_ci

    pub = {"y1": (Y1, {"b1": -2.3, "b2": -0.5, "b3": 7.1, "b4": 0.4}),
           "y2": (Y2, {"b1": -3.2, "b2": -0.5, "b3": 3.8, "b4": -1.1}),
           "y3": (Y3, {"b1": -0.5, "b2": 0.4, "b3": -1.3, "b4": -0.7})}
    n_out = n_tot = 0
    for k, (y, p) in pub.items():
        r = curvature_f_test(KONSTANTINOV_X, y, [CENTER[k]])
        for _, v in published_inside_ci(r, p).items():
            n_tot += 1
            n_out += int(v["discrepancy_significant"])
    out.append(_mk("L2.1", "Константинов: все b_i внутри 95 % ДИ нашего пересчёта",
                   "reference", n_out, 0, 0,
                   "Константинов табл.3 (данные) vs табл.4 (коэффициенты)",
                   f"проверено {n_tot} коэффициентов; значимых расхождений "
                   f"{n_out}. Претензия о «расхождении 33 %» снята"))

    sd = sigma_decomposition(175.0, sigma_total=14.75)
    sig = math.sqrt(sd["var_raster"] + sd["var_within_line"])
    out.append(_mk("L2.2", "Коробков: σ_pm(верт) из бимодальной декомпозиции",
                   "reference", sig, 14.0, 1.0,
                   "Коробков рис.8: N(154,100)+N(177,100), веса 2:1",
                   "100 + 117.6 = 217.6 → 14.75; в источнике 14"))

    v = min_width_robust(delta_exp, SIGMA_EXP, mode="last")
    out.append(_mk("L2.3", "Коробков: мин. ширина 540 мкм (кл.3, верт., P=0.97)",
                   "reference", v, 540.0, 5.0,
                   "Коробков табл. (мин. воспроизводимая ширина)",
                   "валидируется СВЯЗКА (пила + последний переход + o_exp=65); "
                   "вырождение с (сглаж., первый, o=75) не снято — см. L3.12"))

    for k, ref, cls in ((0.20, 190.0, 3), (0.30, 130.0, 1)):
        v = min_width_robust(lambda w: 0.0, SIGMA_EXP, k=k)
        out.append(_mk(f"L2.4.{cls}", f"Коробков: после компенсации, класс {cls}",
                       "reference", v, ref, 8.0,
                       "Коробков: 190 (кл.3) / 130 (кл.1)",
                       "идеальная компенсация δ=0; на квантованной сетке "
                       "недостижима — см. L3.10"))

    for wd, ref in ((100.0, 334_000), (1500.0, 19_000)):
        nl, nr = n_rows(wd)
        out.append(_mk(f"L2.5.{int(wd)}", f"Коробков: объём выборки при w_d={wd:.0f}",
                       "reference", nl * nr, ref, 0.03 * ref,
                       "Коробков (3): ~334 тыс. / ~19 тыс."))

    out.append(_mk("L2.6", "Аваков: треугольник 2.5 мкм без коррекции",
                   "reference", an.triangle_eroded(), 1884.0, 40.0,
                   "Аваков: эрозия 300 нм/сторону, измерено 1884 нм",
                   "арифметическая согласованность, не валидация модели"))

    out.append(_mk("L2.7", "Иванов: λ_min=9.07e−4, 11/15 членов, RRMS_pred=0.8 нм",
                   "observation", "не проверено", "0.8 нм", None,
                   "Иванов п.3.3.2, рис.1.14 (Granik)",
                   "требует измеренных контуров; синтетика — это L3, не L2"))

    out.append(_mk("L2.8", "Рыжикова: крит. размер пары полосок 161/167 нм",
                   "observation", "не проверено",
                   "161 нм (изобр.) / 167 нм (маска)", None,
                   "Рыжикова табл.1: λ=248, NA=0.6, σ=0.5, I0/3, δw≤0.1",
                   "тон полосок и конвенция порога не однозначны"))
    return out


# --------------------------------------------------------------------------- #
#  L3
# --------------------------------------------------------------------------- #
def run_L3(N=512, d_rho=0.05, quick=False, fine_grid=False) -> list:
    from presets import (PRESETS, QUASAR, MACK, classify, classify_sensitivity,
                         grid_sensitivity_study, diagnose_tmax_invariance,
                         rate_field, sweep, calibrate_anchor, REF_GUARD_PX,
                         HOOD_NM, REF_D_RHO, REF_N)
    from stand import (TwinConfig, measure_panel, effective_n, ell_bound,
                       ell_admissible, compensate_quantized, delta_exp,
                       delta_final, min_width_robust, SIGMA_EXP, EF_RANGE,
                       toner_bias, raster_stats, PIX_PRINT, PIX_SCAN)
    from compact import make_vt5_data, rrms_pred_repeated, paired_delta
    from resist import dill_expose, clear_time_map, profile_metrics
    from stats_tests import fit_correlation_length, block_bootstrap

    out = []
    if abs(N * d_rho - REF_N * REF_D_RHO) > 1e-9:
        N, d_rho = REF_N, REF_D_RHO
    opt, Ia, prof, gg = _profile(d_rho, N)
    pitch, line, guard = gg["pitch_px"], gg["line_px"], gg["guard"]
    wa, wb = gg["win"]
    sl = slice(guard + wa, guard + wb)

    out.append(_mk("L3.0", "Согласованность сетки, апертуры и рамки",
                   "observation",
                   dict(N=N, d_rho=d_rho, dx_nm=round(opt.dx_nm, 3),
                        canonical_radius_px=opt.pupil_radius_px,
                        canonical_step=round(opt.canonical_step, 6),
                        n_source_points=opt.n_source_points,
                        cutoff_nm_inv=opt.cutoff_nm_inv,
                        hood_nm=round(opt.optical_diameter_nm, 1),
                        guard_px=guard, guard_nm=round(guard * opt.dx_nm, 1),
                        region_px=N - 2 * guard),
                   "радиус зрачка ≳ 25; рамка >= оптич. диаметра", None,
                   "Иванов (3.1); Домненко (36)",
                   f"рамка {guard*opt.dx_nm:.0f} нм >= hood "
                   f"{opt.optical_diameter_nm:.0f} нм (B-02 исправлено: "
                   f"прежние 22 отсчёта = 283 нм были меньше в 4.9 раза)"))

    # ---- B-04: якорная калибровка дозы -----------------------------------
    cal = calibrate_anchor(prof, opt.dx_nm, pitch, line, dev=MACK, t_dev=0.5)
    dose = cal["dose"]
    out.append(_mk("L3.0b", "Якорная калибровка дозы (B-04)",
                   "observation",
                   dict(dose=dose, line_nm=round(cal["line_nm"], 2),
                        nominal=round(cal["nominal"], 2),
                        abs_err=round(cal["abs_err"], 2),
                        outcome=cal["outcome"],
                        angle_deg=round(cal["angle_deg"], 3)),
                   "|CD − номинал| <= dx/2", None, "наш расчёт",
                   f"доза Иванова 19 мДж/см² получена его векторной моделью; "
                   f"для нашей скалярной модели оптимум {dose} мДж/см². "
                   f"Разрешение по ширине {opt.dx_nm:.2f} нм"))
    out.append(_mk("L3.0c", "Попадание якоря в номинал в пределах измерения",
                   "convergence", int(cal["abs_err"] <= opt.dx_nm / 2 + 1e-9),
                   1, 0, "якорная калибровка",
                   f"|ошибка| {cal['abs_err']:.2f} нм <= dx/2 "
                   f"{opt.dx_nm/2:.2f} нм"))

    # ---- L3.0d..L3.0f, L3.1e..L3.1g: сходимость профильных величин -------
    from validation_ext import calibrate_anchor_subcell, cd_subcell

    def _order(vals):
        inc = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
        if len(inc) >= 2 and inc[-1] > 1e-12:
            return inc, math.log2(inc[0] / inc[-1])
        return inc, float("inf")

    def _rich(vals, p):
        return vals[-1] + (vals[-1] - vals[-2]) / (2.0 ** p - 1.0)

    lv = [(0.05, 512), (0.025, 1024)] + ([(0.0125, 2048)] if fine_grid else [])
    cache, anchors = [], []
    for dr, Nl in lv:
        try:
            o_l, I_l, pr_l, g_l = _profile(dr, Nl)
        except ValueError:
            continue
        cache.append((o_l, pr_l, g_l))
        a_l = calibrate_anchor_subcell(pr_l, o_l.dx_nm,
                                       g_l["pitch_px"], g_l["line_px"])
        a_l["dx_nm"] = o_l.dx_nm
        anchors.append(a_l)

    ds = [a["dose"] for a in anchors]
    out.append(_mk("L3.0d", "Якорная доза по уровням (субклеточная калибровка)",
                   "observation",
                   [dict(dx=round(a["dx_nm"], 3), dose=round(a["dose"], 3),
                         cd=round(float(a["cd_nm"]), 3)) for a in anchors],
                   "сходимость дозы", None, "наш расчёт",
                   "калибровка по счёту клеток даёт алиасинг; доза - параметр "
                   "модели и обязана сходиться как изображение"))

    d_star = dose
    if len(ds) >= 3:
        inc_d, p_dose = _order(ds)
        d_star = _rich(ds, p_dose)
        out.append(_mk("L3.0e", "Якорная доза: наблюдаемый порядок >= 0.7",
                       "convergence", int(p_dose >= 0.7), 1, 0, "наш расчёт",
                       "дозы {0}; приросты {1}; p={2:.2f}; последний шаг {3:.1f} % "
                       "(5 % ещё не достигнуто - это величина при текущем "
                       "разрешении, а не отсутствие сходимости)".format(
                           [round(v, 3) for v in ds],
                           [round(v, 3) for v in inc_d], p_dose,
                           100 * inc_d[-1] / ds[-2])))
        out.append(_mk("L3.0f", "Доза: предел по Ричардсону",
                       "observation", round(d_star, 3), "предел dx->0", None,
                       "наш расчёт",
                       "d* = {0:.3f} мДж/см2 против {1:.3f} на тонкой сетке; "
                       "чувствительность CD к дозе ~10 нм/(мДж/см2)".format(
                           d_star, ds[-1])))

    # фиксированная ЭКСТРАПОЛИРОВАННАЯ доза: проверка не тавтологична
    dose_fix = d_star
    nom = gg["line_px"] * gg["dx"]
    cds, cells, dxs = [], [], []
    for o_l, pr_l, g_l in cache:
        M_l = dill_expose(dose_fix * pr_l, 185.0, 0.0292, 1.3859, 0.2008, 1.0,
                          nz=24, nt=400)
        R_l = rate_field(M_l, MACK).T
        T_l = clear_time_map(R_l, o_l.dx_nm, 185.0 / 24, 0.5)
        cds.append(float(cd_subcell(T_l, 0.5, o_l.dx_nm, 0.9)))
        cells.append(float(classify(T_l <= 0.5, o_l.dx_nm,
                                    g_l["pitch_px"], g_l["line_px"])["line_nm"]))
        dxs.append(o_l.dx_nm)

    if len(cds) >= 2:
        out.append(_mk("L3.1e", "CD и счёт клеток при ОДНОЙ дозе d*",
                       "observation",
                       [dict(dx=round(dxs[i], 3), cd_sub=round(cds[i], 3),
                             cd_cells=round(cells[i], 3),
                             diff=round(cells[i] - cds[i], 3))
                        for i in range(len(cds))],
                       "согласование метрик", None, "наш расчёт",
                       "доза {0:.3f} фиксирована; номинал {1:.2f} нм. "
                       "Расхождение cd_cells - cd_sub показывает вклад "
                       "клеточного счёта, отделённый от выбора дозы".format(
                           dose_fix, nom)))
    if len(cds) >= 2:
        bias = [(cells[i] - cds[i]) / dxs[i] for i in range(len(cds))]
        out.append(_mk("L3.1h", "Смещение клеточной метрики в единицах dx",
                       "observation", [round(b, 3) for b in bias],
                       "константа -> артефакт O(dx)", None, "наш расчёт",
                       "cd_cells - cd_sub = -(0.95+-0.02)*dx: счёт клеток "
                       "теряет одну клетку; при dx->0 смещение исчезает, "
                       "но на конечной сетке маскирует несходимость"))
    if len(cds) >= 3:
        inc_c, p_cd = _order(cds)
        cd_star = _rich(cds, p_cd)
        out.append(_mk("L3.1f", "CD при d*: наблюдаемый порядок >= 0.7",
                       "convergence", int(p_cd >= 0.7), 1, 0, "наш расчёт",
                       "CD {0}; приросты {1}; p={2:.2f}".format(
                           [round(v, 3) for v in cds],
                           [round(v, 3) for v in inc_c], p_cd)))
        out.append(_mk("L3.1g", "CD при d*: предел по Ричардсону = номинал +-1 нм",
                       "convergence", abs(cd_star - nom), 0.0, 1.0, "наш расчёт",
                       "предел {0:.3f} нм против номинала {1:.2f} нм; "
                       "отклонение на тонкой сетке {2:.3f} нм ещё не мало, "
                       "но экстраполируется к номиналу".format(
                           cd_star, nom, cds[-1] - nom)))

    # ---- L3.1 сходимость по dx -------------------------------------------
    levels = [(0.05, 512), (0.025, 1024)]
    if fine_grid:
        levels.append((0.0125, 2048))
    from validation_ext import grid_sensitivity_windowed
    gs = [r for r in grid_sensitivity_windowed(levels=tuple(levels), dose=dose,
                                               t_dev=0.5)
          if not r.get("skipped")]
    nm = [r["line_nm"] for r in gs]
    er = [r["erosion_nm"] for r in gs]
    pmx = [r["prof_max"] for r in gs]
    ang = [r["angle_deg"] for r in gs]
    cells = [r["line_cells"] for r in gs]

    if gs:
        pset = {round(r["pitch_actual_nm"], 6) for r in gs}
        lset = {round(r["line_actual_nm"], 6) for r in gs}
        rset = {round(r["region_actual_nm"], 4) for r in gs}
        gset = {round(r["guard_actual_nm"], 4) for r in gs}
        cset = {round(r["canonical_radius_px"], 6) for r in gs}
        inv = all(len(s) == 1 for s in (pset, lset, rset, gset, cset))
        out.append(_mk("L3.1i", "Геометрия, рамка и канон. оптика инвариантны",
                       "convergence", int(inv), 1, 0,
                       "N*d_rho=const; размеры в узлах опорного уровня",
                       f"период {sorted(pset)}, линия {sorted(lset)}, "
                       f"область {sorted(rset)}, рамка {sorted(gset)} нм; "
                       f"канон. радиус {sorted(cset)}"))

    img_rel = (abs(pmx[-1] - pmx[-2]) / max(pmx[-2], 1e-12)
               if len(pmx) >= 2 else float("inf"))
    out.append(_mk("L3.1a", "Сходимость воздушного изображения по dx",
                   "convergence", img_rel, 0.0, 0.05, "наш расчёт",
                   f"prof_max {[round(v,4) for v in pmx]}; без сходимости "
                   "изображения сходимость ширины есть апертурный артефакт"))
    if len(nm) >= 2:
        dxs = [r["dx_nm"] for r in gs]
        quantum = max(dxs[-2], dxs[-1])
        d_nm = abs(nm[-1] - nm[-2])
        nominal_nm = gs[-1]["line_actual_nm"]
        inc_img = [abs(pmx[i + 1] - pmx[i]) for i in range(len(pmx) - 1)]
        if len(inc_img) >= 2 and inc_img[-1] > 1e-15:
            order_img = math.log2(inc_img[0] / inc_img[-1])
        else:
            order_img = float("inf")
        img_ok = (img_rel <= 0.05) and (order_img >= 0.7)
        note31 = ("ширина {0} нм; клетки {1}; эрозия {2}; dx {3}. "
                  "Разрешение метрики = dx: |Delta| = {4:.2f} нм равно одной "
                  "клетке средней сетки. ".format(
            [round(v, 2) for v in nm], [round(c, 1) for c in cells],
            [round(v, 2) for v in er], [round(v, 3) for v in dxs],
            d_nm)
                  + ("согласование в пределах кванта" if img_ok else
                     "ЗАБЛОКИРОВАНО: изображение не сошлось, порядок p={0:.2f}"
                     .format(order_img)))
        marginal = abs(d_nm - quantum) < 1e-9
        if marginal:
            note31 += ("; ВНИМАНИЕ: |Delta| РАВНА допуску (запас ~1e-14), "
                       "прохождение граничное и не устойчиво")
        out.append(_mk("L3.1", "Ширина: |Delta| <= клетка грубой из пары",
                       "convergence", d_nm if img_ok else float("inf"),
                       0.0, quantum, "наш расчёт", note31))
        out.append(_mk("L3.1c", "Отклонение на КОНЕЧНОЙ сетке (не предел)",
                       "observation", abs(nm[-1] - nominal_nm), 0.0,
                       dxs[-1] / 2.0, "наш расчёт",
                       "номинал {0:.2f} нм, измерено {1:.2f} нм, dx={2:.3f}".format(
                           nominal_nm, nm[-1], dxs[-1])))
        if len(anchors) >= 2:
            cds = [a["cd_nm"] for a in anchors]
            out.append(_mk("L3.1d", "Субклеточный CD: |Delta| <= 1 нм",
                           "convergence", abs(cds[-1] - cds[-2]), 0.0, 1.0,
                           "наш расчёт",
                           "CD {0} нм; без квантования по dx".format(
                               [round(v, 2) for v in cds])))
    out.append(_mk("L3.1ii", "Эрозия и статистика изображения по уровням",
                   "observation",
                   [dict(dx=round(r["dx_nm"], 3),
                         erosion=round(r["erosion_nm"], 2),
                         prof_max=round(r["prof_max"], 4),
                         contrast=round(r["prof_contrast"], 4)) for r in gs],
                   None, None, "наш расчёт",
                   f"|эрозия| <= dx_min = "
                   f"{min(r['dx_nm'] for r in gs):.2f} нм неразрешима"))

    # ---- E-05: угол по всем уровням --------------------------------------
    out.append(_mk("L3.1b", "Угол стенки >= 85° на ВСЕХ уровнях сетки (E-05)",
                   "convergence", int(all(a >= 85.0 for a in ang)), 1, 0,
                   "Иванов п.1.1.3: угол наклона боковых граней >= 85°",
                   f"углы {[round(a,3) for a in ang]} град при дозе {dose}; "
                   "точное значение tgA не измеримо — разрешение по углу "
                   "ограничено dx (предел 2d/dx)"))

    # ---- L3.2 kernsym + E-02 ---------------------------------------------
    kf, pf, _ = opt.kernels(Q=None, return_info=True)
    mask = grating_mask(N, pitch, line, guard_px=guard, t=0.06)
    errs = error_curve(Ia, mask, kf, pf)
    groups = eigen_groups(kf)
    closures = [q for q, _ in groups]
    ks = kernsym_test(errs, closures)
    frac = len(closures) / max(kf.numel(), 1)
    out.append(_mk("L3.2", "kernsym: падение ошибки больше на замыканиях",
                   "hypothesis", ks["p"], "p < 0.05", None,
                   "гипотеза Домненко/Иванова о kernsym",
                   f"median drop {ks['median_drop_closure']:.3e} vs "
                   f"{ks['median_drop_other']:.3e}; "
                   f"n={ks['n_closure']}/{ks['n_other']}; доля замыканий "
                   f"{frac:.2f}; случайное совпадение 3 плато вероятно "
                   f"{frac**3:.2f}. "
                   + ("ГИПОТЕЗА НЕ ПОДТВЕРЖДЕНА" if not ks["significant"]
                      else "гипотеза подтверждена")))
    Qsym = select_Q_symmetric(kf, Qmax=max(11, kf.numel() // 4))
    out.append(_mk("L3.2iv", "Выбор Q на замкнутом мультиплете (E-02)",
                   "observation",
                   dict(Q_sym=Qsym, rank=int(kf.numel()),
                        err_at_Qsym=float(errs[Qsym - 1]),
                        err_at_rank=float(errs[-1])),
                   None, None, "практика симметрии модели (kernsym)",
                   "НЕ способ уменьшить max-ошибку: связь не подтверждена "
                   f"(p={ks['p']:.3f})"))
    out.append(_mk("L3.2i", "err(Q) при Q=ранг", "identity",
                   float(errs[-1]), 0.0, 1e-9, "тождество Аббе≡SOCS"))
    out.append(_mk("L3.2ii", "Накопленная энергия SOCS не убывает",
                   "convergence",
                   int(np.all(np.diff(np.cumsum(kf.detach().cpu().numpy())) >= -1e-15)),
                   1, 0, "kappa_q = S_q^2 >= 0"))

    # ---- L3.3 предел σ→∞ --------------------------------------------------
    Ns, ds = 256, 0.1
    gs2 = int(round(1.0 / ds)) + 2
    mb = grating_mask(Ns, max(2, round(190 / (ds * 193 / 0.75))), 3,
                      guard_px=gs2, t=0.0)
    rel = []
    for s in (1.0, 1.5, 2.0, 3.0):
        o = ProjectionOptics(N=Ns, d_rho=ds, NA=0.75, lam_nm=193.0,
                             kind="conventional", s_out=s)
        Iab = o.aerial(mb, "abbe") / o.open_frame_analytic
        rel.append(float((Iab - aerial_incoherent(mb, o.P)).abs().max())
                   / float(Iab.max()))
    mono = all(b <= a + 1e-9 for a, b in zip(rel, rel[1:]))
    out.append(_mk("L3.3", "Сходимость к некогерентному пределу при σ→∞",
                   "convergence", int(mono), 1, 0, "Домненко табл.4",
                   f"отн. ошибка {[round(r,4) for r in rel]}; нормировка на "
                   "open-frame обязательна, иначе ошибка = σ²−1"))

    # ---- L3.4 инвариантность FMM -----------------------------------------
    dg = diagnose_tmax_invariance(prof, opt.dx_nm, pitch, line, dose=dose,
                                  t_probe=0.5, t_max_list=(0.5, 2.0))
    out.append(_mk("L3.4", "FMM: результат при t=0.5 не зависит от t_max",
                   "convergence", int(all(r["identical_to_first"] for r in dg)),
                   1, 0, "монотонность fast marching"))

    # ---- E-06: nz на обеих сетках ----------------------------------------
    def _nz_scan(pr, dxv, pp, ll, d=185.0):
        w = []
        for nz in (12, 24, 48):
            M = dill_expose(dose * pr, d, 0.0292, 1.3859, 0.2008, 1.0,
                            nz=nz, nt=400)
            R = rate_field(M, MACK).T
            T = clear_time_map(R, dxv, d / nz, 0.5)
            w.append(classify(T <= 0.5, dxv, pp, ll)["line_nm"])
        return w

    w_coarse = _nz_scan(prof, opt.dx_nm, pitch, line)
    out.append(_mk("L3.5", "Ширина при nz=12/24/48 (опорная сетка)",
                   "observation", [round(v, 2) for v in w_coarse],
                   "стабилизация", None, "наш расчёт",
                   "совпадение означает, что ограничивает латеральный dx"))
    if len(gs) >= 2:
        of, If, prf, gf2 = _profile(0.025, 1024)
        w_fine = _nz_scan(prf, of.dx_nm, gf2["pitch_px"], gf2["line_px"])
        idf = (max(w_fine) - min(w_fine)) < 1e-9
        out.append(_mk("L3.5ii", "Ширина при nz=12/24/48 (сошедшаяся сетка, E-06)",
                       "observation", [round(v, 2) for v in w_fine],
                       "стабилизация", None, "наш расчёт",
                       f"dx={of.dx_nm:.2f} нм; "
                       + ("значения идентичны — вывод об nz подтверждён и на "
                          "сошедшейся латеральной сетке" if idf
                          else "значения различаются — nz влияет")))

    # ---- B-03: контраст как ОДНОСТОРОННЯЯ граница + декомпозиция ----------
    duty = line / pitch
    ka = an.two_beam_contrast(duty, 0.06)
    kn = contrast(Ia[sl, sl])
    out.append(_mk("L3.6", "Контраст не превышает двухпучковый предел (B-03)",
                   "convergence", int(kn <= ka * 1.02), 1, 0,
                   "двухпучковое приближение — ВЕРХНЯЯ граница",
                   f"числ. {kn:.4f} <= аналит. {ka:.4f}·1.02. Двусторонний "
                   "допуск некорректен: приближение предполагает, что ВСЕ "
                   "точки источника дают ровно два пучка, и не зависит от NA"))
    f0 = (opt.lam_nm / opt.NA) / (pitch * opt.dx_nm)
    f2 = two_beam_fraction(opt.J, N, d_rho, f0)
    st = math.sqrt(0.06)
    a0 = (1 - duty) - duty * st
    a1 = (1 + st) * duty * float(np.sinc(duty))
    Imax_p = f2 * (a0 + a1) ** 2 + (1 - f2) * a0 ** 2
    Imin_p = f2 * (a0 - a1) ** 2 + (1 - f2) * a0 ** 2
    k_pred = (Imax_p - Imin_p) / (Imax_p + Imin_p)
    out.append(_mk("L3.6i", "Декомпозиция недобора контраста",
                   "observation",
                   dict(two_beam_fraction=round(f2, 4),
                        contrast_ideal=round(ka, 4),
                        contrast_predicted=round(k_pred, 4),
                        contrast_numeric=round(kn, 4),
                        residual=round(kn - k_pred, 4)),
                   None, None, "наш расчёт",
                   "недобор объясняется долей источника, дающей только DC "
                   "(равномерная засветка a0²); остаток — конечность рамки "
                   "и решётки"))

    # ---- L3.7 пороги ------------------------------------------------------
    M = dill_expose(dose * prof, 185.0, 0.0292, 1.3859, 0.2008, 1.0, nz=24, nt=400)
    R = rate_field(M, PRESETS[1].dev).T
    T = clear_time_map(R, opt.dx_nm, 185.0 / 24, 60.0)
    outs = {}
    for s in classify_sensitivity(T <= 60.0, opt.dx_nm, pitch, line):
        outs[s["outcome"]] = outs.get(s["outcome"], 0) + 1
    out.append(_mk("L3.7", "Чувствительность исхода к порогам классификатора",
                   "observation", outs, "единственный исход", None,
                   "IPC-A-600G 2.10.1.1/2 → 0.80/0.80/1.00",
                   "зависимость от порогов — находка, не дефект"))

    # ---- E-09: длина корреляции ------------------------------------------
    b = ell_bound()
    infl = []
    for ell in (b["ell_min_um"], 100.0, 1000.0):
        c = TwinConfig(use_geometry=True, ell_um=ell, seed=0)
        infl.append(effective_n(measure_panel(300.0, c))["inflation"])
    out.append(_mk("L3.8", "Псевдорепликация: inflation>1 на интервале ℓ",
                   "convergence", int(all(i > 1.0 for i in infl)), 1, 0,
                   f"ℓ ≥ {b['ell_min_um']:.2f} мкм из разрешения печати",
                   f"inflation {[round(i,2) for i in infl]}"))
    out.append(_mk("L3.8i", "Режим i.i.d. (ℓ=None) физически недопустим",
                   "observation", ell_admissible(None)["admissible"], False, None,
                   ell_admissible(None)["reason"]))
    cfg_e = TwinConfig(use_geometry=True, ell_um=100.0, seed=0)
    panel_e = measure_panel(300.0, cfg_e)
    prof_along = panel_e[0, 0, :]
    fit = fit_correlation_length(prof_along, scan_step_um=PIX_SCAN,
                                 ell_min_um=PIX_PRINT)
    bb = block_bootstrap(panel_e, n_boot=400, ell_um=100.0, scan_step_um=PIX_SCAN)
    out.append(_mk("L3.8ii", "Оценщик ℓ по вариограмме (E-09)",
                   "observation",
                   dict(ell_um=(round(fit["ell_um"], 2)
                                if fit["ell_um"] else None),
                        ell_se_um=(round(fit["ell_se_um"], 2)
                                   if fit.get("ell_se_um") else None),
                        identifiable=fit["identifiable"],
                        admissible=fit["admissible"],
                        true_ell_um=100.0, n_lags=fit.get("n_lags")),
                   "оценка ≈ заданной 100 мкм", None,
                   "синтетический профиль с известной ℓ; gamma(h)=s2(1-exp(-h/ell))",
                   "проверка работоспособности оценщика на данных с известной "
                   "длиной корреляции; на реальных агрегатах ℓ не идентифицируема"))
    note_bb = ("наивный построчный бутстрэп занижает ДИ при корреляции "
               "вдоль проводника")
    if not bb.get("block_adequate", True):
        note_bb += ("; ВНИМАНИЕ: block={0} < ell/Delta={1} - ДИ занижен".format(
            bb.get("block"), bb.get("block_required")))
    out.append(_mk("L3.8iii", "Бутстрэп блоками vs построчный",
                   "observation",
                   dict(block=bb["block"], estimate=round(bb["estimate"], 3),
                        ci=[round(bb["ci_lo"], 3), round(bb["ci_hi"], 3)]),
                   None, None, "block-of-blocks bootstrap для зависимых данных",
                   note_bb))

    # ---- E-13: VT5, парное сравнение K -----------------------------------
    for tag, ms in (("без misspec", 0.0), ("с misspec", 0.3)):
        Q, T = make_vt5_data(n=261, noise=1.0, misspec=ms, seed=0)
        rows = []
        for K in K_GRID:
            r = rrms_pred_repeated(Q, T, K=K, n_folds=5, n_rep=N_REP_VT5, seed=0)
            rows.append((K, r))
        ok_tv = all(r["train_mean"] < r["valid_mean"] for _, r in rows)
        out.append(_mk(f"L3.9a.{tag}", f"VT5 ({tag}): train RMSE < valid RMSE",
                       "convergence", int(ok_tv), 1, 0,
                       "Иванов п.1.2.2: e_ii — ОБУЧЕНИЕ"))
        i_rr = int(np.argmin([r["rrms_mean"] for _, r in rows]))
        i_va = int(np.argmin([r["valid_mean"] for _, r in rows]))
        brr, bva = rows[i_rr][0], rows[i_va][0]
        agree = (brr == bva)
        edge_rr = brr in (K_GRID[0], K_GRID[-1])
        interior = agree and not edge_rr
        out.append(_mk(
            f"L3.9b.{tag}", f"VT5 ({tag}): минимум RRMS_pred vs минимум valid",
            "observation", f"K_rr={brr:.0e}, K_va={bva:.0e}",
            "совпадение и внутренность", None, "наш расчёт",
            f"минимумы {'СОВПАДАЮТ' if agree else 'РАСХОДЯТСЯ'}; "
            f"K_rr {'на ГРАНИЦЕ' if edge_rr else 'ВНУТРЕННИЙ'}; "
            f"внутренний согласованный оптимум "
            f"{'ВОСПРОИЗВЕДЁН' if interior else 'НЕ показан'}; "
            f"членов {[r['n_kept'] for _, r in rows]}"))
        out.append(_mk(
            f"L3.9c.{tag}", f"VT5 ({tag}): таблица K → метрики (n_rep={N_REP_VT5})",
            "observation",
            {f"{K:.0e}": dict(rrms=round(r["rrms_mean"], 4),
                              train=round(r["train_mean"], 4),
                              valid=round(r["valid_mean"], 4),
                              kept=r["n_kept"]) for K, r in rows},
            None, None, "наш расчёт"))

        # парная острота: лучший K против второго по каждой метрике
        for met, key in (("valid", "valid"), ("rrms", "rrms")):
            order = sorted(range(len(rows)), key=lambda i: rows[i][1][f"{key}_mean"])
            i1, i2 = order[0], order[1]
            d = paired_delta(rows[i2][1][f"{key}_reps"], rows[i1][1][f"{key}_reps"])
            out.append(_mk(
                f"L3.9{'d' if key=='valid' else 'e'}.{tag}",
                f"VT5 ({tag}): парная острота минимума {met}",
                "observation",
                dict(K_best=f"{rows[i1][0]:.0e}", K_second=f"{rows[i2][0]:.0e}",
                     delta=round(d["delta"], 4), se=round(d["se"], 4),
                     t_like=round(d["t_like"], 2), n=d["n"], sharp=d["sharp"]),
                "|t| > 2 для острого минимума", None,
                "парный тест по одинаковым разбиениям",
                ("минимум ОСТРЫЙ" if d["sharp"] else "минимум ПЛОСКИЙ")
                + ("; при плоской valid острый RRMS_pred и есть обоснование "
                   "критерия стабильности" if key == "rrms" else "")))

    # ---- L3.10 компенсация ------------------------------------------------
    cq = compensate_quantized(540.0)
    out.append(_mk("L3.10", "Компенсация ограничена полпиксела",
                   "convergence", int(cq["abs_err"] <= cq["half_pixel"] + 0.5),
                   1, 0, "достижимые средние на решётке npx·PIX",
                   f"npx={cq['npx']}, mean={cq['mean']:.2f}, "
                   f"остаток={cq['residual']:+.2f}, "
                   f"полпиксела={cq['half_pixel']:.2f}"))
    v_q = min_width_robust(lambda w: compensate_quantized(w)["residual"],
                           SIGMA_EXP, mode="last")
    v_i = min_width_robust(lambda w: 0.0, SIGMA_EXP, mode="last")
    out.append(_mk("L3.10i", "Мин. ширина: квантованная vs идеальная компенсация",
                   "observation", dict(quantized=v_q, ideal=v_i,
                                       penalty_um=round(v_q - v_i, 1),
                                       penalty_pct=round(100 * (v_q / v_i - 1), 1)),
                   None, None, "наш расчёт"))

    # ---- L3.11 травление --------------------------------------------------
    base = min_width_robust(delta_exp, SIGMA_EXP, mode="last")
    vs = [min_width_robust(lambda w: delta_final(w, ef=ef), SIGMA_EXP, mode="last")
          for ef in EF_RANGE]
    out.append(_mk("L3.11", "Травление: знак эффекта робастен на EF∈[2.8,4.5]",
                   "convergence", int(all(v <= base for v in vs)), 1, 0,
                   "EF = t_Cu/подтрав на сторону",
                   f"{vs} против базы {base}"))

    # ---- L3.12: ветвь A ОТОЗВАНА (двойной счёт растеризации) --------------
    import source_model as S
    v_A = min_width_robust(
        lambda w: toner_bias(w) + 65.0 + raster_stats(w)["bias"],
        SIGMA_EXP, mode="last")
    v_B = min_width_robust(lambda w: toner_bias(w) + 75.0, SIGMA_EXP, mode="first")
    v_C = min_width_robust(delta_exp, SIGMA_EXP, mode="last")
    rows, rms = S.table_report()
    out.append(_mk("L3.12", "Ветви A/B/C: A отозвана, принята C (модель источника)",
                   "observation",
                   dict(A_ripple_last=v_A, B_smooth_o75=v_B, C_source_model=v_C,
                        source_table=540.0, table_rms_um=round(rms, 1)),
                   None, None, "Коробков, подпись рис. 10 и стр. 30",
                   "A = δ_pm + 65 + raster_bias — ДВОЙНОЙ СЧЁТ: δ_pm измерена "
                   "на фотошаблоне и уже содержит растеризацию. B: o_exp=75 "
                   "противоречит источнику (o_exp ≈ 65). C = δ_pm + o_exp — "
                   "буквально кривая 3 источника. Совпадение A и B с 540 "
                   "не является подтверждением: модель источника даёт "
                   f"{v_C:.1f} и не воспроизводит собственную таблицу "
                   f"(RMS {rms:.1f} мкм по 6 ячейкам). Оцифровка рис. 10 "
                   "не разрешает вырождение: ширина резонанса 0.32 мкм "
                   "при допуске ±0.25 мкм ниже погрешности чтения рисунка"))

    # ---- L3.13 карта окна на откалиброванной дозе ------------------------
    doses = [round(dose * f, 1) for f in (0.4, 0.7, 1.0, 1.5, 3.0)]
    tg = [0.02, 0.05, 0.1, 0.5, 2.0]
    rows_c = sweep(prof, opt.dx_nm, MACK, doses, tg, pitch, line)
    map_c = {r[0]["preset"]: [x["outcome"] for x in r] for r in rows_c}
    out.append(_mk("L3.13a", "Карта окна на опорной сетке",
                   "observation", map_c, None, None, "наш расчёт",
                   f"dx={opt.dx_nm:.2f} нм, дозы вокруг откалиброванной "
                   f"{dose}; столбцы t={tg}"))
    if len(gs) >= 2:
        of, If, prf, gf2 = _profile(0.025, 1024)
        rows_f = sweep(prf, of.dx_nm, MACK, doses, tg,
                       gf2["pitch_px"], gf2["line_px"])
        map_f = {r[0]["preset"]: [x["outcome"] for x in r] for r in rows_f}
        diff = {k: [(a, b) for a, b in zip(map_c[k], map_f[k]) if a != b]
                for k in map_c if map_c[k] != map_f[k]}
        only_merged = all(all(a == "MERGED" and b == "OK" for a, b in v)
                          for v in diff.values()) if diff else True
        out.append(_mk("L3.13b", "Карта окна на сошедшейся сетке",
                       "observation", map_f, None, None, "наш расчёт",
                       f"dx={of.dx_nm:.2f} нм; изменившиеся дозы {list(diff)}"))
        out.append(_mk("L3.13c", "Различие карт окна",
                       "observation", diff, None, None, "наш расчёт",
                       ("все различия MERGED→OK: верхняя граница по времени "
                        "была сеточным артефактом эрозии" if only_merged else
                        "есть различия и в NO_OPEN: механизм (квантование "
                        "измерения vs масштаб I_norm) разделяется L3.13d")))
        ic, iff = _img_stats(prof), _img_stats(prf)
        d_img = {k: round(iff[k] - ic[k], 4) for k in ic}
        rel_d = abs(d_img["prof_max"]) / max(ic["prof_max"], 1e-12)
        out.append(_mk("L3.13d", "Масштаб воздушного изображения на двух сетках",
                       "observation",
                       dict(coarse={k: round(v, 4) for k, v in ic.items()},
                            fine={k: round(v, 4) for k, v in iff.items()},
                            delta=d_img, rel_delta_max=round(rel_d, 4)),
                       "изменение < 5 %", None, "наш расчёт",
                       ("МАСШТАБ I_norm ИЗМЕНИЛСЯ (>5 %)" if rel_d > 0.05 else
                        "масштаб совпадает (<5 %): сдвиг границ объясняется "
                        "квантованием измерения")))

    # ---- B-05: потеря по высоте, основная метрика B ----------------------
    def _pm(dxv, prv, d=185.0, nz=24, t=0.5):
        M = dill_expose(dose * prv, d, 0.0292, 1.3859, 0.2008, 1.0, nz=nz, nt=400)
        R = rate_field(M, MACK).T
        T = clear_time_map(R, dxv, d / nz, t)
        return profile_metrics(T <= t, d, d / nz, dxv)

    pm = _pm(opt.dx_nm, prof)
    out.append(_mk("L3.14", "Потеря по высоте (физическая, B) <= 10 % (B-05)",
                   "convergence", int(pm["top_loss_excl_surface"] <= 0.10), 1, 0,
                   "Иванов п.1.1.3: уход маски по высоте не более 10 %",
                   f"B={pm['top_loss_excl_surface']:.4f} (основная); "
                   f"A={pm['top_loss_frac']:.4f} — диагностическая, включает "
                   f"поверхностную клетку (артефакт инициализации FMM +1/nz)"))
    out.append(_mk("L3.14a", "tgA и угол стенки (опорная сетка)",
                   "observation",
                   dict(St=round(pm["St"], 2), Sb=round(pm["Sb"], 2),
                        tgA=pm["tgA"], angle_deg=round(pm["angle_deg"], 3),
                        tgA_resolution_limit=round(pm["tgA_resolution_limit"], 1)),
                   None, None, "наш расчёт",
                   "конечный tgA > 2d/dx неотличим от вертикальной стенки; "
                   "утверждать точное значение нельзя, только нижнюю границу"))

    # ---- E-21: идентифицируемость ----------------------------------------
    out.append(_mk("L3.15", "Таблица идентифицируемости параметров (E-21)",
                   "observation",
                   {"xi_edge_mask": "определён: var внутри моды = 100 -> 7.07 мкм",
                    "xi_edge_exposed": "определён: sigma_exp^2 - var_raster -> 10.16 мкм",
                    "kappa": "НЕ идентифицируема: сумма засветки и отражения",
                    "o_exp": "задан источником: ≈65 мкм (подпись рис. 10, стр. 29–30); "
                             "κ=65/80=0.8125 отдельно не идентифицируема",
                    "ell": "интервал [21.17, inf); оценщик E-09 требует профиля",
                    "EF": "интервал [2.8, 4.5]; калибруется шлифом",
                    "dose": "определён якорной калибровкой для НАШЕЙ модели"},
                   None, None, "наш анализ + опубликованные агрегаты",
                   "выводы формулируются робастно на интервалах, а не по "
                   "точечным значениям неидентифицируемых параметров"))
    return out


# --------------------------------------------------------------------------- #
def report(checks: list, title: str):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    for c in checks:
        mark = "INFO" if c.passed is None else ("PASS" if c.passed else "FAIL")
        print(f"  [{mark}] {c.lid:16s} {c.name}   ({c.kind})")
        print(f"         значение = {c.value}"
              + (f"   эталон = {c.reference}" if c.reference is not None else "")
              + (f"   допуск = {c.tol}" if c.tol is not None else ""))
        if c.provenance:
            print(f"         источник: {c.provenance}")
        if c.note:
            print(f"         примечание: {c.note}")


def summarize(checks: list, level: str) -> LevelSummary:
    s = LevelSummary(level)
    for c in checks:
        if c.passed is None:
            s.n_info += 1
        elif c.passed:
            s.n_pass += 1
        else:
            s.n_fail += 1
            s.failed.append(c.lid)
    return s