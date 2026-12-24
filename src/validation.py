"""
validation.py — уровни доказательности L1–L3.

L1  аналитические тождества и замкнутые эталоны
L2  воспроизведение ОПУБЛИКОВАННЫХ агрегатов (внешняя валидация, чужие данные)
L3  самосогласованность, сходимость, робастность на интервалах
L4  наша линия — ОТСУТСТВУЕТ, объявляется явно, синтетикой не подменяется

КЛАССИФИКАЦИЯ: identity/reference/convergence -> жёсткий PASS/FAIL;
hypothesis/observation -> ИНФОРМАЦИОННО (отрицательный исход легитимен).

============================================================================
ДОБАВЛЕНО ПОСЛЕ ОБНАРУЖЕНИЯ АПЕРТУРНОГО АРТЕФАКТА
============================================================================
L1.14  физическая частота отсечки тождественно равна NA/lambda.
       Независимая проверка МАСШТАБА. Прежние проверки (Аббе ≡ SOCS,
       когерентный предел, open-frame) наследуют одну сетку и потому
       не ловили ошибку канонического шага.
L1.15  изображение инвариантно при измельчении dx при N*d_rho = const
       и масштабировании геометрии из опорного уровня.
L3.1   сходимость ширины засчитывается ТОЛЬКО если сошлось и само
       воздушное изображение (prof_max). Иначе это апертурный артефакт.
L3.9e  оговорка: острый минимум на ГРАНИЦЕ сетки K — не внутренний экстремум.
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
                    socs_kernels, open_frame_value, open_frame_abbe_analytic,
                    error_curve, kernsym_test, eigen_groups, canonical_step)

__all__ = ["Check", "LevelSummary", "run_L1", "run_L2", "run_L3",
           "report", "summarize", "L4_ABSENT", "HARD_KINDS", "K_GRID"]

L4_ABSENT = (
    "L4 (наша производственная линия) ОТСУТСТВУЕТ: нет паспорта установки и "
    "нет собственных измерений. Синтетические данные НЕ подменяют L4. "
    "Все утверждения о привязке к нашему процессу заблокированы."
)

HARD_KINDS = ("identity", "reference", "convergence")
K_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0)

NA_REF, LAM_REF = 0.75, 193.0
REF_D_RHO, REF_N = 0.05, 512
REF_PITCH_PX, REF_LINE_PX, REF_GUARD_PX = 15, 6, 22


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
    from presets import QUASAR
    scale = int(round((REF_D_RHO * LAM_REF / NA_REF) / (d_rho * LAM_REF / NA_REF)))
    g = dict(pitch_px=REF_PITCH_PX * scale, line_px=REF_LINE_PX * scale,
             guard=REF_GUARD_PX * scale, N=N, dx=d_rho * LAM_REF / NA_REF)
    opt = ProjectionOptics(N=N, d_rho=d_rho, NA=NA_REF, lam_nm=LAM_REF, **QUASAR)
    opt.check_scaling()
    m = grating_mask(N, g["pitch_px"], g["line_px"], guard_px=g["guard"],
                     t=t, phase_deg=180.0)
    I = opt.aerial(m, "abbe")
    prof = I[:, N // 2].detach().cpu().numpy()[g["guard"]:N - g["guard"]]
    return opt, I, prof, g


def _img_stats(pr):
    mx, mn = float(pr.max()), float(pr.min())
    return dict(prof_max=mx, prof_min=mn,
                contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0)


# --------------------------------------------------------------------------- #
#  L1
# --------------------------------------------------------------------------- #
def run_L1(N=64, d_rho=0.1, NA=0.75, lam=193.0) -> list:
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
                   f"проверено {len(rats)} комбинаций"))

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
                   f"конечное n: до {lim['max_bias_finite']:.2f} мкм ≈ полпиксела "
                   f"{lim['half_pixel']:.2f}"))

    out.append(_mk("L1.13", "N_min = 1/(Δρ Δη) при Δρ=0.1, Δη=0.25",
                   "identity", an.nyquist_N_min(), 40.0, 1e-9,
                   "Домненко (41)"))

    # --- НОВОЕ: независимые проверки физического масштаба ---
    errs = []
    for N_x, d_x in ((64, 0.1), (128, 0.05), (256, 0.05), (512, 0.025)):
        o = ProjectionOptics(N=N_x, d_rho=d_x, NA=NA, lam_nm=lam,
                             kind="conventional", s_out=0.8)
        want = NA / lam
        errs.append(abs(o.cutoff_nm_inv - want) / want)
    out.append(_mk("L1.14", "Частота отсечки ≡ NA/lambda (пересипрокность БПФ)",
                   "identity", max(errs), 0.0, 1e-9,
                   "Домненко (36): Δη·Δρ=1/N; канон. шаг = 1/(N*d_rho)",
                   "независимая проверка МАСШТАБА. Тождества Аббе≡SOCS и "
                   "open-frame наследуют одну сетку и ошибку шага не ловят"))

    # инвариантность изображения при измельчении dx, N*d_rho = const
    o1, I1, pr1, g1 = _profile(0.1, 64)
    o2, I2, pr2, g2 = _profile(0.05, 128)
    m1, m2 = float(pr1.max()), float(pr2.max())
    rel = abs(m2 - m1) / max(m1, 1e-12)
    out.append(_mk("L1.15", "Изображение инвариантно при измельчении dx",
                   "convergence", rel, 0.0, 0.05,
                   "N*d_rho=const, геометрия масштабирована из опорного уровня",
                   f"I_max {m1:.4f} -> {m2:.4f}; канон. радиус "
                   f"{o1.pupil_radius_px:.2f} -> {o2.pupil_radius_px:.2f} px; "
                   f"точек источника {o1.n_source_points} -> "
                   f"{o2.n_source_points}; период "
                   f"{g1['pitch_px']*g1['dx']:.1f} -> "
                   f"{g2['pitch_px']*g2['dx']:.1f} нм"))
    return out


# --------------------------------------------------------------------------- #
#  L2
# --------------------------------------------------------------------------- #
def run_L2() -> list:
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
                   f"проверено {n_tot} коэффициентов; значимых расхождений {n_out}"))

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
    from presets import (PRESETS, classify, classify_sensitivity,
                         grid_sensitivity_study, diagnose_tmax_invariance,
                         rate_field, sweep, MACK, QUASAR)
    from stand import (TwinConfig, measure_panel, effective_n, ell_bound,
                       ell_admissible, compensate_quantized, delta_exp,
                       delta_final, min_width_robust, SIGMA_EXP, EF_RANGE,
                       toner_bias, raster_stats)
    from compact import make_vt5_data, rrms_pred_repeated
    from resist import dill_expose, clear_time_map, profile_metrics

    out = []
    opt, Ia, prof, gg = _profile(d_rho, N)
    pitch, line, guard = gg["pitch_px"], gg["line_px"], gg["guard"]
    sl = slice(guard, N - guard)
    out.append(_mk("L3.0", "Согласованность сетки и разрешение апертуры",
                   "observation",
                   dict(N=N, d_rho=d_rho, dx_nm=round(opt.dx_nm, 3),
                        canonical_radius_px=opt.pupil_radius_px,
                        canonical_step=round(opt.canonical_step, 6),
                        n_source_points=opt.n_source_points,
                        cutoff_nm_inv=opt.cutoff_nm_inv),
                   "радиус зрачка ≳ 25 отсчётов", None, "наш расчёт",
                   "при N*d_rho < 20 источник сложной формы дискретизирован "
                   "слишком грубо; каноническая отсечка = 1"))

    # ---- L3.1 сходимость: и изображение, и ширина -------------------------
    levels = [(0.05, 512), (0.025, 1024)]
    if fine_grid:
        levels.append((0.0125, 2048))
    gs = [r for r in grid_sensitivity_study(levels=tuple(levels), t_dev=0.5)
          if not r.get("skipped")]
    nm = [r["line_nm"] for r in gs]
    er = [r["erosion_nm"] for r in gs]
    pm = [r["prof_max"] for r in gs]
    cells = [r["line_cells"] for r in gs]

    if gs:
        pset = {round(r["pitch_actual_nm"], 6) for r in gs}
        lset = {round(r["line_actual_nm"], 6) for r in gs}
        rset = {round(r["region_actual_nm"], 4) for r in gs}
        cset = {round(r["canonical_radius_px"], 6) for r in gs}
        inv = (len(pset) == 1 and len(lset) == 1 and len(rset) == 1
               and len(cset) == 1)
        out.append(_mk("L3.1i", "Геометрия и каноническая оптика инвариантны",
                       "convergence", int(inv), 1, 0,
                       "N*d_rho=const; размеры в узлах опорного уровня",
                       f"период {sorted(pset)}, линия {sorted(lset)}, "
                       f"область {sorted(rset)} нм; канон. радиус {sorted(cset)}"))

    if len(nm) >= 2:
        img_rel = abs(pm[-1] - pm[-2]) / max(pm[-2], 1e-12)
        img_ok = img_rel <= 0.05
        out.append(_mk("L3.1a", "Сходимость воздушного изображения по dx",
                       "convergence", img_rel, 0.0, 0.05, "наш расчёт",
                       f"prof_max {[round(v,4) for v in pm]}; "
                       "без сходимости изображения сходимость ширины "
                       "является апертурным артефактом"))
        d_nm = abs(nm[-1] - nm[-2])
        out.append(_mk("L3.1", "Сходимость ширины линии по dx",
                       "convergence", d_nm if img_ok else float("inf"),
                       0.0, 2.0, "наш расчёт",
                       f"ширина {[round(v,2) for v in nm]} нм; "
                       f"клетки {[round(c,1) for c in cells]}; "
                       f"эрозия {[round(v,2) for v in er]}"
                       + ("" if img_ok else
                          "; ЗАБЛОКИРОВАНО: изображение не сошлось")))
    out.append(_mk("L3.1ii", "Эрозия и статистика изображения по уровням",
                   "observation",
                   [dict(dx=round(r["dx_nm"], 3),
                         erosion=round(r["erosion_nm"], 2),
                         prof_max=round(r["prof_max"], 4),
                         contrast=round(r["prof_contrast"], 4)) for r in gs],
                   None, None, "наш расчёт",
                   f"|эрозия| ≤ dx_min = "
                   f"{min(r['dx_nm'] for r in gs):.2f} нм неразрешима"))

    # ---- L3.2 kernsym -----------------------------------------------------
    kf, pf, _ = opt.kernels(Q=None, return_info=True)
    mask = grating_mask(N, pitch, line, guard_px=guard, t=0.06)
    errs = error_curve(Ia, mask, kf, pf)
    closures = [q for q, _ in eigen_groups(kf)]
    ks = kernsym_test(errs, closures)
    frac = len(closures) / max(kf.numel(), 1)
    out.append(_mk("L3.2", "kernsym: падение ошибки больше на замыканиях",
                   "hypothesis", ks["p"], "p < 0.05", None,
                   "гипотеза Домненко/Иванова о kernsym",
                   f"median drop {ks['median_drop_closure']:.3e} vs "
                   f"{ks['median_drop_other']:.3e}; "
                   f"n={ks['n_closure']}/{ks['n_other']}; "
                   f"доля замыканий {frac:.2f}; случайное совпадение 3 плато "
                   f"вероятно {frac**3:.2f}. "
                   + ("ГИПОТЕЗА НЕ ПОДТВЕРЖДЕНА" if not ks["significant"]
                      else "гипотеза подтверждена")))
    out.append(_mk("L3.2i", "err(Q) при Q=ранг", "identity",
                   float(errs[-1]), 0.0, 1e-9, "тождество Аббе≡SOCS"))
    out.append(_mk("L3.2ii", "Накопленная энергия SOCS не убывает",
                   "convergence",
                   int(np.all(np.diff(np.cumsum(kf.detach().cpu().numpy())) >= -1e-15)),
                   1, 0, "kappa_q = S_q^2 >= 0"))

    # ---- L3.3 предел σ→∞ --------------------------------------------------
    Ns, ds = 256, 0.1
    gs2 = int(round(1.0 / ds)) + 2
    mb = grating_mask(Ns, max(2, round(190 / (ds * LAM_REF / NA_REF))), 3,
                      guard_px=gs2, t=0.0)
    rel = []
    for s in (1.0, 1.5, 2.0, 3.0):
        o = ProjectionOptics(N=Ns, d_rho=ds, NA=NA_REF, lam_nm=LAM_REF,
                             kind="conventional", s_out=s)
        Iab = o.aerial(mb, "abbe") / o.open_frame_analytic
        rel.append(float((Iab - aerial_incoherent(mb, o.P)).abs().max())
                   / float(Iab.max()))
    mono = all(b <= a + 1e-9 for a, b in zip(rel, rel[1:]))
    out.append(_mk("L3.3", "Сходимость к некогерентному пределу при σ→∞",
                   "convergence", int(mono), 1, 0,
                   "Домненко табл.4",
                   f"отн. ошибка {[round(r,4) for r in rel]}; нормировка на "
                   "open-frame обязательна, иначе ошибка = σ²−1"))

    # ---- L3.4 инвариантность FMM -----------------------------------------
    dg = diagnose_tmax_invariance(prof, opt.dx_nm, pitch, line,
                                  t_probe=0.5, t_max_list=(0.5, 2.0))
    out.append(_mk("L3.4", "FMM: результат при t=0.5 не зависит от t_max",
                   "convergence", int(all(r["identical_to_first"] for r in dg)),
                   1, 0, "монотонность fast marching"))

    # ---- L3.5 nz ----------------------------------------------------------
    def _nz_scan(pr, dxv, pp, ll, d=185.0):
        w = []
        for nz in (12, 24, 48):
            M = dill_expose(19.0 * pr, d, 0.0292, 1.3859, 0.2008, 1.0,
                            nz=nz, nt=400)
            R = rate_field(M, MACK).T
            T = clear_time_map(R, dxv, d / nz, 0.5)
            w.append(classify(T <= 0.5, dxv, pp, ll)["line_nm"])
        return w

    widths = _nz_scan(prof, opt.dx_nm, pitch, line)
    out.append(_mk("L3.5", "Ширина линии при nz=12/24/48",
                   "observation", widths, "стабилизация", None, "наш расчёт",
                   "совпадение означает, что ограничивает латеральный dx"))

    # ---- L3.6 контраст ----------------------------------------------------
    ka = an.two_beam_contrast(line / pitch, 0.06)
    kn = contrast(Ia[sl, sl])
    out.append(_mk("L3.6", "Контраст: численный vs двухпучковая аналитика",
                   "reference", kn, ka, 0.02, "наш расчёт vs приближение",
                   "приближение не зависит от NA и не валидирует масштаб; "
                   "масштаб проверяется L1.14"))

    # ---- L3.7 пороги ------------------------------------------------------
    M = dill_expose(19.0 * prof, 185.0, 0.0292, 1.3859, 0.2008, 1.0, nz=24, nt=400)
    R = rate_field(M, PRESETS[1].dev).T
    T = clear_time_map(R, opt.dx_nm, 185.0 / 24, 60.0)
    outs = {}
    for s in classify_sensitivity(T <= 60.0, opt.dx_nm, pitch, line):
        outs[s["outcome"]] = outs.get(s["outcome"], 0) + 1
    out.append(_mk("L3.7", "Чувствительность исхода к порогам классификатора",
                   "observation", outs, "единственный исход", None,
                   "IPC-A-600G 2.10.1.1/2 → 0.80/0.80/1.00",
                   "зависимость от порогов — находка, не дефект"))

    # ---- L3.8 псевдорепликация -------------------------------------------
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

    # ---- L3.9 VT5 ---------------------------------------------------------
    for tag, ms in (("без misspec", 0.0), ("с misspec", 0.3)):
        Q, T = make_vt5_data(n=261, noise=1.0, misspec=ms, seed=0)
        rows = []
        for K in K_GRID:
            r = rrms_pred_repeated(Q, T, K=K, n_folds=5, n_rep=5, seed=0)
            rows.append((K, r["rrms_mean"], r["train_mean"],
                         r["valid_mean"], r["n_kept"],
                         r["valid_std"], r["rrms_std"]))
        ok_tv = all(t < v for _, _, t, v, _, _, _ in rows)
        out.append(_mk(f"L3.9a.{tag}", f"VT5 ({tag}): train RMSE < valid RMSE",
                       "convergence", int(ok_tv), 1, 0,
                       "Иванов п.1.2.2: e_ii — ОБУЧЕНИЕ"))
        brr = min(rows, key=lambda t: t[1])[0]
        bva = min(rows, key=lambda t: t[3])[0]
        agree = (brr == bva)
        edge_rr = brr in (K_GRID[0], K_GRID[-1])
        interior = agree and not edge_rr
        out.append(_mk(
            f"L3.9b.{tag}", f"VT5 ({tag}): минимум RRMS_pred vs valid",
            "observation", f"K_rr={brr:.0e}, K_va={bva:.0e}",
            "совпадение и внутренность", None, "наш расчёт",
            f"минимумы {'СОВПАДАЮТ' if agree else 'РАСХОДЯТСЯ'}; "
            f"K_rr {'на ГРАНИЦЕ' if edge_rr else 'ВНУТРЕННИЙ'}; "
            f"внутренний согласованный оптимум "
            f"{'ВОСПРОИЗВЕДЁН' if interior else 'НЕ показан'}; "
            f"членов {[r[4] for r in rows]}"))
        out.append(_mk(
            f"L3.9c.{tag}", f"VT5 ({tag}): таблица K → метрики",
            "observation",
            {f"{K:.0e}": dict(rrms=round(rr, 4), train=round(tr, 4),
                              valid=round(va, 4), kept=k)
             for K, rr, tr, va, k, _, _ in rows},
            None, None, "наш расчёт"))

        srt = sorted(rows, key=lambda t: t[3])
        (K1, _, _, v1, _, s1, _), (K2, _, _, v2, _, _, _) = srt[0], srt[1]
        se = s1 / math.sqrt(5)
        sharp = (v2 - v1) / se if se > 0 else float("inf")
        out.append(_mk(
            f"L3.9d.{tag}", f"VT5 ({tag}): острота минимума valid",
            "observation",
            dict(K_best=f"{K1:.0e}", delta_valid=round(v2 - v1, 4),
                 SE=round(se, 4), delta_in_SE=round(sharp, 2)),
            "> 2 SE", None, "наш расчёт",
            "минимум ОСТРЫЙ" if sharp > 2 else "минимум ПЛОСКИЙ"))

        srt_r = sorted(rows, key=lambda t: t[1])
        (Kr1, r1, _, _, _, _, sr1), (Kr2, r2, _, _, _, _, _) = srt_r[0], srt_r[1]
        se_r = sr1 / math.sqrt(5)
        sharp_r = (r2 - r1) / se_r if se_r > 0 else float("inf")
        edge_r = Kr1 in (K_GRID[0], K_GRID[-1])
        out.append(_mk(
            f"L3.9e.{tag}", f"VT5 ({tag}): острота минимума RRMS_pred",
            "observation",
            dict(K_best=f"{Kr1:.0e}", delta_rrms=round(r2 - r1, 4),
                 SE=round(se_r, 4), delta_in_SE=round(sharp_r, 2),
                 on_boundary=edge_r),
            "> 2 SE и не на границе", None, "наш расчёт",
            ("крутое убывание к ГРАНИЦЕ сетки K — внутренний экстремум "
             "не локализован, расширьте K_GRID" if edge_r else
             "минимум ОСТРЫЙ и ВНУТРЕННИЙ")
            + "; при плоской valid это обоснование критерия стабильности"))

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

    # ---- L3.12 вырождение -------------------------------------------------
    vs_ripple = []
    for o in (65.0, 75.0, 80.0):
        d = lambda w, o=o: toner_bias(w) + o + raster_stats(w)["bias"]
        vs_ripple.append(min_width_robust(d, SIGMA_EXP, mode="last"))
    alt = min_width_robust(lambda w: toner_bias(w) + 75.0, SIGMA_EXP, mode="first")
    out.append(_mk("L3.12", "Вырождение: (пила, last, o=65) vs (сглаж., first, o=75)",
                   "observation",
                   dict(ripple_last=vs_ripple, smooth_first_o75=alt, source=540.0),
                   None, None, "Коробков: «около 65» и «≈ 80»",
                   "ОБЕ гипотезы дают ~540; разрешается оцифровкой рис.10 "
                   f"при w≈476: пила δ="
                   f"{toner_bias(476.0)+65.0+raster_stats(476.0)['bias']:.1f}, "
                   f"сглаженная o=75 δ={toner_bias(476.0)+75.0:.1f}"))

    # ---- L3.13 карта окна на согласованной сетке --------------------------
    doses = [6, 12, 19, 60, 180]
    tg = [0.02, 0.05, 0.1, 0.5, 2.0]
    rows = sweep(prof, opt.dx_nm, MACK, doses, tg, pitch, line)
    out.append(_mk("L3.13a", "Карта окна на согласованной сетке",
                   "observation",
                   {r[0]["preset"]: [x["outcome"] for x in r] for r in rows},
                   None, None, "наш расчёт",
                   f"dx={opt.dx_nm:.2f} нм, столбцы t={tg}"))
    if len(gs) >= 2:
        o2, I2, pr2, g2 = _profile(0.025, 1024)
        rows2 = sweep(pr2, o2.dx_nm, MACK, doses, tg,
                      g2["pitch_px"], g2["line_px"])
        m2 = {r[0]["preset"]: [x["outcome"] for x in r] for r in rows2}
        m1 = {r[0]["preset"]: [x["outcome"] for x in r] for r in rows}
        diff = {k: [(a, b) for a, b in zip(m1[k], m2[k]) if a != b]
                for k in m1 if m1[k] != m2[k]}
        out.append(_mk("L3.13b", "Карта окна при dx вдвое меньше",
                       "observation", m2, None, None, "наш расчёт",
                       f"dx={o2.dx_nm:.2f} нм; изменившиеся дозы {list(diff)}"))
        out.append(_mk("L3.13c", "Различие карт окна",
                       "observation", diff, None, None, "наш расчёт",
                       "различия указывают на сеточную природу границ окна"))

    # ---- L3.14 tgA --------------------------------------------------------
    def _pm(dxv, prv, d=185.0, nz=24, t=0.5):
        M = dill_expose(19.0 * prv, d, 0.0292, 1.3859, 0.2008, 1.0, nz=nz, nt=400)
        R = rate_field(M, MACK).T
        T = clear_time_map(R, dxv, d / nz, t)
        return profile_metrics(T <= t, d, d / nz, dxv)

    pm = _pm(opt.dx_nm, prof)
    out.append(_mk("L3.14", "Угол стенки ≥ 85° на согласованной сетке",
                   "convergence", int(pm["angle_deg"] >= 85.0), 1, 0,
                   "Иванов п.1.1.3: угол наклона боковых граней ≥ 85°",
                   f"St={pm['St']:.2f}, Sb={pm['Sb']:.2f}, tgA={pm['tgA']}, "
                   f"угол={pm['angle_deg']:.3f}°; потеря по высоте "
                   f"A={pm['top_loss_frac']:.4f} (артефакт +1/nz), "
                   f"B={pm['top_loss_excl_surface']:.4f} (физическая); "
                   f"предел разрешения tgA > {pm['tgA_resolution_limit']:.1f}"))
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