"""Эксперимент L3: самосогласованность, сходимость, робастность на интервалах.

Правила уровня:
  * конфигурация сетки не подменяется молча: несовпадение N*d_rho с опорным
    значением — явная ошибка конфигурации;
  * первичная метрика ширины — субклеточный CD по изолинии при ФИКСИРОВАННОЙ
    (экстраполированной) дозе; быстрый марш для неё решается на сетке,
    измельчённой в 4 раза (log R билинейно), кромка локализуется
    интегралом медленности; счёт клеток сохранён только как диагностика;
  * порядок сходимости выдаётся лишь по трём и более уровням сетки;
  * сравнение регуляризации VT5 — все пары K, парный тест по одинаковым
    разбиениям, поправка Холма на множественность.
"""
from __future__ import annotations

import math

import numpy as np

from core.analytic import two_beam_contrast
from core.optics import (ProjectionOptics, aerial_incoherent, contrast,
                         eigen_groups, error_curve, grating_mask,
                         kernsym_test, select_Q_symmetric,
                         two_beam_fraction)
from core.resist import (cd_at_depth_refined, cd_subcell, clear_time_map,
                         dill_expose, profile_metrics)
from experiment.checks import mk
from experiment.profile import (calibrate_anchor_subcell,
                                grid_sensitivity_windowed, img_stats as image_stats,
                                profile_at_level)
from methods.compact import make_vt5_data, paired_delta, rrms_pred_repeated
from methods.stats_tests import block_bootstrap, fit_correlation_length
import process.source_model as S
from process.presets import (MACK, PRESETS, REF_D_RHO, REF_N,
                             calibrate_anchor, classify,
                             classify_sensitivity,
                             diagnose_tmax_invariance, rate_field, sweep)
from process.stand import (EF_RANGE, PIX_PRINT, PIX_SCAN, SIGMA_EXP,
                           TwinConfig, compensate_quantized, delta_exp,
                           delta_final, effective_n, ell_admissible,
                           ell_bound, measure_panel, min_width_robust,
                           raster_stats, toner_bias)

__all__ = ["run_L3"]

K_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0)
N_REP_VT5 = 20
_DILL = (0.0292, 1.3859, 0.2008)   # A, B, C модели Дилла
D_NM = 185.0
T_DEV = 0.5
DOSE_SIGMA = 0.25                  # мДж/см2, шаг якорной калибровки / 2


def _mk(lid, name, kind, value, reference=None, tol=None,
        provenance="", note=""):
    return mk(lid, name, kind, value, reference, tol, provenance, note)


def _order(vals):
    """Приросты и наблюдаемый порядок по равношаговым уровням."""
    inc = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
    if len(inc) >= 2 and inc[-1] > 1e-12 and inc[0] > 1e-12:
        return inc, math.log2(inc[0] / inc[-1])
    return inc, float("inf")


def _rich(vals, p):
    if not (math.isfinite(p) and p > 0.05):
        return float(vals[-1])
    return vals[-1] + (vals[-1] - vals[-2]) / (2.0 ** p - 1.0)


def _two_sided_t_p(t_abs, df):
    try:
        from scipy import stats
        return float(2.0 * stats.t.sf(abs(t_abs), df))
    except Exception:
        return float(math.erfc(abs(t_abs) / math.sqrt(2.0)))


def _holm(pairs, alpha=0.05):
    """Процедура Холма (step-down) поверх списка пар с ключом 'p'."""
    m = len(pairs)
    order = sorted(range(m), key=lambda i: pairs[i]["p"])
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pairs[idx]["p"])
        running = max(running, adj)
        pairs[idx]["p_holm"] = float(running)
        pairs[idx]["significant"] = bool(running <= alpha)
    return pairs


def _pairwise_sharpness(rows, reps_key, alpha=0.05):
    """Все пары K: парные повторы, t-подобная статистика, Холм.

    rows — список кортежей (K, результат rrms_pred_repeated). Основной путь —
    compact.pairwise_sharpness({K: повторы}) с разбором ключей вида
    «K1_vs_K2»; запасной — локальный расчёт через paired_delta.
    Возвращается: pairs, best_K, second_K, holm_significant, p_holm_best_second.
    """
    pairs = None
    try:
        from methods.compact import pairwise_sharpness
        res = pairwise_sharpness({float(K): r[reps_key] for K, r in rows})
    except Exception:
        res = None
    if isinstance(res, dict) and res:
        pairs = []
        for key, pr in res.items():
            try:
                a, b = str(key).split("_vs_")
                k1, k2 = float(a), float(b)
            except (ValueError, TypeError):
                continue
            pairs.append(dict(K1=k1, K2=k2, delta=float(pr["delta"]),
                              se=float(pr["se"]), t_like=float(pr["t_like"]),
                              p=float(pr["p"])))
        if not pairs:
            pairs = None
    if pairs is None:
        pairs = []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                d = paired_delta(rows[j][1][reps_key], rows[i][1][reps_key])
                pairs.append(dict(
                    K1=float(rows[i][0]), K2=float(rows[j][0]),
                    delta=float(d["delta"]), se=float(d["se"]),
                    t_like=float(d["t_like"]),
                    p=_two_sided_t_p(d["t_like"], max(d["n"] - 1, 1))))
    _holm(pairs, alpha)
    order = sorted(range(len(rows)),
                   key=lambda i: float(np.mean(rows[i][1][reps_key])))
    kb, ks = float(rows[order[0]][0]), float(rows[order[1]][0])
    bs = next((p for p in pairs
               if {p["K1"], p["K2"]} == {kb, ks}), None)
    return dict(pairs=pairs, best_K=kb, second_K=ks,
                holm_significant=bool(bs and bs["significant"]),
                p_holm_best_second=(float(bs["p_holm"]) if bs else None),
                n_pairs=len(pairs), alpha=float(alpha))


def run_L3(N=512, d_rho=0.05, quick=False, fine_grid=False) -> list:
    """quick принимается для совместимости сигнатуры и на состав L3
    не влияет (все уровни нужны для выводов о сходимости)."""
    if abs(N * d_rho - REF_N * REF_D_RHO) > 1e-9 * REF_N * REF_D_RHO:
        raise ValueError(
            f"run_L3: N*d_rho={N * d_rho:.6f} не равно опорному "
            f"{REF_N * REF_D_RHO:.6f}; каноническая оптика зависит от "
            f"N*d_rho, подмена конфигурации недопустима")

    out = []
    opt, Ia, prof, gg = profile_at_level(d_rho, N)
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
                   "радиус зрачка не менее 25; рамка не меньше оптич. диаметра",
                   None, "Иванов (3.1); Домненко (36)",
                   f"рамка {guard * opt.dx_nm:.0f} нм >= hood "
                   f"{opt.optical_diameter_nm:.0f} нм; рамка выведена из "
                   "оптического диаметра, а не из шага сетки"))

    # ---- Якорная калибровка дозы -------------------------------------------
    # Клеточная калибровка сохранена для L3.0b; допуск L3.0c учитывает
    # неопределённость дозы: шаг калибровки, пересчитанный в CD.
    cal = calibrate_anchor(prof, opt.dx_nm, pitch, line, dev=MACK, t_dev=T_DEV)
    dose = cal["dose"]
    sigma_cd = cal.get("cd_from_dose_sigma_nm")
    if sigma_cd is None:
        sens = (cal.get("dose_sensitivity_nm_per_mJcm2")
                or cal.get("dose_sensitivity_nm_per_mj_cm2"))
        sigma_cd = float(sens) * DOSE_SIGMA if sens else 0.0
    tol_anchor = max(opt.dx_nm / 2.0, float(sigma_cd))
    out.append(_mk("L3.0b", "Якорная калибровка дозы", "observation",
                   dict(dose=dose, line_nm=round(cal["line_nm"], 2),
                        nominal=round(cal["nominal"], 2),
                        abs_err=round(cal["abs_err"], 2),
                        outcome=cal["outcome"],
                        angle_deg=round(cal["angle_deg"], 3)),
                   "|CD - номинал| в пределах измерения", None, "наш расчёт",
                   f"доза для векторной модели источника равна 19 мДж/см2; "
                   f"для нашей скалярной модели оптимум {dose} мДж/см2. "
                   f"Разрешение по ширине {opt.dx_nm:.2f} нм"))
    out.append(_mk("L3.0c", "Попадание якоря в номинал в пределах измерения",
                   "convergence",
                   int(cal["abs_err"] <= tol_anchor + 1e-9), 1, 0,
                   "якорная калибровка",
                   f"|ошибка| {cal['abs_err']:.2f} нм <= max(dx/2 "
                   f"{opt.dx_nm / 2:.2f}, sigma_dose->CD {float(sigma_cd):.2f})"
                   f" = {tol_anchor:.2f} нм"))

    # ---- Сходимость профильных величин по уровням --------------------------
    lv = [(0.05, 512), (0.025, 1024)] + ([(0.0125, 2048)] if fine_grid else [])
    cache, anchors = [], []
    for dr, Nl in lv:
        try:
            o_l, _I_l, pr_l, g_l = profile_at_level(dr, Nl)
        except ValueError:
            continue
        cache.append((o_l, pr_l, g_l))
        a_l = calibrate_anchor_subcell(pr_l, o_l.dx_nm,
                                       g_l["pitch_px"], g_l["line_px"])
        a_l["dx_nm"] = o_l.dx_nm
        anchors.append(a_l)

    out.append(_mk("L3.0d", "Якорная доза по уровням (субклеточная калибровка)",
                   "observation",
                   [dict(dx=round(a["dx_nm"], 3), dose=round(a["dose"], 3),
                         cd=round(float(a["cd_nm"]), 3)) for a in anchors],
                   "сходимость дозы", None, "наш расчёт",
                   "калибровка по счёту клеток даёт алиасинг; доза — параметр "
                   "модели и обязана сходиться как изображение"))

    ds = [a["dose"] for a in anchors]
    d_star = dose
    if len(ds) >= 3:
        inc_d, p_dose = _order(ds)
        d_star = _rich(ds, p_dose)
        out.append(_mk("L3.0e", "Якорная доза: наблюдаемый порядок >= 0.7",
                       "convergence", int(p_dose >= 0.7), 1, 0, "наш расчёт",
                       "дозы {0}; приросты {1}; p={2:.2f}; последний шаг "
                       "{3:.1f} %".format(
                           [round(v, 3) for v in ds],
                           [round(v, 3) for v in inc_d], p_dose,
                           100 * inc_d[-1] / ds[-2] if ds[-2] else float("nan"))))
        out.append(_mk("L3.0f", "Доза: предел по Ричардсону", "observation",
                       round(float(d_star), 3), "предел dx->0", None,
                       "наш расчёт",
                       f"d* = {d_star:.3f} мДж/см2 против {ds[-1]:.3f} "
                       "на тонкой сетке; чувствительность CD к дозе "
                       "около 10 нм/(мДж/см2)"))
    else:
        out.append(_mk("L3.0e", "Якорная доза: наблюдаемый порядок", "info",
                       float("nan"), None, None, "наш расчёт",
                       "нужен --fine-grid: по двум уровням порядок "
                       "не определён"))

    # Фиксированная экстраполированная доза: проверка не тавтологична.
    # Быстрый марш — на сетке, измельчённой в 4 раза: на исходной сетке
    # ошибка T в нижнем ряду (dz=7.7 нм) даёт разброс CD ~1 нм между
    # уровнями dx (diag_l31: linear 3.034, slowness 1.106, slowR4 0.530 нм).
    dose_fix = d_star
    nom = gg["line_px"] * gg["dx"]
    cds, cells, dxs = [], [], []
    for o_l, pr_l, g_l in cache:
        M_l = dill_expose(dose_fix * pr_l, D_NM, *_DILL, 1.0, nz=24, nt=400)
        R_l = rate_field(M_l, MACK).T
        cd_ref, T_l = cd_at_depth_refined(R_l, o_l.dx_nm, D_NM / 24,
                                          T_DEV, 0.9, refine=4)
        cds.append(float(cd_ref))
        cells.append(float(classify(T_l <= T_DEV, o_l.dx_nm,
                                    g_l["pitch_px"], g_l["line_px"])["line_nm"]))
        dxs.append(o_l.dx_nm)

    if len(cds) >= 2:
        out.append(_mk("L3.1e", "CD и счёт клеток при одной дозе d*",
                       "observation",
                       [dict(dx=round(dxs[i], 3), cd_sub=round(cds[i], 3),
                             cd_cells=round(cells[i], 3),
                             diff=round(cells[i] - cds[i], 3))
                        for i in range(len(cds))],
                       "согласование метрик", None, "наш расчёт",
                       f"доза {dose_fix:.3f} фиксирована; номинал {nom:.2f} нм. "
                       "Расхождение cd_cells - cd_sub показывает вклад "
                       "клеточного счёта, отделённый от выбора дозы"))
        bias = [(cells[i] - cds[i]) / dxs[i] for i in range(len(cds))]
        out.append(_mk("L3.1h", "Смещение клеточной метрики в единицах dx",
                       "observation", [round(b, 3) for b in bias],
                       "константа -> артефакт первого порядка по dx", None,
                       "наш расчёт",
                       f"cd_cells - cd_sub в единицах dx: "
                       f"{[round(b, 3) for b in bias]}. Счёт клеток "
                       "квантован шагом dx; субклеточная изолиния "
                       "(интеграл медленности, быстрый марш на сетке, "
                       "измельчённой в 4 раза) — первичная метрика. "
                       "До исправления интерполяции здесь стояло "
                       "-(0.95+-0.02)*dx — артефакт линейной по T "
                       "интерполяции, а не свойство клеток"))
    if len(cds) >= 3:
        inc_c, p_cd = _order(cds)
        cd_star = _rich(cds, p_cd)
        out.append(_mk("L3.1f", "CD при d*: наблюдаемый порядок >= 0.7",
                       "convergence", int(p_cd >= 0.7), 1, 0, "наш расчёт",
                       "CD {0}; приросты {1}; p={2:.2f}".format(
                           [round(v, 3) for v in cds],
                           [round(v, 3) for v in inc_c], p_cd)))
        out.append(_mk("L3.1g", "CD при d*: предел по Ричардсону = номинал",
                       "convergence", abs(cd_star - nom), 0.0, 1.0,
                       "наш расчёт",
                       "предел {0:.3f} нм против номинала {1:.2f} нм; "
                       "отклонение на тонкой сетке {2:.3f} нм ещё не мало, "
                       "но экстраполируется к номиналу".format(
                           cd_star, nom, cds[-1] - nom)))
        out.append(_mk("L3.1k", "Субклеточный CD при d*: порядок по трём сеткам",
                       "convergence", int(p_cd >= 0.7), 1, 0, "наш расчёт",
                       f"p={p_cd:.2f} по CD {[round(v, 3) for v in cds]} нм "
                       "при фиксированной дозе"))
    elif len(cds) >= 2:
        out.append(_mk("L3.1k", "Субклеточный CD при d*: порядок по трём сеткам",
                       "info", float("nan"), None, None, "наш расчёт",
                       "нужен --fine-grid: по двум уровням порядок "
                       "не определён"))

    # ---- Геометрия/изображение по уровням (оконная чувствительность) -------
    levels = [(0.05, 512), (0.025, 1024)]
    if fine_grid:
        levels.append((0.0125, 2048))
    gs = [r for r in grid_sensitivity_windowed(levels=tuple(levels), dose=dose,
                                               t_dev=T_DEV)
          if not r.get("skipped")]
    nm = [r["line_nm"] for r in gs]
    er = [r["erosion_nm"] for r in gs]
    pmx = [r["prof_max"] for r in gs]
    ang = [r["angle_deg"] for r in gs]
    cell_nm = [r["line_cells"] for r in gs]

    if gs:
        sets = [sorted({round(r[k], 6) for r in gs}) for k in
                ("pitch_actual_nm", "line_actual_nm", "region_actual_nm",
                 "guard_actual_nm", "canonical_radius_px")]
        inv = all(len(s) == 1 for s in sets)
        out.append(_mk("L3.1i", "Геометрия, рамка и канон. оптика инвариантны",
                       "convergence", int(inv), 1, 0,
                       "N*d_rho=const; размеры в узлах опорного уровня",
                       f"период {sets[0]}, линия {sets[1]}, область {sets[2]}, "
                       f"рамка {sets[3]} нм; канон. радиус {sets[4]}"))

    img_rel = (abs(pmx[-1] - pmx[-2]) / max(pmx[-2], 1e-12)
               if len(pmx) >= 2 else float("inf"))
    out.append(_mk("L3.1a", "Сходимость воздушного изображения по dx",
                   "convergence", img_rel, 0.0, 0.05, "наш расчёт",
                   f"prof_max {[round(v, 4) for v in pmx]}; без сходимости "
                   "изображения сходимость ширины есть апертурный артефакт"))
    inc_img = [abs(pmx[i + 1] - pmx[i]) for i in range(len(pmx) - 1)]
    if len(inc_img) >= 2 and inc_img[-1] > 1e-15:
        order_img = math.log2(inc_img[0] / inc_img[-1])
    else:
        order_img = float("inf")
    img_ok = (img_rel <= 0.05) and (order_img >= 0.7)

    # Первичный критерий: субклеточный CD при фиксированной дозе.
    if len(cds) >= 2:
        d_sub = abs(cds[-1] - cds[-2])
        note31 = (f"субклеточный CD { [round(v, 3) for v in cds] } нм при "
                  f"фиксированной дозе d*={dose_fix:.3f}; "
                  f"|Delta|={d_sub:.3f} нм без квантования по dx. ")
        note31 += ("изображение сошлось (порядок p={0:.2f})".format(order_img)
                   if img_ok else
                   "ЗАБЛОКИРОВАНО: изображение не сошлось, порядок "
                   "p={0:.2f}".format(order_img))
        out.append(_mk("L3.1", "Субклеточный CD при d*: |Delta| <= 1 нм",
                       "convergence", d_sub if img_ok else float("inf"),
                       0.0, 1.0, "наш расчёт", note31))
        # Диагностика прежнего клеточного критерия (не жёсткая проверка).
        dxs_g = [r["dx_nm"] for r in gs]
        if len(nm) >= 2:
            quantum = max(dxs_g[-2], dxs_g[-1])
            d_cell = abs(nm[-1] - nm[-2])
            marginal = abs(d_cell - quantum) < 1e-9
            note_j = (f"ширина по клеткам { [round(v, 2) for v in nm] } нм; "
                      f"клетки {[round(c, 1) for c in cell_nm]}; dx "
                      f"{[round(v, 3) for v in dxs_g]}; |Delta|={d_cell:.2f} нм "
                      f"равна одной клетке ({quantum:.2f} нм грубой сетки). "
                      "Диагностика: разрешение метрики равно dx, поэтому "
                      "значение не используется как критерий сходимости.")
            if marginal:
                note_j += (" ВНИМАНИЕ: |Delta| равна кванту метрики, "
                           "прохождение граничное и не устойчиво")
            out.append(_mk("L3.1j", "Клеточный CD: |Delta| против кванта dx",
                           "observation", float(d_cell), None, None,
                           "наш расчёт", note_j))
            nominal_nm = gs[-1]["line_actual_nm"]
            out.append(_mk("L3.1c", "Отклонение на конечной сетке (не предел)",
                           "observation", abs(nm[-1] - nominal_nm), 0.0,
                           dxs_g[-1] / 2.0, "наш расчёт",
                           "номинал {0:.2f} нм, измерено {1:.2f} нм, "
                           "dx={2:.3f}".format(nominal_nm, nm[-1], dxs_g[-1])))
        if len(anchors) >= 2:
            cds_a = [a["cd_nm"] for a in anchors]
            out.append(_mk("L3.1d", "Субклеточный CD при дозе своего уровня",
                           "observation",
                           float(abs(cds_a[-1] - cds_a[-2])), None, None,
                           "наш расчёт",
                           "CD {0} нм при калибровке на каждом уровне "
                           "отдельно; слабее L3.1, где доза фиксирована"
                           .format([round(v, 2) for v in cds_a])))
    else:
        out.append(_mk("L3.1", "Субклеточный CD при d*: |Delta| <= 1 нм",
                       "info", float("nan"), None, None, "наш расчёт",
                       "нужно не менее двух уровней сетки"))

    if gs:
        out.append(_mk("L3.1ii", "Эрозия и статистика изображения по уровням",
                       "observation",
                       [dict(dx=round(r["dx_nm"], 3),
                             erosion=round(r["erosion_nm"], 2),
                             prof_max=round(r["prof_max"], 4),
                             contrast=round(r["prof_contrast"], 4)) for r in gs],
                       None, None, "наш расчёт",
                       "модуль эрозии не больше dx_min означает "
                       "неразрешимость эффекта на доступной сетке"))

    out.append(_mk("L3.1b", "Угол стенки >= 85° на всех уровнях сетки",
                   "convergence",
                   int(bool(ang) and all(a >= 85.0 for a in ang)), 1, 0,
                   "Иванов п.1.1.3: угол наклона боковых граней >= 85°",
                   f"углы {[round(a, 3) for a in ang]} град при дозе {dose}; "
                   "точное значение tgA не измеримо — разрешение по углу "
                   "ограничено dx (предел 2d/dx)"))

    # ---- Kernsym -------------------------------------------------------------
    kf, pf, _info = opt.kernels(Q=None, return_info=True)
    mask = grating_mask(N, pitch, line, guard_px=guard, t=0.06)
    errs = error_curve(Ia, mask, kf, pf)
    groups = eigen_groups(kf)
    closures = [q for q, _ in groups]
    ks = kernsym_test(errs, closures)
    frac = len(closures) / max(kf.numel(), 1)
    out.append(_mk("L3.2", "kernsym: падение ошибки больше на замыканиях",
                   "hypothesis", ks["p"], "p < 0.05", None,
                   "гипотеза о kernsym",
                   f"median drop {ks['median_drop_closure']:.3e} vs "
                   f"{ks['median_drop_other']:.3e}; "
                   f"n={ks['n_closure']}/{ks['n_other']}; доля замыканий "
                   f"{frac:.2f}; случайное совпадение 3 плато вероятно "
                   f"{frac ** 3:.2f}. "
                   + ("ГИПОТЕЗА НЕ ПОДТВЕРЖДЕНА" if not ks["significant"]
                      else "гипотеза подтверждена")))
    Qsym = select_Q_symmetric(kf, Qmax=max(11, kf.numel() // 4))
    out.append(_mk("L3.2iv", "Выбор Q на замкнутом мультиплете", "observation",
                   dict(Q_sym=Qsym, rank=int(kf.numel()),
                        err_at_Qsym=float(errs[Qsym - 1]),
                        err_at_rank=float(errs[-1])),
                   None, None, "практика симметрии модели (kernsym)",
                   "не способ уменьшить max-ошибку: связь не подтверждена "
                   f"(p={ks['p']:.3f})"))
    out.append(_mk("L3.2i", "err(Q) при Q=ранг", "identity",
                   float(errs[-1]), 0.0, 1e-9, "тождество Аббе и SOCS"))
    out.append(_mk("L3.2ii", "Накопленная энергия SOCS не убывает",
                   "convergence",
                   int(np.all(np.diff(np.cumsum(
                       kf.detach().cpu().numpy())) >= -1e-15)), 1, 0,
                   "kappa_q >= 0 по построению"))

    # ---- Предел sigma -> бесконечность -------------------------------------
    Ns, ds_ = 256, 0.1
    gs2 = int(round(1.0 / ds_)) + 2
    mb = grating_mask(Ns, max(2, round(190 / (ds_ * 193 / 0.75))), 3,
                      guard_px=gs2, t=0.0)
    rel = []
    for s in (1.0, 1.5, 2.0, 3.0):
        o = ProjectionOptics(N=Ns, d_rho=ds_, NA=0.75, lam_nm=193.0,
                             kind="conventional", s_out=s)
        Iab = o.aerial(mb, "abbe") / o.open_frame_analytic
        rel.append(float((Iab - aerial_incoherent(mb, o.P)).abs().max())
                   / float(Iab.max()))
    mono = all(b <= a + 1e-9 for a, b in zip(rel, rel[1:]))
    out.append(_mk("L3.3", "Сходимость к некогерентному пределу при sigma->inf",
                   "convergence", int(mono), 1, 0, "Домненко табл.4",
                   f"отн. ошибка {[round(r, 4) for r in rel]}; нормировка на "
                   "open-frame обязательна, иначе ошибка растёт как sigma^2"))

    # ---- Инвариантность быстрого марша -------------------------------------
    dg = diagnose_tmax_invariance(prof, opt.dx_nm, pitch, line, dose=dose,
                                  t_probe=T_DEV, t_max_list=(0.5, 2.0))
    out.append(_mk("L3.4", "FMM: результат при t=0.5 не зависит от t_max",
                   "convergence",
                   int(all(r["identical_to_first"] for r in dg)), 1, 0,
                   "монотонность быстрого марша"))

    # ---- Скан nz на обеих сетках -------------------------------------------
    def _nz_scan(pr, dxv, pp, ll, d=D_NM):
        w = []
        for nz in (12, 24, 48):
            M = dill_expose(dose * pr, d, *_DILL, 1.0, nz=nz, nt=400)
            R = rate_field(M, MACK).T
            T = clear_time_map(R, dxv, d / nz, T_DEV)
            w.append(classify(T <= T_DEV, dxv, pp, ll)["line_nm"])
        return w

    w_coarse = _nz_scan(prof, opt.dx_nm, pitch, line)
    out.append(_mk("L3.5", "Ширина при nz=12/24/48 (опорная сетка)",
                   "observation", [round(v, 2) for v in w_coarse],
                   "стабилизация", None, "наш расчёт",
                   "совпадение означает, что ограничивает латеральный dx"))
    if len(gs) >= 2:
        of, _If, prf, gf2 = profile_at_level(0.025, 1024)
        w_fine = _nz_scan(prf, of.dx_nm, gf2["pitch_px"], gf2["line_px"])
        idf = (max(w_fine) - min(w_fine)) < 1e-9
        out.append(_mk("L3.5ii", "Ширина при nz=12/24/48 (сошедшаяся сетка)",
                       "observation", [round(v, 2) for v in w_fine],
                       "стабилизация", None, "наш расчёт",
                       f"dx={of.dx_nm:.2f} нм; "
                       + ("значения идентичны — вывод об nz подтверждён и на "
                          "сошедшейся латеральной сетке" if idf
                          else "значения различаются — nz влияет")))

    # ---- Контраст: односторонняя граница и декомпозиция --------------------
    duty = line / pitch
    ka = two_beam_contrast(duty, 0.06)
    kn = contrast(Ia[sl, sl])
    out.append(_mk("L3.6", "Контраст не превышает двухпучковый предел",
                   "convergence", int(kn <= ka * 1.02), 1, 0,
                   "двухпучковое приближение — верхняя граница",
                   f"числ. {kn:.4f} <= аналит. {ka:.4f}*1.02. Двусторонний "
                   "допуск некорректен: приближение предполагает, что все "
                   "точки источника дают ровно два пучка, и не зависит от NA"))
    f0 = (opt.lam_nm / opt.NA) / (pitch * opt.dx_nm)
    f2 = two_beam_fraction(opt.J, N, d_rho, f0)
    st = math.sqrt(0.06)
    a0 = (1 - duty) - duty * st
    a1 = (1 + st) * duty * float(np.sinc(duty))
    Imax_p = f2 * (a0 + a1) ** 2 + (1 - f2) * a0 ** 2
    Imin_p = f2 * (a0 - a1) ** 2 + (1 - f2) * a0 ** 2
    k_pred = (Imax_p - Imin_p) / (Imax_p + Imin_p)
    out.append(_mk("L3.6i", "Декомпозиция недобора контраста", "observation",
                   dict(two_beam_fraction=round(f2, 4),
                        contrast_ideal=round(ka, 4),
                        contrast_predicted=round(k_pred, 4),
                        contrast_numeric=round(kn, 4),
                        residual=round(kn - k_pred, 4)),
                   None, None, "наш расчёт",
                   "недобор объясняется долей источника, дающей только DC "
                   "(равномерная засветка a0^2); остаток — конечность рамки "
                   "и решётки"))

    # ---- Чувствительность исхода к порогам классификатора ------------------
    M = dill_expose(dose * prof, D_NM, *_DILL, 1.0, nz=24, nt=400)
    R = rate_field(M, PRESETS[1].dev).T
    T = clear_time_map(R, opt.dx_nm, D_NM / 24, 60.0)
    outs = {}
    for s in classify_sensitivity(T <= 60.0, opt.dx_nm, pitch, line):
        outs[s["outcome"]] = outs.get(s["outcome"], 0) + 1
    out.append(_mk("L3.7", "Чувствительность исхода к порогам классификатора",
                   "observation", outs, "единственный исход", None,
                   "IPC-A-600G: пороги по классам точности",
                   "зависимость от порогов — находка, не дефект"))

    # ---- Длина корреляции и псевдорепликация -------------------------------
    b = ell_bound()
    infl = []
    for ell in (b["ell_min_um"], 100.0, 1000.0):
        c = TwinConfig(use_geometry=True, ell_um=ell, seed=0)
        infl.append(effective_n(measure_panel(300.0, c))["inflation"])
    out.append(_mk("L3.8", "Псевдорепликация: inflation>1 на интервале длины",
                   "convergence", int(all(i > 1.0 for i in infl)), 1, 0,
                   f"нижняя граница из разрешения печати: {b['ell_min_um']:.2f} мкм",
                   f"inflation {[round(i, 2) for i in infl]}"))
    out.append(_mk("L3.8i", "Режим независимых остатков физически недопустим",
                   "observation", ell_admissible(None)["admissible"], False,
                   None, ell_admissible(None)["reason"]))
    cfg_e = TwinConfig(use_geometry=True, ell_um=100.0, seed=0)
    panel_e = measure_panel(300.0, cfg_e)
    prof_along = panel_e[0, 0, :]
    fit = fit_correlation_length(prof_along, scan_step_um=PIX_SCAN,
                                 ell_min_um=PIX_PRINT)
    bb = block_bootstrap(panel_e, n_boot=400, ell_um=100.0, scan_step_um=PIX_SCAN)
    out.append(_mk("L3.8ii", "Оценщик длины корреляции по вариограмме",
                   "observation",
                   dict(ell_um=(round(fit["ell_um"], 2) if fit["ell_um"] else None),
                        ell_se_um=(round(fit["ell_se_um"], 2)
                                   if fit.get("ell_se_um") else None),
                        identifiable=fit["identifiable"],
                        admissible=fit["admissible"],
                        true_ell_um=100.0, n_lags=fit.get("n_lags")),
                   "оценка около заданной 100 мкм", None,
                   "синтетический профиль с известной длиной корреляции",
                   "проверка работоспособности оценщика на данных с "
                   "известной длиной; на реальных агрегатах длина "
                   "не идентифицируема"))
    note_bb = ("наивный построчный бутстрэп занижает интервал при корреляции "
               "вдоль проводника")
    if not bb.get("block_adequate", True):
        note_bb += ("; ВНИМАНИЕ: block={0} < ell/Delta={1} — интервал занижен"
                    .format(bb.get("block"), bb.get("block_required")))
    out.append(_mk("L3.8iii", "Бутстрэп блоками против построчного",
                   "observation",
                   dict(block=bb["block"], estimate=round(bb["estimate"], 3),
                        ci=[round(bb["ci_lo"], 3), round(bb["ci_hi"], 3)]),
                   None, None, "наш расчёт",
                   note_bb))

    # ---- VT5: все пары K, Холм ---------------------------------------------
    for tag, ms in (("без misspec", 0.0), ("с misspec", 0.3)):
        Q, Tt = make_vt5_data(n=261, noise=1.0, misspec=ms, seed=0)
        rows = [(K, rrms_pred_repeated(Q, Tt, K=K, n_folds=5,
                                       n_rep=N_REP_VT5, seed=0))
                for K in K_GRID]
        ok_tv = all(r["train_mean"] < r["valid_mean"] for _, r in rows)
        out.append(_mk(f"L3.9a.{tag}", f"VT5 ({tag}): train RMSE < valid RMSE",
                       "convergence", int(ok_tv), 1, 0,
                       "диагnoналь матрицы ошибок — обучение"))
        i_rr = int(np.argmin([r["rrms_mean"] for _, r in rows]))
        i_va = int(np.argmin([r["valid_mean"] for _, r in rows]))
        brr, bva = rows[i_rr][0], rows[i_va][0]
        agree = (brr == bva)
        edge_rr = brr in (K_GRID[0], K_GRID[-1])
        interior = agree and not edge_rr
        pw = {"valid": _pairwise_sharpness(rows, "valid_reps"),
              "rrms": _pairwise_sharpness(rows, "rrms_reps")}
        out.append(_mk(f"L3.9b.{tag}",
                       f"VT5 ({tag}): минимум RRMS_pred vs минимум valid",
                       "observation", f"K_rr={brr:.0e}, K_va={bva:.0e}",
                       "совпадение и внутренность", None, "наш расчёт",
                       f"минимумы {'СОВПАДАЮТ' if agree else 'РАСХОДЯТСЯ'}; "
                       f"K_rr {'на ГРАНИЦЕ' if edge_rr else 'ВНУТРЕННИЙ'}; "
                       f"внутренний согласованный оптимум "
                       f"{'ВОСПРОИЗВЕДЁН' if interior else 'НЕ показан'}; "
                       f"членов {[r['n_kept'] for _, r in rows]}"))
        out.append(_mk(f"L3.9c.{tag}",
                       f"VT5 ({tag}): таблица K и попарная острота (n_rep={N_REP_VT5})",
                       "observation",
                       dict(table={f"{K:.0e}": dict(
                           rrms=round(r["rrms_mean"], 4),
                           train=round(r["train_mean"], 4),
                           valid=round(r["valid_mean"], 4),
                           kept=r["n_kept"]) for K, r in rows},
                           pairwise=pw),
                       None, None, "наш расчёт",
                       "все пары K парным тестом по одинаковым разбиениям; "
                       "значимость лучшего против второго — с поправкой "
                       "Холма на все пары"))
        for met in ("valid", "rrms"):
            p = pw[met]
            bs = next((x for x in p["pairs"]
                       if {x["K1"], x["K2"]} == {p["best_K"], p["second_K"]}),
                      None)
            out.append(_mk(
                f"L3.9{'d' if met == 'valid' else 'e'}.{tag}",
                f"VT5 ({tag}): попарная острота минимума {met}",
                "observation",
                dict(K_best=f"{p['best_K']:.0e}",
                     K_second=f"{p['second_K']:.0e}",
                     holm_significant=p["holm_significant"],
                     p_holm=p["p_holm_best_second"],
                     n_pairs=p["n_pairs"],
                     delta=(round(bs["delta"], 4) if bs else None),
                     se=(round(bs["se"], 4) if bs else None),
                     t_like=(round(bs["t_like"], 2) if bs else None)),
                "|t| > 2 для острого минимума; значимость — по Холму", None,
                "парный тест по одинаковым разбиениям",
                ("минимум ОСТРЫЙ по Холму" if p["holm_significant"]
                 else "минимум НЕ отделён от второго по Холму")
                + ("; при плоской valid острый RRMS_pred и есть обоснование "
                   "критерия стабильности" if met == "rrms" else "")))

    # ---- Компенсация ---------------------------------------------------------
    cq = compensate_quantized(540.0)
    out.append(_mk("L3.10", "Компенсация ограничена полпиксела",
                   "convergence", int(cq["abs_err"] <= cq["half_pixel"] + 0.5),
                   1, 0, "достижимые средние на решётке пикселей",
                   f"npx={cq['npx']}, mean={cq['mean']:.2f}, "
                   f"остаток={cq['residual']:+.2f}, "
                   f"полпиксела={cq['half_pixel']:.2f}"))
    v_q = min_width_robust(lambda w: compensate_quantized(w)["residual"],
                           SIGMA_EXP, mode="last")
    v_i = min_width_robust(lambda w: 0.0, SIGMA_EXP, mode="last")
    out.append(_mk("L3.10i", "Мин. ширина: квантованная vs идеальная компенсация",
                   "observation",
                   dict(quantized=v_q, ideal=v_i,
                        penalty_um=round(v_q - v_i, 1),
                        penalty_pct=round(100 * (v_q / v_i - 1), 1)),
                   None, None, "наш расчёт"))

    # ---- Травление -----------------------------------------------------------
    base = min_width_robust(delta_exp, SIGMA_EXP, mode="last")
    vs = [min_width_robust(lambda w, ef=ef: delta_final(w, ef=ef),
                           SIGMA_EXP, mode="last") for ef in EF_RANGE]
    out.append(_mk("L3.11", "Травление: знак эффекта робастен на интервале EF",
                   "convergence", int(all(v <= base for v in vs)), 1, 0,
                   "EF = толщина меди / подтрав на сторону",
                   f"{vs} против базы {base}"))

    # ---- Ветви компенсации: принята буквальная модель источника ------------
    v_A = min_width_robust(
        lambda w: toner_bias(w) + 65.0 + raster_stats(w)["bias"],
        SIGMA_EXP, mode="last")
    v_B = min_width_robust(lambda w: toner_bias(w) + 75.0,
                           SIGMA_EXP, mode="first")
    v_C = min_width_robust(delta_exp, SIGMA_EXP, mode="last")
    _rows_s, rms_s = S.table_report()
    out.append(_mk("L3.12", "Ветви A/B/C: A отклонена, принята C",
                   "observation",
                   dict(A_ripple_last=v_A, B_smooth_o75=v_B,
                        C_source_model=v_C, source_table=540.0,
                        table_rms_um=round(rms_s, 1)),
                   None, None, "подпись к рисунку источника и текст стр. 30",
                   "A = смещение на фотошаблоне + 65 + raster_bias — двойной "
                   "счёт: смещение измерено на фотошаблоне и уже содержит "
                   "растеризацию. B: o_exp=75 противоречит источнику "
                   "(o_exp около 65). C — буквально кривая источника. "
                   "Совпадение A и B с 540 не является подтверждением: "
                   f"модель источника даёт {v_C:.1f} и не воспроизводит "
                   f"собственную таблицу (RMS {rms_s:.1f} мкм по 6 ячейкам). "
                   "Оцифровка рисунка не разрешает вырождение: ширина "
                   "резонанса 0.32 мкм при допуске +-0.25 мкм ниже "
                   "погрешности чтения рисунка"))

    # ---- Карта окна на откалиброванной дозе ---------------------------------
    doses = [round(dose * f, 1) for f in (0.4, 0.7, 1.0, 1.5, 3.0)]
    tg = [0.02, 0.05, 0.1, 0.5, 2.0]
    rows_c = sweep(prof, opt.dx_nm, MACK, doses, tg, pitch, line)
    map_c = {r[0]["preset"]: [x["outcome"] for x in r] for r in rows_c}
    out.append(_mk("L3.13a", "Карта окна на опорной сетке", "observation",
                   map_c, None, None, "наш расчёт",
                   f"dx={opt.dx_nm:.2f} нм, дозы вокруг откалиброванной "
                   f"{dose}; столбцы t={tg}"))
    if len(gs) >= 2:
        of, _If, prf, gf2 = profile_at_level(0.025, 1024)
        rows_f = sweep(prf, of.dx_nm, MACK, doses, tg,
                       gf2["pitch_px"], gf2["line_px"])
        map_f = {r[0]["preset"]: [x["outcome"] for x in r] for r in rows_f}
        diff = {k: [(a, b) for a, b in zip(map_c[k], map_f[k]) if a != b]
                for k in map_c if map_c[k] != map_f[k]}
        diff_pairs = [(k, a, b) for k, v in diff.items() for a, b in v]
        out.append(_mk("L3.13b", "Карта окна на сошедшейся сетке",
                       "observation", map_f, None, None, "наш расчёт",
                       f"dx={of.dx_nm:.2f} нм; изменившиеся дозы {list(diff)}"))
        out.append(_mk("L3.13c", "Различие карт окна", "observation", diff,
                       None, None, "наш расчёт",
                       (f"изменившиеся дозы: {list(diff)}; пары (крупная "
                        f"сетка -> тонкая): {diff_pairs}. Механизм "
                        "разделяется следующей проверкой: масштаб "
                        "изображения (L3.13d) против квантования "
                        "измерения dx" if diff else
                        "карты окна идентичны на обеих сетках")))
        ic, iff = image_stats(prof), image_stats(prf)
        d_img = {k: round(iff[k] - ic[k], 4) for k in ic}
        rel_d = abs(d_img["prof_max"]) / max(ic["prof_max"], 1e-12)
        out.append(_mk("L3.13d", "Масштаб воздушного изображения на двух сетках",
                       "observation",
                       dict(coarse={k: round(v, 4) for k, v in ic.items()},
                            fine={k: round(v, 4) for k, v in iff.items()},
                            delta=d_img, rel_delta_max=round(rel_d, 4)),
                       "изменение < 5 %", None, "наш расчёт",
                       ("МАСШТАБ НОРМИРОВКИ ИЗМЕНИЛСЯ (>5 %)" if rel_d > 0.05 else
                        "масштаб совпадает (<5 %): сдвиг границ объясняется "
                        "квантованием измерения")))

    # ---- Потеря по высоте -----------------------------------------------------
    def _pm(dxv, prv, d=D_NM, nz=24, t=T_DEV):
        M = dill_expose(dose * prv, d, *_DILL, 1.0, nz=nz, nt=400)
        R = rate_field(M, MACK).T
        T = clear_time_map(R, dxv, d / nz, t)
        return profile_metrics(T <= t, d, d / nz, dxv)

    pm = _pm(opt.dx_nm, prof)
    out.append(_mk("L3.14", "Потеря по высоте (физическая) <= 10 %",
                   "convergence", int(pm["top_loss_excl_surface"] <= 0.10),
                   1, 0, "уход маски по высоте не более 10 %",
                   f"B={pm['top_loss_excl_surface']:.4f} (основная); "
                   f"A={pm['top_loss_frac']:.4f} — диагностическая, включает "
                   "поверхностную клетку (артефакт инициализации марша +1/nz)"))
    out.append(_mk("L3.14a", "tgA и угол стенки (опорная сетка)", "observation",
                   dict(St=round(pm["St"], 2), Sb=round(pm["Sb"], 2),
                        tgA=pm["tgA"], angle_deg=round(pm["angle_deg"], 3),
                        tgA_resolution_limit=round(
                            pm["tgA_resolution_limit"], 1)),
                   None, None, "наш расчёт",
                   "конечный tgA > 2d/dx неотличим от вертикальной стенки; "
                   "утверждать точное значение нельзя, только нижнюю границу"))

    # ---- Идентифицируемость параметров ---------------------------------------
    out.append(_mk("L3.15", "Таблица идентифицируемости параметров",
                   "observation",
                   {"xi_edge_mask": "определён: дисперсия внутри моды 100 "
                                     "-> 7.07 мкм",
                    "xi_edge_exposed": "определён: sigma_exp^2 - var_raster "
                                       "-> 10.16 мкм",
                    "kappa": "не идентифицируема: сумма засветки и отражения",
                    "o_exp": "задан источником: около 65 мкм; отдельно "
                             "не идентифицируема",
                    "ell": "интервал [21.17, inf); оценщик требует профиля",
                    "EF": "интервал [2.8, 4.5]; калибруется шлифом",
                    "dose": "определён якорной калибровкой для нашей модели"},
                   None, None, "наш анализ + опубликованные агрегаты",
                   "выводы формулируются робастно на интервалах, а не по "
                   "точечным значениям неидентифицируемых параметров"))
    return out