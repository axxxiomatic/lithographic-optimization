"""Профиль решётки и исследование сетки на внутреннем окне.
experiment/l1 и l3 импортируют только отсюда; импорты — только core/process."""
from __future__ import annotations

import numpy as np

from constants import DILL_A, DILL_B, DILL_C
from core.optics import ProjectionOptics, grating_mask
from core.resist import (cd_subcell, clear_time_map, dill_expose,
                         profile_metrics, cd_at_depth_refined)
from process.presets import (HOOD_NM, LAM_REF, MACK, NA_REF, QUASAR,
                             REF_D_RHO, REF_GUARD_PX, REF_LINE_PX, REF_N,
                             REF_PITCH_PX, classify, interior_window,
                             rate_field)

__all__ = ["profile_at_level", "img_stats", "cd_subcell",
           "calibrate_anchor_subcell", "grid_sensitivity_windowed",
           "imax_at_level"]


def profile_at_level(d_rho, N, t=0.06):
    """Явная валидация масштаба: scale целая >= 1 и N*d_rho инвариантен."""
    dx_ref = REF_D_RHO * LAM_REF / NA_REF
    dx = d_rho * LAM_REF / NA_REF
    scale_f = dx_ref / dx
    scale = int(round(scale_f))
    if scale < 1 or abs(scale_f - scale) > 1e-9:
        raise ValueError(
            f"profile_at_level(d_rho={d_rho}, N={N}): scale={scale_f:.4f} "
            f"не целый >= 1. d_rho должен быть REF_D_RHO/2^k, "
            f"REF_D_RHO={REF_D_RHO}")
    R_ref = REF_N * REF_D_RHO
    if abs(N * d_rho - R_ref) > 1e-9 * R_ref:
        raise ValueError(
            f"profile_at_level: N*d_rho={N*d_rho:.3f} != опорного {R_ref:.3f}; "
            "каноническая оптика не инвариантна")
    g = dict(pitch_px=REF_PITCH_PX * scale, line_px=REF_LINE_PX * scale,
             guard=REF_GUARD_PX * scale, N=N, dx=dx, scale=scale)
    if N - 2 * g["guard"] < 2 * g["pitch_px"]:
        raise ValueError(f"profile_at_level: область {N-2*g['guard']}px < 2 периодов")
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


def img_stats(pr):
    mx, mn = float(pr.max()), float(pr.min())
    return dict(prof_max=mx, prof_min=mn,
                contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0)


def calibrate_anchor_subcell(prof, dx_nm, pitch_px, line_px, dev=None,
                             t_dev=0.5, d_nm=185.0, nz=24, nt=400,
                             z_frac=0.9, refine=4):
    """Доза, при которой субклеточный CD равен номиналу.

    Стадия 1: скан и бисекция на исходной сетке (refine=1) — окрестность.
    Стадия 2: бисекция по CD с быстрым маршем на сетке, измельчённой
    в `refine` раз, — та же числовая модель, которой измеряется L3.1.
    Без стадии 2 остаточная ошибка T в нижнем ряду (dz=7.7 нм) даёт
    разброс CD ~1 нм между уровнями dx (tools/diag_l31.py).
    """
    dev = MACK if dev is None else dev
    nominal = line_px * dx_nm

    def cd_at(E, ref=1):
        M = dill_expose(E * prof, d_nm, DILL_A, DILL_B, DILL_C, 1.0,
                        nz=nz, nt=nt)
        R = rate_field(M, dev).T
        if ref <= 1:
            T = clear_time_map(R, dx_nm, d_nm / nz, t_dev)
            return cd_subcell(T, t_dev, dx_nm, z_frac, R=R)
        return cd_at_depth_refined(R, dx_nm, d_nm / nz, t_dev,
                                   z_frac, refine=ref)[0]

    best = None
    for E in np.arange(4.0, 40.01, 1.0):
        e = abs(cd_at(float(E)) - nominal)
        if best is None or e < best["abs_err"]:
            best = dict(dose=float(E), abs_err=e)
    lo, hi = best["dose"] - 1.0, best["dose"] + 1.0
    for E in np.arange(lo, hi + 1e-9, 0.05):
        e = abs(cd_at(float(E)) - nominal)
        if e < best["abs_err"]:
            best = dict(dose=float(E), abs_err=e)

    def _bisect(ref, blo, bhi, n=7):
        # CD убывает с дозой: на blo CD>=номинала, на bhi CD<=номинала
        if cd_at(blo, ref) - nominal < 0.0 or cd_at(bhi, ref) - nominal > 0.0:
            return None
        for _ in range(n):
            mid = 0.5 * (blo + bhi)
            if cd_at(mid, ref) - nominal >= 0.0:
                blo = mid
            else:
                bhi = mid
        e = 0.5 * (blo + bhi)
        return e, abs(cd_at(e, ref) - nominal)

    r1 = _bisect(1, best["dose"] - 0.05, best["dose"] + 0.05)
    if r1 is not None and r1[1] < best["abs_err"]:
        best = dict(dose=float(r1[0]), abs_err=float(r1[1]))

    r4 = _bisect(refine, best["dose"] - 0.75, best["dose"] + 0.75)
    if r4 is None:
        r4 = _bisect(refine, best["dose"] - 2.0, best["dose"] + 1.0)
    if r4 is not None:
        best = dict(dose=float(r4[0]), abs_err=float(r4[1]))
    best["cd_nm"] = cd_at(best["dose"], refine)
    best["nominal"] = nominal
    best["refine"] = int(refine)
    return best


def grid_sensitivity_windowed(levels, dose, t_dev=0.5,
                              d_nm=185.0, nz=24, nt=400):
    """Исследование сетки на внутреннем окне измерения."""
    out = []
    for dr, N in levels:
        try:
            opt, I, prof, g = profile_at_level(dr, N)
        except ValueError as e:
            out.append(dict(d_rho=dr, N=N, skipped=True, reason=str(e)))
            continue
        dx = opt.dx_nm
        pitch, line, guard = g["pitch_px"], g["line_px"], g["guard"]
        M = dill_expose(dose * prof, d_nm, DILL_A, DILL_B, DILL_C, 1.0,
                        nz=nz, nt=nt)
        R = rate_field(M, MACK).T
        T = clear_time_map(R, dx, d_nm / nz, t_dev)
        cl = classify(T <= t_dev, dx, pitch, line)
        pm = profile_metrics(T <= t_dev, d_nm, d_nm / nz, dx)
        cd_sub = float(cd_at_depth_refined(R, dx, d_nm / nz, t_dev, refine=3)[0])
        nominal = line * dx
        measured = cl["line_nm"]
        mx, mn = float(prof.max()), float(prof.min())
        out.append(dict(
            d_rho=dr, N=N, dx_nm=dx, skipped=False,
            line_nm=measured, line_cells=measured / dx,
            cd_subcell_nm=cd_sub, cd_cells_nm=measured,
            erosion_nm=nominal - measured,
            prof_max=mx, prof_min=mn,
            prof_contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0,
            angle_deg=pm["angle_deg"], outcome=cl["outcome"],
            pitch_actual_nm=pitch * dx, line_actual_nm=nominal,
            region_actual_nm=(N - 2 * guard) * dx,
            guard_actual_nm=guard * dx,
            canonical_radius_px=opt.pupil_radius_px,
            win_periods=g["win_periods"], win_nm=g["win_nm"],
            margin_nm=g["margin_nm"]))
    return out


def _source_kwargs():
    """Конфигурация источника — из presets.QUASAR без переопределений."""
    kw = dict(QUASAR)
    kw.update(NA=NA_REF, lam_nm=LAM_REF)
    return kw


def imax_at_level(dr, Nl):
    """I_max на той же маске и оптике, что profile_at_level."""
    scale_f = REF_D_RHO / dr
    scale = int(round(scale_f))
    if scale < 1 or abs(scale_f - scale) > 1e-9:
        raise ValueError(f"scale={scale_f}: требуется целый >= 1")
    o = ProjectionOptics(N=Nl, d_rho=dr, **_source_kwargs())
    g = REF_GUARD_PX * scale
    m = grating_mask(Nl, REF_PITCH_PX * scale, REF_LINE_PX * scale,
                     guard_px=g, t=0.06, phase_deg=180.0)
    I = o.aerial(m, "abbe")
    prof_all = I[:, Nl // 2].detach().cpu().numpy()[g:Nl - g]
    wa, wb = interior_window(Nl - 2 * g, REF_PITCH_PX * scale, HOOD_NM / o.dx_nm)
    return float(prof_all[wa:wb].max()), scale