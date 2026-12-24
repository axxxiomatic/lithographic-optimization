"""
presets.py — режимы фотолитографии с разным исходом + свип границы выживания.

Пороги классификатора по умолчанию — из IPC-A-600G:
gap_frac = line_frac = 1-k (0.80 кл.3/2, 0.70 кл.1), count_frac = 1.00
(потеря линии = обрыв цепи, допуск по ширине к ней неприменим).

============================================================================
ИСПРАВЛЕНИЕ ПРОТОКОЛА СХОДИМОСТИ ПО dx
============================================================================
После исправления канонического шага в optics.py каноническая оптика
инвариантна при N*d_rho = const. Поэтому уровни сходимости обязаны
удовлетворять этому условию: N удваивается, d_rho делится пополам.
Тогда dx = d_rho*lam/NA уменьшается вдвое, а радиус зрачка в отсчётах
(N*d_rho), каноническая отсечка (=1) и число точек источника остаются
постоянными — меняется ТОЛЬКО физическая дискретизация.

Геометрия задаётся в узлах опорного уровня и масштабируется целым
множителем scale = dx_ref/dx, поэтому период, ширина линии, рамка и
число периодов инвариантны в физических единицах.

Уровни по умолчанию: (0.05, 512), (0.025, 1024) -> N*d_rho = 25.6,
радиус зрачка 25.6 отсчёта, ~249 точек источника quasar. При N*d_rho < 20
источник сложной формы дискретизирован слишком грубо.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from resist import dill_expose, dev_rate, dev_rate_mack, clear_time_map

try:
    from stand import ipc_thresholds
except ImportError:  # pragma: no cover
    def ipc_thresholds(ipc_class: int = 3) -> dict:
        k = {3: 0.20, 2: 0.20, 1: 0.30}[ipc_class]
        return dict(gap_frac=1.0 - k, line_frac=1.0 - k, count_frac=1.0,
                    k=k, ipc_class=ipc_class,
                    source="IPC-A-600G 2.10.1.1 (width), 2.10.1.2 (spacing)")

__all__ = [
    "QUASAR", "CONV", "MACK", "EXPON", "Preset", "PRESETS",
    "rate_field", "widest_run", "count_runs", "classify",
    "classify_sensitivity", "run_preset", "sweep",
    "grid_sensitivity_study", "diagnose_tmax_invariance", "ipc_thresholds",
]

QUASAR = dict(kind="quasar", s_in=0.60, s_out=0.85, alpha_deg=30.0)
CONV = dict(kind="conventional", s_in=0.0, s_out=0.85, alpha_deg=0.0)
MACK = dict(model="mack", Rmax=2704.1, Rmin=0.001, Mth=0.5, n=17.26)
EXPON = dict(model="exp", E1=4.0, E2=-8.0, E3=3.0)


@dataclass
class Preset:
    name: str
    illum: dict
    dose: float
    dev: dict
    t_dev_grid: list
    expect: dict = field(default_factory=dict)
    note: str = ""
    t_exp: float = 1.0
    d_nm: float = 185.0
    nz: int = 24
    cls_kw: dict = field(default_factory=dict)


PRESETS = [
    Preset("S1 номинал", QUASAR, 19.0, MACK, [0.05, 0.1, 0.5, 2.0],
           {}, "исходы определяются прогоном на согласованной сетке"),
    Preset("S2 пере-проявление", QUASAR, 19.0, EXPON, [60., 100., 150., 200.],
           {}, "контраст 148; физическое слияние при t~100 c"),
    Preset("S3 граница", QUASAR, 19.0, EXPON, [4., 6., 8., 12.],
           {}, "переход через t_clear"),
    Preset("S4 пере-экспонирование", QUASAR, 180.0, MACK, [0.2, 0.5],
           {0.2: "MERGED", 0.5: "MERGED"}, "тёмные области выбелены"),
    Preset("S5 недо-экспонирование", QUASAR, 1.5, MACK, [10., 60.],
           {10.: "NO_OPEN", 60.: "NO_OPEN"}, "R~0.002 нм/с"),
    Preset("S6 неверный осветитель", CONV, 19.0, MACK, [0.2, 0.5],
           {}, "геометрия в одной точке НЕ характеризует окно процесса"),
]


def rate_field(M, dev: dict) -> np.ndarray:
    if dev["model"] == "mack":
        return dev_rate_mack(M, Rmax=dev["Rmax"], Rmin=dev["Rmin"],
                             Mth=dev["Mth"], n=dev["n"])
    if dev["model"] == "exp":
        return dev_rate(M, E1=dev["E1"], E2=dev["E2"], E3=dev["E3"])
    raise ValueError(f"неизвестная модель проявления: {dev['model']}")


def widest_run(mask_1d, dx: float) -> float:
    idx = np.flatnonzero(np.asarray(mask_1d, bool))
    if idx.size == 0:
        return 0.0
    br = np.flatnonzero(np.diff(idx) > 1)
    st = np.concatenate(([0], br + 1))
    en = np.concatenate((br, [idx.size - 1]))
    return float((idx[en] - idx[st] + 1).max() * dx)


def count_runs(mask_1d) -> int:
    idx = np.flatnonzero(np.asarray(mask_1d, bool))
    if idx.size == 0:
        return 0
    return 1 + int((np.diff(idx) > 1).sum())


def classify(rem, dx: float, pitch_px: int | None = None,
             line_px: int | None = None, z_bot: float = 0.9,
             ipc_class: int = 3, gap_frac: float | None = None,
             line_frac: float | None = None,
             count_frac: float | None = None) -> dict:
    rem = np.asarray(rem, bool)
    if rem.ndim != 2:
        raise ValueError("rem должна иметь форму (nx, nz)")
    kb = int(round(z_bot * (rem.shape[1] - 1)))
    row = rem[:, kb]
    gap = widest_run(row, dx)
    line = widest_run(~row, dx)
    n_lines = count_runs(~row)

    if pitch_px is None or line_px is None:
        out = "NO_OPEN" if gap <= 0 else ("MERGED" if line <= 0 else "OK")
        return dict(outcome=out, gap_nm=gap, line_nm=line, n_lines=n_lines,
                    n_expected=None, line_nom=None, space_nom=None,
                    degraded=False, strict=False, z_bot_nm=kb,
                    reason="геометрия не задана: мягкий критерий")

    d = ipc_thresholds(ipc_class)
    gf = d["gap_frac"] if gap_frac is None else gap_frac
    lf = d["line_frac"] if line_frac is None else line_frac
    cf = d["count_frac"] if count_frac is None else count_frac

    line_nom = line_px * dx
    space_nom = (pitch_px - line_px) * dx
    n_exp = len(range(0, rem.shape[0], pitch_px))
    gap_thr, line_thr = gf * space_nom, lf * line_nom

    if gap < gap_thr:
        out, reason = "NO_OPEN", f"колодец {gap:.1f} < {gap_thr:.1f} нм"
    elif n_lines < cf * n_exp:
        out, reason = "MERGED", f"линий {n_lines} < {cf:.2f}*{n_exp} (обрыв)"
    elif line < line_thr:
        out, reason = "MERGED", f"линия {line:.1f} < {line_thr:.1f} нм"
    else:
        out, reason = "OK", "все критерии приёмки выполнены"

    return dict(outcome=out, gap_nm=gap, line_nm=line, n_lines=n_lines,
                n_expected=n_exp, line_nom=line_nom, space_nom=space_nom,
                degraded=bool(out == "OK" and line < 0.8 * line_nom),
                strict=True, ipc_class=ipc_class, gap_frac=gf, line_frac=lf,
                count_frac=cf, gap_thr=gap_thr, line_thr=line_thr,
                z_bot_nm=kb, reason=reason)


def classify_sensitivity(rem, dx, pitch_px, line_px,
                         gap_fracs=(0.3, 0.5, 0.7, 0.8),
                         line_fracs=(0.3, 0.5, 0.7, 0.8),
                         count_fracs=(0.6, 0.8, 1.0)) -> list:
    out = []
    for gf in gap_fracs:
        for lf in line_fracs:
            for cf in count_fracs:
                r = classify(rem, dx, pitch_px, line_px,
                             gap_frac=gf, line_frac=lf, count_frac=cf)
                out.append(dict(gap_frac=gf, line_frac=lf, count_frac=cf,
                                outcome=r["outcome"], reason=r["reason"]))
    return out


def run_preset(p: Preset, I_profile, dx: float,
               pitch_px: int | None = None, line_px: int | None = None,
               A: float = 0.0292, B: float = 1.3859, C: float = 0.2008,
               **cls_kw) -> list:
    I_profile = np.asarray(I_profile, float)
    if I_profile.ndim != 1:
        raise ValueError("I_profile должен быть одномерным (сечение по x)")
    I0 = (p.dose / p.t_exp) * I_profile
    M = dill_expose(I0, p.d_nm, A, B, C, p.t_exp, nz=p.nz, nt=400)
    R = rate_field(M, p.dev).T
    dz = p.d_nm / p.nz
    T = clear_time_map(R, dx, dz, max(p.t_dev_grid))
    kw = {**p.cls_kw, **cls_kw}
    rows = []
    for t in p.t_dev_grid:
        r = classify(T <= t, dx, pitch_px, line_px, **kw)
        r.update(preset=p.name, t_dev=t, expect=p.expect.get(t, "?"),
                 dose=p.dose, dev_model=p.dev["model"], t_max=max(p.t_dev_grid),
                 M_bright=float(M[:, I0.argmax()].mean()),
                 M_dark=float(M[:, I0.argmin()].mean()),
                 R_max=float(R.max()), R_min=float(R.min()),
                 t_clear_est=(p.d_nm / float(R.max())
                              if R.max() > 0 else float("inf")))
        rows.append(r)
    return rows


def sweep(I_profile, dx, dev, doses, t_dev_grid, pitch_px=None, line_px=None,
          d_nm=185., nz=24, A=0.0292, B=1.3859, C=0.2008, **cls_kw) -> list:
    return [run_preset(Preset(f"E={E}", QUASAR, float(E), dev, list(t_dev_grid),
                              d_nm=d_nm, nz=nz),
                       I_profile, dx, pitch_px, line_px, A, B, C, **cls_kw)
            for E in doses]


# --------------------------------------------------------------------------- #
def diagnose_tmax_invariance(I_profile, dx, pitch_px, line_px,
                             dose=19.0, dev=None, t_probe=0.5,
                             t_max_list=(0.5, 2.0), d_nm=185.0, nz=24):
    """FMM монотонен: T <= t_probe не должно зависеть от t_max >= t_probe."""
    dev = dev or MACK
    I0 = (dose / 1.0) * np.asarray(I_profile, float)
    M = dill_expose(I0, d_nm, 0.0292, 1.3859, 0.2008, 1.0, nz=nz, nt=400)
    R = rate_field(M, dev).T
    dz = d_nm / nz
    out, ref = [], None
    for tm in t_max_list:
        T = clear_time_map(R, dx, dz, tm)
        rem = T <= t_probe
        r = classify(rem, dx, pitch_px, line_px)
        r.update(t_max=tm, t_probe=t_probe, n_removed=int(rem.sum()))
        if ref is None:
            ref = rem.copy()
        r["identical_to_first"] = bool(np.array_equal(rem, ref))
        out.append(r)
    return out


def grid_sensitivity_study(levels=((0.05, 512), (0.025, 1024)),
                           pitch_px_ref: int = 15, line_px_ref: int = 6,
                           guard_px_ref: int = 22,
                           preset: Preset | None = None, t_dev: float = 0.5,
                           ipc_class: int = 3, NA: float = 0.75,
                           lam_nm: float = 193.0) -> list:
    """Сходимость по dx при ИНВАРИАНТНОЙ канонической оптике и геометрии.

    Требование к уровням: N*d_rho = const (каноническая оптика инвариантна),
    scale = dx_ref/dx — целое (геометрия масштабируется в узлах).

    Возвращает по уровню: dx, scale, px-размеры, физические размеры,
    канонический радиус зрачка, число точек источника, измеренную ширину
    в нм и клетках, эрозию, статистику изображения, исход.
    """
    from optics import ProjectionOptics, grating_mask

    if len(levels) < 2:
        raise ValueError("нужно >= 2 уровня")
    R = [float(N) * float(d) for d, N in levels]
    if max(R) - min(R) > 1e-9 * max(R):
        raise ValueError(
            f"N*d_rho не постоянно: {R}. Каноническая оптика менялась бы "
            "между уровнями, и сходимость ширины была бы апертурным "
            "артефактом. Требуется N ∝ 1/d_rho.")

    p = preset or PRESETS[0]
    d_rho_ref, N_ref = levels[0]
    dx_ref = d_rho_ref * lam_nm / NA

    out = []
    for d_rho, N in levels:
        dx = d_rho * lam_nm / NA
        scale_f = dx_ref / dx
        scale = int(round(scale_f))
        if abs(scale_f - scale) > 1e-6 or scale < 1:
            out.append(dict(d_rho=d_rho, N=N, dx_nm=dx, skipped=True,
                            reason=f"scale={scale_f:.4f} не целый"))
            continue
        pitch_px = pitch_px_ref * scale
        line_px = line_px_ref * scale
        guard = guard_px_ref * scale
        region = N - 2 * guard
        if region < 2 * pitch_px:
            out.append(dict(d_rho=d_rho, N=N, dx_nm=dx, skipped=True,
                            reason=f"область {region}px < 2 периодов"))
            continue
        opt = ProjectionOptics(N=N, d_rho=d_rho, NA=NA, lam_nm=lam_nm, **p.illum)
        opt.check_scaling()
        m = grating_mask(N, pitch_px, line_px, guard_px=guard,
                         t=0.06, phase_deg=180.0)
        I = opt.aerial(m, "abbe")
        prof = I[:, N // 2].detach().cpu().numpy()[guard:N - guard]
        pp = Preset(p.name, p.illum, p.dose, p.dev, [t_dev],
                    d_nm=p.d_nm, nz=p.nz, t_exp=p.t_exp, cls_kw=p.cls_kw)
        r = run_preset(pp, prof, dx, pitch_px, line_px, ipc_class=ipc_class)[0]
        nom = line_px * dx
        mx, mn = float(prof.max()), float(prof.min())
        r.update(d_rho=d_rho, N=N, dx_nm=dx, scale=scale, skipped=False,
                 canonical_radius_px=opt.pupil_radius_px,
                 canonical_step=opt.canonical_step,
                 n_source_points=opt.n_source_points,
                 cutoff_nm_inv=opt.cutoff_nm_inv,
                 pitch_px=pitch_px, line_px=line_px, guard_px=guard,
                 region_px=region,
                 pitch_actual_nm=pitch_px * dx, line_actual_nm=nom,
                 guard_actual_nm=guard * dx, region_actual_nm=region * dx,
                 n_periods=region / pitch_px,
                 line_cells=r["line_nm"] / dx,
                 erosion_nm=nom - r["line_nm"],
                 prof_max=mx, prof_min=mn,
                 prof_contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0)
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
def _selftest():
    print("1. Пороги из IPC-A-600G")
    for cls, k in ((3, 0.20), (2, 0.20), (1, 0.30)):
        d = ipc_thresholds(cls)
        assert abs(d["gap_frac"] - (1 - k)) < 1e-9 and d["count_frac"] == 1.0

    print("2. Геометрические примитивы")
    row = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 0], bool)
    assert count_runs(row) == 2 and abs(widest_run(row, 10.0) - 30.0) < 1e-9

    print("3. NO_OPEN / MERGED / OK")
    rem = np.zeros((60, 10), bool); rem[0:5, :] = True
    assert classify(rem, 10.0, 15, 6)["outcome"] == "NO_OPEN"
    rem = np.ones((60, 10), bool); rem[30, :] = False
    assert classify(rem, 10.0, 15, 6)["outcome"] == "MERGED"
    rem = np.zeros((60, 10), bool)
    for x0 in range(0, 60, 15):
        rem[x0:x0 + 9, :] = True
    assert classify(rem, 10.0, 15, 6)["outcome"] == "OK"

    print("4. Инвариантность канонической оптики: N*d_rho = const")
    for d, N in ((0.05, 512), (0.025, 1024), (0.0125, 2048)):
        assert abs(N * d - 25.6) < 1e-9
    print("   N*d_rho = 25.6 на всех уровнях")

    print("5. Инвариантность геометрии при масштабировании из опорного уровня")
    dx_ref = 0.05 * 193 / 0.75
    for d, N in ((0.05, 512), (0.025, 1024), (0.0125, 2048)):
        dx = d * 193 / 0.75
        s = int(round(dx_ref / dx))
        assert abs(15 * s * dx - 193.0) < 1e-9
        assert abs(6 * s * dx - 77.2) < 1e-9
        assert abs((N - 2 * 22 * s) * dx - 6021.6) < 1e-6
    print("   период 193.0, линия 77.2, область 6021.6 нм на всех уровнях")

    print("6. Отсечка тождественно равна NA/lambda")
    for d, N in ((0.05, 128), (0.025, 512), (0.1, 64)):
        dx = d * 193 / 0.75
        cut = (N * d) / (N * dx)
        assert abs(cut - 0.75 / 193) < 1e-12
    print("   (N*d_rho)/(N*dx) = NA/lam при любых N, d_rho")

    print("\nВсе самопроверки пройдены.")


if __name__ == "__main__":
    _selftest()