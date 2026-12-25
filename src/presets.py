"""
presets.py — режимы, свип окна, якорная калибровка, сходимость по сетке.

Пороги классификатора по умолчанию — из IPC-A-600G:
gap_frac = line_frac = 1-k (0.80 кл.3/2, 0.70 кл.1), count_frac = 1.00
(потеря линии = обрыв цепи, допуск по ширине к ней неприменим).

ИСПРАВЛЕНО:
B-02  Защитная рамка выводится из ОПТИЧЕСКОГО ДИАМЕТРА (Иванов (3.1)):
      hood = 10*(lam/NA)/(1+sigma_max) = 1391 нм. Прежние 22 отсчёта = 283 нм
      были меньше в 4.9 раза, из-за чего светлая рамка загрязняла ~46 %
      анализируемой области и контраст падал с 0.96 до 0.79.
B-01  Валидация scale: round(0.5)==0 в Python давало pitch_px=0 и
      range(lo,hi,0) -> ValueError. Теперь scale >= 1 и целочисленность
      проверяются явно, а также инвариантность N*d_rho.
B-04  calibrate_anchor: подбор дозы, дающей номинальную ширину якорной
      структуры. Доза 19 мДж/см² взята из якорной калибровки Иванова его
      векторной моделью; наша скалярная модель с исправленным масштабом
      даёт другое воздушное изображение, поэтому доза требует пересчёта.
E-05  Угол стенки и эрозия возвращаются по всем уровням сетки.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from resist import (dill_expose, dev_rate, dev_rate_mack, clear_time_map,
                    profile_metrics)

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
    "NA_REF", "LAM_REF", "REF_D_RHO", "REF_N", "REF_PITCH_PX", "REF_LINE_PX",
    "HOOD_NM", "REF_GUARD_PX", "rate_field", "widest_run", "count_runs",
    "classify", "classify_sensitivity", "run_preset", "sweep",
    "calibrate_anchor", "grid_sensitivity_study", "diagnose_tmax_invariance",
    "ipc_thresholds",
]

QUASAR = dict(kind="quasar", s_in=0.60, s_out=0.85, alpha_deg=30.0)
CONV = dict(kind="conventional", s_in=0.0, s_out=0.85, alpha_deg=0.0)
MACK = dict(model="mack", Rmax=2704.1, Rmin=0.001, Mth=0.5, n=17.26)
EXPON = dict(model="exp", E1=4.0, E2=-8.0, E3=3.0)

NA_REF, LAM_REF = 0.75, 193.0
REF_D_RHO, REF_N = 0.05, 512
REF_PITCH_PX, REF_LINE_PX = 15, 6
SIGMA_MAX_REF = QUASAR["s_out"]
HOOD_NM = 10.0 * (LAM_REF / NA_REF) / (1.0 + SIGMA_MAX_REF)      # 1391.0 нм
REF_GUARD_PX = int(math.ceil(HOOD_NM / (REF_D_RHO * LAM_REF / NA_REF)))  # 109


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
    gap, line = widest_run(row, dx), widest_run(~row, dx)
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


def _develop(I_profile, dose, dx, dev, t_dev_grid, d_nm, nz, t_exp=1.0,
             A=0.0292, B=1.3859, C=0.2008):
    I0 = (dose / t_exp) * np.asarray(I_profile, float)
    M = dill_expose(I0, d_nm, A, B, C, t_exp, nz=nz, nt=400)
    R = rate_field(M, dev).T
    T = clear_time_map(R, dx, d_nm / nz, max(t_dev_grid))
    return M, R, T


def run_preset(p: Preset, I_profile, dx: float,
               pitch_px: int | None = None, line_px: int | None = None,
               A: float = 0.0292, B: float = 1.3859, C: float = 0.2008,
               **cls_kw) -> list:
    I_profile = np.asarray(I_profile, float)
    if I_profile.ndim != 1:
        raise ValueError("I_profile должен быть одномерным (сечение по x)")
    M, R, T = _develop(I_profile, p.dose, dx, p.dev, p.t_dev_grid,
                       p.d_nm, p.nz, p.t_exp, A, B, C)
    I0 = (p.dose / p.t_exp) * I_profile
    kw = {**p.cls_kw, **cls_kw}
    rows = []
    for t in p.t_dev_grid:
        rem = T <= t
        r = classify(rem, dx, pitch_px, line_px, **kw)
        pm = profile_metrics(rem, p.d_nm, p.d_nm / p.nz, dx)
        r.update(preset=p.name, t_dev=t, expect=p.expect.get(t, "?"),
                 dose=p.dose, dev_model=p.dev["model"], t_max=max(p.t_dev_grid),
                 M_bright=float(M[:, I0.argmax()].mean()),
                 M_dark=float(M[:, I0.argmin()].mean()),
                 R_max=float(R.max()), R_min=float(R.min()),
                 angle_deg=pm["angle_deg"], tgA=pm["tgA"],
                 top_loss_A=pm["top_loss_frac"],
                 top_loss_B=pm["top_loss_excl_surface"],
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
def calibrate_anchor(I_profile, dx, pitch_px, line_px, dev=None,
                     doses=None, t_dev=0.5, d_nm=185.0, nz=24,
                     ipc_class=3):
    """B-04: подбор дозы, дающей номинальную ширину якорной структуры.

    Критерий: |CD − номинал| минимально при номинальном фокусе. Доза 19
    мДж/см² из якорной калибровки Иванова получена его векторной моделью;
    для нашей скалярной модели с исправленным масштабом требуется пересчёт.
    """
    dev = dev or MACK
    doses = np.arange(4.0, 24.01, 0.5) if doses is None else np.asarray(doses, float)
    nom = line_px * dx
    table, best = [], None
    for E in doses:
        p = Preset(f"E={E:.1f}", QUASAR, float(E), dev, [t_dev],
                   d_nm=d_nm, nz=nz)
        r = run_preset(p, I_profile, dx, pitch_px, line_px, ipc_class=ipc_class)[0]
        err = abs(r["line_nm"] - nom)
        row = dict(dose=float(E), line_nm=r["line_nm"], nominal=nom,
                   abs_err=err, outcome=r["outcome"], angle_deg=r["angle_deg"])
        table.append(row)
        if best is None or err < best["abs_err"]:
            best = row
    best = dict(best)
    best["table"] = table
    best["resolved_nm"] = dx
    best["note"] = ("разрешение по ширине = dx; |ошибка| < dx/2 означает "
                    "попадание в номинал в пределах измерения")
    return best


def diagnose_tmax_invariance(I_profile, dx, pitch_px, line_px,
                             dose=19.0, dev=None, t_probe=0.5,
                             t_max_list=(0.5, 2.0), d_nm=185.0, nz=24):
    dev = dev or MACK
    _, _, T = None, None, None
    out, ref = [], None
    for tm in t_max_list:
        _, _, T = _develop(I_profile, dose, dx, dev, [tm], d_nm, nz)
        rem = T <= t_probe
        r = classify(rem, dx, pitch_px, line_px)
        r.update(t_max=tm, t_probe=t_probe, n_removed=int(rem.sum()))
        if ref is None:
            ref = rem.copy()
        r["identical_to_first"] = bool(np.array_equal(rem, ref))
        out.append(r)
    return out


def grid_sensitivity_study(levels=((0.05, 512), (0.025, 1024)),
                           dose=None, t_dev=0.5, ipc_class=3,
                           dev=None, d_nm=185.0, nz=24):
    """Сходимость по dx при ИНВАРИАНТНОЙ геометрии и канонической оптике.

    Требования к уровням: N*d_rho = const (каноническая оптика инвариантна),
    scale = dx_ref/dx — целое (геометрия масштабируется в узлах опорного
    уровня). Рамка = REF_GUARD_PX * scale, где REF_GUARD_PX выведен из
    оптического диаметра, а не из 1/d_rho.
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
    dev = dev or MACK
    dx_ref = REF_D_RHO * LAM_REF / NA_REF
    dose = float(PRESETS[0].dose if dose is None else dose)

    out = []
    for d_rho, N in levels:
        dx = d_rho * LAM_REF / NA_REF
        scale_f = dx_ref / dx
        scale = int(round(scale_f))
        if scale < 1 or abs(scale_f - scale) > 1e-9:
            out.append(dict(d_rho=d_rho, N=N, dx_nm=dx, skipped=True,
                            reason=f"scale={scale_f:.4f} не целый >= 1; "
                                   f"d_rho должен быть REF_D_RHO/2^k"))
            continue
        pitch_px, line_px = REF_PITCH_PX * scale, REF_LINE_PX * scale
        guard = REF_GUARD_PX * scale
        region = N - 2 * guard
        if region < 2 * pitch_px:
            out.append(dict(d_rho=d_rho, N=N, dx_nm=dx, skipped=True,
                            reason=f"область {region}px < 2 периодов "
                                   f"({2*pitch_px}px); увеличьте N"))
            continue
        opt = ProjectionOptics(N=N, d_rho=d_rho, NA=NA_REF, lam_nm=LAM_REF,
                               **QUASAR)
        opt.check_scaling()
        m = grating_mask(N, pitch_px, line_px, guard_px=guard,
                         t=0.06, phase_deg=180.0)
        I = opt.aerial(m, "abbe")
        prof = I[:, N // 2].detach().cpu().numpy()[guard:N - guard]
        p = Preset("grid", QUASAR, dose, dev, [t_dev], d_nm=d_nm, nz=nz)
        r = run_preset(p, prof, dx, pitch_px, line_px, ipc_class=ipc_class)[0]
        nom = line_px * dx
        mx, mn = float(prof.max()), float(prof.min())
        r.update(d_rho=d_rho, N=N, dx_nm=dx, scale=scale, skipped=False,
                 dose=dose, canonical_radius_px=opt.pupil_radius_px,
                 canonical_step=opt.canonical_step,
                 n_source_points=opt.n_source_points,
                 cutoff_nm_inv=opt.cutoff_nm_inv,
                 hood_nm=opt.optical_diameter_nm,
                 pitch_px=pitch_px, line_px=line_px, guard_px=guard,
                 region_px=region,
                 pitch_actual_nm=pitch_px * dx, line_actual_nm=nom,
                 guard_actual_nm=guard * dx, region_actual_nm=region * dx,
                 n_periods=region / pitch_px,
                 line_cells=r["line_nm"] / dx, erosion_nm=nom - r["line_nm"],
                 prof_max=mx, prof_min=mn,
                 prof_contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0)
        out.append(r)
    return out


def interior_window(region_px: int, pitch_px: int, hood_px: float,
                    n_periods: int = 10) -> tuple:
    """Окно измерения: целое число периодов, центрировано, отступ >= hood/2.

    Область (N - 2*guard) содержит 19.6 периода. Глобальный max по такой
    области выбирает краевой всплеск у обрезанного периода, а не пик
    изображения. Всплеск НЕ исчезает при измельчении сетки, а растёт
    (разрешается лучше), имитируя расходимость: p ~ 0.02 против p = 3.37
    на внутреннем окне. Все метрики изображения и профиля брать здесь.
    """
    if n_periods < 3:
        raise ValueError("n_periods >= 3")
    half = (n_periods // 2) * pitch_px
    c = region_px // 2
    a = ((c - half) // pitch_px) * pitch_px
    b = a + n_periods * pitch_px
    if a < 0 or b > region_px:
        raise ValueError("окно {0} периодов не помещается в {1}px".format(
            n_periods, region_px))
    margin = min(a, region_px - b)
    if margin < hood_px / 2.0:
        raise ValueError("отступ {0}px < hood/2={1:.1f}px".format(
            margin, hood_px / 2.0))
    return a, b


# --------------------------------------------------------------------------- #
def _selftest():
    print("1. Пороги из IPC-A-600G")
    for cls, k in ((3, 0.20), (2, 0.20), (1, 0.30)):
        d = ipc_thresholds(cls)
        assert abs(d["gap_frac"] - (1 - k)) < 1e-9 and d["count_frac"] == 1.0

    print("2. Рамка из оптического диаметра (B-02)")
    print(f"   hood = {HOOD_NM:.1f} нм; REF_GUARD_PX = {REF_GUARD_PX}")
    assert HOOD_NM > 1300 and REF_GUARD_PX >= 100
    dx_ref = REF_D_RHO * LAM_REF / NA_REF
    assert REF_GUARD_PX * dx_ref >= HOOD_NM

    print("3. Инвариантность геометрии и рамки по уровням")
    for d, N in ((0.05, 512), (0.025, 1024), (0.0125, 2048)):
        dx = d * LAM_REF / NA_REF
        s = int(round(dx_ref / dx))
        assert abs(N * d - REF_N * REF_D_RHO) < 1e-9
        assert abs(REF_PITCH_PX * s * dx - 193.0) < 1e-9
        assert abs(REF_LINE_PX * s * dx - 77.2) < 1e-9
        reg = (N - 2 * REF_GUARD_PX * s) * dx
        assert abs(reg - (REF_N - 2 * REF_GUARD_PX) * dx_ref) < 1e-6
        print(f"   N={N:5d} d_rho={d:.4f}: период 193.0, линия 77.2, "
              f"область {reg:.1f} нм")

    print("4. Отсечка тождественно равна NA/lambda")
    for d, N in ((0.05, 512), (0.025, 1024), (0.1, 256)):
        dx = d * LAM_REF / NA_REF
        assert abs((N * d) / (N * dx) - NA_REF / LAM_REF) < 1e-15

    print("5. Валидация scale (B-01)")
    try:
        grid_sensitivity_study(levels=((0.05, 512), (0.05, 1024)))
        raise AssertionError("ожидалось исключение")
    except ValueError as e:
        assert "N*d_rho" in str(e)
    r = grid_sensitivity_study(levels=((0.1, 512), (0.05, 1024)))[0]
    assert r.get("skipped") and "scale" in r["reason"]
    print("   некорректные уровни отвергаются с явной причиной")

    print("\nВсе самопроверки пройдены.")


if __name__ == "__main__":
    _selftest()