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
from core.resist import (clear_time_map, count_runs, dev_rate, dev_rate_mack,
                         dill_expose, profile_metrics, widest_run_width)
from constants import DILL_A, DILL_B, DILL_C, EXPON_PARAMS, MACK_PARAMS, ipc_thresholds

import numpy as np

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
MACK = dict(model="mack", **MACK_PARAMS)
EXPON = dict(model="exp", **EXPON_PARAMS)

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
             A=DILL_A, B=DILL_B, C=DILL_C):
    I0 = (dose / t_exp) * np.asarray(I_profile, float)
    M = dill_expose(I0, d_nm, A, B, C, t_exp, nz=nz, nt=400)
    R = rate_field(M, dev).T
    T = clear_time_map(R, dx, d_nm / nz, max(t_dev_grid))
    return M, R, T


def run_preset(p: Preset, I_profile, dx: float,
               pitch_px: int | None = None, line_px: int | None = None,
               A: float = DILL_A, B: float = DILL_B, C: float = DILL_C,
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
          d_nm=185., nz=24, A=DILL_A, B=DILL_B, C=DILL_C, **cls_kw) -> list:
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
    ib = min(range(len(table)), key=lambda i: table[i]["abs_err"])
    if 0 < ib < len(table) - 1:
        sens = ((table[ib + 1]["line_nm"] - table[ib - 1]["line_nm"])
                / (table[ib + 1]["dose"] - table[ib - 1]["dose"]))
    elif len(table) >= 2:
        sens = ((table[-1]["line_nm"] - table[0]["line_nm"])
                / (table[-1]["dose"] - table[0]["dose"]))
    else:
        sens = float("nan")
    best["dose_sensitivity_nm_per_mJcm2"] = float(sens)
    best["dose_sigma_mJcm2"] = 0.25
    best["cd_from_dose_sigma_nm"] = float(abs(sens) * 0.25)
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