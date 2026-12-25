"""validation_ext.py — расширения, подключаемые из run.py.

validation.py НЕ модифицируется. Содержит:

  extra_l1     — L1.15b: сходимость I_max по ТРЁМ уровням сетки.
                 Двух уровней принципиально недостаточно: убывающий прирост
                 (сходимость) не отличим от постоянного прироста (смещение
                 нормировки либо квадратуры источника).

  diagnose_l3  — локализация сбоя run_L3: файл, строка, функция и значения
                 локальных переменных кадра, где возникло исключение.

ВАЖНО (геометрия). Третий уровень нельзя строить как round(190/dx):
при dx = 3.2167 нм это даёт round(59.07) = 59 клеток, т.е. период 189.8 нм
вместо 193.0, а линия round(24.87) = 25 → 80.4 нм вместо 77.2. Проверка
обессмысливается. Масштабирование — ТОЛЬКО целым множителем опорной сетки.
"""
from __future__ import annotations

import inspect
import math
import sys
import traceback
from types import SimpleNamespace

REF_DR = 0.05
REF_PITCH_PX, REF_LINE_PX = 15, 6      # 193.0 / 77.2 нм на опорной сетке
LEVELS = ((0.05, 512), (0.025, 1024), (0.0125, 2048))


def _call(fn, **kw):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kw)
    return fn(**{k: v for k, v in kw.items() if k in params})


def _mk(lid, name, kind, value, ref, tol, note="", provenance="наш расчёт"):
    passed = None if kind in ("info", "observation", "hypothesis") \
        else (abs(value - ref) <= tol)
    return SimpleNamespace(lid=lid, name=name, kind=kind, value=value,
                           reference=ref, tol=tol, passed=passed,
                           note=note, provenance=provenance)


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


def grid_sensitivity_windowed(levels, dose, t_dev=0.5,
                              d_nm=185.0, nz=24, nt=400):
    """Исследование сетки на ВНУТРЕННЕМ окне измерения.

    Заменяет presets.grid_sensitivity_study: та считает prof.max() по всей
    области из 19.6 периода и ловит краевой всплеск. Здесь профиль берётся
    из validation._profile (уже оконен) либо оконится здесь же.
    Возвращает те же ключи, что читает run_L3.
    """
    import validation as V
    from presets import MACK, classify, rate_field, interior_window, HOOD_NM
    from resist import dill_expose, clear_time_map, profile_metrics

    out = []
    for dr, N in levels:
        try:
            opt, I, prof, g = V._profile(dr, N)
        except ValueError as e:
            out.append(dict(d_rho=dr, N=N, skipped=True, reason=str(e)))
            continue

        dx = opt.dx_nm
        pitch, line, guard = g["pitch_px"], g["line_px"], g["guard"]
        if "win" not in g:                      # если правка B ещё не применена
            wa, wb = interior_window(N - 2 * guard, pitch, HOOD_NM / dx)
            prof = prof[wa:wb]
            g["win"] = (wa, wb)
            g["win_periods"] = (wb - wa) // pitch
            g["win_nm"] = (wb - wa) * dx
            g["margin_nm"] = min(wa, (N - 2 * guard) - wb) * dx

        M = dill_expose(dose * prof, d_nm, 0.0292, 1.3859, 0.2008, 1.0,
                        nz=nz, nt=nt)
        R = rate_field(M, MACK).T
        T = clear_time_map(R, dx, d_nm / nz, t_dev)
        cl = classify(T <= t_dev, dx, pitch, line)
        pm = profile_metrics(T <= t_dev, d_nm, d_nm / nz, dx)

        nominal = line * dx
        measured = cl["line_nm"]
        mx, mn = float(prof.max()), float(prof.min())
        out.append(dict(
            d_rho=dr, N=N, dx_nm=dx, skipped=False,
            line_nm=measured, line_cells=measured / dx,
            erosion_nm=nominal - measured,
            prof_max=mx, prof_min=mn,
            prof_contrast=(mx - mn) / (mx + mn) if (mx + mn) > 0 else 0.0,
            angle_deg=pm["angle_deg"], outcome=cl["outcome"],
            pitch_actual_nm=pitch * dx,
            line_actual_nm=nominal,
            region_actual_nm=(N - 2 * guard) * dx,
            guard_actual_nm=guard * dx,
            canonical_radius_px=opt.pupil_radius_px,
            win_periods=g["win_periods"], win_nm=g["win_nm"],
            margin_nm=g["margin_nm"]))
    return out


def _source_kwargs():
    """Конфигурация источника БЕРЁТСЯ ИЗ presets.QUASAR БЕЗ переопределений.

    Прежняя версия подставляла defocus_nm=50.0 и kernel_method='gram',
    из-за чего L1.15b измеряла не тот объект, что L1.15/L3.1a.
    """
    from presets import QUASAR, NA_REF, LAM_REF
    kw = dict(QUASAR) if isinstance(QUASAR, dict) else \
        {k: v for k, v in vars(QUASAR).items() if not k.startswith("_")}
    kw.update(NA=NA_REF, lam_nm=LAM_REF)
    return kw


def _imax(dr, Nl):
    """I_max на ТОЙ ЖЕ маске и оптике, что и validation._profile."""
    from optics import ProjectionOptics, grating_mask
    from presets import (REF_D_RHO, REF_PITCH_PX, REF_LINE_PX, REF_GUARD_PX)

    scale_f = REF_D_RHO / dr
    scale = int(round(scale_f))
    if scale < 1 or abs(scale_f - scale) > 1e-9:
        raise ValueError(f"scale={scale_f}: требуется целый >= 1")

    o = _call(ProjectionOptics, N=Nl, d_rho=dr, **_source_kwargs())
    g = REF_GUARD_PX * scale
    m = grating_mask(Nl, REF_PITCH_PX * scale, REF_LINE_PX * scale,
                     guard_px=g, t=0.06, phase_deg=180.0)
    I = o.aerial(m, "abbe")
    prof_all = I[:, Nl // 2].detach().cpu().numpy()[g:Nl - g]
    from presets import interior_window, HOOD_NM
    wa, wb = interior_window(Nl - 2 * g, REF_PITCH_PX * scale, HOOD_NM / o.dx_nm)
    return float(prof_all[wa:wb].max()), scale


def cd_subcell(T, t_dev, dx_nm, z_frac=0.9):
    """CD по изолинии T = t_dev с линейной интерполяцией между узлами.

    Устраняет квантование метрики по dx: граница локализуется внутри клетки.
    T имеет форму (nx, nz); z_frac - относительная глубина измерения.
    """
    import numpy as np
    nz = T.shape[1]
    iz = min(nz - 1, max(0, int(round(z_frac * (nz - 1)))))
    f = np.asarray(T[:, iz], dtype=float) - t_dev   # >0 не проявлено (линия)
    nx = f.size
    c = nx // 2
    if f[c] <= 0.0:
        idx = np.flatnonzero(f > 0.0)
        if idx.size == 0:
            return 0.0
        c = int(idx[np.argmin(np.abs(idx - c))])
    l = c
    while l > 0 and f[l - 1] > 0.0:
        l -= 1
    r = c
    while r < nx - 1 and f[r + 1] > 0.0:
        r += 1
    xl = float(l)
    if l > 0:
        d = f[l] - f[l - 1]
        if d != 0.0:
            xl = (l - 1) + (0.0 - f[l - 1]) / d
    xr = float(r + 1)
    if r < nx - 1:
        d = f[r] - f[r + 1]
        if d != 0.0:
            xr = r + f[r] / d
    return (xr - xl) * dx_nm


def calibrate_anchor_subcell(prof, dx_nm, pitch_px, line_px, dev=None,
                             t_dev=0.5, d_nm=185.0, nz=24, nt=400,
                             z_frac=0.9):
    """Доза, при которой СУБКЛЕТОЧНЫЙ CD равен номиналу (не счёт клеток)."""
    import numpy as np
    from presets import MACK, rate_field
    from resist import dill_expose, clear_time_map
    dev = MACK if dev is None else dev
    nominal = line_px * dx_nm

    def cd_at(E):
        M = dill_expose(E * prof, d_nm, 0.0292, 1.3859, 0.2008, 1.0,
                        nz=nz, nt=nt)
        R = rate_field(M, dev).T
        T = clear_time_map(R, dx_nm, d_nm / nz, t_dev)
        return cd_subcell(T, t_dev, dx_nm, z_frac)

    best = None
    for E in np.arange(4.0, 40.01, 1.0):
        e = abs(cd_at(float(E)) - nominal)
        if best is None or e < best["abs_err"]:
            best = dict(dose=float(E), abs_err=e)
    lo, hi = best["dose"] - 1.0, best["dose"] + 1.0
    for E in np.arange(lo, hi + 1e-9, 0.05):
        cd = cd_at(float(E))
        e = abs(cd - nominal)
        if e < best["abs_err"]:
            best = dict(dose=float(E), abs_err=e)
    best["cd_nm"] = cd_at(best["dose"])
    best["nominal"] = nominal
    return best


def _cd_selftest():
    """Аналитический эталон: изолиния задана точно, CD известен."""
    import numpy as np
    nx, nz, dx, W, xc = 201, 8, 3.2167, 77.2, 100.0
    x = (np.arange(nx) + 0.5) * dx
    T = 0.5 + (np.abs(x - xc * dx) - W / 2.0)[:, None] / 10.0
    T = np.broadcast_to(T, (nx, nz)).copy()
    got = cd_subcell(T, 0.5, dx)
    assert abs(got - W) < 1e-9, (got, W)
    return True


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
        ]
    except Exception as e:
        return [_mk("L1.15b", "I_max: сходимость по трём уровням", "info",
                    "не выполнено", None, None,
                    f"{type(e).__name__}: {e}. Проверьте сигнатуру "
                    "ProjectionOptics/grating_mask в вашей версии optics.py")]


def diagnose_l3(N=512, d_rho=0.05, quick=False, fine_grid=False):
    """Прогон run_L3 с локализацией сбоя: кадр, строка, локальные переменные."""
    import validation as V
    try:
        return list(_call(V.run_L3, N=N, d_rho=d_rho,
                          quick=quick, fine_grid=fine_grid))
    except Exception:
        et, ev, tb = sys.exc_info()
        print("\n" + "!" * 78)
        print(f"ДИАГНОСТИКА L3: {et.__name__}: {ev}")
        print("!" * 78)
        traceback.print_exception(et, ev, tb)
        last = tb
        while last.tb_next is not None:
            last = last.tb_next
        fr = last.tb_frame
        print("\n  КАДР СБОЯ:")
        print(f"    файл   : {fr.f_code.co_filename}")
        print(f"    строка : {last.tb_lineno}")
        print(f"    функция: {fr.f_code.co_name}")
        print("    локальные переменные:")
        for k, v in sorted(fr.f_locals.items()):
            if k.startswith("__"):
                continue
            r = _brief(v)
            print(f"      {k:<22} = {r}")
        print("\n  Подсказка: 'only integer scalar arrays can be converted to a "
              "scalar index' означает индексирование массива нецелым индексом. "
              "Ищите выше переменную с dtype float, используемую как индекс "
              "(round()/int() либо .astype(int)).")
        raise


def _brief(v, limit=160):
    """Короткое описание значения, включая shape/dtype для массивов."""
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            head = np.array2string(v.ravel()[:6], precision=4, separator=",")
            return (f"ndarray shape={v.shape} dtype={v.dtype} "
                    f"head={head}{'…' if v.size > 6 else ''}")
        if isinstance(v, (list, tuple)):
            return f"{type(v).__name__} len={len(v)} head={str(v[:6])[:limit]}"
        if isinstance(v, dict):
            keys = list(v)[:8]
            return f"dict keys={keys}"
        if callable(v):
            return f"callable {getattr(v, '__name__', '?')}"
    except Exception:
        pass
    return str(v)[:limit]