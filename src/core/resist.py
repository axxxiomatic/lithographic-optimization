"""
resist.py — фотохимия (Дилл) и проявление фоторезиста.

Основной метод проявления — fast marching (решение |grad T| = 1/R).
Монотонен, не требует переинициализации, не имеет дрейфа интерфейса.
Level-set со схемой Годунова сохранён как develop_slice_levelset() для
сопоставления (даёт численную диффузию порядка клетки).

Единицы: A, B в 1/мкм (переводятся в 1/нм); C в см^2/мДж;
I0 — АБСОЛЮТНАЯ интенсивность, мДж/(см^2*с); глубина и шаги в нм; время в с.

ИСПРАВЛЕНО: profile_metrics. Прежняя единственная метрика top_loss_frac
завышала потерю по высоте ровно на 1/nz. Причина — инициализация FMM
T[i,0] = 0: клетка z=0 объявляется проявленной при любом t>0, тогда как
в линии R ~ 0.001 нм/с и за t=0.5 с растворяется 0.0005 нм, т.е. физически
ноль. Теперь возвращаются ДВЕ конвенции:
  top_loss_frac          — A: включает поверхностную клетку (как прежде);
  top_loss_excl_surface  — B: от второй клетки, физическая потеря.
Для номинально проявлённой решётки ожидается A = 1/nz, B = 0.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from constants import MACK_PARAMS

__all__ = [
    "absolute_intensity", "dill_from_transmittance", "dill_expose",
    "dev_rate", "dev_rate_mack", "clear_time_map", "develop_slice",
    "develop_slice_levelset", "profile_metrics", "contour_at_depth",
    "cd_from_contour", "widest_run_width", "count_runs", "cd_subcell",
]


# --------------------------------------------------------------------------- #
def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


def absolute_intensity(I_norm, dose_mJ_cm2: float, t_exp_s: float) -> np.ndarray:
    """Нормированное воздушное изображение -> абсолютная интенсивность."""
    if t_exp_s <= 0:
        raise ValueError("t_exp_s должно быть положительным")
    return (float(dose_mJ_cm2) / float(t_exp_s)) * _to_numpy(I_norm)


def dill_from_transmittance(d_nm, T0, Tinf, dTdt0, I0):
    """A = ln(Tinf/T0)/d, B = -ln(Tinf)/d, C = (A+B)dT/dt/(A I0 T0 (1-T0)).

    Из T(0)=exp(-(A+B)d), T(inf)=exp(-B d). В тексте первоисточника знаки
    в (5),(6) искажены распознаванием; здесь конвенция A, B >= 0.
    """
    if not (0.0 < T0 < 1.0 and 0.0 < Tinf < 1.0):
        raise ValueError("T0 и Tinf должны лежать в (0,1)")
    if T0 >= Tinf:
        raise ValueError("для позитивного резиста ожидается T0 < Tinf")
    d_um = float(d_nm) * 1e-3
    A = math.log(Tinf / T0) / d_um
    B = -math.log(Tinf) / d_um
    C = (A + B) * float(dTdt0) / (A * float(I0) * T0 * (1.0 - T0))
    return A, B, C


# --------------------------------------------------------------------------- #
#  Дилл
# --------------------------------------------------------------------------- #
def dill_expose(I0_xy, d_nm, A_um, B_um, C_cm2mJ, t_s,
                nz=48, nt=400, cfl=0.02, nt_max=2_000_000,
                return_info=False, verbose=False):
    """dI/dz = -(A*M+B) I;  dM/dt = -C*I*M;  I(0,t)=I0;  M(z,0)=1.

    Расщепление по операторам; nt увеличивается АВТОМАТИЧЕСКИ до C*Imax*dt<=cfl.
    """
    I0 = _to_numpy(I0_xy)
    if not np.isfinite(I0).all():
        raise ValueError("I0 содержит NaN/Inf — проверьте оптический расчёт")
    if I0.min() < -1e-12:
        raise ValueError("I0 отрицательна")
    I0 = np.maximum(I0, 0.0)

    Imax = float(I0.max())
    if Imax > 1e4:
        raise ValueError(
            f"Imax={Imax:.3e} мДж/(см2*с) — нефизично. Вероятно, подано "
            "нормированное изображение; используйте absolute_intensity().")
    if d_nm <= 0 or nz < 2 or t_s <= 0:
        raise ValueError("d_nm>0, nz>=2, t_s>0")

    A, B = float(A_um) * 1e-3, float(B_um) * 1e-3
    if A < 0 or B < 0:
        raise ValueError("A и B должны быть неотрицательными")
    dz = float(d_nm) / nz

    rate = float(C_cm2mJ) * Imax
    nt_need = int(math.ceil(t_s * rate / cfl)) if rate > 0 else 1
    nt_used = max(int(nt), nt_need)
    if nt_used > nt_max:
        raise RuntimeError(f"требуется nt={nt_used} > nt_max={nt_max}")
    dt = float(t_s) / nt_used
    if verbose:
        print(f"  [resist] Dill: nt {nt} -> {nt_used}, dt={dt:.3e} с, "
              f"C*Imax*dt={rate*dt:.4f}, dz={dz:.3f} нм")

    M = np.ones((nz,) + I0.shape, dtype=np.float64)
    Iz = np.empty_like(M)
    for _ in range(nt_used):
        I = I0.copy()
        for k in range(nz):
            Iz[k] = I
            I = I * np.exp(-(A * M[k] + B) * dz)
        M -= float(C_cm2mJ) * Iz * M * dt
        np.clip(M, 0.0, 1.0, out=M)

    if not return_info:
        return M
    return M, dict(nt_used=nt_used, dt=dt, dz=dz, Imax=Imax,
                   cfl_actual=rate * dt)


# --------------------------------------------------------------------------- #
#  Скорость проявления
# --------------------------------------------------------------------------- #
def dev_rate(M, Rmax=MACK_PARAMS["Rmax"], Rmin=MACK_PARAMS["Rmin"], Mth=MACK_PARAMS["Mth"], n=MACK_PARAMS["n"]):
    """R(M)=exp(E1+E2*M+E3*M^2), нм/с. Для ПОЗИТИВного резиста E2 < 0.
    Иллюстративные значения: R(0)=54.6, R(1)=0.37 -> контраст 148."""
    M = np.clip(_to_numpy(M), 0.0, 1.0)
    return np.exp(E1 + E2 * M + E3 * M * M)


def dev_rate_mack(M, Rmax=2704.1, Rmin=0.001, Mth=0.5, n=17.26):
    """Модель Мака: a=(n+1)/(n-1)*(1-Mth)^n;
       R = Rmax*(a+1)(1-M)^n/(a+(1-M)^n) + Rmin.
    Пределы: R(0)=Rmax+Rmin, R(1)=Rmin. Параметры — спецификация 65 нм."""
    if n <= 1:
        raise ValueError("для модели Мака требуется n > 1")
    M = np.clip(_to_numpy(M), 0.0, 1.0)
    a = (n + 1.0) / (n - 1.0) * (1.0 - Mth) ** n
    q = (1.0 - M) ** n
    return Rmax * (a + 1.0) * q / (a + q) + Rmin


# --------------------------------------------------------------------------- #
#  Fast marching (основной метод)
# --------------------------------------------------------------------------- #
def _fmm_solve(i, j, T, acc, R, dx, dz):
    """Локальное решение эйконала |grad T| = 1/R по принятым соседям."""
    nx, nz = T.shape
    if R[i, j] <= 0.0:
        return math.inf
    s = 1.0 / R[i, j]
    tx = math.inf
    if i > 0 and acc[i - 1, j]:
        tx = min(tx, T[i - 1, j])
    if i < nx - 1 and acc[i + 1, j]:
        tx = min(tx, T[i + 1, j])
    tz = math.inf
    if j > 0 and acc[i, j - 1]:
        tz = min(tz, T[i, j - 1])
    if j < nz - 1 and acc[i, j + 1]:
        tz = min(tz, T[i, j + 1])

    if math.isfinite(tx) and math.isfinite(tz):
        A = 1.0 / dx ** 2 + 1.0 / dz ** 2
        B = -2.0 * (tx / dx ** 2 + tz / dz ** 2)
        C = tx ** 2 / dx ** 2 + tz ** 2 / dz ** 2 - s ** 2
        disc = B * B - 4.0 * A * C
        if disc >= 0.0:
            t = (-B + math.sqrt(disc)) / (2.0 * A)
            if t >= max(tx, tz) - 1e-12:
                return t
    cands = []
    if math.isfinite(tx):
        cands.append(tx + dx * s)
    if math.isfinite(tz):
        cands.append(tz + dz * s)
    return min(cands) if cands else math.inf


def clear_time_map(R_xz, dx_nm, dz_nm, t_max_s, **_ignored):
    """Карта времён проявления T(x,z), с. Решение |grad T| = 1/R.

    КОНВЕНЦИЯ: фронт стартует с поверхности z=0, T[i,0]=0. Клетка z=0
    считается проявленной при любом t>0 — это влияет на top_loss_frac
    (см. profile_metrics, конвенция A).

    Kwargs cfl/reinit_every принимаются и игнорируются (совместимость API).
    """
    R = _to_numpy(R_xz)
    if R.ndim != 2:
        raise ValueError("R_xz должна быть двумерной (nx, nz)")
    if not np.isfinite(R).all() or (R < 0).any():
        raise ValueError("R_xz должна быть конечной и неотрицательной")
    if dx_nm <= 0 or dz_nm <= 0:
        raise ValueError("шаги должны быть положительными")

    nx, nz = R.shape
    T = np.full((nx, nz), np.inf)
    acc = np.zeros((nx, nz), dtype=bool)
    heap = []
    for i in range(nx):
        T[i, 0] = 0.0
        heapq.heappush(heap, (0.0, i, 0))

    while heap:
        t, i, j = heapq.heappop(heap)
        if acc[i, j]:
            continue
        if t > t_max_s:
            break
        acc[i, j] = True
        T[i, j] = t
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ii, jj = i + di, j + dj
            if not (0 <= ii < nx and 0 <= jj < nz) or acc[ii, jj]:
                continue
            tt = _fmm_solve(ii, jj, T, acc, R, dx_nm, dz_nm)
            if tt < T[ii, jj]:
                T[ii, jj] = tt
                heapq.heappush(heap, (tt, ii, jj))
    return T


def develop_slice(R_xz, d_nm, t_dev_s, dx_nm, dz_nm, **kw):
    """Булева маска УДАЛЁННОГО материала, (nx, nz). Метод: fast marching."""
    R = _to_numpy(R_xz)
    if abs(R.shape[1] * dz_nm - float(d_nm)) > 1e-6 * max(d_nm, 1.0):
        print(f"  [resist] ВНИМАНИЕ: d_nm={d_nm} != nz*dz_nm="
              f"{R.shape[1]*dz_nm:.6g}; используется сетка (nz, dz_nm)")
    return clear_time_map(R, dx_nm, dz_nm, float(t_dev_s)) <= float(t_dev_s)


# --------------------------------------------------------------------------- #
#  Level-set + Годунов (референсная реализация, НЕ по умолчанию)
# --------------------------------------------------------------------------- #
def _one_sided(phi, dx, dz):
    Dmx = np.empty_like(phi); Dpx = np.empty_like(phi)
    Dmz = np.empty_like(phi); Dpz = np.empty_like(phi)
    Dmx[1:, :] = (phi[1:, :] - phi[:-1, :]) / dx
    Dmx[0, :] = Dmx[1, :]
    Dpx[:-1, :] = (phi[1:, :] - phi[:-1, :]) / dx
    Dpx[-1, :] = Dpx[-2, :]
    Dmz[:, 1:] = (phi[:, 1:] - phi[:, :-1]) / dz
    Dmz[:, 0] = Dmz[:, 1]
    Dpz[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / dz
    Dpz[:, -1] = Dpz[:, -2]
    return Dmx, Dpx, Dmz, Dpz


def _godunov_norm(Dmx, Dpx, Dmz, Dpz, positive=True):
    """Схема Годунова (Osher–Sethian): энтропийное решение."""
    if positive:
        ax = np.maximum(Dmx, 0.0) ** 2 + np.minimum(Dpx, 0.0) ** 2
        az = np.maximum(Dmz, 0.0) ** 2 + np.minimum(Dpz, 0.0) ** 2
    else:
        ax = np.minimum(Dmx, 0.0) ** 2 + np.maximum(Dpx, 0.0) ** 2
        az = np.minimum(Dmz, 0.0) ** 2 + np.maximum(Dpz, 0.0) ** 2
    return np.sqrt(ax + az)


def _reinit(phi, dx, dz, n_iter=3):
    """Sussman–Smereka–Osher. Смещает нулевой уровень при большом контрасте R."""
    h = min(dx, dz)
    dtau = 0.5 * h
    for _ in range(n_iter):
        S = phi / np.sqrt(phi ** 2 + h ** 2)
        Dmx, Dpx, Dmz, Dpz = _one_sided(phi, dx, dz)
        gp = _godunov_norm(Dmx, Dpx, Dmz, Dpz, True)
        gm = _godunov_norm(Dmx, Dpx, Dmz, Dpz, False)
        phi = phi - dtau * S * (np.where(S > 0.0, gp, gm) - 1.0)
    return phi


def develop_slice_levelset(R_xz, d_nm, t_dev_s, dx_nm, dz_nm,
                           cfl=0.4, reinit_every=0):
    """Референсный level-set. reinit_every=0 по умолчанию (дрейф интерфейса)."""
    R = _to_numpy(R_xz)
    nx, nz = R.shape
    Rmax = float(R.max())
    if Rmax <= 0 or t_dev_s <= 0:
        return np.zeros((nx, nz), dtype=bool)
    Z = np.meshgrid(np.arange(nx) * dx_nm, np.arange(nz) * dz_nm,
                    indexing="ij")[1].astype(float)
    phi = Z.copy()
    dt = cfl * min(dx_nm, dz_nm) / Rmax
    t, step = 0.0, 0
    while t < t_dev_s - 1e-12:
        h = min(dt, t_dev_s - t)
        phi = phi - h * R * _godunov_norm(*_one_sided(phi, dx_nm, dz_nm), True)
        t += h
        step += 1
        if reinit_every and step % reinit_every == 0:
            phi = _reinit(phi, dx_nm, dz_nm)
    return phi < 0.0


# --------------------------------------------------------------------------- #
#  Метрики
# --------------------------------------------------------------------------- #
def widest_run_width(mask_1d, dx):
    idx = np.flatnonzero(mask_1d)
    if idx.size == 0:
        return 0.0
    br = np.flatnonzero(np.diff(idx) > 1)
    st = np.concatenate(([0], br + 1))
    en = np.concatenate((br, [idx.size - 1]))
    return float((idx[en] - idx[st] + 1).max() * dx)


def count_runs(mask_1d):
    idx = np.flatnonzero(mask_1d)
    if idx.size == 0:
        return 0
    return 1 + int((np.diff(idx) > 1).sum())


def profile_metrics(removed_xz, d_nm, dz_nm, dx_nm, z_top=0.1, z_bot=0.9):
    """St, Sb — ширина РАСКРЫТОГО колодца; tgA = 2d/(St-Sb).

    ПОТЕРЯ ПО ВЫСОТЕ — ДВЕ КОНВЕНЦИИ:
      top_loss_frac         (A) включает поверхностную клетку z=0, которая
                            при инициализации FMM T[i,0]=0 считается
                            проявленной всегда. Завышение ровно на 1/nz.
      top_loss_excl_surface (B) от второй клетки; физическая потеря в линии.
    Для номинально проявлённой решётки: A = 1/nz, B = 0.

    Разрешение по углу: конечный tgA > 2*d/dx неотличим от вертикальной
    стенки (sub-клеточная разница St-Sb ненаблюдаема).
    """
    rem = np.asarray(removed_xz, dtype=bool)
    if rem.ndim != 2:
        raise ValueError("removed_xz должна быть двумерной (nx, nz)")
    nz = rem.shape[1]
    kt = int(np.clip(round(z_top * (nz - 1)), 0, nz - 1))
    kb = int(np.clip(round(z_bot * (nz - 1)), 0, nz - 1))
    St = _widest_run_width(rem[:, kt], dx_nm)
    Sb = _widest_run_width(rem[:, kb], dx_nm)
    run = (St - Sb) / 2.0
    tgA = float("inf") if abs(run) < 1e-9 else float(d_nm) / run
    angle = 90.0 if not np.isfinite(tgA) else math.degrees(math.atan(tgA))

    remaining = ~rem
    top_loss_A = 1.0 - float(remaining.sum(axis=1).max() * dz_nm) / float(d_nm)
    if nz > 1:
        d_inner = float(d_nm) - float(dz_nm)
        top_loss_B = (1.0 - float(remaining[:, 1:].sum(axis=1).max() * dz_nm)
                      / d_inner)
    else:
        top_loss_B = 0.0

    return dict(St=St, Sb=Sb, tgA=tgA, angle_deg=angle,
                top_loss_frac=max(top_loss_A, 0.0),
                top_loss_excl_surface=max(top_loss_B, 0.0),
                top_loss_note="A включает поверхностную клетку (артефакт "
                              "инициализации FMM, +1/nz); B — физическая",
                tgA_resolution_limit=2.0 * float(d_nm) / float(dx_nm),
                cleared_through=bool(rem[:, -1].any()),
                n_lines_bot=_count_runs(~rem[:, kb]),
                z_top_nm=kt * dz_nm, z_bot_nm=kb * dz_nm)


def cd_subcell(T, t_dev, dx_nm, z_frac=0.9):
    """CD по изолинии T = t_dev с линейной интерполяцией между узлами."""
    nz = T.shape[1]
    iz = min(nz - 1, max(0, int(round(z_frac * (nz - 1)))))
    f = np.asarray(T[:, iz], dtype=float) - t_dev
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


def contour_at_depth(M, depth_frac, threshold=0.5):
    M = _to_numpy(M)
    if M.ndim != 3:
        raise ValueError("M должна иметь форму (nz, Nx, Ny)")
    k = int(np.clip(round(depth_frac * (M.shape[0] - 1)), 0, M.shape[0] - 1))
    return M[k] < float(threshold)


def cd_from_contour(contour_xy, dx_nm, axis=0):
    c = np.asarray(contour_xy, dtype=bool)
    widths = [_widest_run_width(line, dx_nm) for line in (c if axis == 0 else c.T)]
    widths = [w for w in widths if w > 0]
    return float(np.mean(widths)) if widths else 0.0
