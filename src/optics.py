"""
optics.py — скалярное оптическое ядро проекционной фотолитографии.

Канонические координаты (Гопкинс / Домненко, Приложение 2):
  * зрачок — круг единичного радиуса, увеличение = 1;
  * плоскость источника и плоскость зрачка в одном масштабе;
  * ВСЕ частотные массивы ЦЕНТРИРОВАНЫ (fftshift), DC в (N//2, N//2);
  * суммирование по источнику — по ИНТЕНСИВНОСТЯМ.

============================================================================
КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: ПЕРЕСИПРОКНОСТЬ БПФ
============================================================================
Домненко (36): Δη·Δρ = 1/N, где Δη — канонический шаг на предмете,
Δρ — канонический шаг на зрачке. При физическом шаге dx = d_rho·λ/NA
имеем Δη = dx·NA/λ = d_rho, следовательно

    Δρ = h = 1/(N·d_rho).

Шаг сетки БПФ в канонических частотах тоже равен 1/(N·d_rho), поэтому
зрачок и источник ОБЯЗАНЫ строиться с шагом h, а не d_rho. Только тогда
поэлементное произведение O(f)·P(f) и целочисленный сдвиг спектра на
отсчёты источника корректны.

Прежняя версия строила зрачок с шагом d_rho. Это согласовано лишь при
d_rho = 1/sqrt(N). В противном случае эффективная каноническая отсечка
равнялась 1/(N·d_rho^2) вместо 1:

    N=128, d_rho=0.05   -> N·d_rho^2 = 0.32  -> отсечка 3.125
    N=256, d_rho=0.025  -> 0.16              -> отсечка 6.25
    N=512, d_rho=0.0125 -> 0.08              -> отсечка 12.5

Отсечка удваивалась на каждом уровне измельчения, проходило всё больше
дифракционных порядков, пик интенсивности рос (0.778 -> 1.171, +50 %),
края становились резче и эрозия падала. «Сходимость ширины линии»
[51.5, 77.2, 77.2] была АРТЕФАКТОМ растущей апертуры, а не сходимостью.

После исправления:
    радиус зрачка в отсчётах = N·d_rho
    каноническая отсечка     = (N·d_rho)·h = 1                (тождество)
    физическая отсечка       = (N·d_rho)/(N·dx) = NA/λ        (тождество)

Инвариантность канонической оптики при измельчении dx достигается при
N·d_rho = const, т.е. N ∝ 1/d_rho. Протокол сходимости: удваивать N и
одновременно делить d_rho пополам.

Ни одна из прежних проверок L1 этот дефект не ловила: Аббе ≡ SOCS,
когерентный предел и open-frame выполняются при любой (в том числе
несогласованной) сетке, поскольку обе модели наследуют одну сетку.
Добавлены независимые проверки масштаба: check_scaling(), а также
L1.14/L1.15 в validation.py.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np
import torch

__all__ = [
    "canonical_step", "canonical_axes", "zernike_radial", "wave_aberration",
    "pupil", "source", "aerial_abbe", "socs_kernels", "socs_kernels_gram",
    "truncate_kernels", "aerial_socs", "aerial_coherent", "aerial_incoherent",
    "open_frame_value", "open_frame_level", "open_frame_abbe_analytic",
    "eigen_groups", "error_curve", "kernsym_test",
    "grating_mask", "rect_mask", "contrast", "ProjectionOptics",
]

CDTYPE = torch.complex128
FDTYPE = torch.float64


# --------------------------------------------------------------------------- #
def canonical_step(N: int, d_rho: float) -> float:
    """Канонический шаг сетки БПФ: h = 1/(N*d_rho).

    При физическом шаге объекта dx = d_rho*lam/NA канонический шаг предмета
    равен d_rho, и по пересипрокности (Домненко (36)) шаг зрачка обязан
    быть 1/(N*d_rho). Этот же шаг используется для источника, чтобы сдвиг
    спектра на целое число отсчётов источника был канонически точным.
    """
    if int(N) <= 0 or float(d_rho) <= 0:
        raise ValueError("N>0 и d_rho>0")
    return 1.0 / (int(N) * float(d_rho))


def canonical_axes(N: int, step: float):
    ax = (torch.arange(N, dtype=FDTYPE) - N // 2) * float(step)
    return torch.meshgrid(ax, ax, indexing="ij")


def zernike_radial(n: int, m: int, rho: torch.Tensor) -> torch.Tensor:
    n, m = int(n), abs(int(m))
    if n < m or (n - m) % 2:
        raise ValueError(f"недопустимые индексы Цернике n={n}, m={m}")
    R = torch.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k * math.factorial(n - k)
             / (math.factorial(k)
                * math.factorial((n + m) // 2 - k)
                * math.factorial((n - m) // 2 - k)))
        R = R + c * rho ** (n - 2 * k)
    return R


def wave_aberration(rho, phi, zernike, defocus_nm, NA, lam_nm,
                    M=4, mask_defocus=False):
    W = torch.zeros_like(rho)
    scale = 1.0 / (M ** 2) if mask_defocus else 1.0
    W = W + scale * defocus_nm * NA ** 2 / (2.0 * lam_nm) * rho ** 2
    for (n, m, c) in zernike:
        ang = torch.cos(m * phi) if m >= 0 else torch.sin(-m * phi)
        W = W + float(c) * zernike_radial(n, m, rho) * ang
    return W


def pupil(N, d_rho, NA, lam_nm, defocus_nm=0.0, zernike=(),
          M=4, mask_defocus=False):
    """Зрачок на канонической сетке БПФ с шагом h = 1/(N*d_rho).

    Радиус апертуры в отсчётах = N*d_rho; канонический радиус = 1.
    """
    h = canonical_step(N, d_rho)
    rx, ry = canonical_axes(N, h)
    rho = torch.sqrt(rx ** 2 + ry ** 2)
    phi = torch.atan2(ry, rx)
    W = wave_aberration(rho, phi, zernike, defocus_nm, NA, lam_nm,
                        M, mask_defocus)
    ap = (rho <= 1.0).to(FDTYPE)
    return torch.polar(ap, -2.0 * math.pi * W)


def source(N, d_rho, kind="quasar", s_in=0.60, s_out=0.85,
           alpha_deg=30.0, centers: Optional[Iterable[float]] = None):
    """Нормированная яркость на той же канонической сетке, sum(J)==1.

    alpha_deg — ПОЛНАЯ угловая ширина полюса. Число точек источника
    определяется площадью фигуры в канонических единицах, делённой на h^2,
    т.е. растёт как (N*d_rho)^2.
    """
    h = canonical_step(N, d_rho)
    rx, ry = canonical_axes(N, h)
    rho = torch.sqrt(rx ** 2 + ry ** 2)
    phi = torch.atan2(ry, rx) * 180.0 / math.pi
    kind = kind.lower()
    if kind == "conventional":
        m = rho <= s_out
    elif kind == "annular":
        m = (rho >= s_in) & (rho <= s_out)
    elif kind in ("quasar", "dipole", "multipole"):
        if centers is None:
            centers = (45, 135, 225, 315) if kind == "quasar" else (0, 180)
        half = alpha_deg / 2.0
        m = torch.zeros_like(rho, dtype=torch.bool)
        for c in centers:
            d = ((phi - c + 180.0) % 360.0) - 180.0
            m |= d.abs() <= half
        m &= (rho >= s_in) & (rho <= s_out)
    else:
        raise ValueError(f"неизвестный тип источника: {kind}")
    J = m.to(FDTYPE)
    s = float(J.sum())
    if s <= 0.0:
        raise ValueError(
            f"источник пуст: при N*d_rho={N*d_rho:.2f} шаг h={h:.4f} слишком "
            "груб для фигуры sigma in/out. Увеличьте N*d_rho.")
    return J / s


# --------------------------------------------------------------------------- #
def _spec(mask):
    return torch.fft.fftshift(torch.fft.fft2(mask))


def _field(S):
    return torch.fft.ifft2(torch.fft.ifftshift(S))


def _shift_spectrum(O, du, dv):
    """Сдвиг спектра на (du,dv) отсчётов = канонический сдвиг на (du,dv)*h."""
    if abs(du - round(du)) < 1e-9 and abs(dv - round(dv)) < 1e-9:
        return torch.roll(O, shifts=(int(round(du)), int(round(dv))), dims=(0, 1))
    obj = _field(O)
    N = obj.shape[0]
    k = torch.arange(N, dtype=FDTYPE) - N // 2
    KX, KY = torch.meshgrid(k, k, indexing="ij")
    ramp = torch.polar(torch.ones_like(KX), 2 * math.pi * (du * KX + dv * KY) / N)
    return _spec(obj * ramp)


def _check(mask, J, P):
    if mask.shape != J.shape or mask.shape != P.shape:
        raise ValueError("mask, J, P должны быть на одной сетке")
    if mask.shape[0] != mask.shape[1]:
        raise ValueError("ожидается квадратная сетка")


def aerial_abbe(mask, J, P):
    _check(mask, J, P)
    N = mask.shape[0]
    O = _spec(mask)
    I = torch.zeros(mask.shape, dtype=FDTYPE)
    for i, j in J.nonzero(as_tuple=False).tolist():
        fld = _field(_shift_spectrum(O, i - N // 2, j - N // 2) * P)
        I = I + J[i, j] * fld.abs() ** 2
    return I


# --------------------------------------------------------------------------- #
def _stack_pupils(J, P):
    N = P.shape[0]
    rows, w = [], []
    for i, j in J.nonzero(as_tuple=False).tolist():
        du, dv = i - N // 2, j - N // 2
        rows.append(torch.roll(P, shifts=(-du, -dv), dims=(0, 1)).reshape(-1))
        w.append(J[i, j].sqrt())
    return torch.stack(rows) * torch.stack(w).unsqueeze(1)


def socs_kernels(J, P, Q=None, return_info=False):
    """SVD стека зрачков. BᴴB = conj(TCC) => Phi_q = Vh[q] (без .conj())."""
    N = P.shape[0]
    B = _stack_pupils(J, P)
    _, S, Vh = torch.linalg.svd(B, full_matrices=False)
    kappa_full = S ** 2
    Qn = S.numel() if Q is None else min(int(Q), S.numel())
    kappa, phi = kappa_full[:Qn], Vh[:Qn].reshape(Qn, N, N)
    if not return_info:
        return kappa, phi
    return kappa, phi, dict(n_source=B.shape[0], rank=int(S.numel()), Q=int(Qn),
                            kappa_full=kappa_full, method="svd",
                            energy_retained=float(kappa.sum() / kappa_full.sum()))


def socs_kernels_gram(J, P, Q=None, return_info=False, tol=1e-12):
    """Грам-матрица G = B Bᴴ (BLAS-3) вместо SVD размера m×N².

    Интенсивность совпадает с SVD: фазовая неоднозначность собственных
    векторов и унитарное вращение внутри вырожденного мультиплета не влияют
    на sum_q kappa_q |F^-1{Phi_q O}|².
    """
    N = P.shape[0]
    B = _stack_pupils(J, P)
    G = B @ B.conj().T
    lam, U = torch.linalg.eigh(G)
    order = torch.argsort(lam, descending=True)
    lam, U = lam[order].clamp_min(0.0), U[:, order]
    keep = lam > tol * float(lam[0])
    lam_k, U_k = lam[keep], U[:, keep]
    S = lam_k.sqrt()
    Vh = (U_k.conj().T @ B) / S.unsqueeze(1)
    Qn = lam_k.numel() if Q is None else min(int(Q), lam_k.numel())
    kappa, phi = lam_k[:Qn], Vh[:Qn].reshape(Qn, N, N)
    if not return_info:
        return kappa, phi
    return kappa, phi, dict(n_source=B.shape[0], rank=int(lam_k.numel()),
                            Q=int(Qn), kappa_full=lam_k, method="gram",
                            energy_retained=float(kappa.sum() / lam_k.sum()))


def truncate_kernels(kappa, phi, Q):
    Q = min(int(Q), kappa.numel())
    return kappa[:Q], phi[:Q]


def aerial_socs(mask, kappa, phi):
    O = _spec(mask)
    I = torch.zeros(mask.shape, dtype=FDTYPE)
    for q in range(kappa.numel()):
        fld = _field(phi[q] * O)
        I = I + kappa[q] * fld.abs() ** 2
    return I


def eigen_groups(kappa, rtol=1e-6):
    """Группировка вырожденных собственных чисел -> (Q_замыкания, размер)."""
    k = kappa.detach().cpu().numpy()
    out, i = [], 0
    while i < len(k):
        j = i + 1
        scale = max(abs(k[i]), 1e-30)
        while j < len(k) and abs(k[j] - k[i]) <= rtol * scale:
            j += 1
        out.append((j, j - i))
        i = j
    return out


def error_curve(I_ref, mask, kappa, phi):
    """max|I_ref − I_SOCS(Q)| для ВСЕХ Q за O(rank) БПФ (инкрементально)."""
    O = _spec(mask)
    acc = torch.zeros(mask.shape, dtype=FDTYPE)
    errs = np.empty(kappa.numel(), dtype=float)
    for q in range(kappa.numel()):
        acc = acc + kappa[q] * _field(phi[q] * O).abs() ** 2
        errs[q] = float((I_ref - acc).abs().max())
    return errs


def kernsym_test(errs, closures):
    """Манн–Уитни: падение ошибки больше на замыканиях мультиплетов?

    Гипотеза, а не тождество: при доле замыканий 0.75 совпадение трёх плато
    случайно вероятно (0.42), поэтому вывод делается только по тесту.
    """
    from scipy import stats
    errs = np.asarray(errs, float)
    drops = errs[:-1] - errs[1:]
    Q = np.arange(2, len(errs) + 1)
    is_cl = np.isin(Q, np.asarray(closures, int))
    a, b = drops[is_cl], drops[~is_cl]
    if a.size < 2 or b.size < 2:
        return dict(p=float("nan"), significant=False, U=float("nan"),
                    n_closure=int(a.size), n_other=int(b.size),
                    median_drop_closure=float("nan"),
                    median_drop_other=float("nan"))
    u, p = stats.mannwhitneyu(a, b, alternative="greater")
    return dict(U=float(u), p=float(p), significant=bool(p < 0.05),
                n_closure=int(a.size), n_other=int(b.size),
                median_drop_closure=float(np.median(a)),
                median_drop_other=float(np.median(b)))


# --------------------------------------------------------------------------- #
def aerial_coherent(mask, P):
    return _field(_spec(mask) * P).abs() ** 2


def aerial_incoherent(mask, P):
    """I = |h|² ⊗ |O|², нормировано на open frame. ТЕРЯЕТ ФАЗУ маски."""
    psf = _field(P).abs() ** 2
    num = _field(_spec(psf.to(CDTYPE)) * _spec((mask.abs() ** 2).to(CDTYPE))).real
    return num / psf.sum()


def open_frame_level(aerial_fn, N):
    """Уровень открытой маски БЕЗ проверки. При sigma>1 он ~1/sigma²."""
    return float(aerial_fn(torch.ones(N, N, dtype=CDTYPE)).max())


def open_frame_abbe_analytic(J, N, d_rho):
    """I(open) = sum_{|s|<=1} J(s) — точно, без БПФ, на сетке с шагом h."""
    h = canonical_step(N, d_rho)
    rx, ry = canonical_axes(N, h)
    rho = torch.sqrt(rx ** 2 + ry ** 2)
    return float(J[rho <= 1.0].sum())


def open_frame_value(aerial_fn, N, tol=1e-6):
    """ПРОВЕРКА нормировки и центрирования. Применима только при sigma<=1."""
    v = open_frame_level(aerial_fn, N)
    if abs(v - 1.0) >= tol:
        raise RuntimeError(
            f"open-frame = {v:.6e}, ожидалось 1.0. Проверьте fftshift, знак "
            "сдвига, нормировку J, канонический шаг. При sigma>1 используйте "
            "open_frame_level / open_frame_abbe_analytic.")
    return v


# --------------------------------------------------------------------------- #
def grating_mask(N, pitch_px, line_px, guard_px=0, tone="dark",
                 t=0.06, phase_deg=180.0):
    m = torch.ones(N, N, dtype=CDTYPE)
    val = math.sqrt(max(t, 0.0)) * complex(math.cos(math.radians(phase_deg)),
                                           math.sin(math.radians(phase_deg)))
    lo, hi = guard_px, N - guard_px
    if hi <= lo:
        raise ValueError(f"guard_px={guard_px} слишком велик для N={N}")
    for x0 in range(lo, hi, pitch_px):
        m[x0:min(x0 + line_px, hi), lo:hi] = val
    return m


def rect_mask(N, x0, y0, w, h, value=0.0):
    m = torch.ones(N, N, dtype=CDTYPE)
    m[x0:x0 + w, y0:y0 + h] = value
    return m


def contrast(I):
    a, b = float(I.max()), float(I.min())
    return 0.0 if (a + b) <= 0 else (a - b) / (a + b)


# --------------------------------------------------------------------------- #
class ProjectionOptics:
    """Проекционная система с кэшем ядер.

    d_rho задаёт ФИЗИЧЕСКИЙ шаг объекта: dx = d_rho*lam/NA.
    N задаёт размер окна: field = N*dx.
    Каноническая оптика (зрачок, источник) инвариантна при N*d_rho = const.
    Радиус зрачка в отсчётах = N*d_rho; для приемлемой дискретизации
    источника сложной формы требуется N*d_rho >~ 25.
    """

    def __init__(self, N=128, d_rho=0.05, NA=0.75, lam_nm=193.0,
                 kind="quasar", s_in=0.60, s_out=0.85, alpha_deg=30.0,
                 zernike=(), M=4, defocus_nm=0.0, mask_defocus=False,
                 kernel_method="gram"):
        self.N, self.d_rho = int(N), float(d_rho)
        self.NA, self.lam_nm, self.M = float(NA), float(lam_nm), int(M)
        self.kind, self.s_in, self.s_out = kind, float(s_in), float(s_out)
        self.alpha_deg = float(alpha_deg)
        self.zernike = tuple(zernike)
        self.defocus_nm = float(defocus_nm)
        self.mask_defocus = bool(mask_defocus)
        if kernel_method not in ("gram", "svd"):
            raise ValueError("kernel_method: 'gram' или 'svd'")
        self.kernel_method = kernel_method
        self._build()

    def _build(self):
        self.P = pupil(self.N, self.d_rho, self.NA, self.lam_nm,
                       self.defocus_nm, self.zernike, self.M, self.mask_defocus)
        self.J = source(self.N, self.d_rho, self.kind,
                        self.s_in, self.s_out, self.alpha_deg)
        self._kappa = self._phi = self._info = None

    # --- масштабные свойства ---
    @property
    def dx_nm(self):
        return self.d_rho * self.lam_nm / self.NA

    @property
    def field_nm(self):
        return self.N * self.dx_nm

    @property
    def canonical_step(self):
        return canonical_step(self.N, self.d_rho)

    @property
    def pupil_radius_px(self):
        """Радиус апертуры в отсчётах = N*d_rho."""
        return self.N * self.d_rho

    @property
    def cutoff_nm_inv(self):
        """Физическая частота отсечки. Тождественно равна NA/lam."""
        return self.pupil_radius_px / self.field_nm

    def check_scaling(self, tol=1e-9):
        want = self.NA / self.lam_nm
        got = self.cutoff_nm_inv
        if abs(got - want) > tol * want:
            raise RuntimeError(
                f"отсечка {got:.6g} != NA/lambda {want:.6g}; канонический шаг "
                f"должен быть 1/(N*d_rho)={self.canonical_step:.6g}")
        return True

    @property
    def n_source_points(self):
        return int((self.J > 0).sum())

    @property
    def open_frame_analytic(self):
        return open_frame_abbe_analytic(self.J, self.N, self.d_rho)

    def set_defocus(self, nm):
        self.defocus_nm = float(nm); self._build()

    def set_zernike(self, zernike):
        self.zernike = tuple(zernike); self._build()

    def kernels(self, Q=None, return_info=False):
        if self._kappa is None:
            fn = (socs_kernels_gram if self.kernel_method == "gram"
                  else socs_kernels)
            self._kappa, self._phi, self._info = fn(
                self.J, self.P, Q=None, return_info=True)
        k, p = ((self._kappa, self._phi) if Q is None
                else truncate_kernels(self._kappa, self._phi, Q))
        if return_info:
            info = dict(self._info)
            info.update(Q=int(k.numel()),
                        energy_retained=float(k.sum() / self._info["kappa_full"].sum()))
            return k, p, info
        return k, p

    def aerial(self, mask, method="abbe", Q=None):
        method = method.lower()
        if method == "abbe":
            return aerial_abbe(mask, self.J, self.P)
        if method == "socs":
            k, p = self.kernels(Q)
            return aerial_socs(mask, k, p)
        if method == "coherent":
            return aerial_coherent(mask, self.P)
        if method == "incoherent":
            return aerial_incoherent(mask, self.P)
        raise ValueError(method)

    def open_frame(self, method="abbe", Q=None):
        return open_frame_value(lambda m: self.aerial(m, method, Q), self.N)