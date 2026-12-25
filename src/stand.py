"""
stand.py — цифровой двойник лабораторного стенда ПП (gray-box).

ОБЛАСТЬ (V3 / уровень L2): валидирует вероятностный блок и компенсацию по
ОПУБЛИКОВАННЫМ агрегатам Коробкова–Барабанова. НЕ валидирует нашу линию (L4
отсутствует) и НЕ валидирует оптимизацию режимов (рецепт фиксирован).

ИЗМЕРЯЕМАЯ ВЕЛИЧИНА: ширина ФОТОРЕЗИСТИВОЙ маски после проявки.

МЕХАНИСТИЧЕСКИЕ БЛОКИ: rasterize (независимое округление рёбер),
scan_quantize, n_rows (геометрия тестовой топологии).
ФЕНОМЕНОЛОГИЧЕСКИЕ: toner_bias (сглаженный фит измеренного отклонения),
expose (kappa НЕ физическая величина), edge_roughness (остаточная неровность).

КЛЮЧЕВЫЕ СВОЙСТВА:
  * sigma_exp — ПОЛНОЕ СКО ширины; var_raster + var_rough = sigma_exp²;
    неровность добавляется ОДИН раз с xi = sqrt((sigma_exp²-var_raster)/2).
  * растровая пила НЕ обнуляется: toner_bias её сглаживает, при конечном
    n_lines сдвиг реален (+10.33 мкм при w_d=540, n_lines=18).
  * компенсация на квантованной сетке ограничена полпиксела: достижимые
    средние лежат на решётке npx·PIX_PRINT + smooth, итерация осциллирует.

ЧЕГО НЕТ И ПОЧЕМУ: травление (вне измеряемой величины), проявление и
ламинирование (фиксированы, поглощены калибровкой), Оцу и отражения
(постоянный сдвиг в o_exp), деформация (0.175 мкм ≪ 18 мкм).
"""
from __future__ import annotations

import math
import warnings
from source_model import delta_pm, O_EXP
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

__all__ = [
    "UM_PER_INCH", "PIX_PRINT", "PIX_SCAN", "T_RESIST", "T_CU", "KAPPA",
    "SIGMA_EXP", "XI_EXP", "EF_RANGE", "ELL_MIN", "IPC_K", "TONER",
    "ORIENTATIONS", "SCOPE", "limitations", "ipc_thresholds",
    "in_domain", "n_rows", "xi_from_sigma_width", "rasterize", "raster_stats",
    "toner_bias", "expose", "edge_roughness", "correlated_rows", "scan_quantize",
    "TwinConfig", "measure", "measure_structured", "compensate",
    "compensate_quantized", "measure_compensated", "measure_panel",
    "line_level_modes", "variance_components", "effective_n",
    "bootstrap_by_sample", "p_empirical", "delta_exp", "etch_undercut",
    "delta_final", "min_width_robust", "sigma_decomposition",
    "ell_bound", "ell_admissible",
]

UM_PER_INCH = 25400.0
PIX_PRINT = UM_PER_INCH / 1200.0        # 21.1667 мкм
PIX_SCAN = UM_PER_INCH / 4800.0         #  5.2917 мкм
T_RESIST = 40.0
T_CU = 18.0
KAPPA = 0.8125                          # o_exp = 2*0.8125*40 = 65 мкм
SIGMA_EXP = 18.0                        # ПОЛНОЕ СКО ширины
XI_EXP = SIGMA_EXP / math.sqrt(2.0)
EF_RANGE = (2.8, 4.5)
ELL_MIN = PIX_PRINT
IPC_K = {3: 0.20, 2: 0.20, 1: 0.30}

ORIENTATIONS = ("vertical", "diagonal", "horizontal")

TONER = {
    "vertical":   dict(t1=-5497.0, t2=13.0,  t3=-1.0,  xi=14.0 / math.sqrt(2)),
    "diagonal":   dict(t1=-9957.0, t2=-7.0,  t3=-33.0, xi=18.0 / math.sqrt(2)),
    "horizontal": dict(t1=-9341.0, t2=-14.0, t3=-38.0, xi=23.0 / math.sqrt(2)),
}

SCOPE = {
    "level": "L2 (опубликованные агрегаты) + L1/L3",
    "L4_absent": True,
    "validates": ["вероятностный блок", "компенсация систематики"],
    "does_not_validate": ["наша линия", "оптимизация режимов процесса"],
    "recipe_fixed": True,
    "X_A_V3": [],
    "params_demoted_to_C": ["4.3", "4.4"],
    "measured_quantity": "ширина фоторезистивной маски после проявки",
}


def limitations() -> dict:
    return {
        "L4_absent": "нет паспорта нашей установки и нет наших измерений",
        "P_is_resist_only": "травление не учтено -> P относится к резисту",
        "kappa_not_identifiable": "сумма засветки и смещения от отражения; "
                                  "подогнана по одному числу 65 мкм",
        "o_exp_degenerate": "источник даёт 65 и ≈80; порог 540 их не различает",
        "no_transfer": "нет предсказания при смене принтера/резиста/толщины",
        "anisotropy_phenomenological": "sigma_pm по ориентациям — калибровка; "
                                       "для диагонали/горизонтали нужна 2D-растеризация",
        "ell_unmeasured": "ℓ ≥ 21.17 мкм выведено; точное значение не измерено",
        "compensation_quantized": "точная компенсация недостижима: остаток ≥ полпиксела",
    }


def ipc_thresholds(ipc_class: int = 3) -> dict:
    k = IPC_K[ipc_class]
    return dict(gap_frac=1.0 - k, line_frac=1.0 - k, count_frac=1.0,
                k=k, ipc_class=ipc_class,
                source="IPC-A-600G 2.10.1.1 (width), 2.10.1.2 (spacing)")


# --------------------------------------------------------------------------- #
def in_domain(w_d, orientation="vertical", raise_on_violation=True):
    ok, msg = True, ""
    if orientation not in ORIENTATIONS:
        ok, msg = False, f"неизвестная ориентация {orientation}"
    elif orientation in ("horizontal", "diagonal") and w_d < 150.0:
        ok, msg = False, f"w_d={w_d} < 150 при {orientation}: вне области"
    elif not (100.0 <= w_d <= 1500.0):
        ok, msg = False, f"w_d={w_d} вне 100..1500 мкм"
    if not ok:
        if raise_on_violation:
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
    return ok


def n_rows(w_d, w_s_mm=21.0, h_s_mm=17.0, r_scan_dpi=4800.0):
    """(n_lines, n_rows_per_line) из геометрии (ф-ла 3 источника)."""
    w_s_um = w_s_mm * 1000.0
    n_lines = int(math.floor((w_s_um - w_d) / (2.0 * w_d)))
    n_pix = int(round(h_s_mm * r_scan_dpi / 25.4))
    if n_lines < 1:
        raise ValueError(f"w_d={w_d} слишком велик для области {w_s_mm} мм")
    return n_lines, n_pix


def xi_from_sigma_width(sigma_width):
    return sigma_width / math.sqrt(2.0)


# --------------------------------------------------------------------------- #
def rasterize(w_d, n_lines=200, pitch=None, pix=PIX_PRINT, phase=0.0):
    pitch = float(pitch if pitch is not None else 2.0 * w_d)
    k = np.arange(n_lines, dtype=float)
    left = phase + k * pitch
    return (np.round((left + w_d) / pix) - np.round(left / pix)) * pix


def raster_stats(w_d, n_lines=None):
    nl = n_rows(w_d)[0] if n_lines is None else n_lines
    r = rasterize(w_d, nl)
    return dict(n_lines=nl, mean=float(r.mean()), bias=float(r.mean() - w_d),
                var=float(r.var(ddof=1)) if nl > 1 else 0.0,
                n_values=int(np.unique(np.round(r, 6)).size))


def toner_bias(w_d, orientation="vertical"):
    """СГЛАЖЕННЫЙ фит измеренного отклонения; пилу усредняет."""
    p = TONER[orientation]
    return p["t1"] / w_d + p["t2"] if w_d <= 400.0 else p["t3"]


def expose(w_mask, t_res=T_RESIST, kappa=KAPPA):
    return np.asarray(w_mask, float) + 2.0 * kappa * t_res


def edge_roughness(w, xi, rng):
    """Шум по w.shape (не w.size!): иначе (n,1)+(n,) раздувается в (n,n)."""
    w = np.asarray(w, float)
    return w + rng.normal(0.0, xi, w.shape) - rng.normal(0.0, xi, w.shape)


def correlated_rows(shape, sigma, rho, rng):
    nx, nr = shape
    out = np.empty(shape)
    out[:, 0] = rng.normal(0.0, sigma, nx)
    if rho <= 0.0:
        if nr > 1:
            out[:, 1:] = rng.normal(0.0, sigma, (nx, nr - 1))
        return out
    innov = rng.normal(0.0, sigma * math.sqrt(1.0 - rho ** 2), shape)
    for j in range(1, nr):
        out[:, j] = rho * out[:, j - 1] + innov[:, j]
    return out


def scan_quantize(w, pix=PIX_SCAN):
    return np.round(np.asarray(w, float) / pix) * pix


# --------------------------------------------------------------------------- #
@dataclass
class TwinConfig:
    orientation: str = "vertical"
    n_lines: int = 200
    n_rows_per_line: int = 1
    use_geometry: bool = False
    w_s_mm: float = 21.0
    h_s_mm: float = 17.0
    r_scan_dpi: float = 4800.0
    t_res: float = T_RESIST
    kappa: float = KAPPA
    sigma_exp: float = SIGMA_EXP
    ell_um: Optional[float] = None
    apply_scan: bool = True
    enforce_domain: bool = True
    bias_at_printed_width: bool = False
    seed: int = 0

    @property
    def rho(self):
        if not self.ell_um or self.ell_um <= 0:
            return 0.0
        return math.exp(-PIX_SCAN / self.ell_um)

    def shape(self, w_d):
        if self.use_geometry:
            return n_rows(w_d, self.w_s_mm, self.h_s_mm, self.r_scan_dpi)
        return self.n_lines, self.n_rows_per_line


def _one_image(w_d, cfg, rng, nl, nr, w_design=None, residual_frac=0.0):
    w_geom = w_d if w_design is None else w_design
    w_ref = w_geom if cfg.bias_at_printed_width else w_d
    r = rasterize(w_geom, nl)
    var_raster = float(r.var(ddof=1)) if nl > 1 else 0.0
    mean_target = w_geom + toner_bias(w_ref, cfg.orientation)
    mean_target += 2.0 * cfg.kappa * cfg.t_res
    if residual_frac and w_design is not None:
        mean_target += residual_frac * (w_d - w_design)
    w = (mean_target - w_geom + r)[:, None] + np.zeros((1, nr))
    xi = math.sqrt(max(cfg.sigma_exp ** 2 - var_raster, 0.0) / 2.0)
    if cfg.rho > 0.0:
        w = (w + correlated_rows(w.shape, xi, cfg.rho, rng)
               - correlated_rows(w.shape, xi, cfg.rho, rng))
    else:
        w = edge_roughness(w, xi, rng)
    return scan_quantize(w) if cfg.apply_scan else w


def measure_structured(w_d, cfg: TwinConfig = TwinConfig()):
    if cfg.enforce_domain:
        in_domain(w_d, cfg.orientation)
    nl, nr = cfg.shape(w_d)
    return _one_image(w_d, cfg, np.random.default_rng(cfg.seed), nl, nr)


def measure(w_d, cfg: TwinConfig = TwinConfig(), flat=True):
    w = measure_structured(w_d, cfg)
    return w.ravel() if flat else w


def compensate(w_d, cfg: TwinConfig = TwinConfig()):
    """Идеализированная компенсация c = -delta_exp. На сетке недостижима."""
    return -delta_exp(w_d, cfg.orientation, ripple=True)


def compensate_quantized(w_d, orientation="vertical", n_lines=None, span=4):
    """Компенсация на квантованной сетке: перебор числа пикселов.

    Самосогласованное уравнение w_design = w_d - smooth - raster_bias(w_design)
    имеет разрывную правую часть (пила со скачками ±PIX), поэтому простая
    итерация осциллирует. Достижимые средние лежат на решётке npx·PIX + smooth,
    и остаток не может быть меньше ~полпиксела.
    """
    nl = n_rows(w_d)[0] if n_lines is None else n_lines
    smooth = toner_bias(w_d, orientation) + 2.0 * KAPPA * T_RESIST
    n0 = int(round(w_d / PIX_PRINT))
    best = None
    for npx in range(max(1, n0 - span), n0 + span + 1):
        w_design = npx * PIX_PRINT
        mean = float(rasterize(w_design, nl).mean()) + smooth
        err = abs(mean - w_d)
        if best is None or err < best["abs_err"]:
            best = dict(npx=npx, w_design=w_design, mean=mean, abs_err=err,
                        c=w_design - w_d, residual=mean - w_d,
                        half_pixel=PIX_PRINT / 2.0, n_lines=nl)
    return best


def measure_compensated(w_d, cfg: TwinConfig = TwinConfig(),
                        residual_frac=0.0, flat=True):
    if cfg.enforce_domain:
        in_domain(w_d, cfg.orientation)
    c = compensate(w_d, cfg)
    nl, nr = cfg.shape(w_d)
    rng = np.random.default_rng(cfg.seed + 1)
    w = _one_image(w_d, cfg, rng, nl, nr,
                   w_design=w_d + c, residual_frac=residual_frac)
    return w.ravel() if flat else w


def measure_panel(w_d, cfg: TwinConfig = TwinConfig(), n_masks=3, n_blanks=3):
    if cfg.enforce_domain:
        in_domain(w_d, cfg.orientation)
    nl, nr = cfg.shape(w_d)
    out = np.empty((n_masks * n_blanks, nl, nr))
    for s in range(n_masks * n_blanks):
        c = TwinConfig(**{**cfg.__dict__, "seed": cfg.seed + 1000 * s})
        out[s] = _one_image(w_d, c, np.random.default_rng(c.seed), nl, nr)
    return out


# --------------------------------------------------------------------------- #
def line_level_modes(panel, pix=PIX_PRINT):
    """Моды на уровне ПРОВОДНИКА: кластеризация по сетке растра.

    Округление средних до 0.1 мкм считало бы шум внутри кластера
    (σ/√n_rows ≈ 0.28 мкм) и давало ~37 «мод» вместо 2–3.
    """
    lm = np.asarray(panel, float).mean(axis=-1).ravel()
    labels = np.round(lm / pix).astype(np.int64)
    uniq = np.unique(labels)
    centers = np.array([lm[labels == L].mean() for L in uniq])
    order = np.argsort(centers)
    centers, uniq = centers[order], uniq[order]
    d = np.diff(centers)
    return dict(n_modes=int(uniq.size), centers=centers, grid_values=uniq * pix,
                spacing=float(np.median(d)) if d.size else 0.0,
                expected_spacing=pix,
                within_cluster_std=float(np.std(lm - labels * pix, ddof=1)),
                counts=np.array([int((labels == L).sum()) for L in uniq]))


def variance_components(panel):
    panel = np.asarray(panel, float)
    if panel.ndim != 3:
        raise ValueError("ожидается (n_samples, n_lines, n_rows)")
    n_s, n_l, n_r = panel.shape
    line_means = panel.mean(axis=2)
    sample_means = line_means.mean(axis=1)
    within = float(panel.var(axis=2, ddof=1).mean()) if n_r > 1 else 0.0
    bl_raw = float(line_means.var(axis=1, ddof=1).mean()) if n_l > 1 else 0.0
    between_line = max(bl_raw - within / max(n_r, 1), 0.0)
    bs_raw = float(sample_means.var(ddof=1)) if n_s > 1 else 0.0
    bs_corr = (between_line + within / max(n_r, 1)) / max(n_l, 1)
    between_sample = bs_raw - bs_corr
    return dict(within_line=within, between_line=between_line,
                between_sample_raw=bs_raw,
                between_sample=max(between_sample, 0.0),
                between_sample_detected=bool(between_sample > 0),
                between_sample_note=("не обнаруживается при данном числе образцов"
                                     if between_sample <= 0 else "обнаружена"),
                total=float(panel.var(ddof=1)),
                dominant=("between_line" if between_line > within else "within_line"))


def effective_n(panel):
    panel = np.asarray(panel, float)
    n_s, n_l, n_r = panel.shape
    n_naive = n_s * n_l * n_r
    se_naive = float(panel.std(ddof=1) / math.sqrt(n_naive))
    sm = panel.mean(axis=(1, 2))
    se_correct = float(sm.std(ddof=1) / math.sqrt(n_s)) if n_s > 1 else float("nan")
    return dict(n_naive=n_naive, n_effective=n_s,
                se_naive=se_naive, se_correct=se_correct,
                inflation=(se_correct / se_naive if se_naive > 0 else float("nan")))


def bootstrap_by_sample(panel, stat: Callable = np.mean, n_boot=2000,
                        alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n_s = panel.shape[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = stat(panel[rng.integers(0, n_s, n_s)].ravel())
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return dict(estimate=float(stat(panel.ravel())),
                ci_lo=float(lo), ci_hi=float(hi),
                n_boot=n_boot, alpha=alpha, unit="sample")


def p_empirical(w, w_d, k_min=0.2, k_max=0.2):
    w = np.asarray(w, float).ravel()
    return float(np.mean((w >= (1 - k_min) * w_d) & (w <= (1 + k_max) * w_d)))


# --------------------------------------------------------------------------- #
def delta_exp(w, orient="vertical", *args, **kw):
    """δ_exp = δ_pm + o_exp (Коробков, Барабанов 2025, стр. 30).

    δ_pm измерена на фотошаблоне и УЖЕ содержит растеризацию.
    Прежняя ветвь A добавляла raster_bias поверх — двойной счёт; отозвана.
    """
    from source_model import delta_pm, O_EXP
    alias = {"v": "vertical", "d": "diagonal", "h": "horizontal",
             "vert": "vertical", "diag": "diagonal", "horiz": "horizontal"}
    o = str(orient).lower()
    o = alias.get(o, o)
    if o not in ("vertical", "diagonal", "horizontal"):
        o = "vertical"
    if kw.get("ripple"):
        import warnings
        warnings.warn("ripple=True отозван: двойной счёт растеризации",
                      DeprecationWarning, stacklevel=2)
    return delta_pm(w, o) + O_EXP


def etch_undercut(ef=3.0, t_cu=T_CU):
    if ef <= 0:
        raise ValueError("EF > 0")
    u = t_cu / ef
    return u, 2.0 * u


def delta_final(w_d, orientation="vertical", ef=3.0, ripple=True):
    _, narrow = etch_undercut(ef)
    return delta_exp(w_d, orientation, ripple) - narrow


def _p_gauss(w, delta, sigma, k=0.2):
    Phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return Phi((k * w - delta) / sigma) - Phi((-k * w - delta) / sigma)


def min_width_robust(arg=None, *args, cls=3, target=0.97, mode="first",
                     sigma=None, o="vertical", **kw):
    """Совместимая обёртка над моделью первоисточника.

    Поддержаны оба стиля вызова:
      min_width_robust("vertical", cls=3)                 — новый
      min_width_robust(lambda w: ... , mode="last")       — прежний (L3.12)

    Ветвь A (пила поверх delta_pm) как УМОЛЧАНИЕ удалена: двойной счёт.
    Явная передача callable остаётся возможной — это демонстрация отозванной
    ветви, а не рабочая модель.
    """
    import numpy as np
    from source_model import min_width as _mw, SIGMA_EXP, TOL, _Phi

    sg = SIGMA_EXP if sigma is None else float(sigma)

    if callable(arg):
        k = TOL[cls]
        g = np.arange(80.0, 900.0, 0.25)
        d = np.array([float(arg(float(w))) for w in g])
        P = np.array([_Phi((k * w - dv) / sg) - _Phi((-k * w - dv) / sg)
                      for w, dv in zip(g, d)])
        ok = P >= target
        tr = np.flatnonzero(ok[1:] & ~ok[:-1]) + 1
        if tr.size == 0:
            return None
        return float(g[tr[0] if mode == "first" else tr[-1]])

    if isinstance(arg, str):
        o = arg
    return _mw(o=o, cls=cls, target=target, sigma=sg)


def sigma_decomposition(w_d, sigma_total=SIGMA_EXP):
    rs = raster_stats(w_d)
    var_edge = max(sigma_total ** 2 - rs["var"], 0.0)
    return dict(var_total=sigma_total ** 2, var_raster=rs["var"],
                var_within_line=var_edge,
                sigma_within_line=math.sqrt(var_edge),
                xi_edge=math.sqrt(var_edge / 2.0),
                raster_bias=rs["bias"], n_lines=rs["n_lines"])


def ell_bound(length_um=17000.0, n_rows_per_line=3213):
    n_eff = length_um / ELL_MIN
    return dict(ell_min_um=ELL_MIN, n_eff_per_line_max=n_eff,
                inflation_min=math.sqrt(n_rows_per_line / n_eff),
                basis="печать не размещает ребро точнее одного пиксела")


def ell_admissible(ell_um):
    if ell_um is None:
        return dict(admissible=False, ell_um=None,
                    reason="i.i.d. шум строк противоречит разрешению печати; "
                           f"ell >= {ELL_MIN:.2f} мкм")
    ok = ell_um >= ELL_MIN
    return dict(admissible=bool(ok), ell_um=ell_um,
                reason="ok" if ok else f"ell < {ELL_MIN:.2f} мкм")