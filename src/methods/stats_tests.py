"""
stats_tests.py — тесты значимости вместо индикаторов + оценщик длины
корреляции и бутстрэп для зависимых данных.

F-тест кривизны: для плана 2^(4-1) с I=x2x3x4 три свободных парных
взаимодействия (x1x2, x1x3, x1x4) не смешаны с главными эффектами и дают
оценку ошибки с 3 df. Тест возможен БЕЗ реплик в центре.

Лиллиефорс вместо некалиброванного KS: при оценённых по выборке mean/std
статистика KS занижена, критические значения 0.805/0.886/1.031 для
alpha=0.10/0.05/0.01 (асимптотика D*sqrt(n)).

ДОБАВЛЕНО (E-09): вариограмма, оценщик длины корреляции ell по модели
gamma(h)=sigma^2*(1-exp(-h/ell)) (экспоненциальная АКФ, rho(ell)=1/e),
и block-of-blocks bootstrap для зависимых данных. На агрегатах ell не
идентифицируема — оценщик возвращает identifiable=False; нижняя граница
ell >= PIX_PRINT выводится из разрешения печати (см. stand.ell_bound).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from src.methods.doe import free_interaction_pairs

__all__ = ["curvature_f_test", "published_inside_ci", "truncation_regression",
           "mannwhitney", "normality_report", "lilliefors_stat",
           "variogram", "fit_correlation_length", "block_bootstrap",
           "LILLIEFORS_CRIT"]

LILLIEFORS_CRIT = {0.10: 0.805, 0.05: 0.886, 0.01: 1.031}


def curvature_f_test(X, y, y_center, n_center=1, alpha=0.05, pairs=None):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n_f = len(y)
    if pairs is None:
        pairs = free_interaction_pairs(X)
    if not pairs:
        raise ValueError("нет свободных 2fi -> нужны реплики в центре")
    C = np.column_stack([X[:, i] * X[:, j] for i, j in pairs])
    if not np.allclose(X.T @ C, 0, atol=1e-9):
        raise ValueError("2fi смешаны с главными эффектами")
    b0 = float(y.mean()); b = X.T @ y / n_f
    c = C.T @ y / n_f
    ss_err = n_f * float(c @ c)
    df_err = len(pairs)
    ms_err = ss_err / df_err
    diff = b0 - float(np.mean(y_center))
    ss_curv = diff ** 2 / (1.0 / n_f + 1.0 / n_center)
    F = ss_curv / ms_err
    p = float(stats.f.sf(F, 1, df_err))
    se = float(math.sqrt(ms_err / n_f))
    tc = float(stats.t.ppf(1 - alpha / 2, df_err))
    ss_tot = float(((y - b0) ** 2).sum())
    ss_main = n_f * float(b @ b)
    return dict(b0=b0, b=b, se_b=se, ci_lo=b - tc * se, ci_hi=b + tc * se,
                curvature=diff, F=float(F), p=p, df=(1, df_err),
                ms_err=ms_err, coefs_2fi=c, pairs=pairs,
                ss_total=ss_tot, ss_main=ss_main, ss_2fi=ss_err,
                decomposition_ok=bool(abs(ss_tot - ss_main - ss_err) < 1e-6),
                significant=bool(p < alpha))


def published_inside_ci(res, published: dict, rounding: float = 0.05) -> dict:
    """Расхождение значимо только при непересечении ДИ и интервала округления.
    Опубликованные коэффициенты округлены до 0.1: истинное значение в ±rounding."""
    out = {}
    for key, val in published.items():
        i = int(key[1:]) - 1
        lo, hi = float(res["ci_lo"][i]), float(res["ci_hi"][i])
        inside = bool(lo - rounding <= val <= hi + rounding)
        out[key] = dict(ours=float(res["b"][i]), published=val,
                        ci=(lo, hi), ci_expanded=(lo - rounding, hi + rounding),
                        inside_ci=inside, discrepancy_significant=not inside)
    return out


def truncation_regression(deficit, rel_err):
    d = np.asarray(deficit, float); e = np.asarray(rel_err, float)
    r = stats.linregress(d, e)
    return dict(slope=float(r.slope), intercept=float(r.intercept),
                r2=float(r.rvalue ** 2), p=float(r.pvalue),
                se_slope=float(r.stderr), n=len(d), df=len(d) - 2,
                slope_significant=bool(r.pvalue < 0.05),
                adequate_df=bool(len(d) - 2 >= 8))


def mannwhitney(a, b, alternative="less"):
    u, p = stats.mannwhitneyu(a, b, alternative=alternative)
    return dict(U=float(u), p=float(p), alternative=alternative,
                median_a=float(np.median(a)), median_b=float(np.median(b)),
                significant=bool(p < 0.05),
                p_min=float(1.0 / math.comb(len(a) + len(b), len(a))))


def lilliefors_stat(x):
    x = np.asarray(x, float)
    n = x.size
    z = np.sort((x - x.mean()) / x.std(ddof=1))
    cdf = stats.norm.cdf(z)
    i = np.arange(1, n + 1)
    D = max(np.max(i / n - cdf), np.max(cdf - (i - 1) / n))
    return float(D * math.sqrt(n))


def normality_report(x, n_sub=1000, n_rep=200, alpha=0.01, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    n = min(n_sub, x.size)
    if n < 8:
        raise ValueError("подвыборка слишком мала")
    crit = LILLIEFORS_CRIT.get(alpha, LILLIEFORS_CRIT[0.01])
    ks = dag = lil = 0
    for _ in range(n_rep):
        s = rng.choice(x, size=n, replace=False)
        if s.std(ddof=1) <= 0:
            continue
        z = (s - s.mean()) / s.std(ddof=1)
        ks += stats.kstest(z, "norm").pvalue > alpha
        dag += stats.normaltest(s).pvalue > alpha
        lil += lilliefors_stat(s) < crit
    return dict(ks_pass_frac=ks / n_rep, dag_pass_frac=dag / n_rep,
                lilliefors_pass_frac=lil / n_rep,
                n_sub=n, n_rep=n_rep, alpha=alpha,
                note="KS с оценёнными параметрами не калиброван; "
                     "корректная доля — lilliefors_pass_frac")


# --------------------------------------------------------------------------- #
#  E-09: длина корреляции вдоль проводника
# --------------------------------------------------------------------------- #
def variogram(w, max_lag=None):
    """gamma(h) = 0.5*E[(w(x+h)-w(x))^2] по строкам одного проводника."""
    w = np.asarray(w, float)
    w = w - w.mean()
    n = len(w)
    if n < 8:
        raise ValueError("профиль слишком короток для вариограммы")
    max_lag = min(n // 4, 512) if max_lag is None else min(int(max_lag), n - 1)
    h = np.arange(1, max_lag + 1)
    g = np.array([0.5 * np.mean((w[lag:] - w[:-lag]) ** 2) for lag in h])
    return h, g


def fit_correlation_length(w, scan_step_um=25400.0 / 4800.0,
                           ell_min_um=25400.0 / 1200.0):
    """Оценка ell по gamma(h)=s2*(1-exp(-h/ell)); rho(ell)=1/e.

    Требует ПРОФИЛЯ вдоль проводника. На агрегатах (среднее/СКО поперёк)
    ell не идентифицируема -> identifiable=False. additionally проверяется
    физическая допустимость ell >= ell_min_um (разрешение печати).
    """
    from scipy.optimize import curve_fit
    h, g = variogram(w)
    x = h * float(scan_step_um)
    f = lambda xx, s2, ell: s2 * (1.0 - np.exp(-xx / ell))
    p0 = [max(float(g[-1]), 1e-9), max(float(x[-1]) / 10.0, scan_step_um)]
    try:
        p, cov = curve_fit(f, x, g, p0=p0, maxfev=40000,
                           bounds=([0.0, scan_step_um / 10.0],
                                   [np.inf, float(x[-1]) * 10.0]))
        s2, ell = float(p[0]), float(p[1])
        se = float(np.sqrt(np.diag(cov))[1]) if np.all(np.isfinite(cov)) else float("nan")
        return dict(ell_um=ell, ell_se_um=se, sigma=math.sqrt(max(s2, 0.0)),
                    identifiable=bool(ell < float(x[-1])),
                    admissible=bool(ell >= ell_min_um),
                    ell_min_um=float(ell_min_um),
                    n_lags=int(len(h)),
                    note="ell >= PIX_PRINT по физике печати; "
                         "identifiable=False означает выход за диапазон лагов")
    except Exception as e:
        return dict(ell_um=None, ell_se_um=None, sigma=None,
                    identifiable=False, admissible=False,
                    ell_min_um=float(ell_min_um), error=str(e))


def block_bootstrap(panel, n_boot=400, alpha=0.05, stat=np.mean, seed=0,
                    block=None, ell_um=None, scan_step_um=None):
    """Block-of-blocks бутстрэп панели (n_samples, n_lines, n_pixels).

    Два уровня ресемплирования:
      1) образцы — с возвращением (межобразцовая дисперсия);
      2) внутри каждого проводника — конкатенация nb случайно расположенных
         блоков длины block (внутрипроводниковая зависимость).

    ИСПРАВЛЕНО (TypeError): прежняя версия итерировала `for st in starts.T`,
    где st — вектор из n_lines стартов, и использовала его как границу среза.
    Старт свой для каждого проводника → take_along_axis, а не срез.

    ИСПРАВЛЕНО (длина блока): block >= ceil(ell/scan_step). При ell=100 мкм
    и шаге 5.29 мкм это >= 19 пикселов; block=4 занижает ДИ примерно в 5 раз.
    """
    P = np.asarray(panel, dtype=float)
    if P.ndim != 3:
        raise ValueError("panel должна иметь форму (n_samples, n_lines, n_pixels)")
    ns, nl, nr = P.shape
    rng = np.random.default_rng(seed)

    required = None
    if ell_um is not None and scan_step_um:
        required = int(math.ceil(float(ell_um) / float(scan_step_um)))
    if block is None:
        block = required if required else max(2, int(round(nr ** (1.0 / 3.0))))
    block = int(block)
    if not (1 <= block <= nr):
        raise ValueError(f"block={block} вне [1, {nr}]")

    nb = int(math.ceil(nr / block))
    offs = np.arange(block)
    estimate = float(stat(P))
    vals = np.empty(int(n_boot), dtype=float)

    for b in range(int(n_boot)):
        s_idx = rng.integers(0, ns, size=ns)
        Q = P[s_idx]                                   # (ns, nl, nr)
        starts = rng.integers(0, nr - block + 1, size=(nl, nb))
        idx = (starts[:, :, None] + offs[None, None, :]).reshape(nl, nb * block)
        idx = idx[:, :nr]                              # (nl, nr)
        sel = np.take_along_axis(
            Q, np.broadcast_to(idx[None, :, :], (ns, nl, idx.shape[1])), axis=2)
        vals[b] = float(stat(sel))

    lo, hi = np.quantile(vals, [alpha / 2.0, 1.0 - alpha / 2.0])
    return dict(estimate=estimate, ci_lo=float(lo), ci_hi=float(hi),
                block=block, nb=nb, n_boot=int(n_boot), alpha=alpha,
                se=float(vals.std(ddof=1)),
                block_required=required,
                block_adequate=(required is None or block >= required))