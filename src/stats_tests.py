"""
stats_tests.py — тесты значимости вместо индикаторов.

F-тест кривизны: для плана 2^(4-1) с I=x2x3x4 три свободных парных
взаимодействия (x1x2, x1x3, x1x4) не смешаны с главными эффектами и дают
оценку ошибки с 3 df. Тест возможен БЕЗ реплик в центре.
Допущение: 2fi пренебрежимы; при их наличии MSE завышена, тест консервативен.

ИСПРАВЛЕНО: KS с оценёнными по выборке mean/std не калиброван. Добавлен
критерий Лиллиефорса (асимптотическая аппроксимация D*sqrt(n) > 1.031
при alpha=0.01) — иначе доля НЕотвержений завышена.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from doe import free_interaction_pairs

__all__ = ["curvature_f_test", "published_inside_ci", "truncation_regression",
           "mannwhitney", "normality_report", "lilliefors_stat"]

# Асимптотические критические значения D*sqrt(n) для Лиллиефорса
LILLIEFORS_CRIT = {0.10: 0.805, 0.05: 0.886, 0.01: 1.031}


def curvature_f_test(X, y, y_center, n_center=1, alpha=0.05, pairs=None):
    """F = SS_curv / MS_2fi ~ F(1, df)."""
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


def published_inside_ci(res, published: dict) -> dict:
    out = {}
    for key, val in published.items():
        i = int(key[1:]) - 1
        inside = bool(res["ci_lo"][i] <= val <= res["ci_hi"][i])
        out[key] = dict(ours=float(res["b"][i]), published=val,
                        ci=(float(res["ci_lo"][i]), float(res["ci_hi"][i])),
                        inside_ci=inside, discrepancy_significant=not inside)
    return out


def truncation_regression(deficit, rel_err):
    """regression rel_err = slope*deficit. Требует >=10 точек (df>=8)."""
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
    """D*sqrt(n) для стандартизированной выборки."""
    x = np.asarray(x, float)
    n = x.size
    z = np.sort((x - x.mean()) / x.std(ddof=1))
    cdf = stats.norm.cdf(z)
    i = np.arange(1, n + 1)
    D = max(np.max(i / n - cdf), np.max(cdf - (i - 1) / n))
    return float(D * math.sqrt(n))


def normality_report(x, n_sub=1000, n_rep=200, alpha=0.01, seed=0):
    """Методика источника: подвыборки по 1000, KS и Д'Агостино.
    Дополнительно — Лиллиефорс (корректен при оценённых параметрах)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    n = min(n_sub, x.size)
    if n < 8:
        raise ValueError("подвыборка слишком мала")
    crit = LILLIEFORS_CRIT.get(alpha, LILLIEFORS_CRIT[0.01])
    ks = dag = lil = 0
    for _ in range(n_rep):
        s = rng.choice(x, size=n, replace=False)
        sd = s.std(ddof=1)
        if sd <= 0:
            continue
        z = (s - s.mean()) / sd
        ks += stats.kstest(z, "norm").pvalue > alpha
        dag += stats.normaltest(s).pvalue > alpha
        lil += lilliefors_stat(s) < crit
    return dict(ks_pass_frac=ks / n_rep, dag_pass_frac=dag / n_rep,
                lilliefors_pass_frac=lil / n_rep,
                n_sub=n, n_rep=n_rep, alpha=alpha,
                note="KS с оценёнными параметрами не калиброван; "
                     "корректная доля — lilliefors_pass_frac")