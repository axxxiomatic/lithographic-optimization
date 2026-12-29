"""
compact.py — компактная модель контура VT5 и её калибровка.

Ключевые методические пункты:
  * признаки СТАНДАРТИЗУЮТСЯ к [-1,1] (bound IMAX/SLOPE/IMIN/FACTOR, Прил.3);
  * по протоколу Иванова (п.1.2.2) модель калибруется на подмножестве i и
    проверяется по ВСЕМ j, включая i -> e_ii есть ОШИБКА ОБУЧЕНИЯ;
  * RRMS_pred измеряет СТАБИЛЬНОСТЬ, valid — точность; нужны обе.

ИСПРАВЛЕНО (E-13): n_rep по умолчанию 20 вместо 5; возвращаются ПАРНЫЕ
повторы (одинаковые разбиения для всех K при фиксированном seed), что
позволяет сравнивать K парным тестом вместо несвязанных SE.
"""
from __future__ import annotations

import numpy as np

__all__ = ["vt5_features", "vt5_features_scaled", "fit_vt5", "rrms_pred",
           "rrms_pred_repeated", "make_vt5_data", "paired_delta",
           "IVANOV_BOUNDS", "IVANOV_A", "select_by_kmeans"]

IVANOV_BOUNDS = dict(IMAX=(0.516981, 0.885061),
                     IMIN=(0.0125191, 0.33494),
                     SLOPE=(2.60955, 5.68673),
                     FACTOR=(-3.61044, 4.02615))

IVANOV_A = np.array([
    0.508245, -0.0978258, 0.124958, 0.046329, 0.00152032,
    -0.118414, 0.0985023, 0.000987581, -0.0171112,
    -0.0712726, 0.046749, 0.00238269,
    -0.0254777, -0.00156329, -0.0182512,
])


def vt5_features(Imax, Imin, Slope, Factor):
    Imax, Imin, Slope, Factor = (np.asarray(v, float)
                                 for v in (Imax, Imin, Slope, Factor))
    one = np.ones_like(Imax)
    return np.column_stack([
        one, Imax, Imin, Slope, Factor,
        Imax ** 2, Imin ** 2, Slope ** 2, Factor ** 2,
        Imax * Imin, Imax * Slope, Imax * Factor,
        Imin * Slope, Imin * Factor, Slope * Factor])


def vt5_features_scaled(Imax, Imin, Slope, Factor, bounds=None):
    Q = vt5_features(Imax, Imin, Slope, Factor)
    if bounds is None:
        lo, hi = Q.min(axis=0), Q.max(axis=0)
    else:
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    Qs = 2.0 * (Q - lo) / span - 1.0
    Qs[:, 0] = 1.0
    return Qs, (lo, hi)


def make_vt5_data(n=261, noise=1.0, misspec=0.0, seed=0, scaled=True):
    """Синтетика в границах Иванова. misspec>0 добавляет член ВНЕ оболочки
    базиса — создаёт неадекватность модели, необходимую для того, чтобы
    критерий стабильности RRMS_pred нашёл оптимум по точности."""
    rng = np.random.default_rng(seed)
    draw = lambda k: rng.uniform(*IVANOV_BOUNDS[k], n)
    Imax, Imin, Slope, Factor = draw("IMAX"), draw("IMIN"), draw("SLOPE"), draw("FACTOR")
    Qraw = vt5_features(Imax, Imin, Slope, Factor)
    Q = vt5_features_scaled(Imax, Imin, Slope, Factor)[0] if scaled else Qraw
    T = Qraw @ IVANOV_A + rng.normal(0.0, noise, n)
    if misspec:
        T = T + float(misspec) * np.sin(3.0 * Imax) * Slope ** 2
    return Q, T


def fit_vt5(Q, T, K=1e-4, w=None):
    Q, T = np.asarray(Q, float), np.asarray(T, float)
    W = np.eye(len(T)) if w is None else np.diag(w)
    Qn = Q.T @ W @ Q
    rhs = Q.T @ W @ T
    lam, V = np.linalg.eigh(Qn)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    keep = (lam[0] / np.maximum(lam, 1e-30) <= 1.0 / K) & (lam > 0)
    b = np.zeros(Q.shape[1])
    for i in np.flatnonzero(keep):
        b += (V[:, i] @ rhs) / lam[i] * V[:, i]
    return b, dict(n_kept=int(keep.sum()),
                   lambda_min=float(lam[keep][-1]) if keep.any() else float("nan"),
                   cond=float(lam[0] / lam[keep][-1]) if keep.any() else float("inf"))


def rrms_pred(Q, T, folds, K=1e-4):
    """RRMS_pred = sqrt( sum_{i!=j} (e_jj - e_ij)^2 / (l-1) ), ф-ла 1.31.
    ДИАГОНАЛЬ e_ii — ОБУЧЕНИЕ; валидация — вне диагонали."""
    l = len(folds)
    e = np.zeros((l, l))
    for i, tr in enumerate(folds):
        b, _ = fit_vt5(Q[tr], T[tr], K)
        for j, te in enumerate(folds):
            e[i, j] = np.sqrt(np.mean((Q[te] @ b - T[te]) ** 2))
    s = sum((e[j, j] - e[i, j]) ** 2
            for i in range(l) for j in range(l) if i != j)
    return float(np.sqrt(s / max(l - 1, 1))), e


def rrms_pred_repeated(Q, T, K=1e-4, n_folds=5, n_rep=20, seed=0):
    """Парные повторы: при фиксированном seed разбиения одинаковы для всех K,
    поэтому сравнение K корректно делать парным тестом (paired_delta)."""
    rng = np.random.default_rng(seed)
    n = len(T)
    off = ~np.eye(n_folds, dtype=bool)
    rp, tr_l, va_l, kept = [], [], [], []
    for _ in range(n_rep):
        perm = rng.permutation(n)
        folds = [perm[i::n_folds] for i in range(n_folds)]
        r, e = rrms_pred(Q, T, folds, K)
        rp.append(r)
        tr_l.append(float(np.mean(np.diag(e))))
        va_l.append(float(np.mean(e[off])))
        kept.append(fit_vt5(Q, T, K)[1]["n_kept"])
    return dict(rrms_mean=float(np.mean(rp)), rrms_std=float(np.std(rp, ddof=1)),
                train_mean=float(np.mean(tr_l)), train_std=float(np.std(tr_l, ddof=1)),
                valid_mean=float(np.mean(va_l)), valid_std=float(np.std(va_l, ddof=1)),
                rrms_reps=np.asarray(rp), valid_reps=np.asarray(va_l),
                train_reps=np.asarray(tr_l),
                n_kept=int(np.mean(kept)), n_folds=n_folds, n_rep=n_rep,
                note="train = diag(e); valid = off-diagonal; повторы парные по K")


def paired_delta(a, b):
    """Парная разница a-b по одинаковым разбиениям: mean, SE, t-подобная
    статистика. Используется для сравнения двух K на одних фолдах."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("повторы должны быть парными (одинаковой длины)")
    d = a - b
    n = len(d)
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return dict(delta=float(np.mean(d)), se=se,
                t_like=float(np.mean(d) / se) if se and se > 0 else float("inf"),
                n=n, sharp=bool(se > 0 and abs(np.mean(d)) > 2 * se))


def select_by_kmeans(feats, n_target=320, seed=0):
    from sklearn.cluster import KMeans
    feats = np.asarray(feats, float)
    Z = (feats - feats.mean(0)) / feats.std(0).clip(1e-9)
    km = KMeans(n_clusters=n_target, random_state=seed, n_init=10).fit(Z)
    idx = []
    for c in range(n_target):
        m = np.flatnonzero(km.labels_ == c)
        if m.size:
            d = np.linalg.norm(Z[m] - km.cluster_centers_[c], axis=1)
            idx.append(int(m[d.argmin()]))
    return np.array(sorted(idx))

def pairwise_sharpness(reps_by_k, alpha=0.05):
    """Все пары K: paired_delta + p (t, df=n-1) + поправка Холма по всем парам."""
    from scipy import stats as _st
    ks = sorted(reps_by_k, key=float)
    out, ps = {}, {}
    for ii, a in enumerate(ks):
        for b in ks[ii + 1:]:
            d = paired_delta(reps_by_k[a], reps_by_k[b])
            n = d["n"]
            p = (float(2 * _st.t.sf(abs(d["t_like"]), df=n - 1))
                 if n > 1 and np.isfinite(d["t_like"]) else float("nan"))
            key = f"{float(a):.0e}_vs_{float(b):.0e}"
            out[key] = dict(delta=d["delta"], se=d["se"],
                            t_like=d["t_like"], p=p)
            ps[key] = p
    items = sorted(ps.items(),
                   key=lambda kv: kv[1] if kv[1] == kv[1] else 1.0)
    m, adj, running = len(items), {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p) if p == p else 1.0)
        adj[k] = running
    for k in out:
        out[k]["p_holm"] = adj[k]
        out[k]["significant_holm"] = bool(adj[k] < alpha)
    return out
