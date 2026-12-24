"""
compact.py — компактная модель контура VT5 и её калибровка.

Ключевые методические пункты:
  * признаки СТАНДАРТИЗУЮТСЯ к [-1,1]. Без этого отсечение по lambda_1/lambda_i
    отсекает "маленькие по единицам" члены, а не коллинеарные (у Иванова
    признаки ограничены: bound IMAX / SLOPE / IMIN / FACTOR, Прил.3);
  * по протоколу Иванова (п.1.2.2) модель калибруется на подмножестве i и
    проверяется по ВСЕМ j, включая i. Значит e_ii — ОШИБКА ОБУЧЕНИЯ.
    Разделены train_mean (диагональ) и valid_mean (вне диагонали);
  * RRMS_pred усредняется по случайным разбиениям: на 4-5 фолдах df=3..4
    и одиночная оценка сама шумна;
  * make_vt5_data(misspec>0) добавляет член ВНЕ линейной оболочки базиса.
    Без него модель точна по построению, компромисса смещение/дисперсия нет,
    и внутренний минимум RRMS_pred не может возникнуть — это объясняет,
    почему синтетика не воспроизводит рис.1.14 Иванова.
"""
from __future__ import annotations

import numpy as np

__all__ = ["vt5_features", "vt5_features_scaled", "fit_vt5", "rrms_pred",
           "rrms_pred_repeated", "make_vt5_data", "IVANOV_BOUNDS",
           "IVANOV_A", "select_by_kmeans"]

# Границы признаков из конфигурационного файла Иванова (Прил.3)
IVANOV_BOUNDS = dict(IMAX=(0.516981, 0.885061),
                     IMIN=(0.0125191, 0.33494),
                     SLOPE=(2.60955, 5.68673),
                     FACTOR=(-3.61044, 4.02615))

# Коэффициенты из табл.15, переставленные в порядок vt5_features
IVANOV_A = np.array([
    0.508245,      # const
    -0.0978258,    # IMAX
    0.124958,      # IMIN
    0.046329,      # SLOPE
    0.00152032,    # FACTOR
    -0.118414,     # IMAX^2
    0.0985023,     # IMIN^2
    0.000987581,   # SLOPE^2
    -0.0171112,    # FACTOR^2
    -0.0712726,    # IMAX*IMIN
    0.046749,      # IMAX*SLOPE
    0.00238269,    # IMAX*FACTOR
    -0.0254777,    # IMIN*SLOPE
    -0.00156329,   # IMIN*FACTOR
    -0.0182512,    # SLOPE*FACTOR
])


def vt5_features(Imax, Imin, Slope, Factor):
    """15 членов полинома VT5 (Иванов, ф-ла 3.3). Столбец 0 — свободный член."""
    Imax, Imin, Slope, Factor = (np.asarray(v, float)
                                 for v in (Imax, Imin, Slope, Factor))
    one = np.ones_like(Imax)
    return np.column_stack([
        one, Imax, Imin, Slope, Factor,
        Imax ** 2, Imin ** 2, Slope ** 2, Factor ** 2,
        Imax * Imin, Imax * Slope, Imax * Factor,
        Imin * Slope, Imin * Factor, Slope * Factor])


def vt5_features_scaled(Imax, Imin, Slope, Factor, bounds=None):
    """Приведение признаков к [-1,1] по наблюдаемым или заданным границам.

    bounds = (lo, hi) — векторы длины 15. Свободный член не масштабируется.
    Возвращает (Qs, (lo, hi)); границы нужны для применения к новым данным.
    """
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
    """Синтетика VT5 в границах Иванова.

    misspec > 0 добавляет член sin(3*Imax)*Slope^2, НЕ лежащий в линейной
    оболочке базиса. Это создаёт смещение модели и компромисс
    смещение/дисперсия — необходимое условие внутреннего минимума RRMS_pred.

    Возвращает (Q, T). Данные синтезированы, эталоном Иванова не являются.
    """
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
    """МНК с отсечением по lambda_1/lambda_i <= 1/K (условие 1.30)."""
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

    e_ij — СКО на подмножестве j модели, откалиброванной на подмножестве i.
    ДИАГОНАЛЬ e_ii — ОБУЧЕНИЕ. Валидация — вне диагонали.
    RRMS_pred измеряет СТАБИЛЬНОСТЬ, не точность.
    """
    l = len(folds)
    e = np.zeros((l, l))
    for i, tr in enumerate(folds):
        b, _ = fit_vt5(Q[tr], T[tr], K)
        for j, te in enumerate(folds):
            e[i, j] = np.sqrt(np.mean((Q[te] @ b - T[te]) ** 2))
    s = sum((e[j, j] - e[i, j]) ** 2
            for i in range(l) for j in range(l) if i != j)
    return float(np.sqrt(s / max(l - 1, 1))), e


def rrms_pred_repeated(Q, T, K=1e-4, n_folds=5, n_rep=5, seed=0):
    """Усреднение по случайным разбиениям + РАЗДЕЛЕНИЕ train/valid."""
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
                n_kept=int(np.mean(kept)), n_folds=n_folds, n_rep=n_rep,
                note="train = diag(e); valid = off-diagonal")


def select_by_kmeans(feats, n_target=320, seed=0):
    """Отбор калибровочных структур: k-средних, по центроиду на кластер."""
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


if __name__ == "__main__":
    print("Самопроверка compact.py")
    rng = np.random.default_rng(0)
    Qs, _ = vt5_features_scaled(*[rng.uniform(0.2, 0.8, 300) for _ in range(4)])
    a = rng.normal(0, 0.05, Qs.shape[1])
    b, info = fit_vt5(Qs, Qs @ a, K=1e-8)
    e = float(np.linalg.norm(b - a))
    print(f"  восстановление без шума: ||Δa|| = {e:.3e}")
    assert e < 1e-6

    for ms in (0.0, 0.3):
        Q, T = make_vt5_data(n=261, noise=1.0, misspec=ms, seed=0)
        print(f"  misspec={ms}:")
        for K in (1e-4, 1e-3, 1e-2, 1e-1):
            r = rrms_pred_repeated(Q, T, K=K, n_folds=5, n_rep=5, seed=0)
            print(f"    K={K:.0e} членов {r['n_kept']:2d} "
                  f"train={r['train_mean']:.4f} valid={r['valid_mean']:.4f} "
                  f"RRMS={r['rrms_mean']:.4f}±{r['rrms_std']:.4f}")
            assert r["train_mean"] < r["valid_mean"]
    print("OK")