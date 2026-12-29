"""
optimize.py — NSGA-II и недоминируемая сортировка.

ВАЖНО О ПРОИЗВОДИТЕЛЬНОСТИ:
наивная реализация сортировки на Python-циклах имеет O(M*N^2) итераций
с numpy-вызовами внутри. При N=7200 это ~52 млн итераций (десятки минут).
Здесь попарные сравнения векторизованы по блокам строк, размер временных
булевых массивов ограничен _BLOCK_ELEMS.

Для больших выборок, где нужен ТОЛЬКО первый фронт, используйте
pareto_front_indices() — она не строит списки доминирования
(при N=7200 они содержали бы ~13 млн элементов).
"""
from __future__ import annotations

import numpy as np

__all__ = ["fast_nondominated_sort", "pareto_front_indices", "crowding", "nsga2"]

_BLOCK_ELEMS = 4_000_000     # ~4 МБ на временный булев массив


def _dominance_blocks(F: np.ndarray, block_elems: int = _BLOCK_ELEMS):
    """Генерирует (start, stop, D), где D[i, j] = True, если F[start+i] доминирует F[j].
   Dominance: все <= и хотя бы одно <. Память O(rows * n)."""
    n, m = F.shape
    rows = max(1, int(block_elems // max(n * m, 1)))
    for s in range(0, n, rows):
        e = min(s + rows, n)
        A = F[s:e, None, :]          # (rows, 1, m)
        B = F[None, :, :]            # (1, n, m)
        yield s, e, (np.all(A <= B, axis=2) & np.any(A < B, axis=2))


def pareto_front_indices(F) -> np.ndarray:
    """Индексы первого фронта. Без списков доминирования -> пригодно для N ~ 1e4."""
    F = np.asarray(F, dtype=float)
    if F.ndim != 2:
        raise ValueError("F должна иметь форму (n, m)")
    cnt = np.zeros(len(F), dtype=np.int64)
    for _, _, D in _dominance_blocks(F):
        cnt += D.sum(axis=0, dtype=np.int64)
    return np.flatnonzero(cnt == 0)


def fast_nondominated_sort(F) -> list:
    """Все фронты. Строит списки доминирования -> только для умеренных N
    (в NSGA-II N = 2*n_pop ~ 120). Для больших выборок — pareto_front_indices."""
    F = np.asarray(F, dtype=float)
    if F.ndim != 2:
        raise ValueError("F должна иметь форму (n, m)")
    n = len(F)
    cnt = np.zeros(n, dtype=np.int64)
    S = [np.empty(0, dtype=int)] * n
    for s, e, D in _dominance_blocks(F):
        cnt += D.sum(axis=0, dtype=np.int64)
        for i in range(e - s):
            S[s + i] = np.flatnonzero(D[i])
    fronts = []
    cur = np.flatnonzero(cnt == 0)
    while cur.size:
        fronts.append(cur.tolist())
        nxt = []
        for p in cur:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(int(q))
        cur = np.asarray(nxt, dtype=int)
    return fronts


def crowding(F: np.ndarray, idx) -> np.ndarray:
    idx = np.asarray(idx, dtype=int)
    k = len(idx)
    d = np.zeros(k)
    if k <= 2:
        d[:] = np.inf
        return d
    for j in range(F.shape[1]):
        o = np.argsort(F[idx, j])
        d[o[0]] = d[o[-1]] = np.inf
        span = F[idx[o[-1]], j] - F[idx[o[0]], j]
        if span > 0:
            d[o[1:-1]] += (F[idx[o[2:]], j] - F[idx[o[:-2]], j]) / span
    return d


def nsga2(fitness, lo, hi, n_pop=60, n_gen=120, seed=0,
          eta_c=15.0, eta_m=20.0, verbose=False):
    """NSGA-II. Все цели минимизируются. Возвращает (X, F) первого фронта."""
    if n_pop % 2:
        raise ValueError("n_pop должно быть чётным (SBX работает парами)")
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    dim = len(lo)
    X = rng.uniform(lo, hi, (n_pop, dim))
    F = np.array([fitness(x) for x in X])

    for gen in range(n_gen):
        fronts = fast_nondominated_sort(F)
        rank = np.empty(n_pop, int)
        cd = np.zeros(n_pop)
        for r, fr in enumerate(fronts):
            rank[fr] = r
            cd[fr] = crowding(F, np.asarray(fr, dtype=int))

        a = rng.integers(0, n_pop, n_pop)
        b = rng.integers(0, n_pop, n_pop)
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (cd[a] > cd[b]))
        parents = X[np.where(better, a, b)]

        u = rng.random((n_pop // 2, dim))
        beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)),
                        (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
        p1, p2 = parents[0::2], parents[1::2]
        off = np.vstack([0.5 * ((1 + beta) * p1 + (1 - beta) * p2),
                         0.5 * ((1 - beta) * p1 + (1 + beta) * p2)])

        pm = 1.0 / dim
        mask = rng.random(off.shape) < pm
        u = rng.random(off.shape)
        delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1,
                         1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
        off = np.clip(off + mask * delta * (hi - lo), lo, hi)
        Fo = np.array([fitness(x) for x in off])

        Xa, Fa = np.vstack([X, off]), np.vstack([F, Fo])
        keep = []
        for fr in fast_nondominated_sort(Fa):
            if len(keep) + len(fr) <= n_pop:
                keep += fr
            else:
                d = crowding(Fa, np.asarray(fr, dtype=int))
                take = np.asarray(fr, dtype=int)[np.argsort(-d)[:n_pop - len(keep)]]
                keep += take.tolist()
                break
        X, F = Xa[keep], Fa[keep]
        if verbose and (gen + 1) % 40 == 0:
            print(f"    gen {gen+1}/{n_gen}, лучший f1={F[:,0].min():.4f}")

    fr = fast_nondominated_sort(F)[0]
    return X[fr], F[fr]