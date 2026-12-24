import math
import numpy as np

def p_gaussian(w_d, delta, xi, k_min=0.2, k_max=0.2):
    """P = Ф((k_max*w_d - delta)/(sqrt2*xi)) - Ф((-k_min*w_d - delta)/(sqrt2*xi))."""
    s = math.sqrt(2.0) * xi
    Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return Phi((k_max * w_d - delta) / s) - Phi((-k_min * w_d - delta) / s)


def p_mixture(w_d, delta, xi, weights, means):
    """Смесевое обобщение: снимает гауссово допущение при бимодальности
    (растеризация ФШ, пик 21 мкм при 1200 dpi)."""

    return float(sum(w * p_gaussian(w_d, delta + m, xi) for w, m in zip(weights, means)))


def compensate(w_d, delta_fn):
    """c(w_d) = -delta_exp(w_d): компенсация систематической составляющей."""
    return -delta_fn(w_d)


def min_width(w_grid, delta_fn, xi, p_target=0.97, **kw):
    for w in w_grid:
        if p_gaussian(w, delta_fn(w), xi, **kw) >= p_target:
            return float(w)

    return None


def p_fail_importance(
        mu, sigma, thr,
        n=200_000, shift=3.0, seed=0):
    """Оценка вероятности редкого отказа (мост/разрыв) методом важной выборки."""

    rng = np.random.default_rng(seed)
    z = rng.normal(mu + shift * sigma, sigma, n)
    ind = (z > thr).astype(float)
    w = np.exp(-shift * (z - mu) / sigma + shift ** 2 / 2)
    est = float(np.mean(ind * w))
    se = float(np.std(ind * w) / math.sqrt(n))

    return est, se
