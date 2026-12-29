"""
doe.py — планирование факторного эксперимента и проверка адекватности.

Матрица KONSTANTINOV_X воспроизведена из табл. 2 источника (8 опытов, 4 столбца).
Это НЕ полный факторный план 2^4, а полуреплика 2^(4-1) с I = x2*x3*x4:
четвёртый столбец тождественно равен произведению x2*x3.
Следствие: b4 неотделим от взаимодействия x2*x3.
"""
from __future__ import annotations
import itertools
import numpy as np

__all__ = ["KONSTANTINOV_X", "Y1", "Y2", "Y3", "CENTER",
           "full_factorial", "fit_first_order", "curvature_test",
           "check_aliasing", "free_interaction_pairs"]

KONSTANTINOV_X = np.array([
    [+1, +1, +1, +1],
    [-1, +1, +1, +1],
    [+1, -1, +1, -1],
    [-1, -1, +1, -1],
    [+1, +1, -1, -1],
    [-1, +1, -1, -1],
    [+1, -1, -1, +1],
    [-1, -1, -1, +1],
], dtype=float)

Y1 = np.array([20, 26, 21, 25, 7, 9, 7, 12], float)      # St - Sf
Y2 = np.array([-2, 11, 7, 9, -4, 2, -4, 0.35])           # Sb - Sf
Y3 = np.array([2.8, 3.9, 4.2, 3.6, 5.5, 8.9, 5.2, 5.0])  # tgA
CENTER = {"y1": 7.0, "y2": 1.0, "y3": 9.5}


def full_factorial(k: int) -> np.ndarray:
    """Полный факторный план 2^k. Для k=4 даёт 16 строк — НЕ соответствует
    опубликованной матрице (8 строк). Оставлен для генерации новых планов."""
    return np.array(list(itertools.product([-1, 1], repeat=k)), dtype=float)


def fit_first_order(X: np.ndarray, y: np.ndarray):
    """b0 = mean(y), bi = sum(x_i*y)/N (ф-лы 2,3 источника)."""
    y = np.asarray(y, float)
    return float(y.mean()), X.T @ y / len(y)


def check_aliasing(X: np.ndarray, tol: float = 1e-9) -> str:
    """Полное сообщение о смешивании: все тройки, дающие I = xi*xj*xk."""
    k = X.shape[1]
    rel = [(i, j, l) for i in range(k) for j in range(i + 1, k)
           for l in range(j + 1, k)
           if np.allclose(X[:, i] * X[:, j], X[:, l], atol=tol)]
    if not rel:
        return "смешивания главных эффектов не обнаружено"
    lines = [f"полуреплика 2^({k}-1), разрешение III"]
    for i, j, l in rel:
        lines.append(f"  I = x{i+1}*x{j+1}*x{l+1}  =>  "
                     f"b{i+1} <-> x{j+1}x{l+1}, "
                     f"b{j+1} <-> x{i+1}x{l+1}, "
                     f"b{l+1} <-> x{i+1}x{j+1}")
    return "\n".join(lines)


def free_interaction_pairs(X: np.ndarray, tol: float = 1e-9) -> list:
    """Парные взаимодействия, НЕ смешанные с главными эффектами.
    Для плана 2^(4-1), I=x2x3x4: (0,1),(0,2),(0,3) -> x1x2, x1x3, x1x4.
    Их оценки дают MSE с df = число пар — основу для F-теста кривизны.
    """
    k = X.shape[1]
    cand = [(i, j) for i in range(k) for j in range(i + 1, k)
            if np.all(np.abs(X.T @ (X[:, i] * X[:, j])) < tol)]
    free = []
    for (i, j) in cand:
        c = X[:, i] * X[:, j]
        if all(abs(float(c @ (X[:, a] * X[:, b]))) < tol for a, b in free):
            free.append((i, j))
    return free


def curvature_test(X: np.ndarray, y: np.ndarray, y_center,
                   tau: float = 0.3) -> dict:
    """ИНДИКАТОР кривизны (не тест значимости).
    Для теста значимости используйте stats_tests.curvature_f_test.
    """
    y = np.asarray(y, float)
    b0, b = fit_first_order(X, y)
    curv = b0 - float(np.mean(y_center))
    ratio = abs(curv) / max(float(np.max(np.abs(b))), 1e-12)
    return dict(b0=b0, b=b, curvature=curv, ratio_to_max_effect=ratio,
                first_order_adequate=bool(ratio < tau))


if __name__ == "__main__":
    print(check_aliasing(KONSTANTINOV_X))
    print("свободные 2fi:", free_interaction_pairs(KONSTANTINOV_X))
    for name, y in [("y1", Y1), ("y2", Y2), ("y3", Y3)]:
        r = curvature_test(KONSTANTINOV_X, y, [CENTER[name]])
        print(f"{name}: b0={r['b0']:.4f} b={np.round(r['b'],4)} "
              f"кривизна={r['curvature']:+.4f} "
              f"отн={r['ratio_to_max_effect']:.3f} "
              f"адекватна={r['first_order_adequate']}")