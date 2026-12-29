"""NSGA-II: фронты, давленность, границы, детерминированность seed."""
import numpy as np
import pytest

from src.methods.optimize import (crowding, fast_nondominated_sort, nsga2,
                                  pareto_front_indices)


def test_pareto_front_simple():
    F = np.array([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0], [1.5, 1.5]])
    assert set(pareto_front_indices(F).tolist()) == {0, 1, 2}


def test_fronts_partition_all_points():
    rng = np.random.default_rng(0)
    F = rng.random((40, 3))
    fronts = fast_nondominated_sort(F)
    flat = [i for fr in fronts for i in fr]
    assert sorted(flat) == list(range(40))


def test_first_front_equals_pareto_front():
    rng = np.random.default_rng(1)
    F = rng.random((60, 2))
    assert set(fast_nondominated_sort(F)[0]) == \
        set(pareto_front_indices(F).tolist())


def test_crowding_endpoints_infinite():
    F = np.array([[0.0, 3.0], [1.0, 1.0], [3.0, 0.0]])
    d = crowding(F, np.array([0, 1, 2]))
    assert np.isinf(d[0]) and np.isinf(d[2])
    assert np.isfinite(d[1])


def test_nsga2_respects_bounds_and_improves():
    def fitness(x):
        return np.array([x[0] ** 2, (x[1] - 1.0) ** 2 + 0.1 * x[0]])
    X, F = nsga2(fitness, lo=np.array([-1.0, -1.0]),
                 hi=np.array([1.0, 2.0]), n_pop=20, n_gen=15, seed=0)
    assert X.shape[1] == 2 and len(X) == len(F) > 0
    assert (X >= -1.0).all() and (X[:, 0] <= 1.0).all()
    assert (X[:, 1] >= -1.0).all() and (X[:, 1] <= 2.0).all()
    assert F[:, 0].min() < 0.25


def test_nsga2_odd_population_rejected():
    with pytest.raises(ValueError):
        nsga2(lambda x: x, lo=np.zeros(2), hi=np.ones(2), n_pop=15, n_gen=1)


def test_nsga2_seed_reproducible():
    f = lambda x: np.array([x[0] ** 2, x[1] ** 2])
    X1, F1 = nsga2(f, np.array([-1., -1.]), np.array([1., 1.]),
                   n_pop=10, n_gen=5, seed=7)
    X2, F2 = nsga2(f, np.array([-1., -1.]), np.array([1., 1.]),
                   n_pop=10, n_gen=5, seed=7)
    assert np.allclose(np.sort(X1, axis=0), np.sort(X2, axis=0))
    assert np.allclose(np.sort(F1, axis=0), np.sort(F2, axis=0))