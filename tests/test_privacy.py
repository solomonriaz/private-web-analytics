import math

import numpy as np
import pytest

from src.heavy import pem
from src.oracles import fwht, grr, hrr, mix, olh, params, simulate, variance
from src.shuffle import analytic_gaussian_sigma, gaussian_delta, local_eps_for, max_local_eps, shuffled_eps

K = 64


def values(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    p = np.arange(1, K + 1) ** -1.1
    return rng.choice(K, n, p=p / p.sum())


@pytest.mark.parametrize("name", ["GRR", "OUE", "OLH", "HRR"])
def test_unbiased_and_variance_matches_closed_form(name):
    v = values()
    c = np.bincount(v, minlength=K)
    rng = np.random.default_rng(1)
    est = np.array([simulate(name, v, 2.0, K, rng) for _ in range(150)])
    theory = variance(name, 2.0, len(v), c)
    assert 0.9 < est.var(0, ddof=1).mean() / theory.mean() < 1.1
    z = (est.mean(0) - c) / np.sqrt(theory / 150)
    assert np.abs(z).max() < 4.5


def test_grr_report_probabilities_satisfy_ldp():
    """Exact check of the eps-LDP ratio from the report distribution."""
    eps, k = 1.5, 10
    p, q = params("GRR", eps, k)
    assert math.isclose(p / q, math.exp(eps))
    assert math.isclose(p + (k - 1) * q, 1.0)
    rng = np.random.default_rng(0)
    r = grr(np.zeros(200_000, dtype=np.int64), eps, k, rng)
    freq = np.bincount(r, minlength=k) / len(r)
    assert abs(freq[0] - p) < 0.005 and np.all(np.abs(freq[1:] - q) < 0.005)


def test_olh_and_hrr_flip_rates():
    eps = 1.0
    rng = np.random.default_rng(0)
    v = np.zeros(100_000, dtype=np.int64)
    seeds, y = olh(v, eps, rng)
    g = round(math.exp(eps)) + 1
    h = (mix(v, seeds) % np.uint64(g)).astype(np.int64)
    assert abs((y == h).mean() - math.exp(eps) / (math.exp(eps) + g - 1)) < 0.005
    j, b = hrr(np.full(100_000, 5), eps, 64, rng)
    truth = 1 - 2 * (np.bitwise_count((5 & j).astype(np.uint64)) & 1).astype(int)
    assert abs((b == truth).mean() - math.exp(eps) / (math.exp(eps) + 1)) < 0.005


def test_fwht_matches_matrix():
    from scipy.linalg import hadamard
    a = np.random.default_rng(0).normal(size=32)
    assert np.allclose(fwht(a), hadamard(32) @ a)


def test_shuffle_inversion():
    n, delta = 10**6, 1e-8
    e0 = local_eps_for(1.0, n, delta)
    assert e0 <= max_local_eps(n, delta)
    assert shuffled_eps(e0, n, delta) <= 1.0 + 1e-9
    assert shuffled_eps(e0 + 1e-3, n, delta) > 1.0
    assert e0 > 1.0  # shuffling allows a weaker local guarantee


def test_gaussian_calibration():
    s = analytic_gaussian_sigma(1.0, 1e-8)
    assert math.isclose(gaussian_delta(s, 1.0, math.sqrt(2)), 1e-8, rel_tol=1e-6)
    assert gaussian_delta(0.95 * s, 1.0, math.sqrt(2)) > 1e-8


def test_pem_finds_heavy_hitters_with_weak_privacy():
    rng = np.random.default_rng(0)
    urls = rng.choice(2**32, 500, replace=False)
    p = np.arange(1, 501) ** -1.2
    v = urls[rng.choice(500, 100_000, p=p / p.sum())]
    found, _ = pem(v, 8.0, rng, top=5)
    assert set(urls[:5].tolist()) <= set(found.tolist())
