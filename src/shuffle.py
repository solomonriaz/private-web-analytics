"""Privacy amplification by shuffling, and the central-model baseline.

If n users each apply an eps0-LDP randomiser and a trusted shuffler strips
identities and order before the server sees the reports, the multiset of
reports is (eps, delta)-DP with (Feldman, McMillan & Talwar, FOCS 2021,
Theorem 3.1; valid when eps0 <= log(n / (16 log(2 / delta)))):

  eps = log(1 + (e^eps0 - 1) / (e^eps0 + 1)
            * (8 sqrt(e^eps0 log(4 / delta)) / sqrt(n) + 8 e^eps0 / n))

`local_eps_for` inverts this: the largest eps0 each user may use so that
the shuffled output meets a central (eps, delta) target. The amplification
holds for any local randomiser, so the frequency oracles are reused as is.
The bound is a theorem and is not checked empirically here; tests check
the inversion and the validity condition.

The central-model baseline is the Gaussian mechanism on the exact
histogram: one user changes two counts by 1 each, so the L2 sensitivity
is sqrt(2), and sigma comes from the analytic Gaussian mechanism (Balle &
Wang, ICML 2018), found by bisection.
"""
import math

from scipy.stats import norm


def shuffled_eps(eps0, n, delta):
    a = (math.exp(eps0) - 1) / (math.exp(eps0) + 1)
    b = 8 * math.sqrt(math.exp(eps0) * math.log(4 / delta)) / math.sqrt(n) + 8 * math.exp(eps0) / n
    return math.log1p(a * b)


def max_local_eps(n, delta):
    return math.log(n / (16 * math.log(2 / delta)))


def local_eps_for(eps, n, delta):
    """Largest eps0 with shuffled_eps(eps0) <= eps, within the theorem's
    validity range (shuffled_eps is increasing in eps0)."""
    lo, hi = 0.0, max_local_eps(n, delta)
    if shuffled_eps(hi, n, delta) <= eps:
        return hi
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if shuffled_eps(mid, n, delta) <= eps else (lo, mid)
    return lo


def gaussian_delta(sigma, eps, sens):
    """delta achieved by the Gaussian mechanism (Balle & Wang, Theorem 8)."""
    a = sens / (2 * sigma)
    b = eps * sigma / sens
    return norm.cdf(a - b) - math.exp(eps) * norm.cdf(-a - b)


def analytic_gaussian_sigma(eps, delta, sens=math.sqrt(2)):
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if gaussian_delta(mid, eps, sens) <= delta else (mid, hi)
    return hi
