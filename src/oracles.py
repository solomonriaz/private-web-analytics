"""Local differential privacy frequency oracles.

Each user holds one value v in {0..k-1} and sends one randomised report
that is eps-LDP: for any two inputs, the probability of any report differs
by at most a factor e^eps. The server estimates the count of every value.

Every oracle here is "pure": each user reports exactly once, so a user's
total privacy loss is the eps of that one report.

- GRR, generalised randomised response (Warner, 1965; k-ary form):
  report v w.p. p = e^eps / (e^eps + k - 1), else another value.
- OUE, optimised unary encoding (Wang et al., USENIX Sec 2017): a k-bit
  one-hot vector, keep 1 w.p. 1/2, flip 0 to 1 w.p. 1 / (e^eps + 1).
- OLH, optimised local hashing (Wang et al., 2017): hash v into
  g = round(e^eps) + 1 buckets with a per-user random hash, then GRR over g.
- HRR, Hadamard randomised response (Cormode et al., VLDB 2018): send one
  +-1 entry of v's Hadamard row, flipped w.p. 1 / (e^eps + 1); the server
  inverts with a fast Walsh-Hadamard transform.

All are unbiased. For GRR, OUE and OLH a value with true count c gets
variance [c p(1-p) + (n-c) q(1-q)] / (p-q)^2, where q is the chance a
report supports a value the user does not hold; for HRR it is n / a^2 - c
with a = (e^eps - 1) / (e^eps + 1). `variance()` returns these, and the
tests and experiment check them against simulation.
"""
import math

import numpy as np

M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)


def mix(x, seed):
    """splitmix64 finaliser of x ^ seed (vectorised, broadcasting)."""
    z = (np.asarray(x, dtype=np.uint64) ^ np.asarray(seed, dtype=np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * M1
        z = (z ^ (z >> np.uint64(27))) * M2
    return z ^ (z >> np.uint64(31))


def olh_g(eps):
    return int(round(math.exp(eps))) + 1


def params(name, eps, k):
    """(p, q) for the support-counting oracles."""
    e = math.exp(eps)
    if name == "GRR":
        return e / (e + k - 1), 1 / (e + k - 1)
    if name == "OUE":
        return 0.5, 1 / (e + 1)
    if name == "OLH":
        g = olh_g(eps)
        return e / (e + g - 1), 1 / g
    raise ValueError(name)


def variance(name, eps, n, counts):
    counts = np.asarray(counts, dtype=float)
    if name == "HRR":
        a = (math.exp(eps) - 1) / (math.exp(eps) + 1)
        return n / a**2 - counts
    p, q = params(name, eps, len(counts))
    return (counts * p * (1 - p) + (n - counts) * q * (1 - q)) / (p - q) ** 2


# --- client side: randomise -------------------------------------------------

def grr(values, eps, k, rng):
    p, _ = params("GRR", eps, k)
    keep = rng.random(len(values)) < p
    other = (values + rng.integers(1, k, len(values))) % k  # uniform over the other k-1 values
    return np.where(keep, values, other)


def oue_counts(values, eps, k, rng, chunk=20_000):
    """Server-side bit sums of the users' OUE vectors (simulated in chunks;
    nothing but the per-position sums is kept)."""
    _, q = params("OUE", eps, k)
    sums = np.zeros(k, dtype=np.int64)
    for i in range(0, len(values), chunk):
        v = values[i:i + chunk]
        bits = rng.random((len(v), k)) < q
        bits[np.arange(len(v)), v] = rng.random(len(v)) < 0.5
        sums += bits.sum(0)
    return sums


def olh(values, eps, rng):
    g = olh_g(eps)
    seeds = rng.integers(1, 2**63, len(values), dtype=np.uint64)
    h = (mix(values, seeds) % np.uint64(g)).astype(np.int64)
    p = math.exp(eps) / (math.exp(eps) + g - 1)
    keep = rng.random(len(values)) < p
    y = np.where(keep, h, (h + rng.integers(1, g, len(values))) % g)
    return seeds, y


def hrr(values, eps, k, rng):
    """k must be a power of two. Returns (row index j, +-1 bit)."""
    j = rng.integers(0, k, len(values))
    bit = 1 - 2 * (np.bitwise_count((values & j).astype(np.uint64)) & 1).astype(np.int64)  # H[v, j]
    flip = rng.random(len(values)) < 1 / (math.exp(eps) + 1)
    return j, np.where(flip, -bit, bit)


# --- server side: estimate --------------------------------------------------

def estimate_grr(reports, eps, k):
    p, q = params("GRR", eps, k)
    support = np.bincount(reports, minlength=k)
    return (support - len(reports) * q) / (p - q)


def estimate_oue(sums, n, eps, k):
    p, q = params("OUE", eps, k)
    return (sums - n * q) / (p - q)


def estimate_olh(seeds, y, eps, candidates, chunk=4096):
    """Support of each candidate value: users whose report equals the
    candidate's hash under their seed. Works for any candidate set, which
    the heavy-hitter search uses."""
    g = olh_g(eps)
    p, q = params("OLH", eps, 0)
    candidates = np.asarray(candidates, dtype=np.uint64)
    support = np.zeros(len(candidates), dtype=np.int64)
    for i in range(0, len(seeds), chunk):
        h = (mix(candidates[None, :], seeds[i:i + chunk, None]) % np.uint64(g)).astype(np.int64)
        support += (h == y[i:i + chunk, None]).sum(0)
    return (support - len(seeds) * q) / (p - q)


def fwht(a):
    """Fast Walsh-Hadamard transform (unnormalised), length a power of two."""
    a = np.array(a, dtype=float)
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2 * h)
        x, y = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = x + y, x - y
        a = a.reshape(-1)
        h *= 2
    return a


def estimate_hrr(j, bits, eps, k):
    a = (math.exp(eps) - 1) / (math.exp(eps) + 1)
    # Each user's contribution to count(x) is bit * H[x, j] / a, so the
    # count vector is H applied to the per-row sums of bits, divided by a.
    row_sums = np.bincount(j, weights=bits, minlength=k)
    return fwht(row_sums) / a


def simulate(name, values, eps, k, rng):
    """End to end: randomise every user's value, return estimated counts."""
    if name == "GRR":
        return estimate_grr(grr(values, eps, k, rng), eps, k)
    if name == "OUE":
        return estimate_oue(oue_counts(values, eps, k, rng), len(values), eps, k)
    if name == "OLH":
        s, y = olh(values, eps, rng)
        return estimate_olh(s, y, eps, np.arange(k))
    if name == "HRR":
        j, b = hrr(values, eps, k, rng)
        return estimate_hrr(j, b, eps, k)
    raise ValueError(name)
