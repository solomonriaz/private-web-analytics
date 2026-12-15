"""Private page-view analytics: local, shuffled and central DP.

    python experiment.py     # writes metrics.json; ~25 min on an M4

Three parts:
1. The four frequency oracles' variance, measured against closed form.
2. Count error per page at the same central guarantee (eps = 1,
   delta = 1e-8) under three trust models: local DP (no trusted party),
   shuffle DP (a trusted shuffler, FMT21 amplification) and central DP (a
   trusted server adding Gaussian noise).
3. Finding the top 20 pages among 2^32 URL hashes with PEM.

Every number in the README comes from metrics.json.
"""
import json
import math
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.heavy import n_groups, pem
from src.oracles import simulate, variance
from src.shuffle import analytic_gaussian_sigma, local_eps_for, shuffled_eps

ROOT = pathlib.Path(__file__).resolve().parent
ORACLES = ("GRR", "OUE", "OLH", "HRR")
K = 1024  # page paths
EPSILONS = (0.5, 1.0, 2.0, 4.0, 8.0)
TRIALS = 40
N_CHECK = 50_000
CENTRAL_EPS, DELTA = 1.0, 1e-8
POPULATIONS = (10**5, 10**6, 10**7)
HH_EPS = (1.0, 2.0, 4.0, 8.0)
HH_USERS = (10**5, 10**6)
HH_SEEDS = (0, 1, 2)
N_URLS = 50_000


def zipf_values(n, k, rng, a=1.1):
    p = np.arange(1, k + 1) ** -a
    return rng.choice(k, n, p=p / p.sum())


def check_oracle(job):
    name, eps = job
    rng = np.random.default_rng([ORACLES.index(name), int(eps * 10)])
    values = zipf_values(N_CHECK, K, np.random.default_rng(0))
    counts = np.bincount(values, minlength=K)
    est = np.array([simulate(name, values, eps, K, rng) for _ in range(TRIALS)])
    theory = variance(name, eps, N_CHECK, counts)
    se_mean = np.sqrt(theory / TRIALS)
    return {"oracle": name, "eps": eps,
            "variance_empirical_over_theory": float(est.var(0, ddof=1).mean() / theory.mean()),
            "bias_z_max_abs": float(np.max(np.abs(est.mean(0) - counts) / se_mean)),
            "mse_per_page": float(((est - counts) ** 2).mean())}


def best_oracle(eps, n, counts):
    v = {name: float(variance(name, eps, n, counts).mean()) for name in ORACLES}
    name = min(v, key=v.get)
    return name, v[name]


def trust_models(n):
    """Per-page count sd at central (eps, delta), from the exact variance
    formulas (validated in part 1, and by simulation at n = 1e6)."""
    p = np.arange(1, K + 1) ** -1.1
    counts = n * p / p.sum()
    local_name, local_var = best_oracle(CENTRAL_EPS, n, counts)
    eps0 = local_eps_for(CENTRAL_EPS, n, DELTA)
    shuf_name, shuf_var = best_oracle(eps0, n, counts)
    sigma = analytic_gaussian_sigma(CENTRAL_EPS, DELTA)
    return {"users": n, "local": {"oracle": local_name, "eps": CENTRAL_EPS, "count_sd": math.sqrt(local_var)},
            "shuffle": {"oracle": shuf_name, "local_eps": eps0, "central_eps_check": shuffled_eps(eps0, n, DELTA),
                        "count_sd": math.sqrt(shuf_var)},
            "central": {"mechanism": "Gaussian", "sigma": sigma, "count_sd": sigma},
            "sd_ratio_local_over_shuffle": math.sqrt(local_var / shuf_var),
            "sd_ratio_shuffle_over_central": math.sqrt(shuf_var) / sigma}


def simulate_trust(n=10**6, trials=5):
    rng = np.random.default_rng(5)
    values = zipf_values(n, K, rng)
    counts = np.bincount(values, minlength=K)
    out = {}
    eps0 = local_eps_for(CENTRAL_EPS, n, DELTA)
    for label, eps in (("local", CENTRAL_EPS), ("shuffle", eps0)):
        name, var = best_oracle(eps, n, counts)
        est = np.array([simulate(name, values, eps, K, rng) for _ in range(trials)])
        out[label] = {"oracle": name, "count_sd_simulated": float(np.sqrt(((est - counts) ** 2).mean())),
                      "count_sd_formula": math.sqrt(var)}
    sigma = analytic_gaussian_sigma(CENTRAL_EPS, DELTA)
    noisy = counts + rng.normal(0, sigma, (trials, K))
    out["central"] = {"count_sd_simulated": float(np.sqrt(((noisy - counts) ** 2).mean())), "count_sd_formula": sigma}
    return out


def heavy(job):
    n, eps, seed = job
    rng = np.random.default_rng(1000 + seed)
    urls = rng.choice(2**32, N_URLS, replace=False)
    values = urls[zipf_values(n, N_URLS, rng, a=1.0)]
    u, c = np.unique(values, return_counts=True)
    true_top = set(u[np.argsort(-c)[:20]].tolist())
    found, est = pem(values, eps, rng)
    true_counts = dict(zip(u.tolist(), c.tolist()))
    hits = [(f, e) for f, e in zip(found.tolist(), est) if f in true_top]
    rel = [abs(e - true_counts[f]) / true_counts[f] for f, e in hits]
    return {"users": n, "eps": eps, "seed": seed, "recall_top20": len(true_top & set(found.tolist())) / 20,
            "median_relative_count_error_found": float(np.median(rel)) if rel else None}


def summarise_heavy(rows):
    out = []
    for n in HH_USERS:
        for eps in HH_EPS:
            r = [x for x in rows if x["users"] == n and x["eps"] == eps]
            errs = [x["median_relative_count_error_found"] for x in r if x["median_relative_count_error_found"] is not None]
            out.append({"users": n, "eps": eps, "recall_top20_mean": float(np.mean([x["recall_top20"] for x in r])),
                        "recall_top20_min": float(min(x["recall_top20"] for x in r)),
                        "median_relative_count_error_found_mean": float(np.mean(errs)) if errs else None})
    return out


def main():
    with ProcessPoolExecutor(2) as ex:
        oracle_rows = list(ex.map(check_oracle, [(o, e) for o in ORACLES for e in EPSILONS]))
        for r in oracle_rows:
            print(r, flush=True)
        hh_rows = list(ex.map(heavy, [(n, e, s) for n in HH_USERS for e in HH_EPS for s in HH_SEEDS]))
    # Shuffled PEM: each group of users is shuffled separately and each user is
    # in one group, so amplification uses the group size, not all users.
    group_size = 10**6 // n_groups()
    eps0 = local_eps_for(CENTRAL_EPS, group_size, DELTA)
    shuffled_pem = [heavy((10**6, eps0, s)) for s in HH_SEEDS]
    metrics = {
        "setup": {"pages": K, "zipf_exponent": 1.1, "users_for_oracle_check": N_CHECK, "trials": TRIALS,
                  "central_target": {"eps": CENTRAL_EPS, "delta": DELTA}, "url_domain_bits": 32, "distinct_urls": N_URLS},
        "oracle_check": oracle_rows,
        "trust_models": [trust_models(n) for n in POPULATIONS],
        "trust_models_simulated_1M": simulate_trust(),
        "heavy_hitters": summarise_heavy(hh_rows),
        "heavy_hitters_runs": hh_rows,
        "heavy_hitters_shuffled_1M": {"local_eps": eps0, "group_size": group_size,
                                      "recall_top20_mean": float(np.mean([r["recall_top20"] for r in shuffled_pem])),
                                      "runs": shuffled_pem},
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")


if __name__ == "__main__":
    main()
