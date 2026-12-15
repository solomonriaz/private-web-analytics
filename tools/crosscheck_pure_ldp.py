"""Cross-check the GRR and OUE oracles against pure-ldp (Maddock et al.),
an independent implementation, and the Gaussian calibration against
Google's dp-accounting.

    pip install pure-ldp==1.2.0 dp-accounting==0.7.0
    python tools/crosscheck_pure_ldp.py    # writes crosscheck.json
"""
import json
import math
import pathlib
import sys

import numpy as np
from dp_accounting.pld import privacy_loss_distribution as pld
from pure_ldp.frequency_oracles.direct_encoding import DEClient, DEServer
from pure_ldp.frequency_oracles.unary_encoding import UEClient, UEServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.oracles import simulate, variance  # noqa: E402
from src.shuffle import analytic_gaussian_sigma  # noqa: E402

K, N, TRIALS = 64, 4000, 150
rng = np.random.default_rng(0)
p = np.arange(1, K + 1) ** -1.1
values = rng.choice(K, N, p=p / p.sum())
counts = np.bincount(values, minlength=K)
ident = lambda x: x  # noqa: E731
rows = []
for eps in (1.0, 4.0):
    for name, make in (("GRR", lambda: (DEClient(eps, K, index_mapper=ident), DEServer(eps, K, index_mapper=ident))),
                       ("OUE", lambda: (UEClient(eps, K, use_oue=True, index_mapper=ident),
                                        UEServer(eps, K, use_oue=True, index_mapper=ident)))):
        ref = []
        for _ in range(TRIALS):
            client, server = make()
            for v in values:
                server.aggregate(client.privatise(int(v)))
            ref.append([server.estimate(x, suppress_warnings=True) for x in range(K)])
        ref = np.array(ref)
        ours = np.array([simulate(name, values, eps, K, rng) for _ in range(TRIALS)])
        theory = variance(name, eps, N, counts).mean()
        rows.append({"oracle": name, "eps": eps, "pure_ldp_mean_abs_bias": float(np.abs(ref.mean(0) - counts).mean()),
                     "this_repo_mean_abs_bias": float(np.abs(ours.mean(0) - counts).mean()),
                     "pure_ldp_var_over_theory": float(ref.var(0, ddof=1).mean() / theory),
                     "this_repo_var_over_theory": float(ours.var(0, ddof=1).mean() / theory)})
        print(rows[-1], flush=True)
sigma = analytic_gaussian_sigma(1.0, 1e-8)
delta = pld.from_gaussian_mechanism(sigma, sensitivity=math.sqrt(2),
                                    value_discretization_interval=1e-5).get_delta_for_epsilon(1.0)
out = {"oracles": rows, "gaussian": {"sigma": sigma, "target_delta": 1e-8, "dp_accounting_delta": delta}}
(ROOT / "crosscheck.json").write_text(json.dumps(out, indent=1) + "\n")
print(out["gaussian"])
