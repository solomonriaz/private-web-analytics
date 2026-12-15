# Private web analytics: local, shuffled and central differential privacy

[![tests](https://github.com/solomonriaz/private-web-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/private-web-analytics/actions/workflows/tests.yml)

Cookie-free analytics still needs to count page views without learning who viewed what. This repo puts three trust models side by side at the **same central guarantee**, (ε = 1, δ = 10⁻⁸), and measures what each costs in accuracy:

- **Local DP**: every browser randomises its own report, and nobody is trusted.
- **Shuffle DP**: a trusted shuffler strips identities and order before the server sees the reports.
- **Central DP**: a trusted server adds noise to exact counts.

**Result.** With 1M users, a shuffler cuts the per-page count error **59×** compared with local DP. Finding the 20 most-viewed URLs among 2³² goes from 28% recall to 97%. Central DP is still 4.5× more accurate than shuffling.

All four local frequency oracles are implemented from scratch. Their variance is checked against closed form, and two of them, plus the central noise calibration, are cross-checked against independent libraries.

## Method

**Frequency oracles** ([`src/oracles.py`](src/oracles.py)). Each user holds one page out of k and sends one ε-LDP report. Each user reports once, so a user's total privacy loss is that report's ε; nothing composes.

| oracle | report | reference |
|---|---|---|
| GRR, generalised randomised response | one value out of k | Warner 1965 |
| OUE, optimised unary encoding | k bits | [Wang et al., USENIX Security 2017](https://www.usenix.org/conference/usenixsecurity17/technical-sessions/presentation/wang-tianhao) |
| OLH, optimised local hashing | a hash seed + one of e^ε+1 buckets | same |
| HRR, Hadamard randomised response | one ±1 entry of a Hadamard row | [Cormode et al., VLDB 2018](https://www.vldb.org/pvldb/vol11/p1655-cormode.pdf) |

All four are unbiased, with variance in closed form. For GRR, OUE and OLH it is [c·p(1−p) + (n−c)·q(1−q)] / (p−q)². For HRR it is n/a² − c, with a = (e^ε−1)/(e^ε+1).

**Shuffle model** ([`src/shuffle.py`](src/shuffle.py)). With n users each running an ε₀-LDP randomiser, the shuffled reports are (ε, δ)-DP by [Feldman, McMillan & Talwar (FOCS 2021)](https://arxiv.org/abs/2012.12803), Theorem 3.1. The code inverts that bound to get the largest ε₀ that meets the central target.

**Central baseline.** The Gaussian mechanism on the exact histogram (L2 sensitivity √2), with σ from the analytic Gaussian mechanism of [Balle & Wang (ICML 2018)](https://arxiv.org/abs/1805.06530).

**Heavy hitters** ([`src/heavy.py`](src/heavy.py)). The URLs are 32-bit hashes, so there are too many to score one by one. PEM ([Wang et al., 2019](https://arxiv.org/abs/1708.01725)) splits users into 6 groups:

- The first group reports a 12-bit prefix of its URL.
- Each later group reports a prefix 4 bits longer, scored only on extensions of the current top 40 prefixes.
- Every report uses OLH, and each user still reports once.
- For the shuffled version, each group is shuffled separately, so amplification uses the group size (166,666 users), not 1M.

**Workloads.** Page views over 1,024 pages, Zipf with exponent 1.1. For heavy hitters, 50,000 distinct URLs, Zipf with exponent 1.0, among 2³² possible values.

## Results

From `metrics.json`.

**1. The oracles match their closed-form variance.** 50,000 users, 1,024 pages, 40 trials per cell. Each cell shows the empirical variance divided by the closed-form value (averaged over pages), then the RMSE per page count:

| ε | GRR | OUE | OLH | HRR |
|---|---|---|---|---|
| 0.5 | 0.984 / 10,945 | 1.010 / 890 | 0.995 / 887 | 0.999 / 914 |
| 1 | 0.985 / 4,138 | 1.001 / 430 | 0.998 / 429 | 1.002 / 484 |
| 2 | 1.010 / 1,132 | 1.012 / 191 | 1.004 / 191 | 0.991 / 292 |
| 4 | 0.990 / 140 | 1.000 / 62 | 0.998 / 62 | 0.984 / 230 |
| 8 | 1.064 / 6.5 | 1.029 / 10.9 | 0.969 / 10.6 | 1.003 / 224 |

- All ratios are within 7% of 1. The largest deviations are at ε = 8, where a few big pages dominate the variance.
- No oracle shows a systematic bias. The largest |mean − truth| over 1,024 pages is 2.9–4.5 standard errors. The top of that range (OUE, ε = 8) is a little high for the maximum of 1,024 normal draws, but at high ε the estimate for near-empty pages is skewed, and 40 trials do not make its mean normal.
- OUE and OLH have the same variance, and they are best at small ε.
- GRR is best at ε = 8, where its error stops depending on k.
- HRR is cheap to send (one bit) but plateaus. At large ε its error stays near √n, because each report carries only one coefficient.

**2. Trust models at the same central (ε = 1, δ = 10⁻⁸).** Each cell is the standard deviation of one page's count, using the best oracle for each model:

| users | local DP (OUE, ε = 1) | shuffle DP: local ε₀ (oracle) | shuffle DP: count sd | central DP (Gaussian, σ) | local ÷ shuffle | shuffle ÷ central |
|---|---|---|---|---|---|---|
| 100k | 607 | 5.45 (OUE) | 42.9 | 7.21 | 14× | 5.9× |
| 1M | 1,919 | 7.73 (GRR) | 32.7 | 7.21 | 59× | 4.5× |
| 10M | 6,069 | 10.03 (GRR) | 29.9 | 7.21 | 203× | 4.1× |

- Local DP's error grows as √n: more users means more noise in each count.
- Shuffling lets each report be far less noisy for the same central guarantee: ε₀ grows with log n. Its error therefore *falls* as users are added.
- Central DP's noise does not depend on n at all.
- These rows use the exact formulas from part 1. They are checked by simulation at 1M users (5 trials): local 1,901 against 1,919 from the formula, shuffle 32.8 against 32.7, central 7.24 against 7.21.

**3. The top 20 URLs among 2³².** Recall of the true top 20, mean over 3 seeds. The median relative count error on the true hits found is in brackets:

| users | ε = 1 | ε = 2 | ε = 4 | ε = 8 |
|---|---|---|---|---|
| 100k | 7% | 18% | 58% (7.9%) | 95% (5.3%) |
| 1M | 28% | 65% (9.7%) | 93% (4.2%) | 98% (2.5%) |
| 1M, shuffled to central ε = 1, δ = 10⁻⁸ (ε₀ = 5.95) | | | | **97% (2.8%)** |

Under pure local DP at ε = 1, even 1M users find barely a quarter of the top 20. A shuffler gives the same central guarantee with an ε₀ of 5.95 per report and finds nearly all of them.

**Cross-checks** ([`tools/crosscheck_pure_ldp.py`](tools/crosscheck_pure_ldp.py), results in `crosscheck.json`):

- **pure-ldp.** GRR and OUE were run against pure-ldp 1.2.0 on the same 4,000 users with 64 pages, at ε = 1 and ε = 4, 150 trials each. The empirical variance divided by the closed form is 0.99–1.02 for pure-ldp and 0.98–1.00 here. Mean absolute bias is the same within noise.
- **dp-accounting.** The analytic Gaussian σ = 7.213 gives δ = 1.0000 × 10⁻⁸ in Google's dp-accounting PLD accountant, against a target of 10⁻⁸.

## Run it

Python 3.12+ (SciPy 1.18).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 10 tests, ~5 s
python experiment.py      # ~25 min on an M4; writes metrics.json
```

The tests check three things:

- Unbiasedness and closed-form variance for each oracle.
- The exact GRR ε-ratio, and the OLH and HRR flip rates.
- The Hadamard transform, the shuffle-bound inversion, the Gaussian calibration, and PEM.

## Limitations

- **The shuffle bound is a theorem, not a measurement.** Nothing here audits it empirically. FMT21's bound is also not the tightest known. FMT21 also give a tighter numerical version, which would allow a larger ε₀ for the same target, so the shuffle column is conservative.
- **The shuffler is trusted, and so is the central server.** The comparison is about accuracy at equal guarantees. It is not about who must be trusted, which is the real deployment question. A shuffler can be run by a separate party or in a TEE, but it must not collude with the server.
- **The data are synthetic.** Zipf page popularity stands in for real traffic. Real analytics also needs repeated reports over time (daily counts), and those compose. Here each user reports once.
- **Each ε covers one report about one page view.** A user who views many pages needs either per-user sampling of a single view (as here) or a budget split across reports.

## Data

No data are downloaded. Page views are drawn from Zipf distributions with fixed seeds.

## License

MIT
