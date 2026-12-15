"""Private heavy-hitter discovery over a huge domain.

Pages are identified by 32-bit hashes of their URLs, so there are 2^32
possible values: too many for a frequency oracle to score one by one.
The prefix extending method (PEM; Wang et al., TDSC 2019) splits the users
into groups. Group 0 reports the first `start_bits` bits of its value
with OLH; the server scores all 2^start_bits prefixes and keeps the top
`keep`. Each later group reports a longer prefix, and the server scores
only the kept prefixes extended by `step` bits. The last group reports
all 32 bits.

Each user is in exactly one group and sends one report, so every user's
privacy loss is the per-report eps; nothing composes.
"""
import numpy as np


def n_groups(start_bits=12, step=4):
    return len(range(start_bits, BITS, step)) + 1

from .oracles import estimate_olh, olh

BITS = 32


def pem(values, eps, rng, top=20, keep=None, start_bits=12, step=4):
    keep = keep or 2 * top
    lengths = list(range(start_bits, BITS, step)) + [BITS]
    groups = np.array_split(rng.permutation(len(values)), len(lengths))
    cands = np.arange(2**start_bits, dtype=np.uint64)
    for i, (length, idx) in enumerate(zip(lengths, groups)):
        prefix = values[idx].astype(np.uint64) >> np.uint64(BITS - length)
        seeds, y = olh(prefix, eps, rng)
        est = estimate_olh(seeds, y, eps, cands)
        best = cands[np.argsort(-est)[: (top if length == BITS else keep)]]
        if length == BITS:
            return best.astype(np.int64), est[np.argsort(-est)[:top]] * len(lengths)
        nxt = lengths[i + 1] - length
        cands = ((best[:, None] << np.uint64(nxt)) | np.arange(2**nxt, dtype=np.uint64)[None, :]).ravel()
