"""Numerical check of the two propositions in docs/theory_sentence_market.md on random small instances.

P1: fractional greedy by density is optimal for the LP relaxation (checked against scipy's LP solver).
P2: the integral market (sentence_market) has value >= LP*(B - s, K_c - s) >= (1 - s / kappa) * OPT, where s is the longest
    sentence and kappa = min(B, min_c K_c)."""
import itertools
import random

import numpy as np
from scipy.optimize import linprog

from maraabsp.experiments.mabsp_study2 import sentence_market


def frac_greedy(w, d, chunk, B, K):
    y, used, per = [0.0] * len(w), 0.0, {c: 0.0 for c in K}
    for i in sorted(range(len(w)), key=lambda i: (-d[i], i)):
        t = max(0.0, min(w[i], B - used, K[chunk[i]] - per[chunk[i]]))
        y[i], used, per[chunk[i]] = t, used + t, per[chunk[i]] + t
    return sum(d[i] * y[i] for i in range(len(w)))


def lp(w, d, chunk, B, K):
    n, cs = len(w), sorted(K)
    A = [[1.0] * n] + [[1.0 if chunk[i] == c else 0.0 for i in range(n)] for c in cs]
    r = linprog([-x for x in d], A_ub=A, b_ub=[B] + [K[c] for c in cs], bounds=[(0, wi) for wi in w], method="highs")
    return -r.fun


def opt(w, d, chunk, B, K):
    best = 0.0
    for m in itertools.product((0, 1), repeat=len(w)):
        if sum(wi for wi, x in zip(w, m) if x) <= B and all(sum(w[i] for i in range(len(w)) if m[i] and chunk[i] == c) <= K[c] for c in K):
            best = max(best, sum(d[i] * w[i] for i in range(len(w)) if m[i]))
    return best


def instance(rng):
    n = rng.randint(3, 10)
    w = [rng.randint(1, 8) for _ in range(n)]
    nc = rng.randint(1, 3)
    chunk = sorted(rng.randrange(nc) for _ in range(n))
    cs = [[i for i in range(n) if chunk[i] == c] for c in range(nc) if c in chunk]
    chunk = [next(k for k, c in enumerate(cs) if i in c) for i in range(n)]
    bids = [rng.random() for _ in cs]
    rel = [rng.random() * 3 for _ in range(n)]
    B = rng.randint(1, sum(w))
    return w, chunk, cs, bids, rel, B


def test_propositions_on_random_instances():
    rng = random.Random(7)
    for _ in range(400):
        w, chunk, cs, bids, rel, B = instance(rng)
        sents = [" ".join(["x"] * wi) for wi in w]
        d = [bids[chunk[i]] * rel[i] for i in range(len(w))]
        K = {k: 0.5 * sum(w[i] for i in c) for k, c in enumerate(cs)}
        keep, _ = sentence_market(sents, cs, bids, rel, B)
        g = sum(d[i] for (i, _j) in keep)                                       # value = sum over kept words of their density
        assert abs(frac_greedy(w, d, chunk, B, K) - lp(w, d, chunk, B, K)) < 1e-6          # P1
        s = max(w)
        assert g >= frac_greedy(w, d, chunk, B - s, {c: max(0.0, k - s) for c, k in K.items()}) - 1e-9   # P2, first part
        kappa = min([B] + list(K.values()))
        assert g >= (1 - s / kappa) * opt(w, d, chunk, B, K) - 1e-9 if s < kappa else True   # P2, second part
        assert g <= opt(w, d, chunk, B, K) + 1e-9
