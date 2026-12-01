"""Offline acquisition experiments (Section 4.7), used to train the utility model."""
import random


def collect(env, y, cluster, seed):
    """Execute every candidate at t = 0, then every candidate at t = 1 after one uniformly random t = 0
    candidate. The label y is only stored as the target's reference; it never reaches env or the features."""
    rows = []

    def expand(E, history, budget, last_v, t):
        before = env.score(E)["logp"]
        cands = env.candidates(E, {a.key for a in history}, budget)
        for a in cands:
            rows.append({"id": env.x["id"], "cluster": cluster, "r": env.r, "t": t, "y": y,
                         "action": [a.kind, a.seed], "f": env.features(E, a, last_v),
                         "logp_before": before, "logp_after": env.score(E | a.add)["logp"]})
        return cands

    E0 = frozenset(env.sel.ids)
    cands = expand(E0, [], env.budget, -1, 0)
    if cands and env.J > 1:
        a = random.Random(seed).choice(cands)
        expand(E0 | a.add, [a], env.budget - a.cost, int(env.verify(E0)), 1)
    return rows
