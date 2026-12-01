"""Offline acquisition experiments (Section 4.7), used to train the utility model."""
import random


def collect(env, y, cluster, seed):
    """Execute every candidate at t = 0, then every candidate at t = 1 after one uniformly random t = 0
    candidate. The label y is only stored as the target's reference; it never reaches env or the features."""
    rows = []

    def expand(E, history, budget, t):
        before = env.score(E)["logp"]
        cands = env.candidates(E, {a.key for a in history}, budget)
        for a in cands:
            rows.append({"id": env.x["id"], "cluster": cluster, "r": env.r, "t": t, "y": y,
                         "verify_before": env.verify(E), "verify_after": env.verify(E | a.add),   # diagnostic only
                         "action": [a.kind, a.seed], "f": env.features(E, a),
                         "logp_before": before, "logp_after": env.score(E | a.add)["logp"]})
        return cands

    E0 = frozenset(env.sel.ids)
    cands = expand(E0, [], env.budget, 0)
    if cands and env.J > 1:
        a = random.Random(seed).choice(cands)
        expand(E0 | a.add, [a], env.budget - a.cost, 1)
    return rows
