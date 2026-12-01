"""Algorithm 1 (one-step lookahead), and the choosers used by P2 and its ablations."""
import numpy as np

from ..decision.loss import decide, risks
from ..decision.model import probs
from .env import Result
from .utility import vector


def run(env, choose, T, L, escalate=True):
    """choose(env, E, p, candidates, last_v, t) returns an Action, or None to stop.
    escalate=False is the "no escalation" ablation: A or D only, and verification is ignored."""
    E, history, budget, last_v = frozenset(env.sel.ids), [], env.budget, -1
    cost, actions = env.new_cost(), []
    for t in range(env.J + 1):
        s = env.score(E)
        cost.decision_tokens += s["tokens"]
        cost.calls += 1
        cost.decision_latency += s["latency"]
        p = probs(s["logp"], T)
        v = env.verify(E)
        cands = env.candidates(E, {a.key for a in history}, budget) if t < env.J else []
        a = choose(env, E, p, cands, last_v, t) if cands else None
        if a is None:
            if escalate:
                d = decide(p, L) if v else "H"
            else:
                d = min(("D", "A"), key=lambda x: risks(p, L)[x])
            return Result(d, E, s["logp"], v, cost, actions, len(history))
        E, budget, last_v = E | a.add, budget - a.cost, int(v)
        history.append(a)
        actions.append({"kind": a.kind, "seed": a.seed, "add": sorted(a.add), "cost": a.cost})
    raise AssertionError("the loop always stops at t = J")


def never(env, E, p, cands, last_v, t):
    return None


def learned(utility, L, lam, eps):
    def choose(env, E, p, cands, last_v, t):
        X = np.stack([vector(p, L, env.features(E, a, last_v), utility.use_edges) for a in cands])
        u = utility.predict(X) - lam * np.array([a.cost for a in cands])
        best = int(np.argmax(u))
        return cands[best] if u[best] > eps else None
    return choose


def fixed_steps(n_steps, pick):
    """Exactly n_steps retrievals (fewer if none is feasible). pick(env, retrievals) chooses each one."""
    def choose(env, E, p, cands, last_v, t):
        rs = [a for a in cands if a.kind == "retrieve"]
        return pick(env, rs) if rs and t < n_steps else None
    return choose


def by_relevance(env, rs):
    return max(rs, key=lambda a: (env.ext.rho[a.seed], -a.seed))


def at_random(rng):
    return lambda env, rs: rng.choice(rs)
