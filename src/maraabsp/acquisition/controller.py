"""Algorithm 1 (one-step lookahead) without verification (PHASE5_PLAN.md, Amendment 1), and the choosers
used by P2 and its ablations. H comes only from the cost-sensitive rule."""
import numpy as np

from ..decision.loss import decide, risks
from ..decision.model import probs
from .env import Result
from .utility import vector


def run(env, choose, T, L, escalate=True):
    """choose(env, E, p, candidates, t) returns an Action, or None to stop.
    escalate=False is the "no escalation" ablation: A or D only."""
    E, history, budget, passed = frozenset(env.sel.ids), [], env.budget, True
    cost, actions = env.new_cost(), []
    for t in range(env.J + 1):
        s = env.score(E)
        cost.decision_tokens += s["tokens"]
        cost.calls += 1
        cost.decision_latency += s["latency"]
        p = probs(s["logp"], T)
        passed = env.verify(E) and passed      # diagnostic only
        cands = env.candidates(E, {a.key for a in history}, budget) if t < env.J else []
        a = choose(env, E, p, cands, t) if cands else None
        if a is None:
            d = decide(p, L) if escalate else min(("D", "A"), key=lambda x: risks(p, L)[x])
            return Result(d, E, s["logp"], passed, cost, actions, len(history))
        E, budget = E | a.add, budget - a.cost
        history.append(a)
        actions.append({"kind": a.kind, "seed": a.seed, "add": sorted(a.add), "cost": a.cost})
    raise AssertionError("the loop always stops at t = J")


def never(env, E, p, cands, t):
    return None


def learned(utility, L, lam, eps):
    def choose(env, E, p, cands, t):
        X = np.stack([vector(p, L, env.features(E, a), utility.use_edges) for a in cands])
        u = utility.predict(X) - lam * np.array([a.cost for a in cands])
        best = int(np.argmax(u))
        return cands[best] if u[best] > eps else None
    return choose


def fixed_steps(n_steps, pick):
    """Exactly n_steps retrievals (fewer if none is feasible). pick(env, retrievals) chooses each one."""
    def choose(env, E, p, cands, t):
        rs = [a for a in cands if a.kind == "retrieve"]
        return pick(env, rs) if rs and t < n_steps else None
    return choose


def by_relevance(env, rs):
    return max(rs, key=lambda a: (env.ext.rho[a.seed], -a.seed))


def at_random(rng):
    return lambda env, rs: rng.choice(rs)
