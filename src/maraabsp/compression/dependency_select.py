"""Dependency-aware span selection: greedy closures and the exact ILP.

edges are (dependent, head) pairs. cl(S) follows them in both directions: an exception needs the
rule it modifies, and that rule can be misread without its exception. With use_edges=False,
cl(S) = S (the "no dependency edges" ablation).
NOTE: the paper's Section 4.4 was not available, so the closure direction is an interpretation."""
import pulp


def closure(ids, edges, use_edges=True):
    out = set(ids)
    if not use_edges:
        return out
    while True:
        new = {b for a, b in edges if a in out} | {a for a, b in edges if b in out}
        if new <= out:
            return out
        out |= new


def greedy(scores, lengths, edges, mandatory, budget, use_edges=True):
    """cl(M) first, then closures by added score / added length, within the budget B_0.
    The budget is a hard limit: if cl(M) does not fit, mandatory closures are added by the same
    ratio while they fit, and overflow=True is returned."""
    chosen, used, overflow = set(), 0, False

    def gain(i):
        new = closure({i}, edges, use_edges) - chosen
        ln = sum(lengths[j] for j in new)
        return new, ln, (sum(scores[j] for j in new) / ln if ln else 0.0)

    cm = closure(mandatory, edges, use_edges)
    if sum(lengths[j] for j in cm) <= budget:
        chosen, used = set(cm), sum(lengths[j] for j in cm)
        pools = [set(range(len(scores)))]
    else:
        overflow, pools = True, [set(cm), set(range(len(scores)))]
    for pool in pools:
        while True:
            cands = [(gain(i), i) for i in sorted(pool - chosen)]
            cands = [(g, i) for g, i in cands if g[0] and used + g[1] <= budget]
            if not cands:
                break
            (new, ln, _), _ = max(cands, key=lambda c: (c[0][2], -c[1]))
            chosen |= new
            used += ln
    return sorted(chosen), overflow


def ilp(scores, lengths, edges, mandatory, budget, use_edges=True):
    """Exact solution of the same problem, or None if cl(M) does not fit the budget."""
    n = len(scores)
    p = pulp.LpProblem("select", pulp.LpMaximize)
    x = [p.add_variable(f"x{i}", cat="Binary") for i in range(n)]
    p += pulp.lpSum(float(scores[i]) * x[i] for i in range(n))
    p += pulp.lpSum(int(lengths[i]) * x[i] for i in range(n)) <= budget
    for i in mandatory:
        p += x[i] >= 1
    if use_edges:
        for a, b in edges:
            # closure in both directions; PuLP 4 treats == between variables as a Python comparison
            p += x[a] - x[b] <= 0
            p += x[b] - x[a] <= 0
    stats = p.solve(pulp.HiGHS(msg=False))
    if stats.status != pulp.LpSolveStatus.Optimal:
        return None
    return [i for i in range(n) if x[i].value() > 0.5]
