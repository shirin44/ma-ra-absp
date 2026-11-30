"""Dependency-aware span selection: greedy closures and the exact ILP.

Follows Section 4.4. An edge (i, j) means z_i <= z_j: keeping span i requires keeping span j.
The closure follows edges in that direction only. With use_edges=False, cl(S) = S (the
"no dependency edges" ablation). If cl(M) alone is longer than B_0, the budget is raised to its
length and the instance is flagged. Callers must report how often that happens and by how much."""
from dataclasses import dataclass

import pulp


def closure(ids, edges, use_edges=True):
    out = set(ids)
    if not use_edges:
        return out
    while True:
        new = {b for a, b in edges if a in out}
        if new <= out:
            return out
        out |= new


@dataclass
class Selection:
    ids: list
    overrun: bool         # cl(M) did not fit in B_0
    budget_used: int      # B_0, or the length of cl(M) if that is larger


def greedy(scores, lengths, edges, mandatory, budget, use_edges=True):
    """Adds cl(M), then closures by added score / added length, until nothing more fits."""
    def length(ids):
        return sum(lengths[j] for j in ids)

    chosen = closure(mandatory, edges, use_edges)
    used = length(chosen)
    overrun, limit = used > budget, max(budget, used)
    while True:
        best = None
        for i in range(len(scores)):
            if i in chosen:
                continue
            new = closure({i}, edges, use_edges) - chosen
            ln = length(new)
            if used + ln <= limit:
                key = (sum(scores[j] for j in new) / ln, -i)
                if best is None or key > best[0]:
                    best = (key, new, ln)
        if best is None:
            return Selection(sorted(chosen), overrun, limit)
        chosen |= best[1]
        used += best[2]


def ilp(scores, lengths, edges, mandatory, budget, use_edges=True):
    """Exact solution, or None if cl(M) does not fit the budget (PuLP 4: avoid == on variables)."""
    n = len(scores)
    p = pulp.LpProblem("select", pulp.LpMaximize)
    x = [p.add_variable(f"x{i}", cat="Binary") for i in range(n)]
    p += pulp.lpSum(float(scores[i]) * x[i] for i in range(n))
    p += pulp.lpSum(int(lengths[i]) * x[i] for i in range(n)) <= budget
    for i in mandatory:
        p += x[i] >= 1
    if use_edges:
        for a, b in edges:
            p += x[a] - x[b] <= 0     # z_i <= z_j
    stats = p.solve(pulp.HiGHS(msg=False))
    if stats.status != pulp.LpSolveStatus.Optimal:
        return None
    return [i for i in range(n) if x[i].value() > 0.5]
