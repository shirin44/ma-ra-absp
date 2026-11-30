"""Executable ground truth f*(policy, request) -> 'A' | 'D' | 'I'.

A policy is {"slots": {...}}: one entry per rule clause. A request is a dict of facts;
None means the request does not state that fact. Each check is three-valued
(True / False / None = unknown) and the checks are joined by Kleene conjunction:
any False -> D; else any None -> I; else A.

Two ways to treat omitted clauses:
  f_star(visible=S)         closed world: an omitted clause simply is not there (what a reader of
                            the compressed policy sees). Used to find decision-flipping spans.
  possible_labels(visible)  open world: an omitted clause could have any effect. A set S is
                            sufficient iff this returns exactly one label.
"""
from itertools import combinations, product

T, F, U = True, False, None
CHECKS = ("threshold", "prerequisite", "authorization", "temporal", "negation", "conjunctive")
MODIFIERS = ("boundary", "exception")


def k_or(a, b):
    if a is T or b is T:
        return T
    return U if (a is U or b is U) else F


def k_and(a, b):
    if a is F or b is F:
        return F
    return U if (a is U or b is U) else T


def label_of(values):
    if any(v is F for v in values):
        return "D"
    return "I" if any(v is U for v in values) else "A"


def _eq(fact, value):
    return U if fact is None else fact == value


def check_value(name, slots, req, inclusive):
    s = slots[name]
    if name == "threshold":
        a = req.get("amount")
        if a is None:
            return U
        return a <= s["limit"] if inclusive else a < s["limit"]
    if name == "prerequisite":
        return req.get("prereq")
    if name == "authorization":
        return _eq(req.get("approver"), s["role"])
    if name == "temporal":
        d = req.get("days")
        return U if d is None else d <= s["days"]
    if name == "negation":
        g = _eq(req.get("group"), s["group"])
        return U if g is None else not g
    if name == "conjunctive":
        return k_and(req.get("doc1"), req.get("doc2"))
    raise KeyError(name)


def exception_value(slots, req):
    return _eq(req.get("status"), slots["exception"]["status"])


def f_star(policy, req, visible=None):
    slots = policy["slots"]
    vis = set(slots) if visible is None else set(visible) & set(slots)
    inclusive = slots["boundary"]["inclusive"] if "boundary" in vis else True
    vals = []
    for c in CHECKS:
        if c not in vis:
            continue
        v = check_value(c, slots, req, inclusive)
        if "exception" in vis and slots["exception"]["modifies"] == c:
            v = k_or(v, exception_value(slots, req))
        vals.append(v)
    if "rule" not in vis:            # nothing grants permission; a visible violation still denies
        vals.append(U)
    return label_of(vals)


def possible_labels(policy, req, visible):
    slots, vis = policy["slots"], set(visible)
    bounds = [slots["boundary"]["inclusive"]] if "boundary" in vis else (
        [True, False] if "boundary" in slots else [True])
    options = [{T} if "rule" in vis else {T, F, U}]
    for c in CHECKS:
        if c not in slots:
            continue
        base = {check_value(c, slots, req, b) for b in bounds} if c in vis else {T, F, U}
        if "exception" in slots and slots["exception"]["modifies"] == c:
            exc = {exception_value(slots, req)} if "exception" in vis else {T, F, U}
            base = {k_or(a, b) for a, b in product(base, exc)}
        options.append(base)
    return {label_of(v) for v in product(*options)}


def minimal_sufficient(policy, req):
    """Section 3.3 as written: E is sufficient iff f*(C|E) = f*(C). This returns a smallest such set,
    which is therefore minimal. Because C|E simply lacks the omitted clauses, the set is {rule} when
    y = A and empty when y = I. See certifying_set for the stricter version."""
    y, names = f_star(policy, req), list(policy["slots"])
    for k in range(len(names) + 1):
        for s in combinations(names, k):
            if f_star(policy, req, s) == y:
                return list(s)


def certifying_set(policy, req):
    """Not in the paper: smallest slot set that fixes the label whatever the omitted clauses say
    (ties: first in slot order)."""
    names = list(policy["slots"])
    for k in range(len(names) + 1):
        for s in combinations(names, k):
            if len(possible_labels(policy, req, s)) == 1:
                return list(s)
    raise AssertionError("the full policy must certify its label")


def critical_slots(policy, req):
    """Slots whose removal alone flips the closed-world label."""
    y, names = f_star(policy, req), list(policy["slots"])
    return [n for n in names if f_star(policy, req, set(names) - {n}) != y]


def dependency_edges(policy):
    """Edges (i, j) as in Section 3.5: keeping i without j may change how i is read.
    Exception -> the clause it modifies; threshold -> its comparison-operator (boundary) clause."""
    s, edges = policy["slots"], []
    if "exception" in s:
        edges.append(("exception", s["exception"]["modifies"]))
    if "boundary" in s:
        edges.append(("threshold", "boundary"))
    return edges
