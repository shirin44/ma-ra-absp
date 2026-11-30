"""Evidence state shared by every method.

E_t is a list of keep-masks, one per span sigma_i and one bool per word. U_t = omitted(E_t, tau).
Every condition (full context included) is rendered the same way: kept words in source order,
joined by single spaces, as in the original ABSP. So formatting never differs between conditions."""
import math
import random


def span_words(inst):
    return [s["text"].split() for s in inst["spans"]]


def full_masks(inst):
    return [[True] * len(w) for w in span_words(inst)]


def from_flat(inst, kept):
    """Flat set of kept word indices -> per-span masks."""
    out, pos = [], 0
    for w in span_words(inst):
        out.append([pos + j in kept for j in range(len(w))])
        pos += len(w)
    return out


def from_spans(inst, ids):
    ids = set(ids)
    return [[i in ids] * len(w) for i, w in enumerate(span_words(inst))]


def restore(masks, ids):
    ids = set(ids)
    return [[True] * len(m) if i in ids else list(m) for i, m in enumerate(masks)]


def render(inst, masks):
    return " ".join(w for ws, m in zip(span_words(inst), masks, strict=True) for w, k in zip(ws, m, strict=True) if k)


def matched_placebo(inst, masks, target_ids, exclude, rng, slack=2):
    """For each target span, pick a random not-fully-kept span outside `exclude`, without repeats, whose
    length is within `slack` words of the target. If there is none, take the closest length (ties at
    random). Returns [(target, placebo), ...]; a target is left out if no spans remain.
    The spans go back with restore(), so they keep their source positions."""
    ln = [len(w) for w in span_words(inst)]
    pool, pairs = [i for i in not_verbatim(masks) if i not in exclude], []
    for t in target_ids:
        if not pool:
            break
        gap = {i: abs(ln[i] - ln[t]) for i in pool}
        best = max(slack, min(gap.values()))
        pick = rng.choice([i for i in pool if gap[i] <= best])
        pairs.append((t, pick))
        pool.remove(pick)
    return pairs


def noncritical_constraints(inst):
    """Constraint clauses (not neutral, not the base rule) whose removal alone does not change the label.
    They may belong to the minimal sufficient set: when y = A, nearly every clause does."""
    crit = set(inst["gold_critical"])
    return {s["id"] for s in inst["spans"] if s["category"] not in ("neutral", "rule") and s["id"] not in crit}


def kept_fraction(masks):
    return [sum(m) / len(m) for m in masks]


def omitted(masks, tau):
    return [i for i, f in enumerate(kept_fraction(masks)) if f < tau]


def not_verbatim(masks):
    return [i for i, f in enumerate(kept_fraction(masks)) if f < 1.0]


def n_keep(n, ratio):
    """floor(r*n), at least 1. The small tolerance avoids float error just below a whole number."""
    return min(n, max(1, math.floor(ratio * n + 1e-9)))


def random_masks(inst, ratio, seed):
    """Random baseline, same as RandomPruning in the original notebook."""
    n = sum(len(w) for w in span_words(inst))
    k = n_keep(n, ratio)
    return from_flat(inst, set(random.Random(seed).sample(range(n), k)))
