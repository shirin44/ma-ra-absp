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
