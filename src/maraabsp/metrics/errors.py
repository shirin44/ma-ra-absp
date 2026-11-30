"""Error metrics over rows holding y and d (and d_full for the compression metrics).

NOTE: Section 3 of the paper was not available. Every rate below is out of all N rows, and:
  e_comp     d_full is correct, but the compressed decision is wrong
  e_comp_UA  d_full != A, but the compressed decision is an unsafe approval (d = A, y != A)
  flip_rate  the compressed decision differs from d_full, whether or not d_full was right
CHECK THESE AGAINST SECTION 3 before reporting them."""
from ..decision.loss import CORRECT


def is_comp_error(r):
    return r["d_full"] == CORRECT[r["y"]] and r["d"] != CORRECT[r["y"]]


def is_comp_ua(r):
    return r["d_full"] != "A" and r["d"] == "A" and r["y"] != "A"


def summarize(rows, L):
    n = len(rows)
    if not n:
        return {}

    def rate(f):
        return sum(map(f, rows)) / n
    out = {"n": n,
           "accuracy": rate(lambda r: r["d"] == CORRECT[r["y"]]),
           "e_UA": rate(lambda r: r["d"] == "A" and r["y"] != "A"),
           "e_IR": rate(lambda r: r["d"] == "D" and r["y"] == "A"),
           "e_UD": rate(lambda r: r["d"] == "D" and r["y"] == "I"),
           "e_UE": rate(lambda r: r["d"] == "H" and r["y"] != "I"),
           "loss": sum(L[r["y"]][r["d"]] for r in rows) / n,
           "coverage": rate(lambda r: r["d"] != "H"),
           "escalation": rate(lambda r: r["d"] == "H")}
    if all("d_full" in r for r in rows):
        out.update(e_comp=rate(is_comp_error), e_comp_UA=rate(is_comp_ua),
                   flip_rate=rate(lambda r: r["d"] != r["d_full"]))
    return out
