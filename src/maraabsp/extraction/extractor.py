"""Rule-based extractor X_psi. For each span it predicts a category kappa_i and a query relevance
rho_i, then dependency edges and the mandatory set M. It sees only span text and the query.

The cue lexicon was written using PHRASES['dev'] only. The test families use different phrasings.
LIMITATION: the same author wrote the benchmark and both phrase sets, so this reduces
circularity but does not remove it."""
import re
import time
from dataclasses import dataclass

import numpy as np

# Checked in this order; the first match wins.
CUES = [
    ("exception", r"\bhowever\b|\bexcept\b|\bexempt\b|\bunless\b|does not apply"),
    ("negation", r"\bnot permitted\b|\bcannot\b|\bprohibited\b|\bforbidden\b|\bmay not\b"),
    ("authorization", r"\bapproved by\b|\bapproval\b|\bauthori[sz]ed by\b"),
    ("temporal", r"\bwithin \d+ (?:days|hours|weeks)\b|\bdeadline\b"),
    ("threshold", r"\bexceed|\bmaximum\b|\bminimum\b|\bat most\b|\bequal to the limit\b"),
    ("conjunctive", r"\bboth\b.*\band\b|\bas well as\b"),
    ("prerequisite", r"\bmust first\b|\bis required\b|\bbefore\b"),
    ("rule", r"\bis permitted\b|\bis allowed\b|\ball conditions\b"),
]
STOP = set("a an and are as at be by for from has if in is it its must not of on or that the this to when who with does do case cases".split())


def content(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP}


@dataclass
class Extraction:
    kappa: list
    rho: list
    edges: list      # (i, j): keeping i requires j
    mandatory: list
    tokens: int      # encoder tokens processed (part of C_init)
    latency: float
    query_tokens: int = 0   # the part of `tokens` spent on the query
    sim: object = None      # cosine similarity between spans (n x n), from the same embeddings as rho


def categorize(text):
    low = text.lower()
    return next((cat for cat, pat in CUES if re.search(pat, low)), "neutral")


def predict_edges(texts, kappa):
    """Match each exception, and each limit-boundary clause, to the constraint that shares the most
    key terms with it (ties: nearest). Edges: exception <-> that clause (both directions);
    threshold -> boundary clause."""
    edges = []
    for i, t in enumerate(texts):
        if kappa[i] == "exception":
            heads = [j for j in range(len(texts)) if kappa[j] not in ("neutral", "exception", "rule")]
        elif kappa[i] == "threshold" and "equal to" in t.lower():
            heads = [j for j in range(len(texts)) if kappa[j] == "threshold" and j != i]
        else:
            continue
        scored = [(len(content(t) & content(texts[j])), -abs(i - j), j) for j in heads]
        scored = [s for s in scored if s[0] > 0]
        if scored:
            j = max(scored)[2]
            edges += [(i, j), (j, i)] if kappa[i] == "exception" else [(j, i)]
    return edges


class Extractor:
    def __init__(self, encoder="sentence-transformers/all-MiniLM-L6-v2", rho_min=0.3):
        from sentence_transformers import SentenceTransformer
        self.enc, self.rho_min = SentenceTransformer(encoder, device="cpu"), rho_min

    def __call__(self, inst):
        t0 = time.perf_counter()
        texts = [s["text"] for s in inst["spans"]]
        kappa = [categorize(t) for t in texts]
        batch = texts + [inst["query"]]
        E = self.enc.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        rho = np.clip(E[:-1] @ E[-1], 0, 1).astype(float).tolist()   # rho_i in [0, 1]
        per_text = [len(x) for x in self.enc.tokenizer(batch, truncation=True,
                                                       max_length=self.enc.max_seq_length)["input_ids"]]
        n_tok = int(sum(per_text))
        # "rule" is not one of the taxonomy's constraint types (Sections 3.4 and 4.3)
        M = [i for i in range(len(texts)) if kappa[i] not in ("neutral", "rule") and rho[i] > self.rho_min]
        return Extraction(kappa, rho, predict_edges(texts, kappa), M, n_tok, time.perf_counter() - t0, per_text[-1], E[:-1] @ E[:-1].T)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": p, "recall": r, "tp": tp, "fp": fp, "fn": fn}


def evaluate(insts, exts):
    """Precision and recall against the gold annotations."""
    out = {}
    cats = sorted({s["category"] for x in insts for s in x["spans"]})
    pairs = [(s["category"], k) for x, e in zip(insts, exts) for s, k in zip(x["spans"], e.kappa)]
    for c in cats:
        out[f"category:{c}"] = prf(sum(g == c == k for g, k in pairs), sum(k == c != g for g, k in pairs),
                                   sum(g == c != k for g, k in pairs))
    out["constraint vs neutral"] = prf(sum(g != "neutral" and k != "neutral" for g, k in pairs),
                                       sum(g == "neutral" and k != "neutral" for g, k in pairs),
                                       sum(g != "neutral" and k == "neutral" for g, k in pairs))

    def sets(name, gold, pred):
        tp = fp = fn = 0
        for x, e in zip(insts, exts):
            g, p = gold(x), pred(e)
            tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        out[name] = prf(tp, fp, fn)
    sets("dependency edges", lambda x: {tuple(e) for e in x["edges"]}, lambda e: set(e.edges))
    sets("M vs gold minimal set (strict)", lambda x: set(x["gold_minimal"]), lambda e: set(e.mandatory))
    sets("M vs gold critical spans", lambda x: set(x["gold_critical"]), lambda e: set(e.mandatory))
    return out
