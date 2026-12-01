"""ABSP word scoring with a DistilGPT2 proxy.

Both variants: whitespace words, each tokenised with a leading space; attention averaged over layers
and heads; word score = mean token score; keep floor(r*n) words (at least 1) in source order.
score_norm:
  "normalized"  The published method (Eqs. 5-7) and Section 4.2 of this paper, i.e. "original ABSP":
                gamma_j = (1/(T-j+1)) * sum_{i>=j} Abar[i,j], where T is the chunk's length.
                Chunks have at most `window` tokens and are cut only between words.
  "column_sum"  Side result only, matching ABSP_thesis.ipynb: gamma_j = sum_i Abar[i,j], fixed-size
                chunks that may split a word.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .evidence import from_flat, n_keep, span_words


def column_scores(abar, score_norm):
    s = abar.sum(axis=0)           # causal attention: rows i < j are zero
    if score_norm == "normalized":
        return s / np.arange(len(s), 0, -1)
    if score_norm == "column_sum":
        return s
    raise ValueError(score_norm)


def chunk_bounds(spans, total, window, at_words):
    """Token ranges of the chunks. With at_words=True, no word is split across two chunks."""
    if not at_words:
        return [(a, min(a + window, total)) for a in range(0, total, window)]
    out, start = [], 0
    for a, b in spans:
        if b - a > window:
            raise ValueError("a single word is longer than the attention window")
        if b - start > window:
            out.append((start, a))
            start = a
    return out + ([(start, total)] if total > start else [])


class ABSP:
    def __init__(self, model_id="distilbert/distilgpt2", window=480):
        self.model_id, self.window = model_id, window
        self.tok = AutoTokenizer.from_pretrained(model_id)
        # "eager" because SDPA attention does not return attention weights
        self.model = AutoModel.from_pretrained(model_id, attn_implementation="eager").eval()
        self._cache = {}

    def _columns(self, words, at_words):
        ids, spans = [], []
        for w in words:
            t = self.tok.encode(" " + w, add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(t)))
            ids += t
        abars = []
        for a, b in chunk_bounds(spans, len(ids), self.window, at_words):
            chunk = ids[a:b]
            if len(chunk) < 2:
                abars.append(None)
                continue
            with torch.no_grad():
                out = self.model(input_ids=torch.tensor([chunk]), output_attentions=True)
            abars.append(torch.stack(out.attentions).squeeze(1).mean((0, 1)).float().numpy())
        return abars, spans, len(ids)

    def score_words(self, inst, score_norm="normalized"):
        """Returns (word scores, proxy tokens processed)."""
        words = [w for ws in span_words(inst) for w in ws]
        key = (tuple(words), score_norm)
        if key not in self._cache:
            abars, spans, n = self._columns(words, at_words=score_norm == "normalized")
            tok = np.concatenate([np.ones(1) if A is None else column_scores(A, score_norm) for A in abars])
            self._cache[key] = (np.array([tok[a:b].mean() for a, b in spans]), n)
        return self._cache[key]

    def compress(self, inst, ratio, score_norm="normalized"):
        """Returns (masks, proxy tokens processed)."""
        scores, n = self.score_words(inst, score_norm)
        k = n_keep(len(scores), ratio)
        return from_flat(inst, set(np.argsort(scores)[-k:].tolist())), n
