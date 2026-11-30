"""ABSP word scoring, ported from ABSP_thesis.ipynb (cell 12).

Same as the notebook: whitespace words, each tokenised with a leading space, non-overlapping
windows of T tokens, attention averaged over layers and heads, word score = mean token score,
keep max(1, floor(r*n)) words in source order.
score_norm:
  "normalized"  gamma_j = (1/(T-j+1)) * sum_{i>=j} Abar[i,j]   (formula in the task prompt)
  "column_sum"  gamma_j = sum_i Abar[i,j]                      (the notebook's scoring)
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .evidence import from_flat, span_words


def column_scores(abar, score_norm):
    s = abar.sum(axis=0)           # causal attention: rows i < j are zero
    if score_norm == "normalized":
        return s / np.arange(len(s), 0, -1)
    if score_norm == "column_sum":
        return s
    raise ValueError(score_norm)


class ABSP:
    def __init__(self, model_id="gpt2", window=480):
        self.model_id, self.window = model_id, window
        self.tok = AutoTokenizer.from_pretrained(model_id)
        # "eager" because SDPA attention does not return attention weights
        self.model = AutoModel.from_pretrained(model_id, attn_implementation="eager").eval()
        self._cache = {}

    def _columns(self, words):
        ids, spans = [], []
        for w in words:
            t = self.tok.encode(" " + w, add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(t)))
            ids += t
        abars = []
        for a in range(0, len(ids), self.window):
            chunk = ids[a:a + self.window]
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
            abars, spans, n = self._columns(words)
            tok = np.concatenate([np.ones(1) if A is None else column_scores(A, score_norm) for A in abars])
            self._cache[key] = (np.array([tok[a:b].mean() for a, b in spans]), n)
        return self._cache[key]

    def compress(self, inst, ratio, score_norm="normalized"):
        """Returns (masks, proxy tokens processed)."""
        scores, n = self.score_words(inst, score_norm)
        k = max(1, int(len(scores) * ratio))
        return from_flat(inst, set(np.argsort(scores)[-k:].tolist())), n
