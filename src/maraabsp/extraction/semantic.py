"""Semantic extractor: kappa_i = category whose prototype sentences are most similar to the span
(mean of the top K cosine similarities, using the same encoder as rho). The prototypes are generic
sentences and are not taken from any benchmark phrase set. Developed on dev2 only.

Edges need no cue words: exception <-> the most similar constraint span (both directions); among threshold spans, one
without digits is the boundary clause of the most similar one with digits (threshold -> boundary)."""
import re
import time

import numpy as np

from .extractor import Extraction, Extractor

TOP_K = 2
PROTOTYPES = {
 "rule": ["This type of request is generally allowed when all the conditions are fulfilled.",
          "Requests that comply with the whole policy will be granted.",
          "The activity may proceed as long as every requirement is met."],
 "threshold": ["The amount may be at most 300.", "Values above 50 are too high.",
               "There is an upper limit of 1000 on the quantity.",
               "An amount that is exactly at the limit counts as allowed.",
               "A value equal to the maximum is treated as being too large."],
 "exception": ["This requirement is waived for urgent cases.", "Special cases are exempt from the condition.",
               "The restriction does not cover emergencies.", "In a crisis, the usual condition can be ignored."],
 "prerequisite": ["The applicant has to hand in a document before starting.", "A completed course is needed first.",
                  "You need to have a certificate in advance.", "Nothing can begin until the form has been supplied."],
 "authorization": ["A manager has to approve this.", "The director's consent is needed.",
                   "It needs to be signed off by a supervisor.", "Permission from an official is needed."],
 "temporal": ["It has to be sent in within two weeks of the event.", "The time window ends 10 days after the date.",
              "Late submissions after 20 days are too late.", "There are 45 days to file it."],
 "negation": ["People in this group are not allowed to apply.", "Certain types of people are banned.",
              "Applicants of this kind are excluded and refused.", "This class of person can never do this."],
 "conjunctive": ["Two documents are needed together, the form and the list.",
                 "Attach the report plus the certificate; having only one is insufficient.",
                 "The first item and the second item are each needed."],
 "neutral": ["The office can be contacted with general questions.", "Background information is available online.",
             "The team publishes a newsletter and reports.", "This document was revised and is stored in a library.",
             "The department changed its location.", "The layout of this document follows a template."],
}


class SemanticExtractor(Extractor):
    def __init__(self, encoder="sentence-transformers/all-MiniLM-L6-v2", rho_min=0.3):
        super().__init__(encoder, rho_min)
        self.cats = list(PROTOTYPES)
        self.protos = {c: self.enc.encode(PROTOTYPES[c], normalize_embeddings=True, show_progress_bar=False)
                       for c in self.cats}

    def __call__(self, inst):
        t0 = time.perf_counter()
        texts = [s["text"] for s in inst["spans"]]
        batch = texts + [inst["query"]]
        E = self.enc.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        S, q = E[:-1], E[-1]
        rho = np.clip(S @ q, 0, 1).astype(float).tolist()
        scores = np.stack([np.sort(S @ self.protos[c].T, axis=1)[:, -TOP_K:].mean(1) for c in self.cats], axis=1)
        kappa = [self.cats[i] for i in scores.argmax(1)]
        per_text = [len(x) for x in self.enc.tokenizer(batch, truncation=True,
                                                       max_length=self.enc.max_seq_length)["input_ids"]]
        n_tok = int(sum(per_text))
        M = [i for i in range(len(texts)) if kappa[i] not in ("neutral", "rule") and rho[i] > self.rho_min]
        return Extraction(kappa, rho, self._edges(texts, kappa, S), M, n_tok, time.perf_counter() - t0, per_text[-1], S @ S.T)

    @staticmethod
    def _edges(texts, kappa, S):
        sim, edges = S @ S.T, []
        for i in range(len(texts)):
            if kappa[i] == "exception":
                heads = [j for j in range(len(texts)) if kappa[j] not in ("neutral", "exception", "rule")]
                if heads:
                    h = max(heads, key=lambda j: sim[i, j])
                    edges += [(i, h), (h, i)]
            elif kappa[i] == "threshold" and not re.search(r"\d", texts[i]):
                heads = [j for j in range(len(texts)) if j != i and kappa[j] == "threshold" and re.search(r"\d", texts[j])]
                if heads:
                    edges.append((max(heads, key=lambda j: sim[i, j]), i))
        return edges
