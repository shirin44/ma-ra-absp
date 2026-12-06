"""Extra baselines for long-document decisions (MA-ABSP study).

LLMLingua2:     the released LLMLingua-2 token classifier (microsoft/llmlingua-2-xlm-roberta-large-meetingbank, MIT licence; Pan et al., 2024).
                Our use: word score = mean keep-probability (label 1) of the word's tokens, 510-token windows, and the top-B words kept
                in source order, so it runs at exactly the same word budget as every other method. (The official package also has
                force-kept tokens and a threshold mode, which we do not use.)
chain_of_agents_mc: Chain of Agents (Zhang et al., 2024) for multiple-choice questions: workers read consecutive chunks in order and
                pass a note; the manager answers from the last note. Uses the same worker prompt as `agents/chain_of_agents.py`.
"""
import numpy as np
import torch

from ..agents.chain_of_agents import MANAGER_EVIDENCE, WORKER

LLMLINGUA2 = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


class LLMLingua2:
    def __init__(self, model_id=LLMLINGUA2, device=None, window=510):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForTokenClassification.from_pretrained(model_id).to(self.device).eval()
        self.window = window

    def word_scores(self, words):
        """Keep-probability per word. Returns (scores, tokens processed)."""
        ids, owner = [], []
        for k, w in enumerate(words):
            t = self.tok.encode(w, add_special_tokens=False)
            ids += t
            owner += [k] * len(t)
        probs = np.zeros(len(ids))
        for a in range(0, len(ids), self.window):
            chunk = [self.tok.cls_token_id] + ids[a:a + self.window] + [self.tok.sep_token_id]
            with torch.no_grad():
                logits = self.model(input_ids=torch.tensor([chunk], device=self.device)).logits[0, 1:-1]
            probs[a:a + self.window] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
        s, n = np.zeros(len(words)), np.zeros(len(words))
        np.add.at(s, owner, probs)
        np.add.at(n, owner, 1)
        return s / np.maximum(n, 1), len(ids)

    def compress(self, words, budget):
        sc, n = self.word_scores(words)
        keep = set(np.argsort(sc)[-budget:].tolist())
        return " ".join(w for k, w in enumerate(words) if k in keep), n


def chain_of_agents_mc(sents, question, options, worker, chunk_words=1500, note_tokens=512):
    """Workers (a model with chat/generate) read chunks in order. Returns (last note, worker tokens, capped notes, number of workers)."""
    chunks, size = [], 0
    for s in sents:
        n = len(s.split())
        if not chunks or size + n > chunk_words:
            chunks.append([])
            size = 0
        chunks[-1].append(s)
        size += n
    note, tokens, capped = "None", 0, 0
    query = question + " Options: " + " | ".join(f"{l}) {o}" for l, o in zip("ABCD", options))
    for c in chunks:
        g = worker.generate(worker.chat("You summarize a text for other agents.", WORKER.format(chunk=" ".join(c), note=note, query=query)
                                        .replace("Is the following request permitted under the policy? ", "")), note_tokens)
        note = g["text"].strip() or "None"
        tokens += g["tokens_in"] + g["tokens_out"]
        capped += g["hit_cap"]
    return MANAGER_EVIDENCE.format(note=note), tokens, capped, len(chunks)
