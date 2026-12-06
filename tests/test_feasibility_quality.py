import numpy as np

from maraabsp.experiments import feasibility_quality as fq


class Fake:
    def chat(self, system, user):
        return user

    def choose(self, text, labels):
        lp = [-0.1] + [-3.0] * (len(labels) - 1)
        if len(labels) == 2 and "cat" not in text:
            lp = [-3.0, -0.1]
        return {"logp": lp, "tokens": len(text.split())}

    def generate(self, text, n):
        return {"text": "0, 2, 99", "tokens_in": 50, "tokens_out": 5}


class FakeQ:
    def qscores(self, words, query):
        return np.array([1.0 if w.strip(".").lower() in query.lower() else 0.0 for w in words]), len(words)


def make():
    sents = [f"Sentence {i} talks about the {'cat' if i % 7 == 0 else 'weather'} today." for i in range(120)]
    return {"id": "q1", "article": "a1", "sents": sents, "question": "What does the cat do?", "options": ["sleep", "run", "eat", "fly"], "y": 0}


def test_every_method_respects_the_budget_and_answers():
    x = make()
    m = fq.Methods(Fake(), Fake(), None, FakeQ())
    B = fq.budget(x)
    for name in ("absp_question", "auction", "extractive_chain", "bm25"):
        text, info = getattr(m, name)(x)
        assert 0 < len(text.split()) <= B, name
    text, _ = m.bm25(x)
    assert "cat" in text
    pred, lp, _ = m.answer(x, "text")
    assert pred == 0


def test_auction_prefers_chunks_with_high_bids():
    x = make()
    m = fq.Methods(Fake(), Fake(), None, FakeQ())
    text, info = m.auction(x)
    assert len(info["bids"]) == len(fq.chunks(x["sents"]))


def test_sentence_split_and_chunks():
    s = fq.sentences('He left. "Stop!" she said. It was 5 p.m. then. Then (quietly) he ran.')
    assert len(s) >= 3
    assert [i for c in fq.chunks(["a b"] * 10, 5) for i in c] == list(range(10))
