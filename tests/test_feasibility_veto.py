from types import SimpleNamespace

from maraabsp.experiments import feasibility_veto as fv


class Fake:
    def __init__(self, name):
        self.name = name

    def chat(self, system, user):
        return user

    def generate(self, text, n):
        return {"text": '{"rules": [{"rule": [0], "modifiers": [1]}, {"rule": [2], "modifiers": []}]}'}

    def choose(self, text, labels):
        bad = "Nothing" in text and self.name != "mistralai/Mistral-7B-Instruct-v0.3"
        return {"logp": [-3.0, -0.1, -3.0] if bad else [-0.1, -3.0, -3.0]}

    def score(self, evidence, query):
        return {"logp": [-0.1, -3.0, -3.0]}


def test_parse_units_and_split():
    assert fv.parse_units('x {"rules": [{"rule": [0, 9], "modifiers": [1]}]} y', 3) == [[0, 1]]
    assert fv.parse_units("nonsense", 3) is None
    assert len(fv.split_sentences("You can get it if:\n* you live here\n* you are 18. Otherwise not.")) >= 3


def test_veto_needs_k_votes():
    r = {"decider": "A", "units_found_verdicts": [{"a": "MET", "b": "VIOLATED", "c": "MISSING"}]}
    assert fv.decide_with_veto(r, "units_found", 2) == "H"
    assert fv.decide_with_veto(r, "units_found", 3) == "A"
    assert fv.decide_with_veto({**r, "decider": "D"}, "units_found", 1) == "D"


def test_end_to_end_with_fake_models(monkeypatch):
    monkeypatch.setattr(fv, "sharc", lambda: {"dev": [{"id": f"s{i}", "tree": "t", "rule": "Rule one. Nothing else. Rule three.", "query": "q",
                                                       "y": "ADI"[i % 3]} for i in range(4)], "eval": []})
    models = {n: Fake(n) for n in fv.CHECKERS}
    fv.run(SimpleNamespace(limit=4), models)
    import json
    s = json.load(open(fv.OUT / "summary.json"))
    assert s["sharc"]["cases"] == 4 and "veto k=2 (found units)" in s["sharc"]
