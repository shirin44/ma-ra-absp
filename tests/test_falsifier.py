from types import SimpleNamespace

from maraabsp.experiments import feasibility_falsifier as ff


class Fake:
    """Stand-in model: approves unless the request mentions 'overseas'; the falsifier proposes one consistent and one contradicting fact."""

    def chat(self, system, user):
        return user

    def score(self, policy, query):
        return {"logp": [-0.1, -3.0, -3.0] if "overseas" not in query else [-3.0, -0.1, -3.0]}

    def generate(self, text, n):
        return {"text": "- The requester is an overseas reseller.\n- The amount is 99999."}

    def choose(self, text, labels):
        return {"logp": [-0.1, -3.0] if "99999" in text else [-3.0, -0.1]}


def test_facts_parsing():
    assert ff.facts("NONE") == []
    assert ff.facts("- a\n- b\n- c\n- d") == ["a", "b", "c"]
    assert ff.facts("1. a\n2) b") == ["a", "b"]


def test_game_escalates_when_a_consistent_fact_flips_the_decision():
    d, log = ff.play(Fake(), "policy", "A request.")
    assert d == "H" and log["d0"] == "A"
    assert [a["contradicts"] for a in log["attacks"]] == [False, True] and log["attacks"][0]["d"] == "D"


def test_game_keeps_denials_without_attacking():
    d, log = ff.play(Fake(), "policy", "An overseas request.")
    assert d == "D" and log["attacks"] == []


def test_all_runs_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ff, "sharc", lambda: {"dev": [{"id": f"s{i}", "tree": "t", "rule": "r", "query": "q", "y": "AID"[i % 3]} for i in range(6)],
                                              "eval": []})
    monkeypatch.chdir(pathlib_root())
    ff.cmd_all(SimpleNamespace(model="fake", limit=3, model_obj=Fake()))


def pathlib_root():
    import pathlib
    return pathlib.Path(__file__).resolve().parents[1]
