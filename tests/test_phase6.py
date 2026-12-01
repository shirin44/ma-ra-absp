import numpy as np
import pytest
from test_phase5 import CFG, L, FakeModel, make_env

from maraabsp.acquisition.env import Cost, public_view
from maraabsp.agents import chain_of_agents as coa
from maraabsp.agents import decide_challenge as dc
from maraabsp.benchmark.build import generate_crossed
from maraabsp.benchmark.templates import SPLITS

P6 = {"challenger_types": ["exception", "prerequisite", "negation", "threshold", "authorization", "temporal"],
      "challenger_chunk_words": 25, "challenger_max_tokens": 32, "challenger_max_ids": 5,
      "chain_chunk_words": 40, "chain_note_tokens": 256}
LABELS = ["PERMITTED", "FORBIDDEN", "UNKNOWN"]


class Agents(FakeModel):
    """Stand-in model. `reply(user)` gives a challenger's output; `objection` is its review answer."""

    def __init__(self, reply=lambda u: "NONE", objection=False):
        self.reply, self.objection, self.prompts = reply, objection, []

    def chat(self, system, user):
        return user

    def generate(self, text, n):
        self.prompts.append(text)
        return {"text": self.reply(text), "tokens_in": 100, "tokens_out": 7, "hit_cap": False, "latency": 0.5}

    def choose(self, text, labels):
        self.prompts.append(text)
        lp = [-1.0, -0.1] if self.objection else [-0.1, -1.0]
        return {"logp": lp if len(labels) == 2 else [-2.0, -0.2, -2.5], "tokens": 60, "latency": 0.2}


@pytest.fixture(scope="module")
def data():
    return generate_crossed(SPLITS["train"][:2], ("dev",), 1, 9, {"medium": 14}, "v", "train")


def first_id(text):
    return text.split("were left out when the decision was proposed:\n")[1].split("]")[0].strip("[")


def test_parse_ids_only_accepts_ids_from_the_chunk():
    assert dc.parse_ids("4, 17, 4 and 99", {4, 17}, 5) == ([4, 17], 1)
    assert dc.parse_ids("NONE", {1}, 5) == ([], 0)
    assert dc.parse_ids("1,2,3,4,5,6", set(range(10)), 5)[0] == [1, 2, 3, 4, 5]


def test_chunks_cover_every_span_once_in_order_within_the_limit():
    ids, ln = [0, 2, 3, 5, 8], {0: 10, 2: 9, 3: 30, 5: 4, 8: 5}
    ch = dc.make_chunks(ids, ln, 20)
    assert [i for c in ch for i in c] == ids and ch == [[0, 2], [3], [5, 8]]
    assert dc.make_chunks([], ln, 20) == []


def test_no_flags_keeps_the_proposal_and_makes_no_second_decision(data):
    for x in data[:12]:
        env, m = make_env(x, r=0.2), Agents()
        r = dc.run(env, m, 1.0, L, P6)
        assert (r.d, r.d1, r.flagged, r.disputed) == (r.d0, None, [], False)
        assert r.cost.calls == 1 and r.cost.agent_calls == len(r.challengers)
        assert r.cost.agent_tokens == 107 * len(r.challengers)


def test_challengers_read_only_omitted_spans_of_the_six_types(data):
    for x in data[:12]:
        env, m = make_env(x, r=0.2), Agents()
        r = dc.run(env, m, 1.0, L, P6)
        shown = [i for c in r.challengers for i in c["chunk"]]
        want = [i for i in range(env.n) if i not in env.sel.ids and env.ext.kappa[i] in P6["challenger_types"]]
        assert shown == want
        assert all(dc.ACTION[r.d0] in p for p in m.prompts)


def test_flags_restore_closed_spans_and_agreement_keeps_the_new_decision(data):
    seen = 0
    for x in data:
        env = make_env(x, r=0.2)
        r = dc.run(env, Agents(reply=lambda u: first_id(u) + ", 9999"), 1.0, L, P6)
        if not r.challengers:
            continue
        seen += 1
        assert r.flagged and set(r.flagged) <= r.E and set(env.sel.ids) <= r.E and env.verify(r.E)
        assert all(c["invalid_ids"] == 1 and c["review"] == "AGREE" for c in r.challengers)
        assert not r.disputed and r.d == r.d1 and r.cost.calls == 2
        assert r.cost.agent_calls == 2 * len(r.challengers)       # one challenge and one review each
    assert seen > 5


def test_a_remaining_objection_escalates_after_one_round(data):
    for x in data:
        env = make_env(x, r=0.2)
        r = dc.run(env, Agents(reply=first_id, objection=True), 1.0, L, P6)
        if r.challengers:
            assert r.disputed and r.d == "H" and r.cost.calls == 2


def test_chain_reads_every_chunk_in_order_and_the_manager_sees_only_the_last_note(data):
    x = public_view(data[0])
    m = Agents(reply=lambda u: f"note {u.count('note')}")
    r = coa.run(x, m, LABELS, P6)
    n = len(r.notes)
    assert n > 1 and r.cost.agent_calls == n and r.cost.calls == 1 and len(m.prompts) == n + 1
    assert "previous source text: None" in m.prompts[0] and f"previous source text: {r.notes[0]}" in m.prompts[1]
    assert all(sum(s["text"] in p for p in m.prompts[:-1]) >= 1 for s in x["spans"])
    assert r.notes[-1] in m.prompts[-1] and not any(s["text"] in m.prompts[-1] for s in x["spans"])
    assert r.cost.proxy_tokens == r.cost.encoder_tokens == 0


def test_agent_tokens_count_in_every_cost_view():
    c = Cost(proxy_tokens=300, encoder_tokens=360, query_encoder_tokens=60, decision_tokens=250, agent_tokens=1000)
    assert (c.view_a(), c.view_b(), c.view_c()) == (1910, 1610, 1310)
    assert np.isclose(c.view_b(10), 1640) and CFG["k"] == 8


# ---- H3 rules and the report
def _case(n=60):
    from maraabsp.experiments.phase5_report import Boot
    return Boot([f"c{i // 2}" for i in range(n)], 2000, 1), n


def _losses(n, **means):
    """Deterministic 0/1 losses with the given means, spread evenly over the cases."""
    from maraabsp.experiments import phase6 as p6
    names = {"absp": p6.ABSP, "b6": p6.B6, "dc": p6.DC, "oracle": p6.ORACLE, "p1": p6.P1, "esc": p6.ESC}
    return {names[k]: (np.arange(n) < round(v * n)).astype(float) for k, v in means.items()}


def test_h3_needs_all_three_conditions():
    from maraabsp.experiments.phase6_report import h3
    boot, n = _case()
    good = h3(_losses(n, absp=.8, b6=.7, dc=.3, oracle=.2), boot, 0.5)
    assert good["verdict"] == "SUPPORTED" and good["fraction_closed"] == pytest.approx(5 / 6)
    assert h3(_losses(n, absp=.3, b6=.7, dc=.3, oracle=.1), boot, 0.5)["c1"] is False
    worse_b6 = h3(_losses(n, absp=.8, b6=.3, dc=.3, oracle=.2), boot, 0.5)
    assert not worse_b6["c2"] and worse_b6["c1"] and worse_b6["verdict"] == "NOT SUPPORTED"


def test_gap_rule_uses_the_point_estimate_and_needs_a_clear_gap():
    from maraabsp.experiments.phase6_report import h3
    boot, n = _case()
    half = h3(_losses(n, absp=.8, b6=.9, dc=.5, oracle=.2), boot, 0.5)
    assert half["fraction_closed"] == pytest.approx(0.5) and half["c3"]
    under = h3(_losses(n, absp=.8, b6=.9, dc=.55, oracle=.2), boot, 0.5)
    assert under["fraction_closed"] < 0.5 and not under["c3"] and under["verdict"] == "NOT SUPPORTED"
    none = h3(_losses(n, absp=.5, b6=.9, dc=.1, oracle=.5), boot, 0.5)
    assert not none["gap_clear"] and none["fraction_closed"] is None and not none["c3"]


def test_required_statements_appear_when_needed():
    from maraabsp.experiments.phase6_report import required_statements
    boot, n = _case()
    _, s = required_statements(_losses(n, dc=.5, p1=.5, esc=.5), boot)
    assert len(s) == 2 and "no clear evidence that the challengers help" in s[0] and "always escalating" in s[1]
    assert required_statements(_losses(n, dc=.2, p1=.6, esc=.8), boot)[1] == []


def test_matched_coverage_ranks_disputed_cases_last():
    from maraabsp.experiments.phase6_report import matched
    sure, unsure = np.log([.01, .98, .01]).tolist(), np.log([.3, .4, .3]).tolist()
    rows = [dict(y="D", logp=sure, temperature=1.0, disputed=True), dict(y="A", logp=unsure, temperature=1.0, disputed=False)]
    assert matched(rows, 0.5, L).tolist() == [1, 2]       # the undisputed case is taken (wrongly denied); the disputed one is escalated


def test_diagnostics_count_flags_against_gold():
    from maraabsp.experiments.phase6_report import diagnostics
    row = dict(id="x", y="A", E0=[0, 1], E=[0, 1, 5, 6], flagged=[5, 7], overrun=True, disputed=False, d0="D", d="A",
               challengers=[dict(chunk=[5, 7], flags=[5, 7], invalid_ids=1, hit_cap=False, output="5, 7, 99", review="AGREE"),
                            dict(chunk=[8], flags=[], invalid_ids=0, hit_cap=False, output="NONE", review=None)])
    d = diagnostics([row], {"x": dict(label="A", gold_critical=[0, 5, 6], gold_minimal=[0, 5, 7])})
    assert d["flag precision, gold-critical"] == 0.5 and d["flag precision, gold minimal set"] == 1.0
    assert d["flag rate, challengers"] == 0.5 and d["flag rate, cases"] == 1.0
    assert d["omitted critical spans shown to a challenger"] == 0.5 and d["omitted critical spans flagged"] == 0.5
    assert d["omitted critical spans restored (with closure)"] == 1.0
    assert d["counts"]["became_correct"] == 1 and d["counts"]["unparsed"] == 0 and d["counts"]["invalid"] == 1


def test_phase6_test_is_refused_before_the_freeze():
    import pathlib
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "maraabsp.experiments.phase6", "test", "--model", "dev", "--tag", "pytest_guard6"],
                       capture_output=True, text=True)
    d = pathlib.Path("results/phase6/pytest_guard6")
    if d.exists():
        d.rmdir()
    assert r.returncode != 0 and "TEST RUN REFUSED" in r.stderr and "not committed" in r.stderr


def test_low_coverage_rule_ignores_always_escalate():
    from maraabsp.experiments import phase6 as p6
    from maraabsp.experiments.phase6_report import low_coverage
    rows = [{"method": p6.ESC, "coverage": 0.0}, {"method": p6.DC, "coverage": 0.05}, {"method": p6.FULL, "coverage": 0.0}]
    assert low_coverage(rows)
    assert not low_coverage(rows + [{"method": p6.ABSP, "coverage": 0.06}])


def test_exploratory_argmax_ignores_temperature_but_keeps_disputes():
    from maraabsp.experiments import phase6 as p6
    from maraabsp.experiments.phase5_report import Boot
    from maraabsp.experiments.phase6_report import argmax_analysis
    lp = np.log([.02, .97, .01]).tolist()
    rows = lambda disputed: [dict(y="D", d="H", logp=lp, temperature=40.0, disputed=disputed)] * 4
    by = {m: rows(False) for m in (p6.FULL, p6.ABSP, p6.P1, p6.P2, p6.B6, p6.ORACLE, p6.ORACLE_E0)}
    by[p6.ESC] = [dict(y="D", d="H", logp=None, temperature=None, disputed=False)] * 4
    by[p6.DC] = rows(True)
    r = {o["method"]: o for o in argmax_analysis(by, Boot(list("abcd"), 100, 0), L)["outcomes"]}
    assert r[p6.FULL]["loss"] == 0 and r[p6.FULL]["coverage"] == 1
    assert r[p6.DC]["loss"] == 1 and r[p6.DC]["coverage"] == 0 and r[p6.ESC]["loss"] == 1
