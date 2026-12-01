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
