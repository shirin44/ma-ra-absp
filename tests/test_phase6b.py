import json

import numpy as np
from test_phase5 import L, make_env
from test_phase6 import P6, Agents, data, first_id  # noqa: F401  (data is a fixture)

from maraabsp.agents import decide_challenge as dc
from maraabsp.experiments import phase6b as p6b
from maraabsp.experiments.phase5_report import Boot
from maraabsp.experiments.phase6b_report import h3b

C = {"note_grid": [256, 384, 512, 768, 1024], "max_truncation": 0.10}


def test_argmax_maps_missing_information_to_escalate():
    assert p6b.argmax([-0.1, -3.0, -3.0]) == "A"
    assert p6b.argmax([-3.0, -0.1, -3.0]) == "D"
    assert p6b.argmax([-3.0, -3.0, -0.1]) == "H"
    assert p6b.argmax([-0.6, -0.9, -5.0]) == "A"        # p(A) well below the cost-sensitive threshold: argmax still approves


def test_note_limit_is_the_smallest_with_under_ten_percent_cut_off():
    lengths = [100] * 85 + [300] * 10 + [600] * 5          # tokens per note at the 1,024 check, all ended by an end token
    limit, rates, ok = p6b.choose_limit(lengths, [False] * 100, C)
    assert ok and limit == 384 and rates[256] == 0.15 and rates[384] == 0.05
    assert p6b.choose_limit([256] * 10, [False] * 10, C)[0] == 256     # exactly the limit, with its end token, is not cut off
    limit, rates, ok = p6b.choose_limit([1024] * 20, [True] * 20, C)
    assert not ok and limit == 1024 and rates[1024] == 1.0


def test_dc_uses_the_rule_it_is_given_for_both_decisions(data):  # noqa: F811
    seen = []

    def rule(lp):
        seen.append(lp)
        return "A"
    for x in data[:8]:
        env = make_env(x, r=0.2)
        m = Agents(reply=lambda u: first_id(u))
        q = dc.run(env, m, 1.0, L, P6, rule=rule)
        assert q.d0 == "A" and (q.d1 in (None, "A")) and q.d in ("A", "H")
        assert q.d == "H" or not q.disputed
    assert seen


def test_dc_escalates_only_after_an_objection_in_the_one_round(data):  # noqa: F811
    for objection in (False, True):
        for x in data[:8]:
            env = make_env(x, r=0.2)
            q = dc.run(env, Agents(reply=lambda u: first_id(u), objection=objection), 1.0, L, P6, rule=p6b.argmax)
            if q.flagged:
                assert q.disputed == objection and (q.d == "H") == (objection or q.d1 == "H")
            else:
                assert q.d == q.d0 and not q.disputed


def test_h3b_needs_all_conditions_and_credits_challengers_only_against_p1():
    n = 200
    clusters = [f"c{i // 2}" for i in range(n)]
    boot = Boot(clusters, 2000, 1)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 1.5, n)
    loss = {p6b.ABSP: base + 1.0, p6b.B6: base + 1.0, p6b.P1: base + 0.5, p6b.DC: base, p6b.ORACLE: base - 0.2}
    unsafe = {m: np.zeros(n) for m in loss}
    for m in (p6b.ABSP, p6b.B6, p6b.P1):
        unsafe[m][:60] = 1
    H = h3b(loss, unsafe, boot, 0.3)
    assert H["verdict"] == "SUPPORTED" and H["challengers_credited"] and abs(H["fraction_closed"] - 1 / 1.2) < 1e-9
    loss[p6b.P1] = base.copy()
    H = h3b(loss, unsafe, boot, 0.3)
    assert H["verdict"] == "NOT SUPPORTED" and not H["c1"] and not H["challengers_credited"]
    loss[p6b.P1] = base + 0.5
    unsafe[p6b.P1][:] = 0
    assert h3b(loss, unsafe, boot, 0.3)["verdict"] == "NOT SUPPORTED"


def test_h3b_test_split_is_new():
    import pathlib
    if not pathlib.Path("data/h3b_test.jsonl").exists():
        return
    old = {(json.loads(s)["context"], json.loads(s)["query"]) for f in ("p5_test", "p5_dev", "p5_train", "p5_cal", "main")
           for s in open(f"data/{f}.jsonl")}
    assert not any((json.loads(s)["context"], json.loads(s)["query"]) in old for s in open("data/h3b_test.jsonl"))
