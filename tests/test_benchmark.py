import pytest

from maraabsp.benchmark.build import generate
from maraabsp.benchmark.rules import critical_slots, f_star, possible_labels
from maraabsp.benchmark.templates import FAMILIES, NEW_FAMILIES, PHRASES, SPLITS

DIST = {"short": 4, "medium": 14, "long": 30}


@pytest.fixture(scope="module")
def data():
    return generate(400, SPLITS, 7, DIST, "t")


def slots_of(x, ids):
    return {x["spans"][i]["slot"] for i in ids}


def test_labels_reproduced_and_all_present(data):
    assert all(f_star(x["policy"], x["request"]) == x["label"] for x in data)
    assert {x["label"] for x in data} == {"A", "D", "I"}


def test_scenarios_give_the_intended_label(data):
    for x in data:
        if x["scenario"] != "counterfactual":
            assert x["label"] == x["scenario"][0], x["id"]


def test_offsets(data):
    for x in data:
        for s in x["spans"]:
            assert x["context"][s["start"]:s["end"]] == s["text"]


def test_literal_minimal_set_follows_section_3_as_first_written(data):
    from itertools import combinations
    for x in data:
        m = slots_of(x, x["gold_minimal_literal"])
        assert f_star(x["policy"], x["request"], m) == x["label"]
        for k in range(len(m)):      # no proper subset is sufficient
            for s in combinations(sorted(m), k):
                assert f_star(x["policy"], x["request"], s) != x["label"]


def test_minimal_set_fixes_the_label_and_every_span_is_needed(data):
    for x in data:
        m = slots_of(x, x["gold_minimal"])
        assert None not in m
        assert possible_labels(x["policy"], x["request"], m) == {x["label"]}
        for s in m:   # removing any one span means the label is no longer certified
            assert len(possible_labels(x["policy"], x["request"], m - {s})) > 1


def test_removing_a_critical_span_flips_the_label(data):
    for x in data:
        names = set(x["policy"]["slots"])
        assert slots_of(x, x["gold_critical"]) == set(critical_slots(x["policy"], x["request"]))
        for s in slots_of(x, x["gold_critical"]):
            assert f_star(x["policy"], x["request"], names - {s}) != x["label"]


def test_dropped_exception_turns_permit_into_deny(data):
    xs = [x for x in data if x["scenario"] == "A_exception"]
    assert xs
    for x in xs:
        assert "exception" in slots_of(x, x["gold_critical"])
        assert f_star(x["policy"], x["request"], set(x["policy"]["slots"]) - {"exception"}) == "D"


def test_counterfactual_pairs_differ_in_one_element(data):
    pairs = {}
    for x in data:
        if x["pair_id"]:
            pairs.setdefault(x["pair_id"], []).append(x)
    assert pairs
    assert {b["cf_kind"] for _, b in pairs.values()} == {"threshold", "exception", "negation", "authorization"}
    for a, b in pairs.values():
        assert a["label"] != b["label"] and a["split"] == b["split"]
        ndiff = sum(s["text"] != t["text"] for s, t in zip(a["spans"], b["spans"], strict=True))
        assert ndiff + (a["query"] != b["query"]) == 1


def test_splits_are_by_family_and_phrase_sets_are_disjoint(data):
    fams = [f for fl in SPLITS.values() for f in fl]
    assert len(fams) == len(set(fams)) == len(FAMILIES) - len(NEW_FAMILIES)
    assert not set(fams) & set(NEW_FAMILIES)      # the new families are in no split
    for x in data:
        assert x["family"] in SPLITS[x["split"]]
        assert x["phrase_set"] == ("test2" if x["split"] == "test" else "dev")
    for slot in PHRASES["dev"]:
        all_phrases = [p for ps in PHRASES.values() for p in ps[slot]]
        assert len(all_phrases) == len(set(all_phrases))
        assert len(PHRASES["test2"][slot]) == len(PHRASES["test"][slot])


def test_deterministic():
    assert generate(30, SPLITS, 3, DIST, "d") == generate(30, SPLITS, 3, DIST, "d")


def test_modified_clause_and_exception_need_each_other(data):
    from maraabsp.compression.dependency_select import closure
    seen = 0
    for x in data:
        s = x["policy"]["slots"]
        if "exception" in s:
            seen += 1
            ids = {sp["slot"]: sp["id"] for sp in x["spans"] if sp["slot"]}
            exc, head = ids["exception"], ids[s["exception"]["modifies"]]
            edges = [tuple(e) for e in x["edges"]]
            assert exc in closure({head}, edges) and head in closure({exc}, edges)
    assert seen


def test_articles(data):
    import re
    for x in data:
        assert not re.search(r"\b[Aa] [aeiouAEIOU]", x["context"] + " " + x["query"])


def test_confirm_sample_follows_the_preregistration():
    from collections import Counter

    from maraabsp.benchmark.build import select_confirm
    main_set = generate(1200, SPLITS, 11, DIST, "c")
    s = select_confirm(main_set, 300, 1)
    assert [x["id"] for x in s] == [x["id"] for x in select_confirm(main_set, 300, 1)]
    assert len({x["id"] for x in s}) == len(s) <= 300 and len(s) >= 299
    assert {x["split"] for x in s} <= {"train", "dev"}
    assert {x["id"] for x in main_set if x["split"] == "dev"} <= {x["id"] for x in s}
    in_main, in_s = Counter(x["pair_id"] for x in main_set), Counter(x["pair_id"] for x in s)
    assert all(in_s[p] == in_main[p] for p in in_s if p)       # pairs are never split


def test_crossed_generator_puts_every_scenario_in_every_cell():
    from collections import Counter

    from maraabsp.benchmark.build import generate_crossed
    xs = generate_crossed(SPLITS["test"], ("test2",), 2, 5, DIST, "x", "test")
    base = [x for x in xs if x["scenario"] != "counterfactual"]
    cells = Counter((x["family"], x["length"], x["scenario"]) for x in base)
    assert len(cells) == len(SPLITS["test"]) * 3 * 4 and set(cells.values()) == {2}
    assert all(f_star(x["policy"], x["request"]) == x["label"] for x in xs)
    assert all(x["label"] == x["scenario"][0] for x in base)
    ids = Counter(x["pair_id"] for x in xs if x["pair_id"])
    assert set(ids.values()) == {2} and len({x["id"] for x in xs}) == len(xs)


def test_long_policies_and_their_short_controls():
    from maraabsp.benchmark.build import generate_long
    from maraabsp.benchmark.rules import f_star
    L, S = generate_long(SPLITS["test"][:1], "test2", [1100, 2900], 2, 5, 14)
    assert [x["id"] for x in L] == [x["id"] for x in S] and {x["label"] for x in L} == {"A", "D", "I"}
    for a, b in zip(L, S, strict=True):
        assert (a["policy"], a["request"], a["query"], a["label"]) == (b["policy"], b["request"], b["query"], b["label"])
        assert f_star(a["policy"], a["request"]) == a["label"]
        n = len(a["context"].split())
        target = int(a["length"].split("_")[1])
        assert 1000 <= n <= 3000 and target <= n <= target + 30
        assert len({s["text"] for s in a["spans"]}) == len(a["spans"])              # no repeated clause
        rules = lambda x: sorted(s["text"] for s in x["spans"] if s["slot"])
        assert rules(a) == rules(b)
        for s in a["spans"]:
            if s["text"].startswith("For a"):
                assert s["category"] == "neutral" and " only, " in s["text"]
    by = {}
    for x in L:
        if x["pair_id"]:
            by.setdefault(x["pair_id"], []).append(x)
    for a, b in by.values():
        assert sum(s["text"] != t["text"] for s, t in zip(a["spans"], b["spans"], strict=True)) + (a["query"] != b["query"]) == 1
