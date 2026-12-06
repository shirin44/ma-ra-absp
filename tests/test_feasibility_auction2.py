from test_feasibility_quality import Fake, FakeQ, make

from maraabsp.experiments import feasibility_auction2 as fa
from maraabsp.experiments import feasibility_quality as fq


def test_clear_respects_budget_caps_and_taken_words():
    vals = {(0, ("a", 1)): 5.0, (0, ("a", 2)): 4.0, (1, ("b", 1)): 3.0, (1, ("b", 2)): 2.0}
    kept, price = fa.clear(vals, {0: 1, 1: 2}, 2, set())
    assert kept == {("a", 1), ("b", 1)} and price == 3.0
    kept, _ = fa.clear(vals, {0: 2, 1: 2}, 2, {("a", 1)})
    assert kept == {("a", 2), ("b", 1)}


def test_all_auctions_stay_within_budget():
    x = make()
    au = fa.Auction(fq.Methods(Fake(), Fake(), None, FakeQ()))
    B = fq.budget(x)
    for text, info in (au.one_round(x), au.two_round(x), au.two_round(x, share_evidence=False)):
        assert 0 < len(text.split()) <= B
    _, info = au.two_round(x)
    assert len(info["leading"]) == 2 and len(info["bids2"]) == len(fq.chunks(x["sents"]))
