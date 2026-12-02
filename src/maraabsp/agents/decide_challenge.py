"""Decide-Challenge (PHASE6_PLAN.md).

1. The decider proposes d0 from the compressed evidence E_0 (P1's spans), using the cost-sensitive rule.
2. Each challenger reads one chunk of omitted spans that the extractor predicts to be one of six constraint types.
   Given d0, it returns the IDs of spans that would overturn d0 or show that information is missing.
   Output is capped. Only IDs from its own chunk count, and at most `challenger_max_ids` are used.
3. No valid flags: keep d0. Otherwise, restore the flagged spans and their closure, and decide again (d1).
   Each challenger that flagged a span then sees the new evidence and d1, and answers AGREE or OBJECT.
   Any OBJECT escalates; otherwise the result is d1. There is only one round.

Only the request, span texts and the extractor's output are used, never labels or gold annotations."""
import re
from dataclasses import dataclass, field

from ..compression.dependency_select import closure
from ..decision.loss import decide
from ..decision.model import probs

ACTION = {"A": "PERMIT the request", "D": "DENY the request", "H": "send the request to a person for review"}
SYSTEM = "You check a proposed decision about a request against policy clauses."
CHALLENGE = """Request:
{query}

Proposed decision: {action}.

These clauses were left out when the decision was proposed:
{clauses}

Which of these clauses apply to this request and would change the proposed decision, or show that a fact needed for the decision is missing?
Ignore clauses about other kinds of request.
Reply with only the clause IDs, separated by commas, for example: 4, 17. If there are none, reply: NONE"""
REVIEW = """Policy:
{evidence}

Request:
{query}

Proposed decision: {action}.

You raised these clauses, which are now included in the policy above:
{clauses}

Is the proposed decision right, given the policy and the facts stated in the request? Answer with one word: AGREE or OBJECT."""
REVIEW_LABELS = ("AGREE", "OBJECT")


def parse_ids(text, allowed, limit):
    """Returns (valid IDs, in order and without repeats, up to `limit`; number of distinct IDs not in `allowed`)."""
    seen = list(dict.fromkeys(int(x) for x in re.findall(r"\d+", text)))
    return [i for i in seen if i in allowed][:limit], sum(i not in allowed for i in seen)


def make_chunks(ids, lengths, max_words):
    """Consecutive groups of at most max_words words (a longer span gets its own chunk)."""
    out, size = [], 0
    for i in ids:
        if not out or size + lengths[i] > max_words:
            out.append([])
            size = 0
        out[-1].append(i)
        size += lengths[i]
    return out


@dataclass
class DCResult:
    d: str
    d0: str
    d1: str | None
    logp0: list
    logp: list                 # from the last decider call
    E: frozenset
    disputed: bool
    flagged: list              # valid IDs, before closure
    challengers: list = field(default_factory=list)   # one record per challenger
    cost: object = None


def run(env, model, T, L, cfg, rule=None):
    """rule(logp) -> action. By default, the cost-sensitive rule at temperature T (Phase 6); H3b passes argmax."""
    cost, q = env.new_cost(), env.x["query"]
    rule = rule or (lambda lp: decide(probs(lp, T), L))
    texts = [s["text"] for s in env.x["spans"]]

    def decide_on(E):
        s = env.score(E)
        cost.decision_tokens += s["tokens"]
        cost.calls += 1
        cost.decision_latency += s["latency"]
        return s["logp"], rule(s["logp"])

    def clauses(ids):
        return "\n".join(f"[{i}] {texts[i]}" for i in ids)

    E0 = frozenset(env.sel.ids)
    logp0, d0 = decide_on(E0)
    omitted = [i for i in range(env.n) if i not in E0 and env.ext.kappa[i] in cfg["challenger_types"]]
    records = []
    for ids in make_chunks(omitted, env.lengths, cfg["challenger_chunk_words"]):
        g = model.generate(model.chat(SYSTEM, CHALLENGE.format(query=q, action=ACTION[d0], clauses=clauses(ids))),
                           cfg["challenger_max_tokens"])
        flags, bad = parse_ids(g["text"], set(ids), cfg["challenger_max_ids"])
        cost.agent_tokens += g["tokens_in"] + g["tokens_out"]
        cost.agent_calls += 1
        cost.agent_latency += g["latency"]
        records.append({"chunk": ids, "output": g["text"], "flags": flags, "invalid_ids": bad, "hit_cap": g["hit_cap"],
                        "review": None, "review_logp": None})
    flagged = sorted({i for r in records for i in r["flags"]})
    if not flagged:
        return DCResult(d0, d0, None, logp0, logp0, E0, False, [], records, cost)
    E1 = frozenset(E0 | closure(flagged, env.edges, env.use_edges))
    logp1, d1 = decide_on(E1)
    for r in records:
        if not r["flags"]:
            continue
        s = model.choose(model.chat(SYSTEM, REVIEW.format(evidence=env.evidence(E1), query=q, action=ACTION[d1],
                                                          clauses=clauses(r["flags"]))), REVIEW_LABELS)
        cost.agent_tokens += s["tokens"]
        cost.agent_calls += 1
        cost.agent_latency += s["latency"]
        r["review"], r["review_logp"] = REVIEW_LABELS[int(s["logp"][1] > s["logp"][0])], s["logp"]
    disputed = any(r["review"] == "OBJECT" for r in records)
    return DCResult("H" if disputed else d1, d0, d1, logp0, logp1, E1, disputed, flagged, records, cost)
