"""B6: Chain of Agents (Zhang et al., NeurIPS 2024), with no proxy model or encoder.

The whole policy is split into consecutive chunks. Workers run in order; each gets its chunk, the request and the
previous worker's note, and writes a new note. The manager sees only the last note. The worker and manager wording
follows the paper's query-based prompts (arXiv:2406.02818v1), with the policy task as the task requirement. The manager
answers in the same way as the other methods: the three status labels are scored, and the cost-sensitive rule chooses.
Adaptations: "None" stands in for the first worker's empty note, and notes are capped (the share that reach the cap is
reported)."""
from dataclasses import dataclass, field

from ..acquisition.env import Cost
from ..decision.model import SYSTEM as DECISION_SYSTEM
from ..decision.model import USER as DECISION_USER
from .decide_challenge import make_chunks

WORKER = """{chunk}

Here is the summary of the previous source text: {note}

Question: Is the following request permitted under the policy? {query}

You need to read current source text and summary of previous source text (if any) and generate a summary to include them both. Later, this summary will be used for other agents to answer the Query, if any. So please write the summary that can include the evidence for answering the Query:"""
MANAGER_EVIDENCE = """The following are given passages. However, the source text is too long and has been summarized. You need to answer based on the summary:
{note}"""


@dataclass
class ChainResult:
    logp: list
    notes: list = field(default_factory=list)
    capped: int = 0
    cost: Cost = None


def run(x, model, labels, cfg):
    """x: public view (id, query, span texts). labels: the decision labels for A, D and I."""
    texts = [s["text"] for s in x["spans"]]
    chunks = make_chunks(range(len(texts)), [len(t.split()) for t in texts], cfg["chain_chunk_words"])
    cost, note, notes, capped = Cost(), "None", [], 0
    for ids in chunks:
        g = model.generate(model.chat("You summarize a policy for other agents.", WORKER.format(
            chunk=" ".join(texts[i] for i in ids), note=note, query=x["query"])), cfg["chain_note_tokens"])
        note = g["text"].strip() or "None"
        notes.append(note)
        capped += g["hit_cap"]
        cost.agent_tokens += g["tokens_in"] + g["tokens_out"]
        cost.agent_calls += 1
        cost.agent_latency += g["latency"]
    user = DECISION_USER.format(evidence=MANAGER_EVIDENCE.format(note=note), query=x["query"], **dict(zip("ADI", labels)))
    s = model.choose(model.chat(DECISION_SYSTEM, user), labels)
    cost.decision_tokens += s["tokens"]
    cost.calls += 1
    cost.decision_latency += s["latency"]
    return ChainResult(s["logp"], notes, capped, cost)
