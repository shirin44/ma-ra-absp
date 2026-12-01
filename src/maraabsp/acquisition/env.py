"""Per-request setting for the span-based methods (P1, P2 and its ablations).

Everything here uses only inference-time information. It holds no label: `inst` is reduced to its span
texts and query, and the gold annotations and the label are dropped (see `public_view`)."""
from dataclasses import dataclass, field

from ..compression import evidence as ev
from ..compression.dependency_select import closure, greedy


def public_view(inst):
    return {"id": inst["id"], "query": inst["query"], "spans": [{"text": s["text"]} for s in inst["spans"]]}


@dataclass(frozen=True)
class Action:
    kind: str            # "retrieve" or "full"
    seed: int            # span that is retrieved (-1 for full context)
    add: frozenset       # spans added to E_t
    cost: int            # tokens in the next decision prompt (exact)

    @property
    def key(self):
        return (self.kind, self.seed)


@dataclass
class Cost:
    proxy_tokens: int = 0      # DistilGPT2 (ABSP scoring)
    encoder_tokens: int = 0    # sentence encoder
    query_encoder_tokens: int = 0   # the part of encoder_tokens spent on the query
    decision_tokens: int = 0   # all decision prompts, summed over calls
    calls: int = 0             # decision-model calls
    proxy_latency: float = 0.0
    encoder_latency: float = 0.0
    decision_latency: float = 0.0
    agent_tokens: int = 0      # challenger or worker prompts plus generated tokens (Phase 6)
    agent_calls: int = 0
    agent_latency: float = 0.0

    def view_a(self):
        """Primary: every processed token, DistilGPT2 included every time."""
        return self.proxy_tokens + self.encoder_tokens + self.decision_tokens + self.agent_tokens

    def view_b(self, K=None):
        """Amortized: ABSP scoring cached per policy. K=None is a cache hit (the limit for large K)."""
        return self.encoder_tokens + self.decision_tokens + self.agent_tokens + (self.proxy_tokens / K if K else 0)

    def view_c(self):
        """Supplementary, assistant's addition: span embeddings cached too, so only the query is encoded."""
        return self.query_encoder_tokens + self.decision_tokens + self.agent_tokens


class Env:
    def __init__(self, inst, r, ext, omega, proxy_tokens, model, cfg, use_edges=True):
        self.x = public_view(inst)
        self.r, self.ext, self.omega, self.model = r, ext, omega, model
        self.k, self.J = cfg["k"], cfg["J"]
        self.use_edges = use_edges
        self.edges = list(ext.edges) if use_edges else []
        self.lengths = [len(s["text"].split()) for s in self.x["spans"]]
        self.n = len(self.lengths)
        self.mandatory = ext.mandatory
        self.B0 = int(r * sum(self.lengths) + 1e-9)
        score = [o + cfg["eta"] * p for o, p in zip(omega, ext.rho, strict=True)]
        self.sel = greedy(score, self.lengths, self.edges, self.mandatory, self.B0, use_edges)
        self.full_tokens = self.prompt_tokens(range(self.n))
        self.budget = cfg["budget_factor"] * self.full_tokens
        self.proxy_tokens = proxy_tokens

    def evidence(self, E):
        return ev.render(self.x, ev.from_spans(self.x, E))

    def prompt_tokens(self, E):
        return self.model.n_tokens(self.evidence(E), self.x["query"])

    def score(self, E):
        return self.model.score(self.evidence(E), self.x["query"])

    def new_cost(self):
        return Cost(proxy_tokens=self.proxy_tokens, encoder_tokens=self.ext.tokens,
                    query_encoder_tokens=getattr(self.ext, "query_tokens", 0),
                    encoder_latency=self.ext.latency)

    def unresolved(self, E):
        """Dependencies of spans in E that are not in E. Used only by the diagnostic check (Amendment 2)."""
        return sum(1 for a, b in self.edges if a in E and b not in E)

    def verify(self, E):
        """Diagnostic only (Amendment 1): reported to show that it never fails. Nothing uses its result."""
        return self.unresolved(E) == 0

    def soft_link(self, i, E):
        """Amendment 1: highest embedding similarity between omitted span i and any retained span."""
        return max((float(self.ext.sim[i][j]) for j in E), default=0.0)

    def linked(self, i, E):
        return any((a == i and b in E) or (b == i and a in E) for a, b in self.edges)

    def candidates(self, E, history, budget):
        """Feasible, not yet executed actions: full context plus at most k-1 retrievals
        (spans linked to E_t first, then the highest rho; ties in source order)."""
        E = set(E)
        U = [i for i in range(self.n) if i not in E]
        out = []
        for i in sorted(U, key=lambda i: (not self.linked(i, E), -self.ext.rho[i], i)):
            if len(out) == self.k - 1:
                break
            add = frozenset(closure({i}, self.edges, self.use_edges) - E)
            if ("retrieve", i) in history:
                continue
            a = Action("retrieve", i, add, self.prompt_tokens(E | add))
            if a.cost <= budget:
                out.append(a)
        if U and ("full", -1) not in history and self.full_tokens <= budget:
            out.append(Action("full", -1, frozenset(U), self.full_tokens))
        return out

    def features(self, E, action):
        """Observable features that do not depend on the decision model's probabilities."""
        full = action.kind == "full"
        i = action.seed
        return {"omega": 0.0 if full else self.omega[i], "rho": 0.0 if full else self.ext.rho[i],
                "category": "none" if full else self.ext.kappa[i],
                "linked": 0 if full else int(self.linked(i, set(E))),
                "soft_link": 0.0 if full else self.soft_link(i, E),
                "cost": action.cost, "is_full": int(full)}


@dataclass
class Result:
    d: str
    E: frozenset
    logp: list
    verified: bool       # diagnostic: True only if the check passed in every state visited; never used
    cost: Cost
    actions: list = field(default_factory=list)
    steps: int = 0
