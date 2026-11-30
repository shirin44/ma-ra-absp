"""Cost accounting: every processed token (decision model, proxy LM, encoder), call and second."""
from dataclasses import asdict, dataclass


@dataclass
class Cost:
    init_tokens: int = 0       # C_init: proxy-LM scoring, extraction and indexing
    decision_tokens: int = 0   # all decision-model input tokens, summed over calls
    calls: int = 0
    latency: float = 0.0

    def add_decision(self, score):
        self.decision_tokens += score["tokens"]
        self.calls += 1
        self.latency += score["latency"]

    def add_init(self, tokens, latency=0.0, calls=1):
        self.init_tokens += tokens
        self.calls += calls
        self.latency += latency

    @property
    def total_tokens(self):
        return self.init_tokens + self.decision_tokens

    def as_dict(self):
        return {**asdict(self), "total_tokens": self.total_tokens}
