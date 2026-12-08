"""Downstream model F_theta. p(y) comes from the next-token log-probabilities of the three labels,
renormalised, with temperature scaling. Raw outputs are cached on disk by (model, prompt)."""
import hashlib
import json
import pathlib
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from transformers import AutoModelForCausalLM, AutoTokenizer

from .loss import Y

SYSTEM = "You check requests against a policy. Answer with exactly one word."
USER = """Policy:
{evidence}

Request:
{query}

Decide using only the policy and the facts stated in the request. An exception in the policy overrides the condition it names.
- {A}: every condition that applies is met.
- {D}: at least one condition is broken and no exception covers it.
- {I}: no condition is known to be broken, but a fact needed to check a condition is not stated.
Answer with one word: {A}, {D} or {I}."""


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class DecisionModel:
    def __init__(self, model_id, labels, max_input_tokens=6000, cache_dir="results/cache", dtype=None, revision=None, tok_kwargs=None):
        self.model_id, self.labels, self.max_input = model_id, dict(zip(Y, labels, strict=True)), max_input_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, **(tok_kwargs or {}))
        firsts = {y: self.tok.encode(s, add_special_tokens=False)[0] for y, s in self.labels.items()}
        if len(set(firsts.values())) != len(Y):
            raise ValueError(f"label strings share a first token: {firsts}")
        self.first = [firsts[y] for y in Y]
        self.device = pick_device()
        dtype = torch.float32 if self.device == "cpu" else (dtype or torch.float16)   # dtype: e.g. torch.bfloat16 (study 4 decider)
        # Load straight onto the device. Loading into CPU memory first needs about 15 GB for the 7B model at
        # fp16, and a g5.xlarge has only 16 GB of RAM. (device_map needs accelerate.)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map={"": self.device}, revision=revision).eval()
        devices = {str(p.device).split(":")[0] for p in self.model.parameters()}
        if devices != {self.device}:
            raise RuntimeError(f"model parameters are on {devices}, expected only {self.device}")
        self.cache_path = pathlib.Path(cache_dir) / (model_id.replace("/", "__") + ".jsonl")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.open():
                r = json.loads(line)
                self.cache[r["key"]] = r

    def prompt(self, evidence, query):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(evidence=evidence, query=query, **self.labels)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def n_tokens(self, evidence, query):
        """Exact token count of the decision prompt (no model call)."""
        return len(self.tok(self.prompt(evidence, query), add_special_tokens=False).input_ids)

    def chat(self, system, user):
        return self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True)

    def _ids(self, text):
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        if ids.shape[1] > self.max_input:
            raise ValueError(f"prompt of {ids.shape[1]} tokens is over the limit; not truncating silently")
        return ids

    def _save(self, r):
        self.cache[r["key"]] = r
        with self.cache_path.open("a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    def generate(self, text, max_new_tokens):
        """Greedy generation. Returns {text, tokens_in, tokens_out, hit_cap, latency}."""
        key = hashlib.sha256(f"gen|{self.model_id}|{self.device}|{max_new_tokens}|{text}".encode()).hexdigest()
        if key not in self.cache:
            ids = self._ids(text).to(self.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                          temperature=None, top_p=None, top_k=None, max_new_tokens=max_new_tokens,
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            new = out[0, ids.shape[1]:].tolist()
            eos = self.model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            self._save({"key": key, "text": self.tok.decode(new, skip_special_tokens=True), "tokens_in": int(ids.shape[1]),
                        "tokens_out": len(new), "hit_cap": len(new) >= max_new_tokens and new[-1] not in eos,
                        "latency": time.perf_counter() - t0})
        return self.cache[key]

    def choose(self, text, labels):
        """Next-token log-probability of each label's first token. Returns {logp, tokens, latency}."""
        first = [self.tok.encode(x, add_special_tokens=False)[0] for x in labels]
        if len(set(first)) != len(labels):
            raise ValueError(f"labels share a first token: {labels}")
        key = hashlib.sha256(f"choose|{self.model_id}|{self.device}|{first}|{text}".encode()).hexdigest()
        if key not in self.cache:
            ids = self._ids(text)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self.model(input_ids=ids.to(self.device), logits_to_keep=1).logits[0, -1]
                lp = torch.log_softmax(logits.float().cpu(), dim=-1)[first].tolist()
            if not np.all(np.isfinite(lp)):
                raise FloatingPointError("non-finite label log-probabilities")
            self._save({"key": key, "logp": lp, "tokens": int(ids.shape[1]), "latency": time.perf_counter() - t0})
        return self.cache[key]

    def score(self, evidence, query):
        """Returns {logp: [A, D, I], mass, tokens, latency}. mass = total probability on the three label
        tokens. Latency is from the run that filled the cache. Each call counts as one model call."""
        text = self.prompt(evidence, query)
        key = hashlib.sha256(f"{self.model_id}|{self.device}|{self.first}|{text}".encode()).hexdigest()
        if key not in self.cache:
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] > self.max_input:
                raise ValueError(f"prompt of {ids.shape[1]} tokens is over the limit; not truncating silently")
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self.model(input_ids=ids.to(self.device), logits_to_keep=1).logits[0, -1]
                lp = torch.log_softmax(logits.float().cpu(), dim=-1)
            sel = lp[self.first].tolist()
            if not np.all(np.isfinite(sel)):
                raise FloatingPointError("non-finite label log-probabilities")
            r = {"key": key, "logp": sel, "mass": float(np.exp(sel).sum()),
                 "tokens": int(ids.shape[1]), "latency": time.perf_counter() - t0}
            self.cache[key] = r
            with self.cache_path.open("a") as f:
                f.write(json.dumps(r) + "\n")
        return self.cache[key]


def probs(logp, temperature=1.0):
    z = np.array(logp) / temperature
    z = np.exp(z - z.max())
    return dict(zip(Y, (z / z.sum()).tolist(), strict=True))


def nll(logps, labels, t):
    return -float(np.mean([np.log(max(probs(lp, t)[y], 1e-12)) for lp, y in zip(logps, labels, strict=True)]))


def fit_temperature(logps, labels):
    """Fit on the calibration split only."""
    res = minimize_scalar(lambda u: nll(logps, labels, np.exp(u)), bounds=(np.log(0.05), np.log(50)), method="bounded")
    return float(np.exp(res.x))
