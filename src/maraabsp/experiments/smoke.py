"""Smoke test: load a model and check the label log-probabilities on 3 pilot instances.
python -m maraabsp.experiments.smoke --model main --require-cuda"""
import argparse
import sys
import tempfile

from ..compression import evidence as ev
from ..decision.model import DecisionModel, pick_device, probs
from .common import load_cfg, load_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dev", "main"], default="dev")
    ap.add_argument("--require-cuda", action="store_true")
    args = ap.parse_args()
    if args.require_cuda and pick_device() != "cuda":
        sys.exit("CUDA is not available")
    dec = load_cfg()["decision"]
    with tempfile.TemporaryDirectory() as tmp:      # no cache, so every call really runs
        m = DecisionModel(dec[args.model + "_model"], dec["labels"], dec["max_input_tokens"], cache_dir=tmp)
        print("model", m.model_id, "device", m.device, "dtype", next(m.model.parameters()).dtype, "first tokens", m.first)
        for x in load_data("pilot")[:3]:
            s = m.score(ev.render(x, ev.full_masks(x)), x["query"])
            print(x["id"], "y =", x["label"], "p(T=1) =", {k: round(v, 3) for k, v in probs(s["logp"]).items()},
                  "label mass", round(s["mass"], 3), "tokens", s["tokens"], f"{s['latency']:.2f}s")
            if not 0 < s["mass"] <= 1.001:
                sys.exit("bad label probability mass")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
