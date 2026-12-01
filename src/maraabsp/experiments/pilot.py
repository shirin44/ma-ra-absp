"""Pilot for H1. Usage: python -m maraabsp.experiments.pilot [--model dev|main] [--data pilot|confirm] --tag NAME
Writes {raw,calibration}.jsonl and meta.json to results/pilot/NAME/. Refuses to overwrite a finished run.
Then build the tables: python -m maraabsp.experiments.pilot_report --tag NAME

Variants of each compressed context:
  compressed       compressor output
  oracle_critical  + every gold-critical span that is not fully intact. Uses gold labels: a diagnostic
                   upper bound, not a method (the same goes for oracle_certify)
  oracle_certify   + every span of the minimal sufficient set that is not fully intact
  placebo          + for each span oracle_critical restores, a random damaged span of matched length
                     from outside both of those gold sets
  placebo_constraint  + for each such span, a damaged non-critical constraint clause, matched in length
                     as closely as possible. There may be too few, so the report compares it with the
                     oracle only where both restore the same number of spans
Every restored span goes back to its original source position; nothing is appended."""
import argparse
import json
import pathlib
import random
import sys
import time

import torch
import transformers
from tqdm import tqdm

from ..compression import evidence as ev
from ..compression.absp import ABSP
from ..decision.loss import Y
from ..decision.model import DecisionModel, fit_temperature, nll
from .common import git_rev, load_cfg, load_data, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dev", "main"], default="dev")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", choices=["pilot", "confirm"], default="pilot")
    args = ap.parse_args()
    out = pathlib.Path("results/pilot") / args.tag
    if (out / "meta.json").exists():
        sys.exit(f"{out} already holds a finished run; choose another --tag")
    cfg = load_cfg()
    seed, comp, dec = cfg["seed"], cfg["compression"], cfg["decision"]
    model = DecisionModel(dec[args.model + "_model"], dec["labels"], dec["max_input_tokens"])
    print("label first-token ids:", dict(zip(Y, model.first)), "device:", model.device, flush=True)
    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_rev(), "config": cfg, "model": model.model_id, "data": args.data, "device": model.device,
            "label_first_tokens": dict(zip(Y, model.first)), "torch": torch.__version__,
            "transformers": transformers.__version__, "python": sys.version.split()[0],
            "model_commit": getattr(model.model.config, "_commit_hash", None)}

    # Temperature: calibration families, full context only.
    cal = []
    for x in tqdm([x for x in load_data("main") if x["split"] == "calibration"], desc="calibration", mininterval=20):
        s = model.score(ev.render(x, ev.full_masks(x)), x["query"])
        cal.append({"id": x["id"], "y": x["label"], "logp": s["logp"], "mass": s["mass"], "tokens": s["tokens"]})
    write_jsonl(out / "calibration.jsonl", cal)
    lps, ys = [c["logp"] for c in cal], [c["y"] for c in cal]
    T = fit_temperature(lps, ys)
    meta.update(temperature=T, calibration_n=len(cal), calibration_nll_T1=nll(lps, ys, 1.0),
                calibration_nll_T=nll(lps, ys, T))

    def n_tokens(text):
        return len(model.tok.encode(text, add_special_tokens=False))

    absp, rows = ABSP(comp["proxy_model"], comp["window"]), []
    for k, x in enumerate(tqdm(load_data(args.data), desc="pilot", mininterval=20)):
        crit, gmin = set(x["gold_critical"]), set(x["gold_minimal"])

        def record(compressor, ratio, variant, masks, restored, proxy_tokens):
            s = model.score(ev.render(x, masks), x["query"])
            rows.append({"id": x["id"], "pair_id": x["pair_id"], "family": x["family"], "length": x["length"],
                         "scenario": x["scenario"], "y": x["label"], "compressor": compressor, "ratio": ratio,
                         "variant": variant, "logp": s["logp"], "mass": s["mass"], "decision_tokens": s["tokens"],
                         "latency": s["latency"], "proxy_tokens": proxy_tokens, "restored": sorted(restored),
                         "kept_fraction": ev.kept_fraction(masks), "gold_critical": x["gold_critical"],
                         "gold_minimal": x["gold_minimal"],
                         "span_words": [len(s["text"].split()) for s in x["spans"]],
                         "r_w": sum(map(sum, masks)) / sum(map(len, masks)),
                         "r_tok": n_tokens(ev.render(x, masks)) / n_tokens(ev.render(x, ev.full_masks(x)))})

        record("full", 1.0, "full", ev.full_masks(x), [], 0)
        for r in comp["ratios"]:
            outs = {"absp_normalized": absp.compress(x, r, "normalized"),
                    "absp_column_sum": absp.compress(x, r, "column_sum"),
                    "random": (ev.random_masks(x, r, seed + k), 0)}
            for name, (m, ptok) in outs.items():
                damaged = set(ev.not_verbatim(m))
                oc, om = sorted(damaged & crit), sorted(damaged & gmin)
                pairs = ev.matched_placebo(x, m, oc, crit | gmin, random.Random(seed * 1000 + k))
                pl = [p for _, p in pairs]
                others = set(range(len(x["spans"]))) - ev.noncritical_constraints(x)
                pc = [p for _, p in ev.matched_placebo(x, m, oc, others, random.Random(seed * 1000 + k + 500000))]
                for variant, ids in (("compressed", []), ("oracle_critical", oc),
                                     ("oracle_certify", om), ("placebo", pl),
                                     ("placebo_constraint", pc)):
                    record(name, r, variant, ev.restore(m, ids), ids, ptok)
    write_jsonl(out / "raw.jsonl", rows)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(f"{len(rows)} rows, temperature {T:.3f}")


if __name__ == "__main__":
    main()
