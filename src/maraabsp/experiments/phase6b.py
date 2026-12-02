"""H3b (PHASE6B_PLAN.md): Decide-Challenge on short policies, with argmax decisions for every method.

  notecheck --model dev|main --tag TAG [--limit N]   B6 notes at 1,024 tokens on the first p5_dev cases -> frozen/notes.json
  devcheck  --model dev|main --tag TAG [--limit N]   every method on a few p5_dev cases; technical fields only
  test      --model main --tag TAG                   h3b_test, once, from the committed note limit
Results go to results/phase6b/TAG/. --limit is only for debugging."""
import argparse
import json
import pathlib
import subprocess
import sys
import time
from dataclasses import asdict, replace

import numpy as np
from tqdm import tqdm

from ..acquisition import controller as ctl
from ..acquisition.env import Cost, public_view
from ..agents import chain_of_agents as coa
from ..agents import decide_challenge as dc
from ..compression import evidence as ev
from ..decision.loss import decide_argmax, loss_matrix
from ..decision.model import probs
from .common import load_cfg, load_data, write_jsonl
from .phase5 import Tools, cluster, meta_for, word_method

ROOT = pathlib.Path("results/phase6b")
ESC, FULL, ABSP, P1 = "Always escalate", "Full context (B0)", "ABSP (B2)", "P1 (no challengers)"
DC, B6, ORACLE = "Decide-Challenge", "Chain of Agents (B6)", "Oracle (gold labels)"
METHODS = [ESC, FULL, ABSP, P1, B6, DC, ORACLE]


def argmax(logp):
    """The H3b rule for every method: the most likely status; I (information missing) gives escalate."""
    return decide_argmax(probs(logp))


def chain_cfg(cfg, limit):
    return {**cfg["phase6"], "chain_note_tokens": limit}


def evaluate(tools, x, limit):
    """Every method on one case. Labels are only copied to the output; gold spans are used only by the oracle."""
    cfg, model = tools.cfg, tools.model
    L, r = loss_matrix(**cfg["loss"]["default"]), cfg["phase6b"]["ratio"]
    prep = tools.prepare(x)
    proxy, plat = prep[2], prep[3]
    base = {"id": x["id"], "cluster": cluster(x), "family": x["family"], "length": x["length"],
            "words": len(x["context"].split()), "y": x["label"]}
    rows = []

    def add(method, logp, cost, d=None, **extra):
        rows.append({**base, "method": method, "d": d or argmax(logp), "logp": logp, "disputed": False,
                     "cost": asdict(cost), "view_a": cost.view_a(), "view_b": cost.view_b(), **extra})

    add(ESC, None, Cost(), d="H")
    _, s, c = word_method(tools, x, ev.full_masks(x), 1.0, L)
    add(FULL, s["logp"], c)
    masks, _ = tools.absp.compress(x, r)
    _, s, c = word_method(tools, x, masks, 1.0, L, proxy, None, plat)
    add(ABSP, s["logp"], c)
    gold = [i for i in x["gold_critical"] if i in ev.not_verbatim(masks)]
    _, s, c = word_method(tools, x, ev.restore(masks, gold), 1.0, L, proxy, None, plat)
    add(ORACLE, s["logp"], c, restored=gold)
    env = tools.env(x, r, prep)
    info = {"E0": sorted(env.sel.ids), "overrun": env.sel.overrun, "B0_words": env.B0, "budget_used": env.sel.budget_used}
    res = ctl.run(env, ctl.never, 1.0, L)
    add(P1, res.logp, res.cost, **info)
    q = dc.run(env, model, 1.0, L, cfg["phase6"], rule=argmax)
    rows.append({**base, "method": DC, "d": q.d, "logp": q.logp, "disputed": q.disputed, "cost": asdict(q.cost),
                 "view_a": q.cost.view_a(), "view_b": q.cost.view_b(), **info, "d0": q.d0, "d1": q.d1, "logp0": q.logp0,
                 "E": sorted(q.E), "flagged": q.flagged, "challengers": q.challengers})
    b = coa.run(public_view(x), model, cfg["decision"]["labels"], chain_cfg(cfg, limit))
    add(B6, b.logp, b.cost, notes=b.notes, capped=b.capped)
    return rows


def choose_limit(lengths, hit_max, c):
    """PHASE6B_PLAN.md section 4. lengths: tokens per note at the check limit (including an end token, if any)."""
    rates = {L: float(np.mean([h or n > L for n, h in zip(lengths, hit_max)])) for L in c["note_grid"]}
    ok = [L for L in c["note_grid"] if rates[L] < c["max_truncation"]]
    return (min(ok) if ok else max(c["note_grid"])), rates, bool(ok)


def cmd_notecheck(args, cfg, out):
    fz = out / "frozen"
    if (fz / "notes.json").exists():
        sys.exit("the note limit for this tag is already frozen")
    c = cfg["phase6b"]
    tools, rows = Tools(cfg, args.model), []
    for x in tqdm(load_data("p5_dev")[:c["note_check_n"]][:args.limit], desc="notes", mininterval=30):
        texts = [s["text"] for s in x["spans"]]
        chunks = dc.make_chunks(range(len(texts)), [len(t.split()) for t in texts], cfg["phase6"]["chain_chunk_words"])
        g = tools.model.generate(tools.model.chat("You summarize a policy for other agents.", coa.WORKER.format(
            chunk=" ".join(texts[i] for i in chunks[0]), note="None", query=x["query"])), c["note_check_max"])
        rows.append({"id": x["id"], "chunks": len(chunks), "tokens_out": g["tokens_out"], "hit_cap": g["hit_cap"], "latency": g["latency"]})
    limit, rates, ok = choose_limit([r["tokens_out"] for r in rows], [r["hit_cap"] for r in rows], c)
    write_jsonl(out / "notecheck.jsonl", rows)
    fz.mkdir(parents=True, exist_ok=True)
    s = {"limit": limit, "rule_met": ok, "truncation_rates": rates, "n": len(rows),
         "multi_chunk_cases": sum(r["chunks"] > 1 for r in rows), "meta": meta_for(args, tools)}
    json.dump(s, open(fz / "notes.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "meta"}))


def frozen_limit(out):
    return json.load(open(out / "frozen" / "notes.json"))["limit"]


def cmd_devcheck(args, cfg, out):
    """Technical checks only: decisions, labels and probabilities are not saved."""
    if (out / "devcheck.json").exists():
        sys.exit("the dev check already exists for this tag")
    limit, tools, tech, t0 = frozen_limit(out), Tools(cfg, args.model), [], time.time()
    for x in tqdm(load_data("p5_dev")[:cfg["phase6b"]["devcheck_n"]][:args.limit], desc="devcheck", mininterval=30):
        t1 = time.time()
        rows = {r["method"]: r for r in evaluate(tools, x, limit)}
        d, b = rows[DC], rows[B6]
        tech.append({"id": x["id"], "words": rows[FULL]["words"], "wall_seconds": time.time() - t1,
                     "challengers": len(d["challengers"]), "invalid_ids": sum(c["invalid_ids"] for c in d["challengers"]),
                     "challenger_caps": sum(c["hit_cap"] for c in d["challengers"]),
                     "unparsed_outputs": sum(not c["flags"] and "none" not in c["output"].lower() for c in d["challengers"]),
                     "workers": len(b["notes"]), "notes_at_cap": b["capped"],
                     "seconds": {m: sum(v for k, v in r["cost"].items() if k.endswith("latency")) for m, r in rows.items()}})
    s = {"meta": meta_for(args, tools), "note_limit": limit, "seconds_total": time.time() - t0, "cases": tech}
    if tools.model.device == "cuda":
        import torch
        s["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(s, open(out / "devcheck.json", "w"), indent=1)
    print(f"{len(tech)} cases; {np.mean([t['wall_seconds'] for t in tech]):.1f} s per case; notes at cap "
          f"{sum(t['notes_at_cap'] for t in tech)}/{sum(t['workers'] for t in tech)}; unparsed challenger outputs "
          f"{sum(t['unparsed_outputs'] for t in tech)}/{sum(t['challengers'] for t in tech)}; peak GPU {s.get('peak_gpu_gb')}")


def check_test_allowed(args, out):
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True)
    problems = []
    if args.model != "main" or args.limit is not None:
        problems.append("the test needs --model main and no --limit")
    if list(ROOT.glob("*/test.jsonl")):
        problems.append("test results already exist")
    for p in (out / "frozen" / "notes.json", pathlib.Path("PHASE6B_PLAN.md")):
        if git("ls-files", "--error-unmatch", str(p)).returncode or git("diff", "--quiet", "HEAD", "--", str(p)).returncode:
            problems.append(f"{p} is not committed")
    if git("status", "--porcelain", "--", ".", ":(exclude)results").stdout.strip():
        problems.append("there are uncommitted changes outside results/")
    try:
        m = json.load(open(out / "frozen" / "notes.json"))["meta"]
        if m["limit"] is not None or m["device"] != "cuda" or "7B" not in m["model"]:
            problems.append("the note limit was not chosen on the full 7B note check")
    except FileNotFoundError:
        pass
    if problems:
        sys.exit("TEST RUN REFUSED: " + "; ".join(problems))


def cmd_test(args, cfg, out):
    check_test_allowed(args, out)
    limit, tools, rows = frozen_limit(out), Tools(cfg, args.model), []
    meta = {**meta_for(args, tools), "note_limit": limit}
    for x in tqdm(load_data("h3b_test"), desc="test", mininterval=30):
        rows += evaluate(tools, x, limit)
    json.dump({**meta, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(out / "test_meta.json", "w"), indent=1)
    write_jsonl(out / "test.jsonl", rows)
    print(len(rows), "test rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["notecheck", "devcheck", "test"])
    ap.add_argument("--model", choices=["dev", "main"], default="dev")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    out = ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    {"notecheck": cmd_notecheck, "devcheck": cmd_devcheck, "test": cmd_test}[args.step](args, load_cfg(), out)


if __name__ == "__main__":
    main()
