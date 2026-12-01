#!/usr/bin/env python3
"""5-minute local demo. No AWS, and no test cases from H2.

  .venv/bin/python scripts/demo.py            both parts (the first run may download the models)
  .venv/bin/python scripts/demo.py --part 1   replay only (no decision model)

Part 1 replays saved 7B decisions from the H1 re-test for the paper's example case.
Part 2 runs the controller live with the small 1.5B model on two development cases. DEMONSTRATION ONLY: the temperature
and utility model were fitted to 7B outputs, and the 1.5B model failed the H1 full-context check. Build data/ first if it
is missing: .venv/bin/python -m maraabsp.benchmark.build"""
import argparse
import json
import textwrap
import time
import warnings

warnings.filterwarnings("ignore")

NAME = {"A": "APPROVE", "D": "DENY", "H": "ESCALATE"}
W = 100


def show(label, text):
    print(textwrap.fill(f"{label}: {text}", W, subsequent_indent="    "))


def part1():
    from maraabsp.decision.loss import CORRECT, decide_argmax
    from maraabsp.decision.model import probs
    case = "main-00179a"       # selected by the fixed rule in paper_assets.real_case()
    x = next(c for c in map(json.loads, open("data/confirm.jsonl")) if c["id"] == case)
    print("=" * W + "\nPART 1: one missing exception (REPLAY of saved 7B decisions from the H1 re-test, r = 0.2)\n" + "=" * W)
    show("Request", x["query"])
    show("Correct action", NAME[CORRECT[x["label"]]])
    print()
    rows = {}
    for r in map(json.loads, open("results/pilot/qwen7b_confirm/raw.jsonl")):
        if r["id"] == case and (r["variant"] == "full" or (r["compressor"], r["ratio"]) == ("absp_normalized", 0.2)):
            rows[r["variant"]] = r
    kept = rows["compressed"]["kept_fraction"]
    for i in x["gold_critical"]:
        show(f"  Critical clause, {kept[i]:.0%} of its words kept", x["spans"][i]["text"])
    print()
    for v, label in (("full", "Full policy"), ("compressed", "After ABSP compression"),
                     ("oracle_critical", "+ critical clauses (oracle: uses gold labels, not a method)"),
                     ("placebo_constraint", "+ other constraint clauses (placebo)"), ("placebo", "+ unrelated text (placebo)")):
        d = decide_argmax(probs(rows[v]["logp"]))
        print(f"  {label:<62} {NAME[d]:<9} {'correct' if d == CORRECT[x['label']] else 'WRONG'}")


def part2():
    from maraabsp.acquisition import controller as ctl
    from maraabsp.acquisition.utility import Utility
    from maraabsp.decision.loss import CORRECT, loss_matrix
    from maraabsp.decision.model import probs
    from maraabsp.experiments.common import load_cfg, load_data
    from maraabsp.experiments.phase5 import Tools
    print("\n" + "=" * W + "\nPART 2: the controller, live on this computer (1.5B model, two development cases, r = 0.2)\n" + "=" * W)
    show("DEMONSTRATION ONLY", "the temperature and utility model were fitted to 7B outputs, and 1.5B failed the H1 "
         "full-context check. These decisions are not results.")
    cfg = load_cfg()
    tools = Tools(cfg, "dev")
    fz = "results/phase5/qwen7b_p5/frozen/"
    T = json.load(open(fz + "summary.json"))["temperature"]
    U, L, p5 = Utility.load(fz + "utility_default.json"), loss_matrix(**cfg["loss"]["default"]), cfg["phase5"]
    base = [x for x in load_data("p5_dev") if x["length"] == "short" and x["scenario"] != "counterfactual"]
    picks = [next(x for x in base if x["scenario"] == s) for s in ("A_exception", "D")]       # first of each, in file order
    for x in picks:
        env = tools.env(x, p5["primary_ratio"], tools.prepare(x))
        print("\n" + "-" * W)
        show("Request", x["query"])
        print(f"\nPolicy ({env.n} clauses; [x] = kept at the start):")
        for i, s in enumerate(x["spans"]):
            print(textwrap.fill(f"  [{'x' if i in env.sel.ids else ' '}] {s['text']}", W, subsequent_indent="      "))
        if env.sel.overrun:
            print(f"  Budget raised from {env.B0} to {env.sel.budget_used} words to keep the mandatory clauses.")
        choose = ctl.learned(U, L, p5["lambda"], p5["epsilon"])

        def traced(e, E, p, cands, t):
            import numpy as np
            from maraabsp.acquisition.utility import vector
            u = U.predict(np.stack([vector(p, L, e.features(E, a), U.use_edges) for a in cands])) - p5["lambda"] * np.array([a.cost for a in cands])
            b = int(np.argmax(u))
            what = "the full policy" if cands[b].kind == "full" else f'"{x["spans"][cands[b].seed]["text"]}"'
            show(f"\nStep {t}", f"p(A, D, I) = ({p['A']:.2f}, {p['D']:.2f}, {p['I']:.2f}). Best of {len(cands)} options: {what}")
            print(f"  utility = {u[b]:+.3f} -> {'ACQUIRE' if u[b] > p5['epsilon'] else 'STOP: not worth its token cost'}")
            return choose(e, E, p, cands, t)
        res = ctl.run(env, traced, T, L)
        p = probs(res.logp, T)
        print(f"\nDecision: {NAME[res.d]} (correct action: {NAME[CORRECT[x['label']]]}); final p(A, D, I) = "
              f"({p['A']:.2f}, {p['D']:.2f}, {p['I']:.2f})")
        c = res.cost
        print(f"Tokens: {c.view_a()} in view (a) = {c.proxy_tokens} proxy + {c.encoder_tokens} encoder + {c.decision_tokens} decision. "
              f"Full context: {env.full_tokens}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[1, 2])
    a = ap.parse_args()
    t0 = time.time()
    if a.part in (None, 1):
        part1()
    if a.part in (None, 2):
        part2()
    print(f"\nDone in {time.time() - t0:.0f} seconds.")


if __name__ == "__main__":
    main()
