"""Phase 5 (PHASE5_PLAN.md). Each step writes to results/phase5/TAG/.

  rollouts --model dev|main --tag TAG [--limit N]   p5_cal decisions, plus p5_train and p5_dev rollouts
  fit      --tag TAG                                temperature and utility models -> frozen/
  eval     --model dev|main --tag TAG --split dev|test [--limit N]
  (then: python -m maraabsp.experiments.phase5_report --tag TAG --split dev|test)

--limit is for debugging only. The test split runs once. It needs --split test, the main model, no --limit,
frozen models in git, no uncommitted changes outside results/, and no existing test results."""
import argparse
import json
import pathlib
import random
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
from tqdm import tqdm

from ..acquisition import controller as ctl
from ..acquisition.env import Cost, Env
from ..acquisition.rollouts import collect
from ..acquisition.utility import Utility, dataset
from ..compression import evidence as ev
from ..compression.absp import ABSP
from ..decision.loss import decide, loss_matrix
from ..decision.model import DecisionModel, fit_temperature, nll, probs
from ..extraction.extractor import categorize
from ..extraction.semantic import SemanticExtractor
from .common import git_rev, load_cfg, load_data, write_jsonl

ROOT = pathlib.Path("results/phase5")
LOSSES = ("default", "moderate", "severe", "symmetric")


class Tools:
    def __init__(self, cfg, which):
        d, c = cfg["decision"], cfg["compression"]
        self.cfg, self.p5 = cfg, cfg["phase5"]
        self.model = DecisionModel(d[which + "_model"], d["labels"], d["max_input_tokens"])
        rho = json.load(open("results/extractor/frozen.json"))["semantic"]["rho_min"]
        self.X = SemanticExtractor(cfg["extractor"]["encoder"], rho)
        self.absp = ABSP(c["proxy_model"], c["window"])
        self.tau = c["omitted_threshold"]

    def prepare(self, x):
        ext = self.X(x)
        t0 = time.perf_counter()
        w, n = self.absp.score_words(x)
        lat, omega, pos = time.perf_counter() - t0, [], 0
        for s in x["spans"]:
            k = len(s["text"].split())
            omega.append(float(w[pos:pos + k].mean()))
            pos += k
        return ext, omega, n, lat

    def env(self, x, r, prep, use_edges=True):
        ext, omega, n, lat = prep
        e = Env(x, r, ext, omega, n, self.model, self.p5, use_edges)
        base = e.new_cost

        def new_cost():
            c = base()
            c.proxy_latency = lat
            return c
        e.new_cost = new_cost
        return e


def meta_for(args, tools):
    return {"git": git_rev(), "model": tools.model.model_id, "device": tools.model.device, "config": tools.cfg,
            "model_commit": getattr(tools.model.model.config, "_commit_hash", None), "torch": torch.__version__,
            "limit": args.limit, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def cluster(x):
    return x["pair_id"] or x["id"]


def cmd_rollouts(args, cfg, out):
    if (out / "rollouts_meta.json").exists():
        sys.exit("these rollouts already exist; use a new --tag")
    tools = Tools(cfg, args.model)
    cal = []
    for x in tqdm(load_data("p5_cal")[:args.limit], desc="cal", mininterval=30):
        s = tools.model.score(ev.render(x, ev.full_masks(x)), x["query"])
        cal.append({"id": x["id"], "y": x["label"], "logp": s["logp"]})
    write_jsonl(out / "calibration.jsonl", cal)
    for split in ("train", "dev"):
        rows = []
        for k, x in enumerate(tqdm(load_data(f"p5_{split}")[:args.limit], desc=split, mininterval=30)):
            prep = tools.prepare(x)
            for j, r in enumerate(tools.p5["ratios"]):
                rows += collect(tools.env(x, r, prep), x["label"], cluster(x), tools.p5["seed"] + 10 * k + j)
        write_jsonl(out / f"rollouts_{split}.jsonl", rows)
        print(split, len(rows), "rollout rows")
    json.dump(meta_for(args, tools), open(out / "rollouts_meta.json", "w"), indent=1)


def read(path):
    return [json.loads(line) for line in open(path)]


def cmd_fit(args, cfg, out):
    fz = out / "frozen"
    if (fz / "summary.json").exists():
        sys.exit("the models for this tag are already frozen; use a new --tag")
    fz.mkdir(parents=True, exist_ok=True)
    cal = read(out / "calibration.jsonl")
    lps, ys = [c["logp"] for c in cal], [c["y"] for c in cal]
    T = fit_temperature(lps, ys)
    train, dev = read(out / "rollouts_train.jsonl"), read(out / "rollouts_dev.jsonl")
    D = {n: loss_matrix(**cfg["loss"][n]) for n in LOSSES}
    (X, t), (Xd, td) = dataset(train, T, D["default"]), dataset(dev, T, D["default"])
    mse = {k: float(np.mean((Utility.fit(k, X, t).predict(Xd) - td) ** 2)) for k in ("ridge", "lightgbm")}
    kind = min(mse, key=mse.get)
    for name in LOSSES:
        Xn, tn = dataset(train, T, D[name])
        Utility.fit(kind, Xn, tn).save(fz / f"utility_{name}.json")
    Xe, te = dataset(train, T, D["default"], use_edges=False)
    Utility.fit(kind, Xe, te, use_edges=False).save(fz / "utility_default_noedges.json")
    ver = [r[k] for r in train + dev for k in ("verify_before", "verify_after")]
    s = {"verification_diagnostic": {"checks": len(ver), "failures": len(ver) - sum(ver)}, "temperature": T, "calibration_n": len(cal), "calibration_labels": {y: ys.count(y) for y in "ADI"},
         "calibration_nll_T1": nll(lps, ys, 1.0), "calibration_nll": nll(lps, ys, T),
         "selected": kind, "dev_mse": mse, "dev_mse_predict_zero": float(np.mean(td ** 2)),
         "dev_mse_train_mean": float(np.mean((td - t.mean()) ** 2)),
         "train_rows": len(t), "dev_rows": len(td), "git": git_rev(),
         "target_share_train": {"positive": float((t > 0).mean()), "negative": float((t < 0).mean()),
                                "zero": float((t == 0).mean())},
         "rollouts_meta": json.load(open(out / "rollouts_meta.json"))}
    json.dump(s, open(fz / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "rollouts_meta"}, indent=1))


def check_test_allowed(args, out):
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True)
    problems = []
    if args.model != "main":
        problems.append("the test split needs --model main")
    if args.limit is not None:
        problems.append("--limit is not allowed")
    if list(ROOT.glob("*/eval_test.jsonl")):
        problems.append("test results already exist")
    names = ["summary.json", "utility_default_noedges.json"] + [f"utility_{n}.json" for n in LOSSES]
    for p in [str(out / "frozen" / n) for n in names]:
        if git("ls-files", "--error-unmatch", p).returncode or git("diff", "--quiet", "HEAD", "--", p).returncode:
            problems.append(f"{p} is not committed")
    if git("status", "--porcelain", "--", ".", ":(exclude)results").stdout.strip():
        problems.append("there are uncommitted changes outside results/")
    try:
        s = json.load(open(out / "frozen" / "summary.json"))["rollouts_meta"]
        if s["limit"] is not None or s["device"] != "cuda" or "7B" not in s["model"]:
            problems.append("the frozen models were not trained on full 7B rollouts")
    except FileNotFoundError:
        pass
    if problems:
        sys.exit("TEST RUN REFUSED: " + "; ".join(problems))


def word_method(tools, x, masks, T, L, proxy=0, ext=None, proxy_latency=0.0):
    """Baselines that choose words or spans without the controller. They make one decision."""
    s = tools.model.score(ev.render(x, masks), x["query"])
    c = Cost(proxy_tokens=proxy, encoder_tokens=ext.tokens if ext else 0,
             query_encoder_tokens=ext.query_tokens if ext else 0, decision_tokens=s["tokens"], calls=1,
             proxy_latency=proxy_latency, encoder_latency=ext.latency if ext else 0.0,
             decision_latency=s["latency"])
    return decide(probs(s["logp"], T), L), s, c


def evaluate_instance(tools, x, k, T, U, D):
    """All methods for one instance. Labels are only copied into the output rows."""
    p5, rows = tools.p5, []
    prep = tools.prepare(x)
    ext, omega, proxy, plat = prep
    base = {"id": x["id"], "cluster": cluster(x), "family": x["family"], "y": x["label"]}
    L = D["default"]

    def add(method, r, loss, d, logp, cost, verified=True, steps=0, actions=(), **extra):
        rows.append({**base, "method": method, "r": r, "loss": loss, "d": d, "logp": logp, "verified": verified,
                     "steps": steps, "actions": list(actions), "cost": asdict(cost),
                     "view_a": cost.view_a(), "view_b": cost.view_b(), "view_c": cost.view_c(), **extra})

    def add_run(method, r, loss, env, res):
        add(method, r, loss, res.d, res.logp, res.cost, res.verified, res.steps, res.actions,
            overrun=env.sel.overrun, B0=env.B0, budget_used=env.sel.budget_used)

    for name, Ln in D.items():
        add("Always escalate", None, name, "H", None, Cost())
        d, s, c = word_method(tools, x, ev.full_masks(x), T, Ln)
        add("B0 full context", None, name, d, s["logp"], c)
    for r in p5["ratios"]:
        absp_masks, _ = tools.absp.compress(x, r)
        constraint = [i for i, s in enumerate(x["spans"]) if categorize(s["text"]) not in ("neutral", "rule")]
        protected = ev.restore(absp_masks, constraint)
        om = ev.omitted(absp_masks, tools.tau)
        for name, Ln in D.items():
            d, s, c = word_method(tools, x, ev.random_masks(x, r, p5["seed"] + k), T, Ln)
            add("B1 random", r, name, d, s["logp"], c)
            d, s2, c2 = word_method(tools, x, absp_masks, T, Ln, proxy, None, plat)
            add("B2 ABSP", r, name, d, s2["logp"], c2)
            d, s, c = word_method(tools, x, protected, T, Ln, proxy, None, plat)
            add("B4 ABSP + keywords", r, name, d, s["logp"], c)
            d, s, c = word_method(tools, x, absp_masks, T, Ln, proxy, ext, plat)
            if om:
                best = max(om, key=lambda i: (ext.rho[i], -i))
                d, s, c5 = word_method(tools, x, ev.restore(absp_masks, [best]), T, Ln)
                c.decision_tokens, c.calls = c.decision_tokens + c5.decision_tokens, c.calls + 1
                c.decision_latency += c5.decision_latency
            add("B5 ABSP + relevance recovery", r, name, d, s["logp"], c, steps=int(bool(om)))

            env = tools.env(x, r, prep)
            add_run("P1 dependency-aware", r, name, env, ctl.run(env, ctl.never, T, Ln))
            choose = ctl.learned(U[name], Ln, p5["lambda"], p5["epsilon"])
            res = ctl.run(env, choose, T, Ln)
            add_run("P2 learned acquisition", r, name, env, res)
            if name != "default":
                continue
            rng = random.Random(f"{p5['seed']}|{x['id']}|{r}")
            add_run("P2 random acquisition", r, name, env,
                    ctl.run(env, ctl.fixed_steps(res.steps, ctl.at_random(rng)), T, L))
            add_run("P2 relevance acquisition", r, name, env,
                    ctl.run(env, ctl.fixed_steps(res.steps, ctl.by_relevance), T, L))
            add_run("P2 no escalation", r, name, env, ctl.run(env, choose, T, L, escalate=False))
            e2 = tools.env(x, r, prep, use_edges=False)
            add_run("P2 no dependency edges", r, name, e2,
                    ctl.run(e2, ctl.learned(U["noedges"], L, p5["lambda"], p5["epsilon"]), T, L))
            for lam in p5["lambda_sensitivity"]:
                add_run(f"P2 lambda={lam:g}", r, name, env, ctl.run(env, ctl.learned(U[name], L, lam, p5["epsilon"]), T, L))
    return rows


def cmd_eval(args, cfg, out):
    if args.split == "test":
        check_test_allowed(args, out)
    path = out / f"eval_{args.split}.jsonl"
    if path.exists():
        sys.exit(f"{path} already exists; a finished run is never repeated")
    fz = out / "frozen"
    T = json.load(open(fz / "summary.json"))["temperature"]
    U = {n: Utility.load(fz / f"utility_{n}.json") for n in LOSSES}
    U["noedges"] = Utility.load(fz / "utility_default_noedges.json")
    D = {n: loss_matrix(**cfg["loss"][n]) for n in LOSSES}
    tools = Tools(cfg, args.model)
    meta = {**meta_for(args, tools), "temperature": T, "split": args.split}
    rows = []
    for k, x in enumerate(tqdm(load_data(f"p5_{args.split}")[:args.limit], desc=f"eval {args.split}", mininterval=30)):
        rows += evaluate_instance(tools, x, k, T, U, D)
    json.dump({**meta, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(out / f"eval_{args.split}_meta.json", "w"), indent=1)
    write_jsonl(path, rows)
    print(len(rows), "evaluation rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["rollouts", "fit", "eval"])
    ap.add_argument("--model", choices=["dev", "main"], default="dev")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    out = ROOT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    {"rollouts": cmd_rollouts, "fit": cmd_fit, "eval": cmd_eval}[args.step](args, load_cfg(), out)


if __name__ == "__main__":
    main()
