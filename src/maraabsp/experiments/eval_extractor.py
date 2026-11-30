"""python -m maraabsp.experiments.eval_extractor --data extractor_dev --tag dev2 [--select]

--select chooses rho_min for each extractor with the rule in configs/default.yaml and saves it to
results/extractor/frozen.json. Without --select, the saved rho_min values are used and never changed.
Writes results/extractor/TAG.{json,md}."""
import argparse
import json
import pathlib
import time

import pandas as pd

from ..compression.absp import ABSP
from ..compression.dependency_select import closure, greedy, ilp
from ..extraction.extractor import Extractor, evaluate
from ..extraction.semantic import SemanticExtractor
from .common import git_rev, load_cfg, load_data

OUT = pathlib.Path("results/extractor")
KINDS = {"lexical": Extractor, "semantic": SemanticExtractor}


def mandatory(ext, rho_min):
    return [i for i, k in enumerate(ext.kappa) if k not in ("neutral", "rule") and ext.rho[i] > rho_min]


def rho_rows(data, exts, grid, ratios):
    rows = []
    for t in grid:
        hit = tot = size = 0
        over = {r: [] for r in ratios}
        for x in data:
            e, M = exts[x["id"]], mandatory(exts[x["id"]], t)
            crit = {i for i in x["gold_critical"] if x["spans"][i]["category"] != "rule"}
            hit, tot, size = hit + len(crit & set(M)), tot + len(crit), size + len(M)
            ln = [len(s["text"].split()) for s in x["spans"]]
            need = sum(ln[j] for j in closure(M, e.edges))
            for r in ratios:
                B = int(r * sum(ln))
                over[r].append((need > B, max(need, B) / B))
        row = {"rho_min": t, "critical recall": hit / tot, "mean |M|": size / len(data)}
        for r in ratios:
            n_over = [m for o, m in over[r] if o]
            row[f"overrun rate r={r}"] = len(n_over) / len(data)
            row[f"mean budget / B0 when overrun r={r}"] = sum(n_over) / len(n_over) if n_over else None
        rows.append(row)
    return rows


def greedy_vs_ilp(data, exts, rho_min, cfg, absp):
    rows = []
    for x in [x for x in data if x["length"] == "short"]:
        e, M = exts[x["id"]], mandatory(exts[x["id"]], rho_min)
        ln = [len(s["text"].split()) for s in x["spans"]]
        w, pos, omega = absp.score_words(x)[0], 0, []
        for n in ln:
            omega.append(float(w[pos:pos + n].mean()))
            pos += n
        sc = [o + cfg["extractor"]["eta"] * r for o, r in zip(omega, e.rho)]
        for r in cfg["compression"]["ratios"]:
            B = int(r * sum(ln))
            sel, o = greedy(sc, ln, e.edges, M, B), ilp(sc, ln, e.edges, M, B)
            opt = sum(sc[i] for i in o) if o else None
            rows.append({"r": r, "ILP feasible": o is not None,
                         "gap": 1 - sum(sc[i] for i in sel.ids) / opt if opt else None})
    d = pd.DataFrame(rows)
    d["gap"] = d["gap"].astype(float)
    return d.groupby("r").agg(n=("gap", "size"), ILP_feasible=("ILP feasible", "mean"),
                              mean_gap=("gap", "mean"), max_gap=("gap", "max")).reset_index().to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    cfg, data = load_cfg(), load_data(args.data)
    ec, ratios = cfg["extractor"], cfg["compression"]["ratios"]
    OUT.mkdir(parents=True, exist_ok=True)
    frozen_path = OUT / "frozen.json"
    frozen = {} if args.select else json.load(open(frozen_path))
    absp = ABSP(cfg["compression"]["proxy_model"], cfg["compression"]["window"])
    sets = sorted({x["phrase_set"] for x in data})
    md = [f"# Extractor evaluation: {args.tag}", "",
          f"Run {time.strftime('%Y-%m-%d %H:%M')}, git {git_rev()}, seed {cfg['seed']}, data/{args.data}.jsonl "
          f"(n={len(data)}, phrase sets {sets}). rho_min: {'chosen on this data' if args.select else 'frozen earlier'}.", ""]
    res = {}
    for kind, cls in KINDS.items():
        X = cls(ec["encoder"])
        exts = {x["id"]: X(x) for x in data}
        rows = rho_rows(data, exts, ec["rho_grid"], ratios)
        if args.select:
            ok = [r["rho_min"] for r in rows if r["rho_min"] in ec["rho_select"]
                  and r["critical recall"] >= ec["min_critical_recall"]]
            frozen[kind] = {"rho_min": max(ok) if ok else min(ec["rho_select"]), "rule_met": bool(ok)}
        t = frozen[kind]["rho_min"]
        for e in exts.values():
            e.mandatory = mandatory(e, t)
        tab = evaluate(data, list(exts.values()))
        gap = greedy_vs_ilp(data, exts, t, cfg, absp)
        res[kind] = {"rho_min": t, "rule_met": frozen[kind]["rule_met"], "metrics": tab, "rho_sweep": rows,
                     "greedy_vs_ilp": gap, "encoder_tokens_per_instance": sum(e.tokens for e in exts.values()) / len(data)}
        md += [f"## {kind} (rho_min = {t}, selection rule met on dev2: {frozen[kind]['rule_met']})", "",
               pd.DataFrame(tab).T.round(3).to_markdown(), "",
               "Mandatory set by rho_min. On an overrun, the budget is raised to the length of cl(M) and flagged (Section 4.4):", "",
               pd.DataFrame(rows).round(3).to_markdown(index=False), "",
               "Greedy vs exact ILP (short instances; score = omega + eta * rho; gap only where cl(M) fits B_0):", "",
               pd.DataFrame(gap).round(4).to_markdown(index=False), "",
               f"Encoder tokens per instance: {res[kind]['encoder_tokens_per_instance']:.0f}", ""]
    if args.select:
        json.dump(frozen, open(frozen_path, "w"), indent=1)
    json.dump(res, open(OUT / f"{args.tag}.json", "w"), indent=1)
    (OUT / f"{args.tag}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
