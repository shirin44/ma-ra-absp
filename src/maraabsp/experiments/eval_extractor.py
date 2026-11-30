"""python -m maraabsp.experiments.eval_extractor -> results/extractor_eval.{json,md}"""
import json
import time

import pandas as pd

from ..compression.dependency_select import greedy, ilp
from ..extraction.extractor import Extractor, evaluate
from .common import git_rev, load_cfg, load_data


def main():
    cfg, data, X = load_cfg(), load_data("main"), Extractor()
    res, md = {}, ["# Extractor and selection evaluation", "",
                   f"Run: {time.strftime('%Y-%m-%d %H:%M')}, git {git_rev()}, seed {cfg['seed']}, data/main.jsonl", ""]
    exts = {x["id"]: X(x) for x in data}
    for split in ("train", "dev", "calibration", "test"):
        xs = [x for x in data if x["split"] == split]
        res[split] = evaluate(xs, [exts[x["id"]] for x in xs])
        md += [f"## {split} (n={len(xs)}, phrase set: {xs[0]['phrase_set']})", "",
               pd.DataFrame(res[split]).T.round(3).to_markdown(), ""]
    # Greedy vs exact ILP, on short dev instances, with predicted scores and edges. B_0 = r * total words.
    rows = []
    for x in [x for x in data if x["split"] == "dev" and x["length"] == "short"]:
        e = exts[x["id"]]
        ln = [len(s["text"].split()) for s in x["spans"]]
        sc = [max(r, 0.0) for r in e.rho]
        for r in cfg["compression"]["ratios"]:
            B = int(r * sum(ln))
            sel = greedy(sc, ln, e.edges, e.mandatory, B)
            g, over = sel.ids, sel.overrun
            o = ilp(sc, ln, e.edges, e.mandatory, B)
            opt = None if o is None else sum(sc[i] for i in o)
            rows.append({"ratio": r, "overflow": over, "feasible": o is not None,
                         "gap": None if not opt else 1 - sum(sc[i] for i in g) / opt})
    d = pd.DataFrame(rows)
    t = d.groupby("ratio").agg(n=("gap", "size"), cl_M_fits=("feasible", "mean"),
                               mean_gap=("gap", "mean"), max_gap=("gap", "max"))
    res["greedy_vs_ilp"] = t.reset_index().to_dict("records")
    md += ["## Greedy vs exact ILP (short dev instances)", "",
           "Gap = 1 - greedy score / ILP score, only where cl(M) fits the budget.", "", t.round(4).to_markdown(), ""]
    json.dump(res, open("results/extractor_eval.json", "w"), indent=1)
    open("results/extractor_eval.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
