"""python -m maraabsp.experiments.mabsp_report [--dir results/mabsp_study] -> DIR/report/{REPORT.md, summary.json, fig_*.pdf/png}

Pre-registered tests of plans/MA_ABSP_STUDY.md, section 4, from the raw rows only."""
import argparse
import json
import pathlib

import numpy as np

BUDGETS = (0.1, 0.2, 0.3)
METHODS = ["absp", "question_absp", "llmlingua2", "bm25", "market_1round", "market_2round", "market_2round_0.5b"]
NAMES = {"full": "Full document", "absp": "ABSP (published)", "question_absp": "Question-aware ABSP (single agent)", "llmlingua2": "LLMLingua-2",
         "bm25": "BM25 sentences", "market_1round": "MA-ABSP, one round", "market_2round": "MA-ABSP, two rounds (method)",
         "market_2round_0.5b": "MA-ABSP, two rounds, 0.5B bidders", "chain_of_agents": "Chain of Agents"}
METHOD = "market_2round"


def load(path):
    return [json.loads(s) for s in open(path)] if path.exists() else []


class Boot:
    def __init__(self, clusters, B=10000, seed=20261206):
        names = sorted(set(clusters))
        idx = {c: i for i, c in enumerate(names)}
        self.c = np.array([idx[c] for c in clusters])
        self.m = len(names)
        self.w = np.random.default_rng(seed).multinomial(self.m, np.full(self.m, 1 / self.m), size=B)
        self.n = self.w @ np.bincount(self.c, minlength=self.m)

    def mean(self, x):
        x = np.asarray(x, float)
        v = self.w @ np.bincount(self.c, weights=x, minlength=self.m) / self.n
        lo, hi = np.percentile(v, [2.5, 97.5])
        return {"est": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def correct(rows, key):
    return np.array([r["methods"][key]["pred"] == r["y"] for r in rows], float)


def pooled(rows, method):
    return np.mean([correct(rows, f"{method}@{b}") for b in BUDGETS], axis=0)


def critical(rows, key):
    return np.array([np.mean([f >= 0.5 for f in r["methods"][key]["critical_kept"]]) for r in rows], float)


def pooled_critical(rows, method):
    return np.mean([critical(rows, f"{method}@{b}") for b in BUDGETS], axis=0)


def fmt(d, pct=True):
    k = 100 if pct else 1
    return f"{k * d['est']:+.1f} [{k * d['lo']:+.1f}, {k * d['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/mabsp_study")
    root = pathlib.Path(ap.parse_args().dir)
    out = root / "report"
    out.mkdir(exist_ok=True)
    Q, P = load(root / "quality.jsonl"), load(root / "policy.jsonl")
    CQ, CP = load(root / "coa_quality.jsonl"), load(root / "coa_policy.jsonl")
    meta = json.load(open(root / "meta.json"))
    S = {"meta": meta, "counts": {"quality": len(Q), "policy": len(P), "coa_quality": len(CQ), "coa_policy": len(CP)}}
    bq, bp = Boot([r["cluster"] for r in Q]), Boot([r["cluster"] for r in P])
    S["clusters"] = {"quality": bq.m, "policy": bp.m}

    # accuracy tables
    tables = {}
    for dom, rows, boot in (("quality", Q, bq), ("policy", P, bp)):
        t = {"full": boot.mean(correct(rows, "full"))}
        for m in METHODS:
            t[m] = {str(b): boot.mean(correct(rows, f"{m}@{b}")) for b in BUDGETS}
            t[m]["pooled"] = boot.mean(pooled(rows, m))
        tables[dom] = t
    S["accuracy"] = tables
    S["critical_retention"] = {m: {**{str(b): bp.mean(critical(P, f"{m}@{b}")) for b in BUDGETS}, "pooled": bp.mean(pooled_critical(P, m))}
                               for m in METHODS}

    # pre-registered tests
    H = {}
    H["H4"] = bq.mean(pooled(Q, METHOD) - pooled(Q, "absp"))
    H["H5"] = bp.mean(pooled_critical(P, METHOD) - pooled_critical(P, "absp"))
    gain = {b: correct(Q, f"{METHOD}@{b}") - correct(Q, f"absp@{b}") for b in BUDGETS}
    H["H6"] = bq.mean(gain[0.1] - gain[0.3])
    H["credit_vs_question_absp"] = bq.mean(pooled(Q, METHOD) - pooled(Q, "question_absp"))
    for k in ("H4", "H5", "H6", "credit_vs_question_absp"):
        H[k]["supported"] = H[k]["lo"] > 0
    S["tests"] = H
    sec = {}
    for name, rows, boot in (("quality", Q, bq), ("policy", P, bp)):
        for other in ("bm25", "llmlingua2", "market_1round", "market_2round_0.5b", "question_absp", "absp"):
            sec[f"{name}: {METHOD} - {other}"] = boot.mean(pooled(rows, METHOD) - pooled(rows, other))
    S["secondary"] = sec

    # costs (means per item)
    def cost(rows, key):
        ms = [r["methods"][key] for r in rows]
        return {"decider tokens": float(np.mean([m["decider_tokens"] for m in ms])), "agent tokens": float(np.mean([m.get("agent_tokens", 0) for m in ms]))}
    S["costs"] = {dom: {k: cost(rows, k) for k in ["full"] + [f"{m}@0.2" for m in METHODS]} for dom, rows in (("quality", Q), ("policy", P))}
    S["bid_tokens"] = {dom: {k: float(np.mean([r["bid_tokens"][k] for r in rows])) for k in ("3b", "0.5b")} for dom, rows in (("quality", Q), ("policy", P))}
    S["chain_of_agents"] = {}
    for dom, rows, base in (("quality", CQ, Q), ("policy", CP, P)):
        if rows:
            ids = {r["id"] for r in rows}
            same = [r for r in base if r["id"] in ids]
            S["chain_of_agents"][dom] = {"n": len(rows), "accuracy": float(np.mean([r["methods"]["chain_of_agents"]["pred"] == r["y"] for r in rows])),
                                         f"{NAMES[METHOD]} at 0.2 on the same items": float(np.mean(correct(same, f"{METHOD}@0.2"))) if same else None,
                                         "agent tokens": float(np.mean([r["methods"]["chain_of_agents"]["agent_tokens"] for r in rows])),
                                         "notes at the cap": float(np.mean([r["methods"]["chain_of_agents"]["capped"] / r["methods"]["chain_of_agents"]["workers"] for r in rows]))}
    json.dump(S, open(out / "summary.json", "w"), indent=1)

    # report
    L = [f"# MA-ABSP final study: report", "", f"Generated by `mabsp_report.py` from the raw rows (git `{meta['git'][:7]}`). QuALITY: {len(Q)} questions in "
         f"{bq.m} articles; long policies: {len(P)} cases in {bp.m} clusters. Intervals: 95% paired cluster bootstrap (10,000 resamples). "
         "Differences are in percentage points.", "", "## Pre-registered tests", ""]
    lab = {"H4": "H4: MA-ABSP more accurate than ABSP on QuALITY (mean over budgets)",
           "H5": "H5: MA-ABSP keeps more gold-critical policy clauses than ABSP (mean over budgets)",
           "H6": "H6: the gain over ABSP is larger at 10% than at 30% (QuALITY)",
           "credit_vs_question_absp": "Credit for the market: MA-ABSP minus question-aware ABSP (QuALITY)"}
    for k, t in lab.items():
        L.append(f"- **{t}:** {fmt(H[k])} -> **{'SUPPORTED' if H[k]['supported'] else 'NOT SUPPORTED'}**")
    L += ["", "The market is credited with value beyond question-aware scoring only if the last line is supported." if not H["credit_vs_question_absp"]["supported"]
          else "The market adds value beyond question-aware scoring (last line).", ""]
    for dom in ("quality", "policy"):
        L += [f"## Accuracy, {dom} (%)", "", "| Method | 10% | 20% | 30% | mean |", "|---|---|---|---|---|"]
        L.append(f"| {NAMES['full']} | {100 * tables[dom]['full']['est']:.1f} (all words) | | | |")
        for m in METHODS:
            t = tables[dom][m]
            L.append(f"| {NAMES[m]} | " + " | ".join(f"{100 * t[str(b)]['est']:.1f}" for b in BUDGETS) + f" | {100 * t['pooled']['est']:.1f} |")
        L.append("")
    L += ["## Gold-critical clauses kept, long policies (%)", "", "| Method | 10% | 20% | 30% | mean |", "|---|---|---|---|---|"]
    for m in METHODS:
        t = S["critical_retention"][m]
        L.append(f"| {NAMES[m]} | " + " | ".join(f"{100 * t[str(b)]['est']:.1f}" for b in BUDGETS) + f" | {100 * t['pooled']['est']:.1f} |")
    L += ["", "## Secondary differences (mean over budgets; no claims)", ""] + [f"- {k}: {fmt(v)}" for k, v in sec.items()]
    L += ["", "## Costs per item at 20% (tokens)", ""]
    for dom in ("quality", "policy"):
        L.append(f"- {dom}: " + "; ".join(f"{NAMES.get(k.split('@')[0], k)}: decider {v['decider tokens']:.0f}, agents {v['agent tokens']:.0f}"
                                          for k, v in S["costs"][dom].items()) + f"; round-1 bids: {S['bid_tokens'][dom]}")
    L += ["", "## Chain of Agents (budget-free; QuALITY: first 150 questions)", "", json.dumps(S["chain_of_agents"], indent=1), ""]
    (out / "REPORT.md").write_text("\n".join(L))
    figures(S, out)
    print("\n".join(L[:12]))


def figures(S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    style = {"absp": ("0.45", "s", "--"), "question_absp": ("#6b46c1", "D", ":"), "llmlingua2": ("#b7791f", "v", "-."), "bm25": ("0.7", "^", ":"),
             "market_1round": ("#4299e1", "o", "--"), "market_2round": ("#08519c", "o", "-"), "market_2round_0.5b": ("#38a169", "P", "-.")}
    panels = [("quality", "QuALITY: accuracy", S["accuracy"]["quality"]), ("policy", "Long policies: accuracy", S["accuracy"]["policy"]),
              ("critical", "Long policies: gold-critical clauses kept", S["critical_retention"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    x = [100 * b for b in BUDGETS]
    for ax, (key, title, t) in zip(axes, panels):
        for m, (c, mk, ls) in style.items():
            ys = [100 * t[m][str(b)]["est"] for b in BUDGETS]
            ax.plot(x, ys, color=c, marker=mk, ls=ls, lw=1.1 if m != "market_2round" else 1.8, ms=4, label=NAMES[m])
        if key != "critical":
            ax.axhline(100 * t["full"]["est"], color="black", lw=0.8, ls=(0, (1, 1)), label=NAMES["full"])
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("Budget (% of words kept)")
        ax.set_xticks(x)
    axes[0].set_ylabel("%")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_mabsp_budgets.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
