"""python -m maraabsp.experiments.phase5_diagnostics -> results/phase5/diagnostics.json

Structural checks on p5_train and p5_dev (Amendment 1 and its Correction), using the frozen extractor and no decision model.
Prompt lengths are approximate (1.3 x words + 250), and only affect which actions fit the budget. Gold-critical spans are
used only to count what P1 drops, never as a controller input."""
import json
from collections import Counter

from ..acquisition.env import Env
from ..compression.absp import ABSP
from ..extraction.semantic import SemanticExtractor
from .common import load_cfg, load_data


class ApproxTokens:
    def n_tokens(self, evidence, query):
        return int(1.3 * len(evidence.split())) + 250


def main():
    cfg = load_cfg()
    p5 = cfg["phase5"]
    rho = json.load(open("results/extractor/frozen.json"))["semantic"]["rho_min"]
    X, A = SemanticExtractor(cfg["extractor"]["encoder"], rho), ABSP(cfg["compression"]["proxy_model"], cfg["compression"]["window"])
    prep = []
    for x in load_data("p5_train") + load_data("p5_dev"):
        w, n = A.score_words(x)
        omega, pos = [], 0
        for s in x["spans"]:
            k = len(s["text"].split())
            omega.append(float(w[pos:pos + k].mean()))
            pos += k
        prep.append((x, X(x), omega, n))
    out = {"instances": len(prep), "edges": sum(len(e.edges) for _, e, _, _ in prep),
           "one_way_edges": sum((b, a) not in set(e.edges) for _, e, _, _ in prep for a, b in e.edges), "by_r": {}}
    for r in p5["ratios"]:
        c = Counter()
        for x, e, omega, n in prep:
            env = Env(x, r, e, omega, n, ApproxTokens(), p5)
            E0 = frozenset(env.sel.ids)
            c["overrun"] += env.sel.overrun
            c["verify_fail_start"] += not env.verify(E0)
            cands = env.candidates(E0, set(), env.budget)
            lost = [i for i in x["gold_critical"] if i not in E0]
            c["critical_dropped"] += len(lost)
            c["critical_reachable"] += sum(any(a.kind == "retrieve" and i in a.add for a in cands) for i in lost)
            for a in cands:
                c["t0"] += 1
                c["t0_linked"] += a.kind == "retrieve" and env.linked(a.seed, E0)
                E1 = E0 | a.add
                c["verify_fail_one_action"] += not env.verify(E1)
                for b in env.candidates(E1, {a.key}, env.budget - a.cost):
                    c["t1"] += 1
                    c["t1_linked"] += b.kind == "retrieve" and env.linked(b.seed, E1)
        out["by_r"][str(r)] = {k: int(v) for k, v in c.items()}
    json.dump(out, open("results/phase5/diagnostics.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
