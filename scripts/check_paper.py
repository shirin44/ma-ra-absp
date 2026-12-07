#!/usr/bin/env python3
"""Check the paper. Usage: .venv/bin/python scripts/check_paper.py
  1. Generated numbers and tables match the result files (paper_assets --check).
  2. Every number typed in a .tex file is on ALLOWED, with a reason. Results must use generated macros.
  3. Illustrative decision risks and the settings on ALLOWED match the code and run config.
  4. Labels, references, citations, figures and inputs all resolve; no TODOs or author names.
Writes results/paper_check.md. Exits with an error if anything fails."""
import json
import pathlib
import re
import subprocess
import sys

P = pathlib.Path("docs/paper")
FILES = sorted(P.glob("0*.tex"))
NUM = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\{,\}\d{3})*(?:\.\d+)?")
# (file pattern, number, reason). "*" means any paper file.
RS = "retention ratio r"
ALLOWED = [
    ("*", "0.2", RS), ("*", "0.4", RS), ("*", "0.6", RS),
    ("*", "95", "confidence level of the intervals"),
    ("*", "0", "zero, index, set bound, or step t=0"), ("*", "1", "unit, index or bound"),
    ("*", "2", "label index (B2, P2, H2) or exponent"), ("*", "3", "example span index"),
    ("*", "750", "running example: illustrative claim"), ("*", "500", "running example: illustrative limit (also Table 1's example)"),
    ("0[05678]*", "50", "matched coverage c=0.5, as a percentage"),
    ("0[58]*", "0.5", "matched coverage"), ("0[58]*", "0.3", "matched coverage"), ("0[58]*", "0.7", "matched coverage"),
    ("05*", "4", "baseline name B4"), ("05*", "5", "baseline name B5"),
    ("0[568]*", "7", "7B model name"), ("0[568]*", "1.5", "1.5B model name"), 
    ("0[45]*", "2.5", "Qwen2.5 model name"), ("01*", "30", "Wang et al. (2026): sessions with deletions after compaction"),
    ("01*", "100", "Wang et al. (2026): sessions"), ("01*", "28", "Wang et al. (2026): deletion sessions where the constraint was dropped"),
    ("03*", "30", "illustrative entry in the constraint taxonomy table"),
    ("03*", "10", "worked illustration of Proposition 1"), ("03*", "0.9", "worked illustration of Proposition 1"),
    ("04*", "10", "worked example: default cost c_UA"), ("04*", "0.9", "worked example: approval threshold"),
    ("04*", "4", "span index in the method"), ("04*", "5", "span index"),
    ("04*", "6", "all-MiniLM-L6-v2 model name"),
    ("04*", "1{,}000", "feature scaling used in the code"),
    ("04*", "7", "7B model name"),
    ("04*", "400", "chunk size in words (CHUNK_WORDS in feasibility_quality.py)"),
    ("02*", "100{,}000", "InfiniteBench: contexts over 100K tokens (its title)"),
    ("05*", "10", "evidence budget in % of words (BUDGETS in mabsp_study.py)"),
    ("0[1-8]*", "4", "study number (studies 1 to 4)"),
    ("05*", "20", "evidence budget in % of words (BUDGETS in mabsp_study.py)"),
    ("05*", "30", "evidence budget in % of words (BUDGETS in mabsp_study.py)"),
    ("04*", "0.5", "chunk cap share (MAX_SHARE in mabsp_study.py)"),
    ("05*", "3", "hypothesis name H3"), ("04*", "3", "hypothesis name H3"),
    ("0[0-7]*", "14", "14B model name (DECIDER in mabsp_study4.py)"),
    ("0[0-7]*", "2{,}000", "study 4 evidence budget in words (BUDGETS4 in mabsp_study4.py)"),
    ("0[0-7]*", "4{,}000", "study 4 evidence budget in words (BUDGETS4 in mabsp_study4.py)"),
    ("0[0-7]*", "8{,}000", "study 4 evidence budget in words (BUDGETS4 in mabsp_study4.py)"),
    ("0[0-7]*", "400", "chunk size in words (CHUNK_WORDS in feasibility_quality.py)"),
    ("05*", "100", "dense retrieval passage size in words (PASSAGE_WORDS in mabsp_study4.py)"),
] + [("04*", n, "worked example: illustrative probability") for n in ("0.25", "0.70", "0.05", "0.96", "0.03", "0.01")]


def strip(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(label|ref|eqref|cite|input|includegraphics|begin|end|hspace|vspace|setlength)(\[[^\]]*\])?\{[^}]*\}(\{[^}]*\})?", " ", tex)
    tex = re.sub(r"p\{[\d.]+\\(?:linewidth|textwidth|columnwidth)\}|p\{[\d.]+cm\}|\[leftmargin=\*\]|\[(?:label=)?\(?\\roman\*\)?[^\]]*\]", " ", tex)
    return re.sub(r"\\[A-Za-z]+", " ", tex)


def literals():
    found, bad = {}, []
    for f in FILES:
        for ln, line in enumerate(strip(f.read_text()).split("\n"), 1):
            for m in NUM.finditer(line):
                why = [w for pat, n, w in ALLOWED if n == m.group() and (pat == "*" or pathlib.PurePath(f.name).match(pat))]
                if why:
                    found.setdefault((f.name, m.group(), why[0]), []).append(ln)
                else:
                    bad.append(f"{f.name}:{ln}: '{m.group()}' in: {line.strip()[:80]}")
    return found, bad


def settings_match():
    """Compare typed settings with the final run's config and the code's risk calculation."""
    c = json.load(open("results/phase5/qwen7b_p5/eval_test_meta.json"))["config"]
    p5, bad = c["phase5"], []
    if [str(r) for r in p5["ratios"]] != ["0.2", "0.4", "0.6"] or p5["primary_ratio"] != 0.2:
        bad.append("retention ratios differ from the paper")
    if sorted(p5["coverages"]) != [0.3, 0.5, 0.7] or p5["coverages"][0] != 0.5:
        bad.append("coverages differ from the paper")
    d = c["loss"]["default"]
    if 1 - d["c_UE"] / d["c_UA"] != 0.9 or d["c_UA"] != 10:
        bad.append("the approval threshold differs from the paper")
    code = pathlib.Path("src/maraabsp/acquisition/utility.py").read_text()
    if 'f["cost"] / 1000' not in code:
        bad.append("cost scaling differs from the paper")
    return bad


def structure():
    bad = []
    src = {f.name: re.sub(r"(?<!\\)%.*", "", f.read_text()) for f in [*FILES, P / "main.tex"]}
    alltex = "\n".join(src.values())
    labels = re.findall(r"\\label\{([^}]+)\}", alltex)
    bad += [f"duplicate label {x}" for x in {x for x in labels if labels.count(x) > 1}]
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", alltex))
    bad += [f"undefined reference {x}" for x in sorted(refs - set(labels))]
    bad += [f"never referenced: {x}" for x in labels if x.startswith(("fig:", "tab:")) and x not in refs]
    bib = re.findall(r"^@\w+\{([^,]+),", (P / "references.bib").read_text(), re.M)
    cites = {k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", alltex) for k in m.split(",")}
    bad += [f"missing bib entry {x}" for x in sorted(cites - set(bib))] + [f"uncited bib entry {x}" for x in sorted(set(bib) - cites)]
    bad += [f"missing figure {x}" for x in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", alltex) if not (P / (x + ".pdf")).exists()]
    bad += [f"missing input {x}" for x in re.findall(r"\\input\{([^}]+)\}", alltex) if not (P / (x + ".tex")).exists()]
    macros = set(re.findall(r"\\newcommand\{\\(\w+)\}", (P / "generated" / "numbers.tex").read_text()))
    used = set(re.findall(r"\\([A-Za-z]+)\{\}", alltex)) - {"date"}
    bad += [f"undefined number macro \\{x}" for x in sorted(used - macros)]
    for name, t in src.items():
        if re.search(r"\\todo|TODO|FIXME|XXX", t):
            bad.append(f"TODO left in {name}")
    for f in [*P.glob("*.tex"), P / "references.bib", *(P / "generated").glob("*")]:
        if re.search("|".join(("sh" + "irin", "shu" + "jaa", "gi" + "nel", "dor" + "leon")), f.read_text(), re.I):
            bad.append(f"author name in {f}")
    return bad, len(labels), len(cites), len(used & macros)


def main():
    gen = subprocess.run([sys.executable, "-m", "maraabsp.experiments.paper_assets", "--check"], capture_output=True, text=True)
    found, bad_lit = literals()
    bad_str, n_labels, n_cites, n_macros = structure()
    problems = ([] if gen.returncode == 0 else [gen.stderr.strip().split("\n")[-1]]) + bad_lit + settings_match() + bad_str
    out = ["# Paper check", "", "Generated by `scripts/check_paper.py`.", "",
           f"**{'PASS' if not problems else 'FAIL'}**: {gen.stdout.strip().splitlines()[-1] if gen.returncode == 0 else 'generated files are out of date'}; "
           f"{n_macros} generated numbers used in the text; {n_labels} labels; {n_cites} citations.", ""]
    out += [f"- PROBLEM: {p}" for p in problems]
    out += ["", "## Numbers typed in the text (none are experimental results from this study)", "", "| File | Number | Uses | Reason |", "|---|---|---|---|"]
    out += [f"| {f} | {n} | {len(v)} | {w} |" for (f, n, w), v in sorted(found.items())]
    pathlib.Path("results/paper_check.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[4:5] + [f"- {p}" for p in problems]))
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
