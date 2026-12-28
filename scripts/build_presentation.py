#!/usr/bin/env python3
"""Fill the presentation templates with generated numbers. Add --check to compare without writing.
Any number typed in a template must be on ALLOWED. Result numbers must use {{Macro}} placeholders."""
import json
import pathlib
import re
import sys

D = pathlib.Path("docs/presentation")
ALLOWED = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",   # slide, figure and table numbers; H1, H2, P1, P2
           "50",                  # matched coverage (%)
           "0.2", "0.4", "0.6",   # retention ratios
           "750", "500",          # the illustrative example
           "1.5", "2.5"}          # model names


def main():
    check = "--check" in sys.argv
    n = json.load(open("assets/generated/numbers.json"))
    problems = []
    for t in sorted((D / "templates").glob("*.md")):
        s = t.read_text()
        bare = re.sub(r"\{\{\w+\}\}|`[^`]*`", " ", s)
        problems += [f"{t}: typed number {x}" for x in sorted(set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?", bare)) - ALLOWED)]
        names = set(re.findall(r"\{\{(\w+)\}\}", s))
        problems += [f"{t}: unknown number {x}" for x in sorted(names - set(n))]
        if names <= set(n):
            text = re.sub(r"\{\{(\w+)\}\}", lambda m: re.sub(r"\\ensuremath\{([^{}]*)\}", r"\1", n[m[1]]["text"].replace("{,}", ",")), s)
            out = D / t.name
            if check and (not out.exists() or out.read_text() != text):
                problems.append(f"{out} is out of date")
            elif not check:
                out.write_text(text)
    print("\n".join(problems) or "OK: presentation files match the generated numbers")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
