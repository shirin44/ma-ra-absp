#!/usr/bin/env bash
# Check the paper's numbers, build docs/paper/main.pdf with tectonic, and fail on LaTeX problems.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/check_paper.py
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
SOURCE_DATE_EPOCH=1796083200 tectonic -X compile docs/paper/main.tex --keep-logs --outdir "$TMP" >"$TMP/out.txt" 2>&1 || { tail -30 "$TMP/out.txt"; exit 1; }
if grep -nE "^!|undefined|multiply defined|Overfull" "$TMP/main.log"; then echo "LaTeX problems found (above)"; exit 1; fi
cp "$TMP/main.pdf" docs/paper/main.pdf
echo "built docs/paper/main.pdf: no errors, undefined references or overfull lines"
