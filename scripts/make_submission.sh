#!/usr/bin/env bash
# Build an anonymous submission copy of the committed repo: no git history, no AWS account details, no working notes.
#   bash scripts/make_submission.sh [OUT_DIR]   (default: ../ma-ra-absp-submission, plus a .zip next to it)
# Refuses if there are uncommitted changes, and fails if any identifying string survives. Personal names are read from the
# untracked file .identity_patterns (one per line), so they never appear in the repo.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=${1:-../ma-ra-absp-submission}
[ -z "$(git status --porcelain)" ] || { echo "Commit first: the copy is built from HEAD"; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT already exists"; exit 2; }
mkdir -p "$OUT"
git archive HEAD | tar -x -C "$OUT"
[ -s .identity_patterns ] || { echo "Missing .identity_patterns (untracked, one name per line)"; exit 2; }
rm -f "$OUT/MORNING_REPORT.md" "$OUT/scripts/make_submission.sh"   # working notes; this script contains the patterns
find "$OUT" -type f \( -name '*.md' -o -name '*.sh' -o -name '*.py' -o -name '*.tex' -o -name '*.yaml' -o -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.txt' -o -name '*.csv' \) -print0 |
  xargs -0 perl -pi -e '
    s/\bi-0[0-9a-f]{8,17}\b/INSTANCE_ID/g;
    s/\bsgr?-0[0-9a-f]{8,17}\b/SG_ID/g;
    s/AISI-gpu-training/GPU_INSTANCE/g;
    s/aisi-gpu-key/ssh-key/g;
    s{s3://aisi-[A-Za-z0-9-]+}{the existing shared bucket}g;
    s/\bthe AISI bucket\b/the existing shared bucket/g;
    s/\bno AISI files\b/no existing files/g;
    s/\bAISI\b/PROFILE/g;
    s/\bRMIT\b/the university/g;
    s/one author \(Claude\)/one author/g;
  '
bad=$( { grep -rIliF -f .identity_patterns "$OUT"; grep -rIlE -i '/Users/|assumed-role|\baisi\b|aisi-|\brmit\b|vnfairness|\bi-0[0-9a-f]{8,}|\bsgr?-0[0-9a-f]{8,}|([0-9]{1,3}\.){3}[0-9]{1,3}' "$OUT"; } | grep -vE '\.(pdf|png)$' | sort -u || true)
[ -z "$bad" ] || { echo "IDENTIFYING STRINGS REMAIN in:"; echo "$bad"; exit 1; }
for f in $(find "$OUT" -name '*.pdf'); do
  if strings "$f" | grep -qiF -f .identity_patterns || strings "$f" | grep -qF /Users/; then echo "IDENTIFYING STRING in $f"; exit 1; fi
done
(cd "$(dirname "$OUT")" && rm -f "$(basename "$OUT").zip" && zip -qr "$(basename "$OUT").zip" "$(basename "$OUT")")
echo "built $OUT ($(find "$OUT" -type f | wc -l | tr -d ' ') files, from git $(git rev-parse --short HEAD)) and $OUT.zip; identity check passed"
