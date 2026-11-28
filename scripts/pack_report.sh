#!/usr/bin/env bash
# Zip the report for Overleaf (New Project -> Upload Project).
# The zip holds main.tex, references.bib and the figures the report uses, in figures/.
# Usage (from the repository root):  bash scripts/pack_report.sh
set -euo pipefail
cd "$(dirname "$0")/.."

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/figures"
cp report/main.tex report/references.bib "$stage/"

# Every figure referenced by \includegraphics{...} in main.tex.
grep -o 'includegraphics\(\[[^]]*\]\)\?{[^}]*}' report/main.tex | sed 's/.*{\(.*\)}/\1/' | sort -u |
while read -r fig; do
  cp "results/figures/$fig" "$stage/figures/"
done

out=report/eventflow_report_overleaf.zip
rm -f "$out"
(cd "$stage" && zip -qr - .) > "$out"
echo "wrote $out"
unzip -l "$out"
