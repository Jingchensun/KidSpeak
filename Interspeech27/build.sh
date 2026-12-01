#!/usr/bin/env bash
# Compile paper.tex -> paper.pdf with pdfLaTeX + BibTeX (TinyTeX in ~/.TinyTeX).
# The Interspeech class checks its own md5 with \pdfmdfivesum, so it only works with pdfLaTeX.
# Usage: bash build.sh [main]   (default: paper)
set -e
cd "$(dirname "$0")"
export PATH=${HOME}/.TinyTeX/bin/x86_64-linux:${PATH}
MAIN=${1:-paper}
for f in Interspeech27.cls IEEEtran.bst; do
  [ -f $f ] || { echo "missing $f: copy it from the official Interspeech 2027 template into $(pwd)"; exit 1; }
done
latexmk -pdf -interaction=nonstopmode -halt-on-error ${MAIN}.tex > ${MAIN}.build.log 2>&1 \
  || { grep -A5 -m3 "^!" ${MAIN}.log || tail -30 ${MAIN}.build.log; exit 1; }
grep -E "LaTeX Warning: (Reference|Citation)|undefined" ${MAIN}.log | sort -u || true
echo "wrote $(pwd)/${MAIN}.pdf ($(grep -oE "[0-9]+ pages" ${MAIN}.log | tail -1))"
