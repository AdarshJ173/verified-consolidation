#!/usr/bin/env bash
# Rebuild figures, the PDF and the web page.
#   needs: python3 + matplotlib, graphviz, TeX Live (IEEEtran, newtx), pandoc >= 3
set -euo pipefail
cd "$(dirname "$0")"
python3 figures/make_figures.py
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
bibtex paper >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null
python3 web/build_site.py
echo "built paper/paper.pdf and paper/site/"
