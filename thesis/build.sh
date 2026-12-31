#!/bin/sh
set -e
cd "$(dirname "$0")"
export TEXINPUTS="./styles/packages/:$TEXINPUTS:"
compile() { xelatex -interaction=nonstopmode -halt-on-error -file-line-error thesis.tex; }
compile
bibtex thesis
compile
compile
compile
if grep -Eq 'undefined references|undefined citations|Missing character:|Overfull \\[hv]box|Rerun to get cross-references' thesis.log; then
    echo 'Inspect thesis.log before release.' >&2
    exit 1
fi
