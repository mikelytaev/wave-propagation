#!/bin/bash
# Rebuilds the figures and the tables of the AWPL letter, then compiles the paper.
#
#   papers/awpl/scripts/build.sh             every figure and table, then paper.pdf
#   papers/awpl/scripts/build.sh --paper     paper.pdf only
#   papers/awpl/scripts/build.sh --figs 1 2  the scripts of figures 1 and 2 only, then paper.pdf
#
# PYTHON is the interpreter with the project environment (default: .venv/bin/python of the
# repository).  Each script caches its numerical runs in scripts/cache and reuses them;
# give --rerun to a script to recompute them.  The run times of Table I and of Fig. 3 are
# measured one run at a time: build.sh runs the scripts one after the other.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
cd "$root"
py="${PYTHON:-$root/.venv/bin/python}"
scripts=(fig1_coordinates tab1_slope_cases tab2_grid_refinement fig2_slope_fields fig3_terrain_short fig4_terrain_long)

# pdflatex + bibtex, then two more passes.  With no TeX installation on the host, the
# docker container "awpl-tex" is used: TeX Live, the repository mounted at /work (a
# stopped container is started).  With rootless docker the root user of the container is
# the user of the host, thus the files keep their owner.  To make the container:
#   docker run -d --name awpl-tex -v "$PWD:/work" ubuntu:26.04 sleep infinity
#   docker exec awpl-tex apt-get update
#   docker exec awpl-tex apt-get install -y --no-install-recommends texlive-latex-base \
#       texlive-latex-recommended texlive-latex-extra texlive-publishers texlive-fonts-recommended
compile() {
    local passes='pdflatex -interaction=nonstopmode paper >/dev/null && bibtex paper >/dev/null \
        && pdflatex -interaction=nonstopmode paper >/dev/null && pdflatex -interaction=nonstopmode paper >/dev/null'
    if command -v pdflatex >/dev/null 2>&1; then
        (cd "$here/.." && eval "$passes")
    elif docker container inspect awpl-tex >/dev/null 2>&1; then
        docker start awpl-tex >/dev/null
        docker exec -e HOME=/tmp awpl-tex bash -c "cd /work/papers/awpl && $passes"
    else
        echo "pdflatex not found: install TeX Live or start the container awpl-tex" >&2
        return 1
    fi
    echo "$root/papers/awpl/paper.pdf"
}

case "${1:-}" in
    --paper)
        compile ;;
    --figs)
        shift
        for n in "$@"; do
            for script in "$here/fig${n}_"*.py; do "$py" -u "$script"; done
        done
        compile ;;
    *)
        for s in "${scripts[@]}"; do
            "$py" -u "$here/$s.py"
        done
        compile ;;
esac
