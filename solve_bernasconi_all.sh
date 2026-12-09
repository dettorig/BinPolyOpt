#!/usr/bin/env bash
# Solve experiment on the Bernasconi instances: Gurobi (1 h per run) without cuts and with the cuts of
# an exact root loop, on the 33 instances with <= 15,000 edges. Resumable: rerun the same command after
# an interruption.
#   variants: st2 / st3 / st4 = spanning tree |F| <= 2 / 3 / 4 (staged), flower, ri;
#             the first variant also computes the baseline (Gurobi alone), the others reuse it.
#   requirements: Python 3.11, numpy, gurobipy 13.0.3 with a valid Gurobi license; the instances are
#   read from bern_data/ (no network needed).
#   usage:  THREADS=6 nohup bash solve_bernasconi_all.sh > solve_bernasconi.out 2>&1 &
#           VARIANTS="st2 flower" THREADS=6 nohup bash solve_bernasconi_all.sh > solve_bernasconi.out 2>&1 &
set -u
PY=${PYTHON:-python3}
THREADS=${THREADS:-6}
VARIANTS=${VARIANTS:-"st2 st3 st4 flower ri"}

first=""
for v in $VARIANTS; do
    case "$v" in
        st2|st3|st4) args="--family st --max-F ${v#st}" ;;
        flower|ri)   args="--family $v" ;;
        *) echo "unknown variant $v"; exit 1 ;;
    esac
    out="bern_results/solve_${v}"
    if [ -z "$first" ]; then
        first="$out"
        $PY -u solve_bernasconi.py --instances upto15k $args --threads "$THREADS" --out "$out"
    else
        $PY -u solve_bernasconi.py --instances upto15k $args --threads "$THREADS" --out "$out" --reuse-base "$first"
    fi
done
