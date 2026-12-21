#!/usr/bin/env bash
# Runs the unit suite with every solve_nonzero answer cross-checked against Z3
# (BRASS_Z3_ORACLE, docs/semantics.md "Solver Cross-Check Against Z3") and
# fails on any disagreement.
#
#   scripts/z3-oracle-gate.sh <brass_unit_tests> [min_agree]
#
# Two runs, from the repository root:
#   1. A mutation run over the solver's own tests, every 20th Sat reported to
#      the oracle as Unsat: it must flag at least one (UNSOUND(mutation)),
#      or the gate could not see a wrong answer and proves nothing.
#   2. The whole suite under the oracle: no UNSOUND, EXPORT_MISMATCH,
#      BAD_SAT_MODEL or SAT_VS_UNSAT; at least min_agree (default 5000)
#      queries agreeing; Z3 timeouts and unknowns at most 2% of the queries.
# Whether the suite's tests pass is not judged here (that is ctest's).
#
# Needs z3 on PATH or BRASS_Z3_BIN. A z3 that does not run fails the gate
# rather than leaving every query "z3_unknown".
set -uo pipefail

bin="${1:?usage: z3-oracle-gate.sh <brass_unit_tests> [min_agree]}"
min_agree="${2:-5000}"
bin="$(cd "$(dirname "$bin")" && pwd)/$(basename "$bin")"
root="$(cd "$(dirname "$0")/.." && pwd)"
z3="${BRASS_Z3_BIN:-z3}"

if ! "$z3" -version >/dev/null 2>&1; then
    echo "error: '$z3' does not run; install z3 or set BRASS_Z3_BIN" >&2
    exit 1
fi
echo "z3: $("$z3" -version)"

work="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/brass-z3-oracle"
rm -rf "$work"
mkdir -p "$work/mutate" "$work/suite"
export BRASS_Z3_TIMEOUT="${BRASS_Z3_TIMEOUT:-10}"
cd "$root" || exit 1

# The log's columns: id brass z3 class theory cone_nodes z3_ms.
count() { awk -F'\t' -v c="$2" '$4 == c { n++ } END { print n + 0 }' "$1"; }

echo "== mutation run (BVSolver tests, every 20th Sat reported as Unsat)"
BRASS_Z3_ORACLE="$work/mutate/log.tsv" BRASS_Z3_ORACLE_MUTATE=20 \
    "$bin" --filter=BVSolver >"$work/mutate/out.txt" 2>&1
if [[ ! -s "$work/mutate/log.tsv" ]]; then
    echo "FAIL: the mutation run logged no queries" >&2
    exit 1
fi
caught=$(count "$work/mutate/log.tsv" "UNSOUND(mutation)")
echo "queries: $(wc -l <"$work/mutate/log.tsv" | tr -d ' '), mutations caught: $caught"
if (( caught == 0 )); then
    echo "FAIL: no injected wrong Unsat was caught" >&2
    exit 1
fi

echo "== the whole suite under the oracle"
BRASS_Z3_ORACLE="$work/suite/log.tsv" "$bin" >"$work/suite/out.txt" 2>&1
tail -3 "$work/suite/out.txt"
log="$work/suite/log.tsv"
if [[ ! -s "$log" ]]; then
    echo "FAIL: the suite logged no queries" >&2
    exit 1
fi
total=$(wc -l <"$log" | tr -d ' ')
echo "by class:"
cut -f4,5 "$log" | sort | uniq -c | sort -rn

fail=0
for c in UNSOUND EXPORT_MISMATCH BAD_SAT_MODEL SAT_VS_UNSAT; do
    n=$(count "$log" "$c")
    if (( n > 0 )); then
        echo "FAIL: $n $c" >&2
        awk -F'\t' -v c="$c" '$4 == c { print "  " $1 }' "$log" | head -20 >&2
        fail=1
    fi
done
agree=$(count "$log" agree)
# The float ICP's refutations are counted apart: Z3 times out on many (f32
# products and quotients), and what it does answer must reach a floor.
icp=$(awk -F'\t' '$4 == "agree" && $5 == "icp" { n++ } END { print n + 0 }' "$log")
unknown=$(awk -F'\t' '($4 == "z3_unknown" || $4 == "inconclusive") && $5 != "icp" { n++ } END { print n + 0 }' "$log")
if (( icp < 50 )); then
    echo "FAIL: $icp float ICP refutations agreed, under the floor of 50" >&2
    fail=1
fi
if (( agree < min_agree )); then
    echo "FAIL: $agree queries agreed, under the floor of $min_agree" >&2
    fail=1
fi
if (( unknown * 50 > total )); then
    echo "FAIL: $unknown of $total queries unknown or inconclusive (over 2%)" >&2
    fail=1
fi
if (( fail )); then
    echo "the disagreeing queries (.smt2, Z3's answer appended) are in $work/suite" >&2
    exit 1
fi
echo "OK: $agree of $total queries agree with Z3"
