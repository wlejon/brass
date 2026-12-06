#!/usr/bin/env bash
# Export the BVSolver #153 regression corpus to SMT-LIB2 files via test_smt_equiv
# and cross-check every query against an external Z3 binary (if installed).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BRASS_BUILD_DIR:-$REPO_ROOT/build}"
TEST_BIN="$BUILD_DIR/tests/test_smt_equiv"

if [[ ! -x "$TEST_BIN" ]]; then
  echo "error: $TEST_BIN not found; build test_smt_equiv first" >&2
  exit 1
fi

TMPDIR_CORPUS="$(mktemp -d "${TMPDIR:-/tmp}/brass_smt2_corpus_XXXXXX")"
trap 'rm -rf "$TMPDIR_CORPUS"' EXIT

set +e
OUTPUT="$(BRASS_DUMP_SMT2_CORPUS_DIR="$TMPDIR_CORPUS" "$TEST_BIN" \
  "--exact=BVSolver #153 - Bitvector Identity & Edge-Case Regression Corpus (with SMT-LIB2 Export Check)" 2>&1)"
RC=$?
set -e
if [[ $RC -ne 0 ]]; then
  printf '%s\n' "$OUTPUT" >&2
  exit "$RC"
fi

shopt -s nullglob
SMT2_FILES=("$TMPDIR_CORPUS"/*.smt2)
shopt -u nullglob

if [[ ${#SMT2_FILES[@]} -eq 0 ]]; then
  echo "error: no .smt2 files exported by corpus test" >&2
  exit 1
fi

echo "Exported ${#SMT2_FILES[@]} SMT-LIB2 corpus queries."

Z3_BIN="$(command -v z3 || true)"
if [[ -z "$Z3_BIN" ]]; then
  echo "z3 not found on PATH; skipping external solver cross-check (SMT-LIB2 export verified)."
  exit 0
fi

for f in "${SMT2_FILES[@]}"; do
  name="$(basename "$f")"
  expected=""
  while IFS= read -r line; do
    if [[ "$line" == *"EXPECTED: unsat"* ]]; then
      expected="unsat"; break
    elif [[ "$line" == *"EXPECTED: sat"* ]]; then
      expected="sat"; break
    fi
  done < "$f"

  if [[ -z "$expected" ]]; then
    echo "error: missing EXPECTED header in $name" >&2
    exit 1
  fi

  z3_out="$("$Z3_BIN" "$f" 2>/dev/null || true)"
  first_line="$(printf '%s\n' "$z3_out" | awk 'NF { gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print; exit }')"
  if [[ "$first_line" != "$expected" ]]; then
    echo "FAIL $name: expected $expected, z3 returned '$first_line'" >&2
    exit 1
  fi
  echo "  [Z3 OK] $name: $first_line"
done
