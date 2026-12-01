#!/usr/bin/env bash
# Run every unittest suite and print: passed / skipped (needs data) / failed.
#
# Usage: scripts/run_tests.sh            (uses `python` on PATH)
#        PYTHON=.venv/bin/python scripts/run_tests.sh
#
# Tests that need third-party raw data or the private evaluation reserve are
# skipped (with a reason) unless those inputs are present; see EMG_DATA_ROOT.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

# Each directory containing test_*.py is one suite, run in its own process.
SUITES=$(find . -path ./.venv -prune -o -path ./.git -prune -o -name 'test_*.py' -print \
         | xargs -n1 dirname | sort -u)

total_run=0; total_skip=0; total_fail=0; failed_suites=()
for d in $SUITES; do
  out=$("$PY" -m unittest discover -s "$d" -t "$d" -p 'test_*.py' 2>&1)
  ran=$(printf '%s\n' "$out" | sed -n 's/^Ran \([0-9]*\) tests\{0,1\}.*/\1/p' | tail -1)
  last=$(printf '%s\n' "$out" | grep -E '^(OK|FAILED)' | tail -1)
  skip=$(printf '%s\n' "$last" | sed -n 's/.*skipped=\([0-9]*\).*/\1/p')
  fail=$(printf '%s\n' "$last" | sed -n 's/.*failures=\([0-9]*\).*/\1/p')
  err=$(printf '%s\n' "$last" | sed -n 's/.*errors=\([0-9]*\).*/\1/p')
  ran=${ran:-0}; skip=${skip:-0}; fail=${fail:-0}; err=${err:-0}
  bad=$((fail + err))
  if [ -z "$last" ]; then bad=$((bad + 1)); fi   # suite crashed before summary
  printf '%-40s ran=%-3s pass=%-3s skip=%-3s fail=%s\n' "$d" "$ran" "$((ran - skip - bad))" "$skip" "$bad"
  if [ "$bad" -gt 0 ]; then failed_suites+=("$d"); printf '%s\n' "$out" | grep -E '^(FAIL|ERROR):' | sed 's/^/    /'; fi
  total_run=$((total_run + ran)); total_skip=$((total_skip + skip)); total_fail=$((total_fail + bad))
done

echo "------------------------------------------------------------------"
echo "passed: $((total_run - total_skip - total_fail))   skipped (needs data): $total_skip   failed: $total_fail   (total: $total_run)"
if [ "$total_fail" -gt 0 ]; then
  echo "failing suites: ${failed_suites[*]}"
  exit 1
fi
