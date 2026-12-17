#!/bin/sh
# Correctness suite for build/sgemm: every case checks every element of
# every run against a double-precision reference (within the float32 error
# bound of its own dot product) and requires all runs to be bit-identical.
# Usage: sudo scripts/sgemm-verify.sh [extra sgemm args, e.g. --bin k.bin]
cd "$(dirname "$0")/.." || exit 1
fail=0
run() {
    out=$(timeout 120 build/sgemm "$@" 2>&1)
    res=$(echo "$out" | tail -1)
    line=$(echo "$out" | grep -E "over bound" | tr -s ' ')
    printf '%-44s %s %s\n' "$*" "$res" "$line"
    [ "$res" = PASS ] || fail=1
}
X="$*"
# edge cases in k, single job
run -n 3 -s 24 1 32 $X
run -n 3 -s 24 2 32 $X
run -n 3 -s 24 3 32 $X
# job grids: 2, 3, 12 jobs; many column pairs per job; tall
run -n 3 -s 24 3 64 $X
run -n 3 -s 24 3 96 $X
run -n 3 -s 24 3 384 $X
run -n 3 -s 288 3 32 $X
run -n 3 -s 24 363 3072 $X
# alpha / beta, including zero
run -n 3 -s 96 100 384 -a 0 -b 1 $X
run -n 3 -s 96 100 384 -a 1 -b 0 $X
run -n 3 -s 192 100 1024 -a 0.5 -b -2 $X
run -n 3 -s 96 100 384 -a -1.5 -b 0.25 $X
# long reductions
run -n 3 -s 96 1000 768 $X
# the benchmark case, many runs
run -n 100 $X
[ $fail = 0 ] && echo "ALL PASS" || echo "SOME CASES FAILED"
exit $fail
