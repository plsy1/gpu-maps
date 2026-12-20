#!/bin/bash
# run.sh [--update]: builds emit_golden (the emitters and the C emitter
# library, no CUDA), runs it and compares its output with golden.txt.
# --update rewrites golden.txt instead (only when a text change is meant).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$(dirname "$HERE")")
WORK=${WORK:-$(mktemp -d)}
CXX=${CXX:-c++}
"$CXX" -std=c++20 -O1 -Wall -I"$ROOT/emit" -I"$ROOT/layout" -I"$ROOT/capi" \
	"$HERE/emit_golden.cpp" "$ROOT/emit/gpu_maps_emit.cpp" \
	"$ROOT/capi/gpu_maps_emit_c.cpp" -o "$WORK/emit_golden"
"$WORK/emit_golden" > "$WORK/out.txt"
if [ "${1:-}" = --update ]; then
	cp "$WORK/out.txt" "$HERE/golden.txt"
	echo "golden.txt updated"
elif cmp -s "$WORK/out.txt" "$HERE/golden.txt"; then
	echo "emit_golden: PASS (identical to golden.txt)"
else
	diff "$HERE/golden.txt" "$WORK/out.txt" | head -40
	echo "emit_golden: FAIL (output differs from golden.txt)"
	exit 1
fi
