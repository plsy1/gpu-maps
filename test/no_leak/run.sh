#!/bin/bash
# run.sh: compiles no_leak.cu with nvcc against device/gpu_maps.cuh and runs it.
set -u
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd); O=${WORK:-$(mktemp -d)}
if ! nvcc -std=c++17 --expt-relaxed-constexpr -I"$R/device" -I"$R/layout" "$H/no_leak.cu" \
	-o "$O/no_leak" 2> "$O/no_leak.log"; then
	grep -m3 "error" "$O/no_leak.log"
	echo "no_leak: FAIL (the header's names reach the global namespace)"; exit 1
fi
"$O/no_leak" && echo "no_leak: PASS" || { echo "no_leak: FAIL (run)"; exit 1; }
