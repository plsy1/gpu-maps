#!/bin/bash
# run.sh GPU_MAPS_BUILD_DIR: builds device_hash_test against a gpu-maps build's C libraries
# (as it is, and with -maxrregcount=24, NVBit's cap) and runs both.
set -u
B=${1:?gpu-maps build dir}
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
O=${OUT:-$H/out}; mkdir -p "$O"
F="-O2 -arch=native -std=c++17 --expt-relaxed-constexpr -I$R/device -I$R/layout -I$R/capi -I$R/host -I$R/store"
L="-L$B -lgpu_maps_stream_c -lgpu_maps_emit_c -Xlinker -rpath=$B -lcuda"
rc=0
for v in plain cap24; do
  X=; [ $v = cap24 ] && X="-maxrregcount=24"
  nvcc $F $X "$H/device_hash_test.cu" -o "$O/device_hash_test_$v" $L 2> "$O/build_$v.log" || { tail -5 "$O/build_$v.log"; exit 2; }
  mkdir -p "$O/$v"
  echo "== $v"
  GPU_MAPS_ROOT="$R" DEVICE_HASH_TEST_DIR="$O/$v" timeout -k 5 300 "$O/device_hash_test_$v" || rc=1
done
exit $rc
