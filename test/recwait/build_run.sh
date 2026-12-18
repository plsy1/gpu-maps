#!/bin/bash
# build_run.sh GPU_MAPS_BUILD_DIR [CASE...]: builds recwait_test (and the control with the
# crosser's ring removed) against a gpu-maps build and runs the cases, each under a deadline
set -u
B=${1:?gpu-maps build dir}; shift
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/../.." && pwd)"
O=${OUT:-$H/out}; mkdir -p "$O"
F="-O2 -arch=sm_87 -std=c++17 --expt-relaxed-constexpr -I$R/device -I$R/layout -I$R/capi -I$R/host"
L="-L$B -lgpu_maps_stream_c -lgpu_maps_emit_c -Xlinker -rpath=$B -lcuda"
nvcc $F "$H/recwait_test.cu" -o "$O/recwait_test" $L 2> "$O/build.log" || { tail -5 "$O/build.log"; exit 2; }
nvcc $F -DGPU_MAPS_RECWAIT_FAULT=1 "$H/recwait_test.cu" -o "$O/recwait_test_fault1" $L 2>> "$O/build.log" || exit 2
nvcc $F -DGPU_MAPS_RECWAIT_FAULT=2 "$H/recwait_test.cu" -o "$O/recwait_test_fault2" $L 2>> "$O/build.log" || exit 2
for c in ${*:-overflow slow stall gone partial drop words wwords ptx unpub control}; do
  if [ $c = unpub ]; then
    timeout -k 5 120 "$O/recwait_test_fault2" unpub > "$O/$c.txt" 2>&1; rc=$?
    v=$(tail -1 "$O/$c.txt")
  elif [ $c = control ]; then
    GPU_MAPS_RECWAIT_TEST_FAULT=1 timeout -k 5 120 "$O/recwait_test_fault1" overflow > "$O/$c.txt" 2>&1; rc=$?
    # the control must fail: the crosser never rings
    [ $rc = 1 ] && v=CAUGHT || v="NOT CAUGHT (rc $rc)"
  else
    timeout -k 5 120 "$O/recwait_test" $c > "$O/$c.txt" 2>&1; rc=$?
    v=$(tail -1 "$O/$c.txt")
  fi
  echo "== $c: $v"; grep -v "^\[gpu_maps" "$O/$c.txt" | head -8
done
