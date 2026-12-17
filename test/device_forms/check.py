#!/usr/bin/env python3
"""Checks device/gpu_maps.cuh against the PTX emitters: for each case one
kernel computes, in the same thread, the slot of the CUDA C form and of the
emitted PTX (inline asm), and counts the threads where they differ.

  python3 -I check.py <libgpu_maps_emit_c.so> <work dir>

Needs nvcc and a GPU (sm_70 or later). Prints one line per case and exits 1
on any difference."""
import ctypes, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
lib = ctypes.CDLL(sys.argv[1])
work = sys.argv[2]
os.makedirs(work, exist_ok=True)
lib.gpu_maps_c_sum_lookup.restype = ctypes.c_void_p
lib.gpu_maps_c_sum_lookup.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
lib.gpu_maps_c_array_lookup.restype = ctypes.c_void_p
lib.gpu_maps_c_array_lookup.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
lib.gpu_maps_c_free.argtypes = [ctypes.c_void_p]

def text(p):
    t = ctypes.string_at(p).decode()
    lib.gpu_maps_c_free(p)
    # inline asm: escape %, then the key (%1) and the result (%0)
    return t.replace('%', '%%').replace('KEYREG', '%1').replace('RETREG', '%0')

BASE = 0x7f0000000000
# (kind, value_size, max_entries, shards or threads, grid, block)
CASES = [
    ('sum', 8, 1, 256, (64, 1, 1), (256, 1, 1)),
    ('sum', 8, 16, 256, (40, 3, 1), (128, 2, 1)),
    ('sum', 8, 1000, 32, (16, 1, 2), (64, 1, 1)),
    ('sum', 16, 300, 1024, (30, 1, 1), (96, 1, 1)),
    ('sum', 8, 1 << 23, 1024, (8, 1, 1), (256, 1, 1)),  # key x shards past 32 bits
    ('array', 8, 1, 64 * 256, (64, 1, 1), (256, 1, 1)),
    ('array', 8, 4, 40 * 3 * 2 * 128 * 2, (40, 3, 2), (32, 2, 2)),
    ('array', 16, 3, 1000, (16, 2, 1), (64, 1, 1)),  # threads past the map
]
src = ['#include "gpu_maps.cuh"', '#include <cstdio>', 'using namespace gpu_maps_dev;']
for i, (kind, vs, me, st, g, b) in enumerate(CASES):
    if kind == 'sum':
        p = lib.gpu_maps_c_sum_lookup(BASE, vs, me, st, i, b'KEYREG', b'RETREG')
        cform = 'sum_slot(%dull, %d, %dull, %d, key)' % (BASE, vs, me, st)
    else:
        p = lib.gpu_maps_c_array_lookup(BASE, vs, me, st, i, b'KEYREG', b'RETREG')
        cform = 'array_slot(%dull, %d, %dull, %dull, key)' % (BASE, vs, me, st)
    asm = text(p)
    src.append('__global__ void k%d(unsigned long long *bad, unsigned long long *n) {' % i)
    src.append('  const unsigned t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x'
               ' + 977u * (blockIdx.x + 3u * blockIdx.y + 11u * blockIdx.z);')
    key = 't %% %du' % (me + 2) if me < (1 << 20) else '(t * 2654435761u) %% %du' % (me + 2)
    src.append('  const unsigned key = %s;' % key.replace('%%', '%'))
    src.append('  unsigned long long a = 0;')
    src.append('  asm volatile(%s : "=l"(a) : "r"(key));' % ' '.join(
        '"%s\\n"' % l.replace('\\', '\\\\').replace('"', '\\"') for l in asm.splitlines()))
    src.append('  const unsigned long long c = %s;' % cform)
    src.append('  atomicAdd(n, 1ull); if (a != c) atomicAdd(bad, 1ull);')
    src.append('}')
src.append('int main() { unsigned long long *d; cudaMalloc(&d, 16); int fail = 0;')
for i, (kind, vs, me, st, g, b) in enumerate(CASES):
    src.append('  cudaMemset(d, 0, 16); k%d<<<dim3(%d,%d,%d), dim3(%d,%d,%d)>>>(d, d + 1);' % ((i,) + g + b))
    src.append('  { unsigned long long h[2]; cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost);'
               ' printf("case %d %s: %%llu threads, %%llu differ\\n", h[1], h[0]);'
               ' if (h[0] || !h[1]) fail = 1; }' % (i, kind))
src.append('  cudaError_t e = cudaGetLastError(); if (e) { printf("%s\\n", cudaGetErrorString(e)); fail = 1; }')
src.append('  printf(fail ? "FAIL\\n" : "PASS\\n"); return fail; }')
cu = os.path.join(work, 'device_forms.cu')
open(cu, 'w').write('\n'.join(src) + '\n')
exe = os.path.join(work, 'device_forms')
subprocess.run(['nvcc', '-O2', '-arch=native', '--expt-relaxed-constexpr', '-I', os.environ.get('GPU_MAPS_DEVICE_DIR', os.path.join(ROOT, 'device')),
                '-I', os.path.join(ROOT, 'layout'), cu, '-o', exe], check=True)
sys.exit(subprocess.run([exe]).returncode)
