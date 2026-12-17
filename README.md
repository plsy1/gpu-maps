# gpu-maps

Map storage for GPU instrumentation: the place where probes inserted into CUDA kernels keep their
data, built so that its memory does not grow with the number of threads a kernel launches and so
that data is combined on the GPU before it reaches the CPU.

An instrumentation tool (the *host*) finds map operations in its probe code, asks gpu-maps for the
PTX that performs each one, and splices that text into the patched kernel. gpu-maps owns the
device layouts, the PTX, the device memory and the delivery of results to the CPU. Hosts so far:
[bpftime](https://github.com/eunomia-bpf/bpftime), [Neutrino](https://github.com/open-neutrino/neutrino)
and [NVBit](https://github.com/NVlabs/NVBit) (whose probes are CUDA C: `device/gpu_maps.cuh`).

## The maps

| Map | For | Device memory | To the CPU |
|---|---|---|---|
| Sum array | adds into keys 0..N-1 (counters, histograms) | keys x (SMs rounded up to a power of two) x 32 shards x 8 B; independent of threads | snapshot, shards summed |
| Per-thread array | one slot per thread and key, kept across launches | keys x threads x value size | snapshot |
| Device hash map | adds and inserts under arbitrary 32-bit keys | fixed rows (open addressing); the first 512 rows sharded like the sum array | snapshot into a CPU mirror |
| Record stream | events that must reach the CPU one by one | one block for the whole GPU: E records (at most a byte cap), two buffers in turn | records moved in bulk by a delivery thread; losses counted, never silent |

Per-thread state that lives only within one kernel execution (an entry probe's timestamp read by
the exit probe) is the host's: bpftime keeps it in registers or thread-private local memory,
Neutrino in its probe registers.

## Layout

| Directory | Contents | Depends on |
|---|---|---|
| `layout/` | device layouts (`gpu_devhash_layout.h`, `gpu_recstream_layout.h`), device sources (`devhash/`, `recstream/`) and their PTX as headers | the C++ standard library |
| `emit/` | map descriptors and the emitters that turn one map operation into PTX text | `layout/` |
| `host/` | `gpu_maps_host.h`: the interface a host implements (log sink, its launch of the layer's own kernels, the application's synchronizations, at-exit) | - |
| `store/` | CPU-side views: the record stream's area and its operations, the arrays, the hash map's mirror | `layout/`, `host/` |
| `deliver/` | the deliveries: snapshots of the arrays and the hash map, the record stream's switch and scan kernels, bulk consume and pacing | CUDA driver API |
| `capi/` | the C interface: `libgpu_maps_emit_c.so` (emitters, no CUDA) and `libgpu_maps_stream_c.so` (maps in the host's process) | |

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

`-DGPU_MAPS_WITH_CUDA=OFF` builds only the layouts, the emitters and `libgpu_maps_emit_c.so`.
The device code needs sm_70 or later. To regenerate the PTX headers after changing a device
source or a layout header: `make -C layout/devhash` and `make -C layout/recstream` (clang 16 or
later).

## Hosting it

1. **At patch time** (`libgpu_maps_emit_c.so`): for each map operation in a probe, call the
   emitter (`gpu_maps_c_sum_lookup`, `gpu_maps_c_array_lookup`, `gpu_maps_c_slot_add`,
   `gpu_maps_c_hash_lookup`, `gpu_maps_c_hash_update`, `gpu_maps_c_record_output`) with the
   map's device address and the registers that hold the key, value or record, and put the
   returned PTX in place of the operation; put `gpu_maps_c_recstream_ptx()` and
   `gpu_maps_c_devhash_ptx()` once before the module's first function when used.
2. **In the application's process** (`libgpu_maps_stream_c.so`): fill a `struct gpu_maps_host`
   and call `gpu_maps_c_set_host` once, open the maps (`gpu_maps_c_stream_open`,
   `gpu_maps_c_array_open`, `gpu_maps_c_hash_open`), and pass their device addresses to step 1.
   Call the host's sync listener after the application's synchronizations.
3. **Read results:** `gpu_maps_c_stream_poll` (record batches), `gpu_maps_c_array_values`,
   `gpu_maps_c_hash_entries`, and each map's status words (attempts, losses, deliveries).

**Probes compiled by nvcc** (for example NVBit's inject functions) skip step 1: include
`device/gpu_maps.cuh` (build with `--expt-relaxed-constexpr` and `-I layout`) and call
`gpu_maps_dev::sum_slot`, `array_slot`, `slot_add` and `record_output` from the probe; the
record stream's geometry argument comes from `gpu_maps_c_record_geom(packed, record_bytes)`.
These forms use the same arithmetic as the emitters; `test/device_forms/check.py` compares
the slot each thread gets from both.

Two things a host must allow for: the layer calls the host interface (for example
`at_exit`) from inside `gpu_maps_c_stream_open` and the array and hash opens, so a host that
holds its own lock around an open needs that lock to be recursive; and the layer's own CUDA
calls (delivery launches, copies, synchronizations) must not be counted or instrumented as
the application's (`own_launch`, `own_sync_begin`/`own_sync_end`).

See `capi/gpu_maps_c.h` and `host/gpu_maps_host.h` for the exact contracts. Some symbol and
register names carry a `bpftime` prefix.

## Measured (Jetson Orin, llama.cpp; overhead in throughput against no tool)

| Tool | Cell | The tool's own storage | gpu-maps |
|---|---|---:|---:|
| threadhist (gpu_ext, on bpftime) | prefill | 24.8-25.0% | 0.7-0.8% |
| kernelretsnoop (gpu_ext, on bpftime), every record | prefill | 18.6% | 5.7-6.5% |
| gmem_bytes (Neutrino) | rope_norm, generation | 25.9-26.2% | about 0% |
| program_progress (Neutrino) | rope_norm, generation | 61.7-62.5% | 1.2-1.4% |
| dmat (Neutrino) | rope_norm, generation | 32.0-32.2% | 2.0% |
| block_sched (Neutrino), every record | mul_mat_vec_q, generation | 62.9-63.5% | 36.8% |
| instr_count (NVBit) | rope_norm, generation | 63.1-63.2% | 53.2-53.4% |
| instr_count (NVBit) | rope_norm, prefill | 96.4% | 75.1-75.4% |
| mem_trace (NVBit) | rope_norm, generation | 10.0-10.3% | 9.2-9.9% |
| mem_trace (NVBit) | rope_norm, prefill | 23.3-24.2% | 24.3-24.5% |

On NVBit most of instr_count's cost is NVBit's own (with an empty instrumentation call:
51.9-52.0% in generation, 73.8-73.9% in prefill; mem_trace: 4.0-4.1% and 10.2-11.1%).

The output is the same as with the tool's own storage in every row.

## Status

A research prototype. NVIDIA GPUs only, measured on one integrated GPU (Jetson Orin); interfaces
may change. The device hash map is single-process here (bpftime adds sharing across processes on
its side); GPU-side deletes are not supported.
