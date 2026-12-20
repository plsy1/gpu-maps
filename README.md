# gpu-maps

English | [中文](README.zh-CN.md)

Map storage for GPU instrumentation. Probes inserted into CUDA kernels keep their data here: in
memory that does not grow with the number of threads a launch has, combined on the GPU before it
reaches the CPU.

An instrumentation tool (the *host*) hands gpu-maps each map operation in its probes and gets back
the code that performs it; gpu-maps owns the device layouts, the device memory and the delivery of
results to the CPU. Hosts so far: [bpftime](https://github.com/eunomia-bpf/bpftime),
[Neutrino](https://github.com/open-neutrino/neutrino) and [NVBit](https://github.com/NVlabs/NVBit).

## The maps

| Map | Use it for | Device memory | To the CPU |
|---|---|---|---|
| Sum array | counters and histograms: adds into keys 0..N-1 | keys x SMs (rounded up to a power of two) x 32 shards x 8 B, whatever the launch | snapshot, shards summed |
| Per-thread array | a value per thread kept across launches | keys x threads x value size (thread count fixed at open) | snapshot |
| Device hash map | adds and inserts under arbitrary 32-bit keys | a fixed number of rows | snapshot into a CPU mirror |
| Record stream | events that must reach the CPU one by one | one block for the whole GPU: E records, two buffers in turn | records in bulk by a delivery thread; losses counted, never silent |

State that lives only within one kernel execution (an entry probe's timestamp read by the exit
probe) stays in the host's own registers or local memory.

Design ideas and how each part works: [docs/DESIGN.md](docs/DESIGN.md).

## Build and install

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build -j
ctest --test-dir build            # -LE gpu: only the tests that need no GPU
cmake --install build
```

Device code needs sm_70 or later. `-DGPU_MAPS_WITH_CUDA=OFF` builds only the layouts, the
emitters and `libgpu_maps_emit_c.so`. The install puts the shared C libraries
(`libgpu_maps_emit_c.so.0`, `libgpu_maps_stream_c.so.0`), the static libraries for hosts in C++,
the headers under `include/gpu_maps/` in this tree's layout, a CMake package and a pkg-config
file. A project that uses it:

```cmake
find_package(gpu_maps 0.1 REQUIRED)
target_link_libraries(my_tool PRIVATE gpu_maps::stream_c gpu_maps::emit_c)  # the C interface
target_link_libraries(my_probes PRIVATE gpu_maps::device)  # nvcc probes: gpu_maps.cuh
```

or `pkg-config --cflags --libs gpu-maps` (the install can be moved; both find it relative to
themselves). Each [release](https://github.com/plsy1/gpu-maps/releases) also has a prebuilt
package for x86_64 Linux (all five libraries and the headers, built with CUDA 12.4 on Ubuntu
22.04): the C libraries run with glibc 2.35 and an NVIDIA driver for CUDA 12 or newer, and
export only the C interface; it is built and linked by the CI but has not been run on an x86_64
GPU (the measurements are from Jetson Orin). A host that builds gpu-maps inside its own tree
(`add_subdirectory`, as bpftime does) gets the same `gpu_maps::` targets and installs nothing of
it. The version is in `capi/gpu_maps_version.h`; before 1.0 a new minor version may change the
interface, a new patch version does not ([CHANGELOG.md](CHANGELOG.md)).

After changing a device source or a layout header, regenerate the PTX headers with
`make -C layout/devhash`, `make -C layout/recstream` and `make -C layout/recwait` (clang 16 or
later); a change meant to keep the PTX should leave them byte for byte the same.

| Directory | Contents |
|---|---|
| `layout/` | device layouts, device sources (sharing `ptx_forms.cuh`, one wrapper per PTX instruction form) and their PTX as headers |
| `emit/` | the emitters: one map operation in, PTX text out |
| `device/` | `gpu_maps.cuh`: the same operations for probes compiled by nvcc |
| `host/` | `gpu_maps_host.h`: the interface a host implements |
| `store/`, `deliver/` | CPU-side views of the maps and their delivery |
| `capi/` | the C interface: `libgpu_maps_emit_c.so` (emitters, no CUDA) and `libgpu_maps_stream_c.so` (the maps in the application's process) |

## Using it from a host

### Probes in PTX (bpftime, Neutrino)

1. **At patch time** (`libgpu_maps_emit_c.so`): for each map operation in a probe, call its
   emitter (`gpu_maps_c_sum_lookup`, `gpu_maps_c_array_lookup`, `gpu_maps_c_slot_add`,
   `gpu_maps_c_hash_lookup`, `gpu_maps_c_hash_update`, `gpu_maps_c_record_output`, or
   `gpu_maps_c_record_output_wait` for a stream in wait mode) with the map's device address and
   the registers that hold the key, value or record, and splice the returned text in place of the
   operation. Put `gpu_maps_c_recstream_ptx()`, `gpu_maps_c_recwait_ptx()` and
   `gpu_maps_c_devhash_ptx()` once before the module's first function when they are used.
2. **In the application's process** (`libgpu_maps_stream_c.so`): fill a `struct gpu_maps_host`,
   call `gpu_maps_c_set_host` once, open the maps (`gpu_maps_c_stream_open` or
   `gpu_maps_c_stream_open_wait`, `gpu_maps_c_array_open`, `gpu_maps_c_hash_open`) and pass their
   device addresses to step 1.
3. **Read the results:** `gpu_maps_c_stream_poll` (record batches), `gpu_maps_c_array_values`,
   `gpu_maps_c_hash_entries`, and each map's status words (attempts, losses, deliveries).

### Probes compiled by nvcc (NVBit)

Skip step 1: include `device/gpu_maps.cuh` (build with `--expt-relaxed-constexpr -I layout`) and
call `gpu_maps_dev::sum_slot`, `array_slot`, `slot_add`, `record_output_words` or
`record_output_wait_words` from the probe. Pass records as 64-bit words by value
(`record_output_words`): the pointer forms (`record_output`, `record_output_wait`) keep the record
in local memory on every call. The stream's geometry argument comes from
`gpu_maps_c_record_geom(packed, record_bytes)`. For the device hash map, make a
`gpu_maps_dev::hash_geom` once from `gpu_maps_c_hash_open`'s base and shards
(`make_hash_geom(base, max_entries, shards)`), then `hash_slot` (the value's address, 0 when
absent), `hash_insert` (BPF_NOEXIST) or `hash_add` (add, inserting the key when absent).

### What a host must do

- **Keep the layer's own CUDA work apart:** launch the layer's kernels through `own_launch`, and
  do not count or instrument them, or the calls between `own_sync_begin` and `own_sync_end`, as
  the application's.
- **Report the application's synchronizations:** call the listener the layer registers
  (`set_app_sync_listener`) on the application's thread after each of them. Deliveries and the
  wait mode's flush run from there.
- **Pre-wait before blocking calls:** call `gpu_maps_c_prewait_stream` before a synchronous copy
  (with the stream it runs on), `gpu_maps_c_prewait_context` before `cuMemFree`/`cuMemFreeHost`,
  and `gpu_maps_c_prewait_async_copy` before an asynchronous copy to host memory, from the host's
  driver hook. Such a call holds every other thread's kernel launch until it returns; without the
  wait the delivery stalls behind it and the stream fills.
- **Allow re-entry:** the opens call back into the host (for example `at_exit`), so a lock the
  host holds around an open must be recursive.

The exact contracts are in `capi/gpu_maps_c.h` and `host/gpu_maps_host.h`. Some symbol and
environment-variable names carry a `bpftime` prefix.

## Record stream: drop or wait

- **Drop when full** (default, `gpu_maps_c_stream_open`): a record that finds the stream full is
  dropped and counted; the application never waits for the consumer.
- **Wait when full** (`gpu_maps_c_stream_open_wait`): such a record goes to an overflow channel in
  host memory instead, and its writer waits while the consumer falls behind. If the consumer
  makes no progress for the wait bound (default 1 s), every writer drops from then on (counted),
  so a stopped consumer never hangs the application. With the consumer keeping up, no record is
  lost.

## Tests

`ctest` runs all of them (label `gpu`: they need a GPU and nvcc; `nvcc`: nvcc only). The GitHub
workflow builds without CUDA, and with CUDA 12.4 in a container (the tests that need no GPU,
the install used by a C and a CUDA project), and on a version tag attaches the x86_64 package to
the release.

- `test/recwait/build_run.sh <build dir> [cases]`: the wait mode. 32 times the stream's size
  through the overflow with every record delivered once (contents checked, also 36-word records,
  a PTX producer built from the emitter's text, and records by value); a paused consumer
  (writers wait, nothing lost); a stopped consumer (drops after the bound, the application ends);
  a partial round after a synchronize; the mode off; and a control with the doorbell removed,
  which must be caught.
- `test/device_forms/check.py`: the nvcc forms give every thread the same slot as the emitters'
  PTX.
- `test/emit_golden/run.sh`: every emitter's text over its branches, against a golden copy.
- `test/device_hash/run.sh <build dir>`: the hash map's nvcc forms, also under a 24-register cap:
  every thread's `hash_slot` equals the emitter's PTX in the same thread (present keys in sharded
  and single rows, absent keys with an empty or a taken home slot); `hash_add` counts reach the
  host's mirror exactly; a full map takes exactly max_entries keys and counts the rest.
- `test/no_leak/run.sh`: a host that has its own globals named like the layer's internals (`u64`,
  `smid`, `MAGIC`, ...) still compiles with `device/gpu_maps.cuh`.

## Measured

Jetson Orin (integrated GPU, sm_87), clocks fixed. The same probe code with the tool's own
storage and with gpu-maps; in every row both give the same output (the same records, counts or
histograms).

**llama.cpp, overhead in throughput against no tool:**

| Tool (host) | Workload | Tool's own storage | gpu-maps |
|---|---|---:|---:|
| threadhist (bpftime, gpu_ext) | prefill | 24.8-25.0% | 0.7-0.8% |
| kernelretsnoop (bpftime, gpu_ext), every record | prefill | 18.6% | 5.7-6.5% |
| gmem_bytes (Neutrino) | rope_norm, generation | 25.9-26.2% | about 0% |
| program_progress (Neutrino) | rope_norm, generation | 61.7-62.5% | 1.2-1.4% |
| dmat (Neutrino) | rope_norm, generation | 32.0-32.2% | 2.0% |
| block_sched (Neutrino), every record | mul_mat_vec_q, generation | 62% | 36% |
| instr_count (NVBit) | rope_norm, generation | 63.1-63.2% | 53.2-53.4% |
| instr_count (NVBit) | rope_norm, prefill | 96.4% | 75.1-75.4% |
| mem_trace (NVBit) | rope_norm, generation | 10.0-10.3% | 9.2-9.9% |
| mem_trace (NVBit) | rope_norm, prefill | 23.3-24.2% | 24.3-24.5% |

On NVBit most of the cost is NVBit's own: an empty instrumentation call costs 51.9-52.0% in
generation and 73.8-73.9% in prefill.

**Record tools on other workloads** (median of 6; region time, lower is better; generation in
tokens/s, higher is better):

| Tool (host) | Workload | No tool | Tool's own storage | gpu-maps |
|---|---|---:|---:|---:|
| block_sched (Neutrino) | Rodinia hotspot | 1,708 ms | 2,642 ms | 2,073 ms |
| | Rodinia lud | 56 ms | 608 ms | 572 ms |
| | FAISS IVF | 1,071 ms | 1,107 ms | 1,066 ms |
| block_sched (NVBit) | Rodinia hotspot | 1,711 ms | 5,977 ms | 6,131 ms |
| | Rodinia lud | 56 ms | 1,208 ms | 1,251 ms |
| | FAISS IVF | 1,071 ms | 1,352 ms | 1,359 ms |
| | llama.cpp generation | 61.5 t/s | 8.36 t/s | 8.30 t/s |
| kernelretsnoop (bpftime) | CUTLASS fp16 GEMM | 1,046 ms | 1,081 ms | 1,055 ms |
| | Rodinia hotspot | 1,714 ms | cannot be created | 1,893 ms |
| | FAISS IVF | 1,071 ms | cannot be created | 1,166 ms |
| mem_trace (NVBit), an 80 GB trace | llama.cpp generation | 1.32 t/s (empty call) | 0.184 t/s | 0.239 t/s, wait mode, none lost |

NVBit's own channel is the one storage gpu-maps does not beat: mem_trace is level in generation
and 0.4-1.4% dearer in prefill; block_sched is 2.6-3.6% slower on hotspot and lud, and level on
FAISS IVF and generation.

## Status

A research prototype. NVIDIA GPUs only, measured on one integrated GPU (Jetson Orin); interfaces
may change. The device hash map is single-process here; GPU-side deletes are not supported.

## License

MIT (see `LICENSE`). The wait mode's overflow protocol follows NVBit's channel
(`core/utils/channel.hpp`, BSD-3-Clause, NVIDIA).
