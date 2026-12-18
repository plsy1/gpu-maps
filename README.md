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
| Sum array | adds into keys 0..N-1 (counters, histograms) | keys x (SMs rounded up to a power of two) x 32 shards x 8 B; independent of threads; a key constant at patch time adds into its SM's first shard only (`sum_lookup`'s `key_constant`) | snapshot, shards summed |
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

## Record stream: wait when full

By default a full record stream drops (and counts) records, so the application never waits for
its consumer. A stream opened with `gpu_maps_c_stream_open_wait` (and written with
`gpu_maps_dev::record_output_wait`) loses none while its consumer keeps going: a record the
stream has no room for goes to an **overflow channel** instead, and its writer waits there
while the consumer falls behind.

- **Why a second channel:** the stream frees room with its own kernels, and a kernel cannot
  start while the application's blocks fill the GPU spinning (measured: a one-block kernel on
  another stream, even at the highest priority, never ran while 2048 spinning blocks were
  resident). The overflow is drained by a host thread with no GPU work at all.
- **Protocol:** NVBit's channel's (`core/utils/channel.hpp`, BSD-3-Clause, NVIDIA): rounds in
  mapped pinned host memory; one add on a head and one on a tail per record (both in device
  memory: system-scope atomics on host memory cost about 230x); the writer that crosses a
  round's end rings a doorbell and waits for the host, the others wait for the reopen.
  `layout/gpu_recwait_layout.h`, `layout/recwait/recwait.cu`.
- **Bounded:** if the consumer makes no progress for the wait bound (default 1 s), a sticky
  "gone" word makes every writer drop at once (counted), so a stopped consumer never hangs the
  application; the longest launch in the test was 1.02 s.
- **The drainer makes no CUDA call while it runs:** under NVBit another thread's CUDA call (a
  copy's issue, a kernel launch) waited 9.5-9.6 s for the running kernel, whose writers were
  waiting for that thread. Partial rounds are flushed by a small kernel launched from the
  application's thread after its synchronizes and at exit; the device counters are read at
  exit. A host must run the layer's sync listener on the application's thread after each
  synchronize, and let calls under `own_sync_begin` through at once.
- **PTX hosts:** `gpu_maps_c_record_output_wait` gives the record output's text for a stream in
  the mode, and `gpu_maps_c_recwait_ptx()` the device function to put after
  `gpu_maps_c_recstream_ptx()`.
- **CUDA C hosts:** `gpu_maps_dev::record_output_wait_words` takes the record as 64-bit words by
  value, as `record_output_words` does for the plain stream: the words stay in registers on the
  stream's path, and only a record that goes to the overflow channel is copied to local memory.
  `record_output_wait` (the record by pointer) keeps the record in local memory on every call.
- **Tests:** `test/recwait/build_run.sh <build dir>`: 32x the stream's size through the
  overflow with every record delivered once (contents checked; also with 36-word records, and
  with the producer a PTX kernel built from the emitter's text, and with the record by value),
  a consumer paused 0.5 s (writers
  wait, none lost), paused 2 s and never polling (dropped after the bound, counted, the
  application ends), a partial round delivered after a synchronize, the mode off (drops as
  before), and a control with the doorbell ring removed (caught).

## Record stream: the scan's copy

Every scanned delivery runs `bpftime_rec_scan` (`layout/recstream/recstream_reader.cu`). Each lane
acquires its slot's commit word and checks it; then the warp copies the payload words of its
valid slots together, neighbouring lanes on neighbouring words (a slot's word count reaches the
other lanes by shuffle), stepping by the warp's own lane count (a partial warp has fewer than
32). The copy sits between two `bar.warp.sync`s: the PTX ISA guarantees memory ordering among the
threads taking part, so each lane's acquire comes before the other lanes' loads, and every copy
before any lane's take. One thread copying its own slot word by word strode by the slot size on
every word: 32-B records cost 2.4x 16-B ones per record. With the warp's copy the cost follows
the bytes (Jetson Orin, scan GPU time per record: 16 B 2.25 -> 1.69 ns, 32 B 5.40 -> 2.85 ns,
288 B 69 -> 12.5 ns).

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
