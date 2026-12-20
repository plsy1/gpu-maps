# gpu-maps: design

Why gpu-maps is built the way it is, and how each part works. For using the library, see the
[README](../README.md). The authoritative definitions are the layout headers
(`layout/gpu_recstream_layout.h`, `layout/gpu_devhash_layout.h`, `layout/gpu_recwait_layout.h`),
the emitters (`emit/gpu_maps_emit.cpp`) and the device sources next to the layouts; this file
explains them.

## 1. The problem

GPU instrumentation inserts a probe into a CUDA kernel, and the probe runs in every thread of
every launch of that kernel. A launch has hundreds of thousands of threads, and an application runs
many launches. Whatever the probe keeps, it keeps that many
times. That shapes the storage:

- **Size.** Storage with a slot per thread grows with the launch, and most of what tools keep
  (counters, histograms, sums per key) is combined in the end anyway.
- **Distance to the CPU.** Moving every thread's raw data to the CPU as it is produced would need
  far more bandwidth than the link between GPU and CPU has, and a probe cannot call into the CPU
  cheaply or wait for it.
- **Cost per call.** Whatever a probe does is multiplied by the number of threads. One extra
  memory operation, or one extra register that lowers how many blocks fit on an SM, shows up in
  the application's run time.
- **Many hosts.** Instrumentation frameworks differ: some rewrite PTX (bpftime, Neutrino), some
  compile probes with nvcc and inject them into SASS (NVBit), and each hooks the CUDA driver its
  own way. Each also comes with storage of its own.

gpu-maps is the storage part on its own: the data structures a probe writes into, their device
memory, and the delivery of their contents to the CPU, behind a small interface any of these
frameworks (*hosts*) can use.

## 2. Design ideas

1. **Combine on the GPU; send results, not events.** Three of the four maps (sum array, per-thread
   array, device hash map) are combined in device memory, and the CPU reads snapshots of them.
   Only the record stream sends individual events, and it sends them in bulk.
2. **Place data by where it is written, not by who writes it.** Sums are split into shards by
   (SM, lane): each SM has its own 32 shards, one per lane. Threads that run at the same time
   rarely add into the same word, and the size is fixed by the GPU, not by the launch. The CPU
   adds the shards up when it reads.
3. **Probe cost is memory operations per thread per call.** A map operation is generated at
   patch time as PTX inside the probe: the map's address and geometry go in as immediates, the
   key comes in the probe's own register, and a key known at patch time takes a shorter path.
   The common path is inline; the hash map's full walk and the record stream's write are device
   functions in the same module. In CUDA C a record is passed by value in registers rather than
   through local memory. No map operation calls the CPU.
4. **Every loss is counted.** When a map has no room, the operation is refused and the refusal is
   counted on the GPU. For a record stream, attempts always equal delivered records plus counted
   refusals.
5. **The application does not wait for the tool**, unless asked. By default a full record stream
   drops (and counts). The wait-when-full mode makes writers wait, and every such wait is
   bounded, so a stopped consumer cannot hang the application.
6. **The layer owns layouts, memory and delivery; the host owns its probes and its hooks.** The
   host finds the map operations in its probe code and splices in the text gpu-maps returns; it
   tells gpu-maps about the application's synchronizations and runs gpu-maps' kernels apart from
   the application's. Nothing in gpu-maps knows a host's probe language.
7. **Deliver with GPU kernels on the layer's own stream.** Snapshots and records are gathered by
   small kernels into pinned host memory, so delivery works whether or not the CPU can read device
   memory directly.

## 3. Architecture

### Two moments

- **Patch time** (in the host's patcher; `libgpu_maps_emit_c.so`, no CUDA needed): for each map
  operation in a probe, the host calls an emitter with the map's descriptor (device address,
  geometry) and the names of its registers, and gets back PTX text to put in place of the
  operation. Maps whose operations call device functions (the device hash map, the record stream)
  also get those functions' PTX once at the start of the module.
- **Run time** (in the application's process; `libgpu_maps_stream_c.so`): gpu-maps allocates each
  map's device memory, runs the delivery threads, and gives the host the results (record batches,
  snapshot values, hash entries) and each map's status words.

### Two probe routes

- **PTX hosts** (bpftime, Neutrino) use the emitters above.
- **nvcc hosts** (NVBit) include `device/gpu_maps.cuh`, which has the same operations as CUDA C
  functions (`sum_slot`, `array_slot`, `slot_add`, `hash_slot`, `hash_insert`, `hash_add`,
  `record_output_words`, `record_output_wait_words`). `test/device_forms/check.py` and
  `test/device_hash` check that both routes give every thread the same slot.

### What the host provides

A `struct gpu_maps_host` (`host/gpu_maps_host.h`) of function pointers; any may be null and has a
default.

| Callback | Why gpu-maps needs it |
|---|---|
| `own_launch` | gpu-maps' own kernels go through the host's launch path, so the host can skip instrumenting and counting them |
| `own_sync_begin` / `own_sync_end` | brackets gpu-maps' own waits, which the host must not count as the application's |
| `app_sync_count`, `set_app_sync_listener` | the application's synchronizations: deliveries cover them, and the wait mode flushes after them |
| `launches_since_last_sync` | lets a status word say whether probed launches ran after the last synchronization |
| `at_exit` | the final delivery |
| `wake_consumers`, `log` | the host's consumer and log |

The host also calls the pre-waits (section 7) from its driver hooks.

## 4. The snapshot maps

### Sum array

For counters and histograms: adds into keys `0..N-1`.

- **Memory:** `N x shards x value size`, where `shards = next_pow2(SMs) x 32`. Independent of the
  launch.
- **Lookup** (`sum_lookup`): shard `(smid mod SM slots) x 32 + laneid`; address
  `base + (key x shards + shard) x value size`, or null for a key out of range. The probe then adds
  into it with `atom.add` when it uses the old value and `red.add` when it does not (`slot_add`).
- **Constant key:** when the key is known at patch time, the lane part is dropped and a warp's
  adds go to its SM's first shard for that key. The warp's adds then share one address, and the
  lane computation is skipped. On Rodinia lud on Jetson Orin, a constant-key counter cost 2.3 ms over the run instead of
  15.3 ms. Totals are unchanged, since the CPU adds all shards anyway.

### Per-thread array

For a value per thread that must survive across launches.

- **Memory:** `N x threads x value size`. This is the one map that grows with the threads, so
  the thread count is fixed when it is opened.
- **Lookup** (`device_array_lookup`): the thread's global number,
  `((ctaid.y + nctaid.y x ctaid.z) x nctaid.x + ctaid.x) x block size + thread number in its
  block`; address `base + (key x threads + thread) x value size`, or null for a thread or key
  outside the map.

### Device hash map

For adds and inserts under arbitrary 32-bit keys, entirely on the GPU.

**Block.** One zeroed device block holds:

- control words (geometry, the reservation count);
- loss counters, sharded by (SM, lane);
- the directory: `next_pow2(2 x N)` slots of one header word each;
- rows of values: the first `r = min(N, 512)` rows sharded by (SM, lane) like the sum array, the
  rest one word each.

**Header word:** `key << 32 | row << 3 | state`, with five states: 0 empty, 1 claiming (no row
yet), 2 live, 3 refused (no row, permanent), 4 opaque (occupied with no key; written only by the
CPU). A walk decides on the state first: empty ends a walk, opaque and other keys are walked
past.

**Hashing.** A key's home slot is the top bits of `(key xor seed) x 0x9e3779b97f4a7c15`, and a walk
goes on linearly from there.

**Lookup.** The emitted code computes the key's home slot and loads its header once. Live with
this key: the result is the calling thread's shard of the key's row. Empty: null. Anything else
(another key, a claim in flight, refused, opaque): the full walk (`__bpftime_devhash_lookup`).
When the host knows at patch time that a key is live, it can supply the header as a constant
word; the code checks that word first and, if it is live, skips the directory load.

**Insert** (`BPF_NOEXIST`):

1. A thread that finds an empty slot reads the reservation count; if the map is full, it reads the
   slot once more and refuses only if it is still empty.
2. It claims the slot with a compare-and-swap from empty to `claiming(K)`. Only one thread wins.
3. The winner adds 1 to the reservation count. If the old count is below `N`, that is its row: it
   adds its value into its shard of the row and publishes `live(K)` with a release store.
   Otherwise it publishes `refused(K)` and returns `E2BIG`.
4. A thread that meets `claiming(K)` waits, bounded, for live (`EEXIST`) or refused (`E2BIG`).
   Past the bound it returns `EEXIST` and the event is counted.

Claiming the slot before reserving a row means a row is never given out to a thread that then
loses the slot, so rows are never wasted or given back.

**Snapshot.** A snapshot kernel reads every header with an acquire load (pairing with the
inserts' release stores, so a live key's first add is included) and, for live keys, sums the
row's shards. The CPU keeps a mirror of every key it has seen. When the count has not changed
since a full snapshot that left no slot claiming, no key can have become live since, and only
the known rows are read.

**Limits.** No deletes from the GPU. One process per map.

### Delivery of the snapshot maps

One delivery thread and one CUDA stream for all snapshot maps in a process.

- **Schedule:** a sum array or hash map every 20 ms while its values change and every 200 ms when
  they do not; a per-thread array (the size of the grid) every 1 s and 2 s. After an application
  synchronization that no delivery has covered yet, the next delivery comes at most 2 ms after the
  previous one (1 s for a per-thread array).
- **What a snapshot covers:** the delivery thread reads the application's synchronization count
  before it enqueues a snapshot. Everything the kernels behind those synchronizations wrote
  happens before the snapshot reads, so the delivered values contain every add of those kernels.
- **Status words** let a reader check this: deliveries made; synchronizations the latest delivery
  covered; synchronizations counted at exit; probed launches after the last synchronization. When
  the covered count equals the count at exit and no probed launch ran after the last
  synchronization, the values hold every add.
- **At exit** every map is delivered once more. This is best effort: CUDA calls after `main`
  returns are not guaranteed to work.

## 5. Record stream

For events that must reach the CPU one by one. One device block holds two buffers of E slots;
writers fill one while the delivery takes records out of the other. The block is one per stream
for the whole GPU, whatever the launch.

### The reservation word

One 64-bit word, alone on its 128-byte line: `COUNT` (bits 63-6, reservations since the reader
last wrote the word; writers add `0x40`), `LAP` (bits 5-2), `CLOSED` (bit 1), `BUF` (bit 0).
Only the reader's kernels write the low six bits; a writer's add cannot carry into them.

### A write

1. **Hint:** a relaxed load of the word. If the stream is closed or the count has reached the
   capacity, count a refusal and stop.
2. **Reserve:** `atom.acquire.gpu.global.add.u64` of `0x40`. Its old value says which buffer is
   open, its lap, and the slot index `i`. Closed, or `i` at or past the capacity: the add itself
   counted the attempt, stop.
3. **Store** the record's words into slot `i` with plain (weak) stores; no other thread holds that
   slot in this lap.
4. **Commit:** `st.release` of the slot's commit word (`1 << 63 | LAP << 44 | words << 32 | i`).

Every attempt performs exactly one count, either its reservation or one refusal counter, so
attempts always equal delivered records plus counted refusals. Losses are counted, never silent.

**Why the reserve is acquire only.** Its acquire half is needed: a slot is reused in a later lap
only after the scan has taken it, and the writer's stores into it must come after the scan's
loads. The chain is: the previous writer's release (step 4), the scan's acquire of the commit
word and its take, the end of the scan kernel and stream order, the switch kernel's `acq_rel`
exchange that offers the buffer again, then this writer's acquiring add. A release half would
have no reader: the word's readers (the switch's exchanges, the clamp's compare-and-swap, other
writers) use only its values, each record is published by its own release commit, and the
refusal counters are relaxed adds read after kernels end. Under the PTX memory model a release
sequence headed by the switch's exchange continues through every later atomic operation on the
word, whatever its qualifier, so each writer's acquire still synchronizes with the exchange.
Every access to the word is a strong `.gpu`-scope operation. An `acq_rel` add would cost one more
GPU-scope barrier per record on sm_87.

### Delivery

A delivery thread per process, on its own stream at the highest priority, runs passes:

- **Switch kernel:** one `atom.acq_rel` exchange seals the open buffer and opens the other (or
  closes the stream); its old value is the authority for how many slots were reserved. It also
  sums the refusal counters into a staging area in pinned host memory.
- **Scan kernel:** copies every committed slot of the closed buffer whose commit word carries the
  buffer's current lap into the staging area, and takes it (zeroes the commit word). A buffer
  with missing commits (a writer between its reserve and its commit) is rescanned, from 2 ms and
  doubling while nothing new arrives, up to 200 ms.
- **Consume:** the staged records go into the consumer's queue in index order, with the status
  words (attempts, refusals, deliveries).

Passes run every 5 ms while they move records and 20 ms after; after an application synchronize
that no pass covered, at most once a period; 20 ms while counters change and 200 ms when idle;
never sooner than four times the last pass's CPU work. At exit: the pass in flight, rescans until
two take nothing, a final counting pass.

**The scan's copy.** Each lane acquires its slot's commit word and checks it; then the warp
copies the payload words of its valid slots together, neighbouring lanes on neighbouring words
(a slot's word count reaches the other lanes by shuffle). The copy sits between two
`bar.warp.sync`s, which order each lane's acquire before the other lanes' loads, and every copy
before any lane's take. The cost follows the bytes: on Jetson Orin 1.69 ns of scan GPU time per
16-byte record, 2.85 ns per 32-byte record, 12.5 ns per 288-byte record.

## 6. Wait when full

By default a full stream drops (and counts) records, so the application never waits for its
consumer. In the wait-when-full mode, a record the stream has no room for goes to an **overflow
channel**, and its writer waits there while the consumer falls behind.

- **Why a second channel:** the stream frees room with its own kernels, and a kernel cannot start
  while the application's blocks fill the GPU spinning (measured on Jetson Orin: a one-block
  kernel on another stream, even at the highest priority, never ran while 2048 spinning blocks
  were resident). The overflow is drained by a host thread with no GPU work at all.
- **Protocol:** NVBit's channel's (`core/utils/channel.hpp`, BSD-3-Clause, NVIDIA): rounds in
  mapped pinned host memory; one add on a head and one on a tail per record, both in device
  memory (system-scope atomics on host memory cost about 230x); the writer that crosses a round's
  end rings a doorbell and waits for the host, the others wait for the reopen. The head add is
  `atom.acquire.gpu`. The crossing writer reopens the round only after it acquires the host's
  clear of the doorbell, and does so with a release store of the head, so stores into a reused
  round come after the host has drained it.
- **Bounded:** CUDA guarantees forward progress between waiting threads only inside a thread-block
  cluster, so every wait on the GPU has a bound. If the consumer makes no progress for the wait
  bound (default 1 s), a sticky "gone" word makes every writer drop at once (counted), so a
  stopped consumer never hangs the application. Records left in a round that was never rung are
  counted at exit.
- **No CUDA call while draining:** under NVBit another thread's CUDA call waited 9.5 s for the
  running kernel, whose writers were waiting for that thread. Partial rounds are flushed by a
  small kernel launched from the application's thread after its synchronizes and at exit.
- **CUDA C writers:** `record_output_wait_words` keeps the record in registers on the stream's
  path; the overflow branch is a separate non-inlined function that takes the words by value, so
  the writer's own frame stays small. Only a record that goes to the overflow is copied to local
  memory.

## 7. Pre-waits

A blocking `cudaMemcpy` (also frees and pageable asynchronous copies to host memory) holds every
other thread's kernel launch until it returns. On Jetson Orin that was up to 1.5 s, during which
the delivery thread could not launch its kernels and the stream filled (hotspot: 25 M of 30 M
records dropped). Waiting on the call's stream (or the context, for frees) before the call holds
launches for 0.03-0.06 ms instead. The host calls `gpu_maps_c_prewait_*` from its driver hook
just before the original call; a host-free route (LD_PRELOAD or CUPTI) did not work on that
board, so each host adds it at its own hook.

## 8. Memory ordering at a glance

| Access | Operation | Read by |
|---|---|---|
| sum / per-thread / hash value add | `atom.add` or `red.add` (relaxed) on the `.global` address | snapshot's `ld.relaxed.gpu` of the same address, after the application's synchronize |
| hash header claim | `atom.relaxed.gpu.global.cas` empty to claiming | other claimers; only the value decides the winner |
| hash row reservation | `atom.acq_rel.gpu.global.add` on the count | inserters' `ld.acquire.gpu` check of the count; the delivery's own acquire read of it |
| hash publish live / refused | `st.release.gpu.global` | snapshot's `ld.acquire.gpu.global` of the header; walks and waiting inserters load it relaxed and act only on its value |
| stream reserve | `atom.acquire.gpu.global.add` | synchronizes with the switch kernel's `atom.acq_rel` exchange |
| stream commit | `st.release.gpu.global` of the commit word | scan's acquire of the commit word |
| overflow head | `atom.acquire.gpu.global.add` | synchronizes with the crossing writer's `st.release.gpu.global` of the head (the reopen) |

## 9. How correctness is checked

- **Layout fingerprints.** The device hash map's and the record stream's layouts each have a
  fingerprint over every constant and offset; the shipped PTX returns the value it was built with,
  so a host's tests can check that the PTX matches the layout header it compiled against
  (bpftime's suite does).
- **Protocol harnesses with broken builds.** `make -C layout/devhash` and
  `make -C layout/recstream` build the protocol harnesses as PTX, together with deliberately
  broken builds (for the hash map: a plain store instead of the claim, no count check by the
  winner, a full-map check that does not read the slot again, and reserving a row before
  claiming the slot). A host's test suite runs them on the GPU under contention and requires every
  broken build to be caught (bpftime's does).
- **The wait mode's test** (`test/recwait/build_run.sh`) runs in this repository: every record of
  32 times the stream's size through the overflow delivered once, a paused and a stopped consumer,
  partial rounds, and a writer that never publishes (the crossing writer's wait ends at the
  bound, and every record is still delivered or counted). A broken build whose crossing writer
  never rings must be caught.
- **The nvcc forms** (`test/device_forms/check.py`, and for the hash map `test/device_hash`,
  on a real map) give every thread the same slot as the emitters' PTX; `test/no_leak` checks that `device/gpu_maps.cuh` adds no name to a host's
  global namespace (the device sources keep their symbols, the C-linkage ones included, inside
  their own namespaces).
- **The emitters' text** (`test/emit_golden/run.sh`) is compared with a golden copy over every
  branch, so a change meant to keep the PTX can be checked to keep it.
- **The PTX headers reproduce.** `make -B` in `layout/devhash`, `layout/recstream` and
  `layout/recwait` with clang 16 regenerates the checked-in headers byte for byte; a change to a
  device source that is meant to keep the PTX is checked that way.
- **Counts in the measurements.** Every run behind the README's numbers checked that delivered
  records plus counted refusals equal the attempts, and that the tool's output matched its own
  storage's.

## 10. Limits

- NVIDIA GPUs only, sm_70 or later; measured on one integrated GPU (Jetson Orin).
- The per-thread array's thread count is fixed when it is opened.
- The device hash map is single-process and has no GPU-side deletes.
- A full record stream in the default mode drops records; how many depends on its capacity and
  the delivery's pace.
- Pre-waits need one call in each host's driver hooks.
- On NVBit, NVBit's own channel is slightly faster than gpu-maps for the densest small records
  (README, Measured).
