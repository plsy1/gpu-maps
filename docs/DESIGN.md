# gpu-maps: design notes

How the maps are laid out and why the record stream works the way it does. For using the
library, see the [README](../README.md). The authoritative definitions are the layout headers
(`layout/gpu_recstream_layout.h`, `layout/gpu_devhash_layout.h`, `layout/gpu_recwait_layout.h`)
and the device sources next to them; this file explains them.

## Memory that does not grow with the threads

A probe runs in every thread of an instrumented kernel. Storage with a slot per thread grows with
the launch (hundreds of thousands of threads), and most of what tools keep (counters,
histograms, per-key sums) is combined anyway. So the maps place data by where it is written,
not by which thread writes it:

- **Sum array:** each key has one 8-byte shard per (SM, lane): keys x SMs (rounded up to a power
  of two) x 32 x 8 B. A thread adds into its own SM's shard for its lane, so threads that
  run at the same time rarely touch the same word, and the size is fixed by the GPU, not the
  launch. The CPU sums the shards when it reads a snapshot. A key that is constant at patch time
  (`sum_lookup`'s `key_constant`) adds into its SM's first shard only, which skips computing the
  lane's shard (on lud, a constant-key counter cost 2.3 ms over the run instead of 15.3 ms).
- **Per-thread array:** the one map that does have a slot per thread and key, for tools that
  need per-thread values kept across launches. Its size is keys x threads x value size, so the
  thread count is fixed when it is opened.
- **Device hash map:** open addressing over a fixed number of slots; the first thread to bring
  a key claims its slot's header and reserves a row of values for it, later adds go to that row;
  the first 512 rows are sharded like the sum array. Snapshots go into a CPU mirror.
- **Record stream:** one block for the whole GPU, E records (capped by a byte limit), see below.

## Record stream

For events that must reach the CPU one by one. One device block holds two buffers of E slots;
writers fill one while the delivery takes records out of the other.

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
Every access to the word is a strong `.gpu`-scope operation. (Before this, the reserve was
`acq_rel`; dropping the release half removes one GPU-scope barrier per record on sm_87.)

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

### Wait when full

By default a full stream drops (and counts) records, so the application never waits for its
consumer. In the wait-when-full mode, a record the stream has no room for goes to an **overflow
channel**, and its writer waits there while the consumer falls behind.

- **Why a second channel:** the stream frees room with its own kernels, and a kernel cannot start
  while the application's blocks fill the GPU spinning (measured: a one-block kernel on another
  stream, even at the highest priority, never ran while 2048 spinning blocks were resident). The
  overflow is drained by a host thread with no GPU work at all.
- **Protocol:** NVBit's channel's (`core/utils/channel.hpp`, BSD-3-Clause, NVIDIA): rounds in
  mapped pinned host memory; one add on a head and one on a tail per record, both in device
  memory (system-scope atomics on host memory cost about 230x); the writer that crosses a round's
  end rings a doorbell and waits for the host, the others wait for the reopen. The head add is
  `atom.acquire.gpu`, so stores into a reused round come after the host's reopen.
- **Bounded:** if the consumer makes no progress for the wait bound (default 1 s), a sticky
  "gone" word makes every writer drop at once (counted), so a stopped consumer never hangs the
  application.
- **No CUDA call while draining:** under NVBit another thread's CUDA call waited 9.5 s for the
  running kernel, whose writers were waiting for that thread. Partial rounds are flushed by a
  small kernel launched from the application's thread after its synchronizes and at exit.
- **CUDA C writers:** `record_output_wait_words` keeps the record in registers on the stream's
  path; the overflow branch is a separate non-inlined function that takes the words by value, so
  the writer's own frame stays small. Only a record that goes to the overflow is copied to local
  memory.

### Pre-waits

A blocking `cudaMemcpy` (also frees and pageable asynchronous copies to host memory) holds every
other thread's kernel launch until it returns. On Jetson Orin that was up to 1.5 s, during which
the delivery thread could not launch its kernels and the stream filled (hotspot: 25 M of 30 M
records dropped). Waiting on the call's stream (or the context, for frees) before the call holds
launches for 0.03-0.06 ms instead. The host calls `gpu_maps_c_prewait_*` from its driver hook
just before the original call; a host-free route (LD_PRELOAD or CUPTI) did not work on that
board, so each host adds it at its own hook.
