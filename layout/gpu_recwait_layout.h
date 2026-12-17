// The record stream's wait-when-full mode: the overflow channel's layout
// (plan gpu/wait-plan-20261217). Separate from gpu_recstream_layout.h, so the
// stream's own layout, fingerprint and device text stay as they are for maps
// without the mode.
//
// A writer that finds the stream full writes its record into the overflow
// channel instead of dropping it. The protocol is NVBit's channel's
// (core/utils/channel.hpp, BSD-3-Clause, NVIDIA): rounds of ROUND bytes; a
// writer reserves with one add on HEAD and publishes with one add on TAIL;
// the writer whose reservation crosses the round's end waits for TAIL to
// reach its start, rings the doorbell with that length and waits for the
// host to clear it, then reopens the round (TAIL, then HEAD, to 0); writers
// past the end wait for the reopen. The host drains a rung round without any
// GPU work (the data is host memory), so a GPU full of waiting writers
// cannot block it. GONE (sticky) makes every writer drop at once: set by the
// host when its consumer makes no progress for the wait bound, by a crossing
// writer that sees no progress (BEAT) for it, and at exit. Every wait on the
// GPU is bounded (CUDA guarantees eventual progress only inside a thread-block
// cluster): the crosser's wait for the writers inside its round (the bound),
// and a writer's wait for the reopen (twice the bound without BEAT); either
// sets GONE at its bound. Records written into a round that GONE kept from
// being rung are counted at exit (OS_LOST_UNRUNG): every attempt is delivered
// or counted.
//
//   control block (device memory, CTL_BYTES): HEAD and TAIL on their own
//     lines (device-scope atomics: in host memory they cost about 230x,
//     results gpu/wait-plan-20261217), the constants the writer reads, the
//     device counters
//   bell (mapped pinned host memory, BELL_BYTES): DOORBELL, GONE, DIRTY, BEAT on
//     their own lines (system scope)
//   data (mapped pinned host memory, ROUND bytes): slots of SLOT = 8 + S
//     bytes, a word (the record's words, never 0), then the record
//
// The host side (in the stream's area, after the main queue): a header of
// its own and an overflow queue of OQE entries of SLOT bytes, entries as the
// main queue's (make_entry_header: the round as epoch, the index in the
// round), one producer (the drainer) and one consumer (the stream's).
#ifndef GPU_MAPS_RECWAIT_LAYOUT_H
#define GPU_MAPS_RECWAIT_LAYOUT_H

#include <cstdint>

#if defined(__CUDA__) || defined(__CUDACC__)
#define RECWAIT_HD __attribute__((host)) __attribute__((device))
#else
#define RECWAIT_HD
#endif

namespace gpu_maps_recwait
{
// ---------------------------------------------------- control block
constexpr uint64_t C_HEAD = 0;
constexpr uint64_t C_TAIL = 128;
constexpr uint64_t C_DATA = 256; // device pointer of the data
constexpr uint64_t C_BELL = 264; // device pointer of the bell
constexpr uint64_t C_ROUND = 272; // ROUND bytes (a multiple of SLOT)
constexpr uint64_t C_SLOT = 280; // SLOT bytes
constexpr uint64_t C_WAIT_NS = 288; // the bound of every wait on the GPU
constexpr uint64_t C_STALLED = 296; // tests only (GPU_MAPS_RECWAIT_FAULT 2): 0 at open
// device counters (red.add; the host reads the line)
constexpr uint64_t C_CTR = 384;
enum : uint32_t {
	DC_FROM_HINT = 0, // attempts sent here by the inline full hint
	DC_FROM_EMIT = 1, // attempts the stream refused (and counted) as full
	DC_WRITTEN = 2, // records written into a round
	DC_DROP_GONE = 3, // attempts dropped: GONE was set
	DC_WAITS = 4, // writes that waited at least once
	DC_RINGS = 5, // rounds rung by a crossing writer or the flush kernel
	DC_FLUSHES = 6, // partial rounds sealed by the flush kernel
	DC_TIMEOUTS = 7, // GONE set by a GPU wait at its bound (writers or the reopen)
	NUM_DC = 8
};
constexpr uint64_t CTL_BYTES = C_CTR + NUM_DC * 8;
RECWAIT_HD constexpr uint64_t dc_offset(uint32_t c)
{
	return C_CTR + uint64_t(c) * 8;
}
// where a write came from (the put's last argument)
enum : uint32_t { FROM_HINT = 0, FROM_EMIT = 1 };

// ------------------------------------------------------------- bell
constexpr uint64_t B_DOORBELL = 0; // bytes of the rung round, 0: none
constexpr uint64_t B_GONE = 128; // 1: every writer drops (sticky)
constexpr uint64_t B_DIRTY = 256; // 1: a writer opened the current round
// the host's progress while it drains a round (bumped per chunk copied): a
// crossing writer gives up only after the wait bound without progress
constexpr uint64_t B_BEAT = 384;
// 1 from the host's launch of a flush kernel until that kernel ends (the
// host makes no CUDA call to learn it)
constexpr uint64_t B_FLUSHING = 512;
constexpr uint64_t BELL_BYTES = 640;

// --------------------------------------------- defaults and returns
constexpr uint64_t DEFAULT_ROUND_BYTES = uint64_t(4) << 20;
constexpr uint64_t DEFAULT_WAIT_NS = 1000000000ull; // 1 s
constexpr int64_t RET_OK = 0;
constexpr int64_t RET_EAGAIN = -11; // dropped (GONE)
constexpr int64_t RET_EOPNOTSUPP = -95; // no channel

// ---------------------------------------------- the host side's area
// The overflow header (OH_BYTES) after the main area, then the queue.
constexpr uint64_t OH_BYTES = 4096;
constexpr uint64_t OH_LINE_WORDS = 16;
constexpr uint64_t OH_MAGIC = 0;
constexpr uint64_t OH_ROUND = 1;
constexpr uint64_t OH_QE = 2;
constexpr uint64_t OH_WAIT_NS = 3;
constexpr uint64_t OH_PROD_POS = OH_LINE_WORDS;
constexpr uint64_t OH_CONS_POS = 2 * OH_LINE_WORDS;
constexpr uint64_t OH_STATUS = 3 * OH_LINE_WORDS;
constexpr uint64_t OH_MAGIC_VALUE = 0x74696177636572ull; // "recwait"
// Overflow status words (C API: GPU_MAPS_C_WAIT_STATUS + w).
enum : uint32_t {
	OS_FROM_HINT = 0, // copies of the device counters, refreshed by
	OS_FROM_EMIT = 1, // the drainer
	OS_WRITTEN = 2,
	OS_DROP_GONE = 3,
	OS_WAITS = 4,
	OS_RINGS = 5,
	OS_FLUSHES = 6,
	// records written into a round that was never rung (GONE came first:
	// a bound fired while the round was open); counted once, at exit
	OS_LOST_UNRUNG = 7,
	OS_ROUNDS = 8, // rounds the host drained
	OS_ENQUEUED = 9, // records the host put in the overflow queue
	OS_CONSUMED = 10, // records the consumer took from it
	OS_HOST_DROP_GONE = 11, // records of a rung round dropped: GONE
	OS_GONE = 12, // 1 once GONE was set
	OS_WAIT_NS_MAX = 13, // the drainer's longest wait for queue room
	OS_FLUSH_LAUNCHES = 14,
	OS_EXIT_DONE = 15, // 1: the exit flush ran and the counts are final
	OS_TIMEOUTS = 16, // copy of DC_TIMEOUTS
	NUM_OS = 17
};
// The overflow queue: two rounds' slots.
RECWAIT_HD constexpr uint64_t overflow_queue_entries(uint64_t round_bytes,
						     uint64_t slot)
{
	return 2 * (round_bytes / slot);
}
RECWAIT_HD constexpr uint64_t overflow_area_bytes(uint64_t round_bytes,
						  uint64_t slot)
{
	return OH_BYTES + overflow_queue_entries(round_bytes, slot) * slot;
}
// A round of whole slots, at least two.
RECWAIT_HD constexpr uint64_t round_bytes_for(uint64_t want, uint64_t slot)
{
	const uint64_t n = want / slot;
	return (n < 2 ? 2 : n) * slot;
}
} // namespace gpu_maps_recwait

#endif
