#ifndef BPFTIME_GPU_MAPS_RECSTREAM_DELIVER_HPP
#define BPFTIME_GPU_MAPS_RECSTREAM_DELIVER_HPP
// The delivery of the record stream (1534, stage one; results
// gpu/rec-design-20261129, STAGE1.md sections 4-7, build step B5).
//
// The pre-pass makes this process's device block of each 1534 map its CUDA
// programs may use (make_block, a context current):
// - the process that claims the map (OWNER_PID) gets the full block
//   (header, word, reader state, counters, two buffers of E slots), zeroed,
//   its epoch seeded from the last clean exit, and pinned staging whose
//   host pointer must equal its device pointer (C2; otherwise the map is
//   refused here);
// - any other process gets a counters-only block (the word closed): its
//   routed calls count NORING, and its passes add its counter rows to the
//   map-level words;
// - a block that cannot be made: PRODUCERS_REFUSED, and find_block returns
//   0 (the routing pass then refuses the map's modules). What refuses a map
//   (a context other than the delivery's, no reader module, staging
//   pointers that differ) is settled before the claim; a claim followed by
//   a failed allocation is given back.
//
// Moved from runtime/src/bpf_map/gpu/nv_gpu_record_stream_agent.hpp in step
// X2 of plan gpu/extract-plan-20261214; the host calls go through
// gpu_maps_host.h.
//
// Delivery: one thread of its own (not the 1531/1533 drain thread: its
// passes keep a 5 ms period that the drain loop's 20 ms cadence would not;
// PLAN decision 3 had it on that thread), a stream per map at the greatest
// priority (a pass may still queue behind a long kernel of the
// application: streams share hardware queues on the Orin, B3). A pass is
// the switch kernel, then the scan kernel when it has grant, late_ok or
// final; one pass in flight per map, found done by a stream query (a pass
// in flight is a state, not a wait); then the consume step: the job's
// tags in index order into queue entries (LATE for a rescan), one release
// of prod_pos, the status words, DELIVERIES, a consumer wake-up. The room
// rule: grant only if QE - (prod - cons) - reserve >= CAP. When: every
// 5 ms (BPFTIME_GPU_REC_PERIOD_MS) while passes move records and 20 ms
// after; a pending buffer's rescans from 2 ms, doubling while they take
// nothing, up to 200 ms; an application synchronize no pass covered, at
// most once a period; otherwise 20 ms while counters change, 200 ms when
// idle; never sooner than four times the last pass's CPU work.
// Exit (atexit, best effort as the other deliveries: CUDA after main is
// undefined): the pass in flight, row X (its FIRST job enqueued only up to
// the room the older pending buffer leaves), rescans until two take
// nothing or the deadline less 0.2 s, a counting pass (EXIT_DELIVERY),
// LOST_PENDING_AT_EXIT, then the claim given back (STATE EXITED).
#include "recstream_store.hpp"
#include "cuda.h"
#include <cstdint>
#include <cstring>

namespace bpftime_gpu_maps::recstream
{
// The room rule (STAGE1 section 5): a seal is granted only if the queue
// keeps room for a whole buffer beside the entries in it (used) and the
// records the device still holds (reserve).
// Blocks of 256 threads for a scan of a buffer of e records (R2): the scan
// strides over the records written by its grid's size, so the grid is capped
// at the default size's (128 blocks); a larger grid only launched blocks
// that exit at once (E = 2,162,688: 402 us per delivery against 13 us).
inline uint32_t scan_blocks(uint64_t e)
{
	constexpr uint64_t cap =
		(bpftime_recstream::DEFAULT_MIN_ENTRIES + 255) / 256;
	const uint64_t want = (e + 255) / 256;
	return (uint32_t)(want == 0 ? 1 : (want < cap ? want : cap));
}

inline bool grants(uint64_t qe, uint64_t used, uint64_t reserve, uint64_t e)
{
	return used <= qe && reserve <= qe - used && qe - used - reserve >= e;
}

// The consume step's copy (B1, results gpu/rsd-20261214): a staging slot
// (tag word, S payload) and a queue entry (header word, S payload) have the
// same size, so the slots are copied in chunks (one memcpy each, cut by the
// queue's wrap and by the room) and then walked in the queue: written slots
// (tag non-zero) get their header in place of the tag and zeros past a short
// record; unwritten ones are closed up by moving the next run of entries
// down. Staging (pinned) is read only by the copies. One copy per record
// (write_entry) held delivery to about 17M records per second under the pass
// guard. The queue bytes and the counts are those of the per-record form:
// room = entries that may still be written this pass; every written slot
// counts in took, those past the room in no_room.
struct enqueue_counts {
	uint64_t took = 0, enq = 0, no_room = 0;
};
// Chunks are cut at chunk_bytes (B2): a chunk as large as the room (up to
// hundreds of MB) was streamed from DRAM twice, once by the copy and once by
// the header walk; at 64 KiB the walk finds the entries in cache.
constexpr uint64_t ENQUEUE_CHUNK_BYTES = 64 * 1024;
inline enqueue_counts enqueue_slots(const uint8_t *slots, uint64_t n,
				    uint64_t s, uint64_t epoch, bool late,
				    uint8_t *queue, uint64_t qe, uint64_t prod,
				    uint64_t room,
				    uint64_t chunk_bytes = ENQUEUE_CHUNK_BYTES)
{
	using namespace bpftime_recstream;
	const uint64_t sb = slot_bytes(s);
	const uint64_t max_chunk = chunk_bytes / sb > 0 ? chunk_bytes / sb : 1;
	enqueue_counts c;
	uint64_t i = 0;
	while (i < n && c.enq < room) {
		const uint64_t pos = prod + c.enq;
		const uint64_t to_wrap = qe - pos % qe;
		uint64_t chunk = room - c.enq < to_wrap ? room - c.enq : to_wrap;
		if (chunk > n - i)
			chunk = n - i;
		if (chunk > max_chunk)
			chunk = max_chunk;
		uint8_t *dst = queue + (pos % qe) * sb;
		std::memcpy(dst, slots + i * sb, chunk * sb);
		uint64_t kept = 0, k = 0;
		while (k < chunk) {
			uint64_t tag;
			std::memcpy(&tag, dst + k * sb, 8);
			if (tag == 0) {
				k++;
				continue;
			}
			// the run of written slots from k, moved down over the gaps
			uint64_t r = k + 1;
			for (;;) {
				if (r >= chunk)
					break;
				uint64_t t2;
				std::memcpy(&t2, dst + r * sb, 8);
				if (t2 == 0)
					break;
				r++;
			}
			if (kept != k)
				std::memmove(dst + kept * sb, dst + k * sb,
					     (r - k) * sb);
			for (uint64_t q = 0; q < r - k; q++) {
				uint8_t *ent = dst + (kept + q) * sb;
				std::memcpy(&tag, ent, 8);
				const uint64_t w = commit_words(tag);
				const uint64_t h = make_entry_header(
					epoch, late, w, i + k + q);
				std::memcpy(ent, &h, 8);
				const uint64_t bytes = w * 8 <= s ? w * 8 : s;
				if (bytes < s)
					std::memset(ent + 8 + bytes, 0,
						    s - bytes);
			}
			kept += r - k;
			k = r;
		}
		c.took += kept;
		c.enq += kept;
		i += chunk;
	}
	// past the room: the written slots left are counted, not copied
	for (; i < n; i++)
		if (__atomic_load_n((const uint64_t *)(slots + i * sb),
				    __ATOMIC_RELAXED) != 0) {
			c.took++;
			c.no_room++;
		}
	return c;
}
// This process's block of the map whose area is at area_words with this
// generation (0: none, or refused); *packed (may be null) =
// pack_map_info(E, S, has_buffers), 0 without a block.
CUdeviceptr find_block(const uint64_t *area_words, uint64_t generation,
		       uint64_t *packed);
// Wait-when-full mode: the overflow channel's control block of the map
// (0: none, the mode off, or refused); the argument the writer takes.
CUdeviceptr find_wait_ctl(const uint64_t *area_words, uint64_t generation);
// Makes this process's block of the map once (a context current) and
// registers it for delivery; returns it (0: refused). Never throws. The
// area must stay at this address for the process's life.
CUdeviceptr make_block(const area_view &area);
// Pre-waits (gpu/pw-20261218). An application call that blocks the host until
// the GPU has run the work queued before it (a synchronous copy, cuMemFree,
// cuMemFreeHost, an asynchronous copy to pageable memory) holds every other
// thread's kernel launch in the context until it returns, so the delivery,
// which launches kernels, stalls as long as the application waits. A host
// calls one of these just before such a call: it waits first with a call that
// does not hold launches, then the original call finds the work done. They do
// nothing until a block is made in the process. Synchronous copies: the
// stream they run on (CU_STREAM_LEGACY, or CU_STREAM_PER_THREAD for the
// per-thread forms); frees: the context; an asynchronous copy to host memory:
// its destination and stream (waits only when it is pageable).
void prewait_stream(CUstream stream);
void prewait_context();
void prewait_async_copy(const void *host_dst, CUstream stream);
// counts: stream, context, async
void prewait_counts(uint64_t out[3]);
// Tests: the exit passes now, as the exit handler runs them.
void exit_now_for_test();
// Tests: passes consumed by this process (all maps).
uint64_t passes_for_test();
// Tests: the next block's staging refused (pointers taken as unequal).
void refuse_staging_for_test(bool refuse);
// Tests: the next successful pass query taken as a failed one.
void fail_next_query_for_test();
// Tests: the next consumed staging header taken as another pass's.
void fail_next_header_for_test();
// Tests: passes launched by this process (all maps).
uint64_t launches_for_test();
} // namespace bpftime_gpu_maps::recstream

#endif
