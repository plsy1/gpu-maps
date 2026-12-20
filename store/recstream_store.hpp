#ifndef BPFTIME_GPU_MAPS_RECSTREAM_STORE_HPP
#define BPFTIME_GPU_MAPS_RECSTREAM_STORE_HPP
// The record stream's CPU side (1534): the area every process that uses the
// map shares (STAGE1 sections 5, 7, 8), and every operation on it, as a view
// over the area's words (plan gpu/extract-plan-20261214, step X2). The host
// keeps the area (bpftime: a buffer in its shared segment, which may be
// mapped at a different address in each process, so a view is made per use
// and holds no pointer beyond the call):
//
//   map header (4,096 B)       magic, geometry, the consumer's claim, the
//                              per-record shim's last-seen counts
//   producer header (4,096 B)  prod_pos and cons_pos (positions in entries,
//                              each alone on its line), the last epoch of a
//                              clean exit, the status words
//   queue                      QE = 2 E entries of SLOT = 8 + S bytes: one
//                              header word (make_entry_header), the record,
//                              zeros to S
//
// One producer (the owner, OWNER_PID: a compare-and-swap 0 -> pid, given
// back only by the owner's own compare-and-swap at a clean exit; no
// takeover of a dead owner), single producer and single consumer queue: the
// owner writes entries, then one release store of prod_pos per pass; the
// consumer acquires prod_pos, hands entries over, then release-stores
// cons_pos after each callback. One consumer (a compare-and-swap of its
// pid; a holder kill(pid, 0) reports gone is taken over).
#include "gpu_recstream_layout.h"
#include "gpu_recwait_layout.h"
#include <cstdint>

namespace bpftime_gpu_maps::recstream
{
// What a batch poll hands over (the host's own batch type, if it has one,
// must have this layout: bpftime asserts it for bpftime_gpu_stream_batch).
struct record_batch {
	uint64_t epoch; // the lap's epoch (the low 31 bits, as the entries)
	uint32_t first_idx; // slot index of the first record
	uint32_t count;
	uint32_t rec_bytes; // 8 * words
	uint32_t flags; // RECORD_BATCH_LATE
	const void *data;
};
constexpr uint32_t RECORD_BATCH_LATE = 1u;
constexpr uint32_t RECORD_BATCH_OVERFLOW = 2u; // from the overflow queue (wait mode)
using batch_fn = int (*)(void *ctx, const record_batch *batch);

// Words of the two headers (u64 indices from the area's start).
constexpr uint64_t LINE_WORDS = 16; // 128 B
constexpr uint64_t MH_MAGIC = 0;
constexpr uint64_t MH_GEOMETRY = 1;
constexpr uint64_t MH_E = 2;
constexpr uint64_t MH_S = 3;
constexpr uint64_t MH_QE = 4;
constexpr uint64_t MH_LOWERED = 5; // the floor did not fit the byte cap
// random per map: an agent's block cache keys on (area, generation), a new
// map at an old area's address is another
constexpr uint64_t MH_GENERATION = 6;
// wait-when-full mode (gpu_recwait_layout.h): the overflow round's bytes (0:
// the mode is off) and the wait bound; the overflow header and queue follow
// the main area (shared_bytes(E, S))
constexpr uint64_t MH_WAIT_ROUND = 7;
constexpr uint64_t MH_WAIT_NS = 8;
constexpr uint64_t MH_CONSUMER = LINE_WORDS; // the consumer's pid (0: none)
// the per-record shim's last-seen counts (the claim's holder writes them)
constexpr uint64_t MH_SHIM_DROPS_SEEN = LINE_WORDS + 1;
constexpr uint64_t MH_SHIM_STATE_SEEN = LINE_WORDS + 2;
constexpr uint64_t PH = bpftime_recstream::MAP_HEADER_BYTES / 8;
constexpr uint64_t PH_PROD_POS = PH;
constexpr uint64_t PH_CONS_POS = PH + LINE_WORDS;
constexpr uint64_t PH_LAST_EPOCH = PH + 2 * LINE_WORDS;
constexpr uint64_t PH_STATUS = PH + 3 * LINE_WORDS;
constexpr uint64_t QUEUE_WORD =
	PH + bpftime_recstream::PRODUCER_HEADER_BYTES / 8;
static_assert(PH_STATUS + bpftime_recstream::NUM_STATUS_WORDS <= QUEUE_WORD,
	      "the status words fit the producer header");
constexpr uint64_t AREA_MAGIC = 0x6d73724334353331ull;

class area_view {
	uint64_t *w_; // the area's first word (a line boundary)
	uint64_t e, s, slot, qe;

	uint64_t *words()
	{
		return w_;
	}
	uint64_t *word(uint64_t i)
	{
		return words() + i;
	}
	// *p = max(*p, v), relaxed
	static void raise_to(uint64_t *p, uint64_t v)
	{
		uint64_t o = __atomic_load_n(p, __ATOMIC_RELAXED);
		while (o < v && !__atomic_compare_exchange_n(p, &o, v, false,
							     __ATOMIC_RELAXED,
							     __ATOMIC_RELAXED)) {
		}
	}

    public:
	area_view(void *area, uint64_t e, uint64_t s, uint64_t slot, uint64_t qe)
		: w_((uint64_t *)area), e(e), s(s), slot(slot), qe(qe)
	{
	}
	uint64_t *area_words() const
	{
		return w_;
	}
	uint64_t entries() const
	{
		return e;
	}
	uint64_t record_size() const
	{
		return s;
	}
	uint64_t slot_bytes() const
	{
		return slot;
	}
	uint64_t queue_entries() const
	{
		return qe;
	}
	uint64_t generation() const
	{
		return w_[MH_GENERATION];
	}
	// Formats the map header (the area's creator, once, before any other
	// use; the area zero-filled): magic, geometry, E, S, QE, whether the
	// floor was lowered, the generation, and the status word GEOMETRY.
	void format(bool lowered, uint64_t generation);

	// ---- status words
	// STATE as a lookup reports it: DIED for a LIVE owner kill(pid, 0)
	// reports gone, when STATE and OWNER_PID still hold the same values
	// after the probe (nothing is stored)
	uint64_t state_word();
	uint64_t status_load(uint32_t w)
	{
		return __atomic_load_n(word(PH_STATUS + w), __ATOMIC_RELAXED);
	}
	// The owner's agent (or, for the map-level words, any producer
	// process) at a consumed pass: relaxed stores and adds, then
	// publish_status.
	void status_store(uint32_t w, uint64_t v)
	{
		__atomic_store_n(word(PH_STATUS + w), v, __ATOMIC_RELAXED);
	}
	void status_add(uint32_t w, uint64_t d)
	{
		__atomic_fetch_add(word(PH_STATUS + w), d, __ATOMIC_RELAXED);
	}
	void status_max(uint32_t w, uint64_t v)
	{
		raise_to(word(PH_STATUS + w), v);
	}
	// DELIVERIES + 1 (release): the words stored before it are seen by a
	// lookup that sees the new count
	void publish_status();
	// A reader's side of publish_status: DELIVERIES acquired, so the status
	// words loaded after it are at least those of that publish.
	void acquire_status()
	{
		(void)__atomic_load_n(word(PH_STATUS +
					   bpftime_recstream::SW_DELIVERIES),
				      __ATOMIC_ACQUIRE);
	}

	// ---- the producer (the owning process's agent)
	// The claim: OWNER_PID 0 -> pid. On success: the gauges (OPEN,
	// PENDING), READER_STATE and EXIT_DELIVERY start at 0, STATE = LIVE,
	// and *seed_epoch = the last clean exit's epoch + 1 (1 for the first
	// owner), from which the agent's device epoch starts. The cumulative
	// words are kept: a new owner adds to them.
	bool claim_producer(uint64_t pid, uint64_t *seed_epoch);
	// A clean exit of the owner: STATE = EXITED, the last epoch, then
	// OWNER_PID pid -> 0. False (nothing changed) when pid is not the
	// owner.
	bool release_producer(uint64_t pid, uint64_t last_epoch);
	// The owner's position (the next entry it writes) and the consumer's.
	uint64_t producer_position()
	{
		return __atomic_load_n(word(PH_PROD_POS), __ATOMIC_RELAXED);
	}
	uint64_t consumer_position()
	{
		return __atomic_load_n(word(PH_CONS_POS), __ATOMIC_ACQUIRE);
	}
	uint8_t *entry_at(uint64_t pos)
	{
		return (uint8_t *)word(QUEUE_WORD) + (pos % qe) * slot;
	}
	// Writes entry pos: the header word, the record's words, zeros to S.
	void write_entry(uint64_t pos, uint64_t header, const void *record,
			 uint64_t record_words);
	// prod_pos = pos (release): entries before pos are the consumer's.
	void publish_entries(uint64_t pos)
	{
		__atomic_store_n(word(PH_PROD_POS), pos, __ATOMIC_RELEASE);
	}

	// ---- the consumer
	// The consumer claim for pid: 0, or EBUSY (another live consumer).
	int claim_consumer(uint64_t pid);
	// Gives pid's consumer claim back (no effect for another pid).
	void release_consumer(uint64_t pid);
	uint64_t consumer_pid()
	{
		return __atomic_load_n(word(MH_CONSUMER), __ATOMIC_ACQUIRE);
	}
	// Whether entries wait to be handed over.
	bool has_entries()
	{
		return __atomic_load_n(word(PH_PROD_POS), __ATOMIC_ACQUIRE) !=
		       __atomic_load_n(word(PH_CONS_POS), __ATOMIC_ACQUIRE);
	}
	// One walk of the queue for pid (claimed first): batches of
	// consecutive entries of one epoch, one size and one LATE flag, not
	// wrapping the queue's end, up to max_records records (0: no limit);
	// cons_pos is released and CONSUMED added after each callback. A
	// callback that returns non-zero ends the walk after its batch. The
	// process's threads walk one at a time; a callback must not poll.
	// Returns the records handed over, or -1 with errno EBUSY.
	int64_t poll_batches(uint64_t pid, batch_fn fn, void *ctx,
			     uint64_t max_records);
	// The drop and loss words a reader watches, summed (wait mode: less the
	// attempts the overflow took over, plus its own drops).
	uint64_t drops_and_losses();

	// ---- wait-when-full mode: the overflow queue (one producer, the
	// drainer; one consumer, the poll above walks it after the main queue)
	bool has_overflow() const
	{
		return w_[MH_WAIT_ROUND] != 0;
	}
	uint64_t wait_round() const
	{
		return w_[MH_WAIT_ROUND];
	}
	uint64_t wait_ns() const
	{
		return w_[MH_WAIT_NS];
	}
	uint64_t *overflow_word(uint64_t i)
	{
		return w_ + bpftime_recstream::shared_bytes(e, s) / 8 + i;
	}
	uint64_t overflow_entries()
	{
		return *overflow_word(gpu_maps_recwait::OH_QE);
	}
	// The overflow queue's positions (as the main queue's: the drainer
	// writes entries, then publishes its position; the consumer's is
	// released after each callback).
	uint64_t overflow_producer_position()
	{
		return __atomic_load_n(overflow_word(gpu_maps_recwait::OH_PROD_POS),
				       __ATOMIC_ACQUIRE);
	}
	uint64_t overflow_consumer_position()
	{
		return __atomic_load_n(overflow_word(gpu_maps_recwait::OH_CONS_POS),
				       __ATOMIC_ACQUIRE);
	}
	void publish_overflow_entries(uint64_t pos)
	{
		__atomic_store_n(overflow_word(gpu_maps_recwait::OH_PROD_POS), pos,
				 __ATOMIC_RELEASE);
	}
	uint8_t *overflow_entry_at(uint64_t pos)
	{
		return (uint8_t *)overflow_word(gpu_maps_recwait::OH_BYTES / 8) +
		       (pos % overflow_entries()) * slot;
	}
	uint64_t os_load(uint32_t w)
	{
		return __atomic_load_n(overflow_word(gpu_maps_recwait::OH_STATUS + w),
				       __ATOMIC_RELAXED);
	}
	void os_store(uint32_t w, uint64_t v)
	{
		__atomic_store_n(overflow_word(gpu_maps_recwait::OH_STATUS + w), v,
				 __ATOMIC_RELAXED);
	}
	void os_add(uint32_t w, uint64_t d)
	{
		__atomic_fetch_add(overflow_word(gpu_maps_recwait::OH_STATUS + w), d,
				   __ATOMIC_RELAXED);
	}
	void os_max(uint32_t w, uint64_t v)
	{
		raise_to(overflow_word(gpu_maps_recwait::OH_STATUS + w), v);
	}
	// Formats the overflow header (the area's creator, once).
	void format_overflow(uint64_t round_bytes, uint64_t wait_ns);
};
} // namespace bpftime_gpu_maps::recstream
#endif
