// The record stream's area (gpu_maps/store/recstream_store.hpp). Moved from
// runtime/src/bpf_map/gpu/nv_gpu_record_stream_map.cpp in step X2 of plan
// gpu/extract-plan-20261214; the bodies are unchanged but for the class name,
// the log macro and the batch type.
#include "recstream_store.hpp"
#include "gpu_maps_log.hpp"
#include <cerrno>
#include <csignal>
#include <cstring>
#include <mutex>
#include <sys/types.h>

using namespace bpftime_recstream;

namespace bpftime_gpu_maps::recstream
{
namespace
{
// kill(pid, 0) finds the process (EPERM: it exists, under another user).
// Pid reuse can make a dead owner look alive, and a pid of another pid
// namespace means nothing (STAGE1 section 7: stated, not handled).
bool pid_alive(uint64_t pid)
{
	if (pid == 0 || pid > (uint64_t)INT32_MAX)
		return false;
	return kill((pid_t)pid, 0) == 0 || errno == EPERM;
}
} // namespace

uint64_t area_view::state_word()
{
	const uint64_t st =
		__atomic_load_n(word(PH_STATUS + SW_STATE), __ATOMIC_ACQUIRE);
	const uint64_t pid = __atomic_load_n(word(PH_STATUS + SW_OWNER_PID),
					     __ATOMIC_ACQUIRE);
	if (pid == 0 || st != ST_LIVE || pid_alive(pid))
		return st;
	// gone: only if the owner did not exit cleanly meanwhile
	const uint64_t st2 =
		__atomic_load_n(word(PH_STATUS + SW_STATE), __ATOMIC_ACQUIRE);
	const uint64_t pid2 = __atomic_load_n(
		word(PH_STATUS + SW_OWNER_PID), __ATOMIC_ACQUIRE);
	if (st2 == ST_LIVE && pid2 == pid)
		return ST_DIED;
	return st2;
}

void area_view::status_max(uint32_t w, uint64_t v)
{
	uint64_t *p = word(PH_STATUS + w);
	uint64_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
	while (cur < v && !__atomic_compare_exchange_n(p, &cur, v, false,
							__ATOMIC_RELAXED,
							__ATOMIC_RELAXED)) {
	}
}

void area_view::publish_status()
{
	__atomic_fetch_add(word(PH_STATUS + SW_DELIVERIES), 1,
			   __ATOMIC_RELEASE);
}

bool area_view::claim_producer(uint64_t pid,
						   uint64_t *seed_epoch)
{
	uint64_t expected = 0;
	if (pid == 0 ||
	    !__atomic_compare_exchange_n(word(PH_STATUS + SW_OWNER_PID),
					 &expected, pid, false,
					 __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
		return false;
	if (seed_epoch)
		*seed_epoch = __atomic_load_n(word(PH_LAST_EPOCH),
					      __ATOMIC_ACQUIRE) +
			      1;
	status_store(SW_OPEN, 0);
	status_store(SW_PENDING, 0);
	status_store(SW_READER_STATE, RD_RUNNING);
	status_store(SW_EXIT_DELIVERY, 0);
	__atomic_store_n(word(PH_STATUS + SW_STATE), (uint64_t)ST_LIVE,
			 __ATOMIC_RELEASE);
	publish_status();
	return true;
}

bool area_view::release_producer(uint64_t pid,
						     uint64_t last_epoch)
{
	if (pid == 0 || __atomic_load_n(word(PH_STATUS + SW_OWNER_PID),
					__ATOMIC_ACQUIRE) != pid)
		return false;
	__atomic_store_n(word(PH_STATUS + SW_STATE), (uint64_t)ST_EXITED,
			 __ATOMIC_RELEASE);
	__atomic_store_n(word(PH_LAST_EPOCH), last_epoch, __ATOMIC_RELEASE);
	publish_status();
	uint64_t expected = pid;
	return __atomic_compare_exchange_n(word(PH_STATUS + SW_OWNER_PID),
					   &expected, 0, false,
					   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

void area_view::write_entry(uint64_t pos, uint64_t header,
						const void *record,
						uint64_t record_words)
{
	uint8_t *p = entry_at(pos);
	const uint64_t bytes = record_words * 8 <= s ? record_words * 8 : s;
	std::memcpy(p, &header, 8);
	std::memcpy(p + 8, record, bytes);
	std::memset(p + 8 + bytes, 0, s - bytes);
}

int area_view::claim_consumer(uint64_t pid)
{
	uint64_t *c = word(MH_CONSUMER);
	uint64_t cur = __atomic_load_n(c, __ATOMIC_ACQUIRE);
	for (;;) {
		if (cur == pid)
			return 0;
		if (cur != 0 && pid_alive(cur))
			return EBUSY;
		// free, or its holder is gone: take it
		if (__atomic_compare_exchange_n(c, &cur, pid, false,
						__ATOMIC_ACQ_REL,
						__ATOMIC_ACQUIRE)) {
			if (cur != 0)
				GPU_MAPS_INFO(
					"GPU record stream: consumer {} took the claim of {}, which is gone",
					pid, cur);
			return 0;
		}
	}
}

void area_view::release_consumer(uint64_t pid)
{
	uint64_t expected = pid;
	__atomic_compare_exchange_n(word(MH_CONSUMER), &expected, 0, false,
				    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

int64_t area_view::poll_batches(uint64_t pid,
						    batch_fn fn, void *ctx,
						    uint64_t max_records)
{
	if (const int err = claim_consumer(pid); err != 0) {
		errno = err;
		return -1;
	}
	// the claim is the process's: its threads take turns (two walks from
	// the same cons_pos would hand the same entries over twice). A
	// callback must not poll.
	static std::mutex consumers;
	std::lock_guard<std::mutex> one_at_a_time(consumers);
	const uint64_t prod =
		__atomic_load_n(word(PH_PROD_POS), __ATOMIC_ACQUIRE);
	uint64_t cons = __atomic_load_n(word(PH_CONS_POS), __ATOMIC_ACQUIRE);
	if (max_records == 0)
		max_records = UINT64_MAX;
	uint64_t handed = 0;
	while (cons < prod && handed < max_records) {
		const uint64_t h0 = *(const uint64_t *)entry_at(cons);
		uint64_t limit = prod - cons;
		if (limit > max_records - handed)
			limit = max_records - handed;
		if (limit > qe - cons % qe)
			limit = qe - cons % qe; // no batch wraps the end
		uint64_t n = 1;
		const uint64_t key = h0 & ~QH_INDEX_MASK; // epoch, LATE, words
		while (n < limit &&
		       (*(const uint64_t *)entry_at(cons + n) & ~QH_INDEX_MASK) ==
			       key)
			n++;
		record_batch b{};
		b.epoch = entry_epoch(h0);
		b.first_idx = (uint32_t)entry_index(h0);
		b.count = (uint32_t)n;
		b.rec_bytes = (uint32_t)(entry_words(h0) * 8);
		b.flags = entry_late(h0) ? RECORD_BATCH_LATE : 0;
		b.data = entry_at(cons);
		const int rc = fn(ctx, &b);
		cons += n;
		__atomic_store_n(word(PH_CONS_POS), cons, __ATOMIC_RELEASE);
		status_add(SW_CONSUMED, n);
		handed += n;
		if (rc != 0)
			break;
	}
	return (int64_t)handed;
}

uint64_t area_view::drops_and_losses()
{
	static const uint32_t ws[] = { SW_DROP_FULL,
				       SW_DROP_CLOSED,
				       SW_DROP_SIZE,
				       SW_DROP_ALIGN,
				       SW_DROP_UNROUTED,
				       SW_DROP_NO_ROOM,
				       SW_DROP_EXIT_QUEUE_FULL,
				       SW_LOST_PENDING_AT_EXIT,
				       SW_DROP_NORING,
				       SW_NORING_SIZE,
				       SW_NORING_ALIGN,
				       SW_NORING_UNROUTED };
	uint64_t sum = 0;
	for (uint32_t w : ws)
		sum += status_load(w);
	return sum;
}
} // namespace bpftime_gpu_maps::recstream
