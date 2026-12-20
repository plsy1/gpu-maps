// The record streams' delivery (recstream_deliver.hpp): each process's
// device block of a map, its passes (the switch and scan kernels of
// recstream_reader.cu, then the consume step into the host's queue), their
// schedule, and the exit passes. The wait-when-full channel is in
// recstream_wait.cpp, the per-pass trace in recstream_trace.cpp, the
// pre-waits in prewait.cpp.
#include "recstream_internal.hpp"
#include "gpu_maps_host.h"
#include "gpu_maps_log.hpp"
#include "recstream_ptx.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <unistd.h>

namespace bpftime_gpu_maps::recstream
{
namespace internal
{
state_t &state()
{
	// never destroyed: the exit handler and the thread may outlive
	// static destructors
	static auto *s = new state_t();
	return *s;
}

std::vector<reg *> regs_now(state_t &s)
{
	std::lock_guard<std::mutex> l(s.reg_mutex);
	return s.regs;
}

CUresult make_device(CUdeviceptr *out, uint64_t n, CUstream st,
		     const std::vector<std::pair<uint64_t, uint64_t>> &words)
{
	CUresult r = cuMemAlloc(out, n);
	if (r == CUDA_SUCCESS)
		r = cuMemsetD8Async(*out, 0, n, st);
	for (auto &w : words)
		if (r == CUDA_SUCCESS)
			r = cuMemcpyHtoDAsync(*out + w.first, &w.second, 8, st);
	if (r == CUDA_SUCCESS)
		r = own_stream_sync(st);
	if (r != CUDA_SUCCESS && *out) {
		cuMemFree(*out);
		*out = 0;
	}
	return r;
}
} // namespace internal

namespace
{
using namespace internal;

// tests
std::atomic<bool> refuse_staging{ false };
std::atomic<bool> fail_next_query{ false };
std::atomic<bool> fail_next_header{ false };
std::atomic<uint64_t> launches{ 0 };

bool owned_here()
{
	return is_this_process(state().owner);
}

// A word of the pass's staging header.
uint64_t H(const reg &r, uint32_t w)
{
	return __atomic_load_n(
		(const uint64_t *)(r.staging + staging_header_offset(w)),
		__ATOMIC_RELAXED);
}

// The reader module, once per process (its layout checked).
bool load_module(state_t &s)
{
	if (s.f_switch)
		return true;
	if (s.module_broken)
		return false;
	CUresult r = cuModuleLoadData(&s.module, RECSTREAM_READER_PTX);
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.f_switch, s.module,
					"bpftime_rec_switch");
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.f_scan, s.module,
					"bpftime_rec_scan");
	uint64_t fp = 0;
	if (r == CUDA_SUCCESS) {
		CUdeviceptr p = 0;
		size_t n = 0;
		r = cuModuleGetGlobal(&p, &n, s.module,
				      "bpftime_rec_reader_layout_fp");
		if (r == CUDA_SUCCESS && n == 8) {
			own_sync_scope a;
			r = cuMemcpyDtoH(&fp, p, 8);
		}
	}
	if (r != CUDA_SUCCESS || fp != RECSTREAM_LAYOUT_FP) {
		GPU_MAPS_ERROR(
			"GPU record stream: the reader module does not load ({}) or has another layout ({:x})",
			(int)r, fp);
		s.module_broken = true;
		s.f_switch = s.f_scan = nullptr;
		return false;
	}
	return true;
}

void on_sync()
{
	auto &s = state();
	if (!s.sync_pending.exchange(true, std::memory_order_acq_rel)) {
		std::lock_guard<std::mutex> lk(s.wake_mutex);
		s.wake.notify_all();
	}
}

// READER_STATE is the owner's: a process with a counters-only block keeps
// its failure to itself (its counts stop reaching the map-level words)
void fail(reg &r, uint64_t why)
{
	r.failed = true;
	r.in_flight = false;
	if (r.has_buffers) {
		r.map->status_store(SW_READER_STATE, why);
		r.map->publish_status();
	}
	GPU_MAPS_ERROR(
		"GPU record stream: the reader failed ({}); no further pass{}",
		why == RD_FAILED_LAUNCH ? "launch" : "query",
		r.has_buffers ? ", writers keep counting" :
				" (a counters-only block)");
}

// ------------------------------------------- a pass

// The pass's flags: grant by the room rule, late_ok when a pending buffer
// is due (counters-only blocks: none).
uint32_t flags_for(reg &r, uint64_t now)
{
	if (!r.has_buffers)
		return 0;
	uint32_t f = 0;
	if (grants(r.qe, used(r), r.reserve, r.e))
		f |= SW_GRANT;
	if (r.reserve > 0 && now >= r.next_rescan_ns)
		f |= SW_LATE_OK;
	return f;
}

// Enqueues a pass (with the run mutex held and the context current).
bool launch(state_t &s, reg &r, uint32_t flags)
{
	if (r.failed)
		return false; // no further pass
	const uint64_t t0 = now_ns();
	const uint64_t c0 = thread_cpu_ns();
	trace_launch(r, t0, flags);
	r.syncs_before = host_app_sync_count();
	r.pass++;
	uint64_t bp = r.block, sp = (uint64_t)(uintptr_t)r.staging,
		 pa = r.pass, cp = r.e, ss = r.s;
	uint32_t fl = flags;
	void *sa[] = { &bp, &sp, &pa, &fl, &cp, &ss };
	CUresult rc = host_own_launch(
		s.f_switch, 1, 1, 1, 96, 1, 1, 0, r.stream, sa, nullptr);
	r.scanned = (flags & (SW_GRANT | SW_LATE_OK | SW_FINAL)) != 0;
	if (rc == CUDA_SUCCESS && r.scanned) {
		void *ca[] = { &bp, &sp, &pa, &cp, &ss };
		rc = host_own_launch(
			s.f_scan, scan_blocks(r.e), 1, 1, 256, 1,
			1, 0, r.stream, ca, nullptr);
	}
	if (rc != CUDA_SUCCESS) {
		fail(r, RD_FAILED_LAUNCH);
		return false;
	}
	r.in_flight = true;
	launches.fetch_add(1, std::memory_order_relaxed);
	r.prev_launched_ns = r.launched_ns;
	r.launched_ns = now_ns();
	r.work_ns = thread_cpu_ns() - c0;
	return true;
}

// What the consume step enqueued: tags taken, entries written, records
// without room (no_room; at exit: exit_drops).
struct enqueued {
	uint64_t took = 0, enq = 0, no_room = 0, exit_drops = 0;
};

// The pass's job (buffer jb, of kind JOB_SEAL or JOB_RESCAN) into the
// queue, up to the room: exit_keep entries are kept free for the older
// pending buffer's records (row X at exit); exiting: records without room
// are exit drops, not a violation.
enqueued enqueue_job(reg &r, uint32_t kind, uint32_t jb, bool exiting,
		     uint64_t exit_keep)
{
	auto *m = r.map;
	enqueued q;
	uint64_t &lost = exiting ? q.exit_drops : q.no_room;
	const uint64_t nj = H(r, jb ? SH_N1 : SH_N0);
	const uint64_t ep = H(r, SH_JOB_EP);
	const uint64_t cons = m->consumer_position();
	auto room_now = [&] {
		const uint64_t u = r.prod - cons;
		return r.qe > u + exit_keep ? r.qe - u - exit_keep : 0;
	};
	if ((uint64_t)(m->entry_at(1) - m->entry_at(0)) == slot_bytes(r.s) &&
	    r.qe > 1) {
		// runs of slots, one copy each (enqueue_slots)
		const enqueue_counts c = enqueue_slots(
			(const uint8_t *)(r.staging + staging_tag_offset(r.s, 0)),
			nj < r.e ? nj : r.e, r.s, ep, kind == JOB_RESCAN,
			m->entry_at(0), r.qe, r.prod, room_now());
		q.took = c.took;
		q.enq = c.enq;
		lost += c.no_room;
		r.prod += c.enq;
		return q;
	}
	// one entry per record (a queue whose entries are not slot-sized)
	for (uint64_t i = 0; i < nj && i < r.e; i++) {
		const uint64_t tag = __atomic_load_n(
			(const uint64_t *)(r.staging + staging_tag_offset(r.s, i)),
			__ATOMIC_RELAXED);
		if (tag == 0)
			continue;
		q.took++;
		if (room_now() == 0) {
			lost++;
			continue;
		}
		m->write_entry(r.prod,
			       make_entry_header(ep, kind == JOB_RESCAN,
						 commit_words(tag), i),
			       r.staging + staging_payload_offset(r.s, i),
			       commit_words(tag));
		r.prod++;
		q.enq++;
	}
	return q;
}

// The device's cumulative counts in the pass's staging, as differences
// from the previous pass's (whose values r keeps).
struct count_deltas {
	uint64_t rows[NUM_CTR_ROWS];
	uint64_t reserved, over, closed, faults;
	bool changed; // any count, or the open COUNT, moved
};

count_deltas take_deltas(reg &r)
{
	count_deltas d{};
	uint64_t rows[NUM_CTR_ROWS] = {};
	for (uint32_t w = 0; w < NUM_CTR_ROWS; w++)
		for (uint32_t g = 0; g < CTR_SM_GROUPS; g++)
			rows[w] += __atomic_load_n(
				(const uint64_t *)(r.staging +
						   staging_counter_offset(w, g)),
				__ATOMIC_RELAXED);
	uint64_t faults = 0;
	for (uint32_t k = 0; k < 3; k++)
		faults += __atomic_load_n(
			(const uint64_t *)(r.staging + staging_fault_offset(k)),
			__ATOMIC_RELAXED);
	const uint64_t reserved = H(r, SH_RESERVED), over = H(r, SH_OVER),
		       closed = H(r, SH_CLOSED_CUR);
	for (uint32_t w = 0; w < NUM_CTR_ROWS; w++) {
		d.rows[w] = rows[w] - r.prev_rows[w];
		r.prev_rows[w] = rows[w];
		d.changed |= d.rows[w] != 0;
	}
	d.reserved = reserved - r.prev_reserved;
	d.over = over - r.prev_over;
	d.closed = closed - r.prev_closed;
	d.faults = faults - r.prev_faults;
	const uint64_t left = H(r, SH_LEFT);
	d.changed |= d.reserved || d.over || d.closed || left != r.last_left;
	r.last_left = left;
	r.prev_reserved = reserved;
	r.prev_over = over;
	r.prev_closed = closed;
	r.prev_faults = faults;
	return d;
}

// The pass's counts into the map's status words (relaxed), then published.
// A process without buffers adds only its counter rows to the map-level
// words.
void store_status(reg &r, uint32_t row, const enqueued &q,
		  const count_deltas &d)
{
	auto *m = r.map;
	if (r.has_buffers) {
		m->status_add(SW_RESERVED, d.reserved);
		m->status_add(SW_DROP_FULL, d.over + d.rows[CTR_FULL]);
		m->status_add(SW_DROP_CLOSED, d.closed + d.rows[CTR_CLOSED]);
		m->status_add(SW_DROP_SIZE, d.rows[CTR_SIZE]);
		m->status_add(SW_DROP_ALIGN, d.rows[CTR_ALIGN]);
		m->status_add(SW_DROP_UNROUTED, d.rows[CTR_UNROUTED]);
		m->status_add(SW_DROP_NORING, d.rows[CTR_NORING]);
		m->status_add(SW_FAULTS, d.faults);
		m->status_add(SW_ENQUEUED, q.enq);
		m->status_add(SW_DROP_NO_ROOM, q.no_room);
		m->status_add(SW_DROP_EXIT_QUEUE_FULL, q.exit_drops);
		m->status_add(SW_HELD_PASSES, row == ROW_H);
		m->status_store(SW_OPEN, H(r, SH_LEFT));
		m->status_store(SW_PENDING, r.reserve);
		m->status_store(
			SW_ATTEMPTS,
			m->status_load(SW_RESERVED) + m->status_load(SW_OPEN) +
				m->status_load(SW_DROP_FULL) +
				m->status_load(SW_DROP_CLOSED) +
				m->status_load(SW_DROP_SIZE) +
				m->status_load(SW_DROP_ALIGN) +
				m->status_load(SW_DROP_UNROUTED));
		// complete: the open buffer sealed (or found idle), every
		// slot taken, nothing pending
		if ((row == ROW_S || row == ROW_E || row == ROW_X) &&
		    r.reserve == 0) {
			r.covered_syncs = r.syncs_before;
			m->status_store(SW_SYNCS_COVERED, r.syncs_before);
		}
		r.last_epoch = H(r, SH_EPOCH);
	} else {
		m->status_add(SW_DROP_NORING, d.rows[CTR_NORING]);
		m->status_add(SW_NORING_SIZE, d.rows[CTR_SIZE]);
		m->status_add(SW_NORING_ALIGN, d.rows[CTR_ALIGN]);
		m->status_add(SW_NORING_UNROUTED, d.rows[CTR_UNROUTED]);
		r.covered_syncs = r.syncs_before;
	}
	// DELIVERIES is the owner's count of passes
	if (r.has_buffers)
		m->publish_status();
}

// What the schedule (due_ns) takes from a consumed pass.
void note_pass(reg &r, uint64_t took, bool changed, uint32_t kind,
	       uint64_t old_reserve)
{
	const uint64_t now = now_ns();
	// the pass's records came in between the two switch launches
	if (r.prev_launched_ns > 0 && r.launched_ns > r.prev_launched_ns) {
		r.rate_took = took;
		r.rate_span_ns = r.launched_ns - r.prev_launched_ns;
	}
	r.last_pass_ns = now;
	if (took)
		r.last_moved_ns = now;
	r.last_changed = changed;
	if (kind == JOB_RESCAN) {
		r.rescan_gap_ns = took ? 2 * MS :
					 std::min<uint64_t>(2 * r.rescan_gap_ns,
							    200 * MS);
		r.next_rescan_ns = now + r.rescan_gap_ns;
	} else if (r.reserve > 0 && old_reserve == 0) {
		r.rescan_gap_ns = 2 * MS;
		r.next_rescan_ns = now + r.rescan_gap_ns;
	}
}

// The consume step of a pass whose stream query succeeded. exit_keep:
// entries kept for the older pending buffer's records (row X at exit);
// exiting: records without room are counted, not a violation. Returns
// the records taken.
uint64_t consume(reg &r, bool exiting, uint64_t exit_keep)
{
	const uint64_t c0 = thread_cpu_ns();
	trace_consume_start(r);
	auto *m = r.map;
	r.in_flight = false;
	// the staging the kernels wrote, after the query that found them done
	std::atomic_thread_fence(std::memory_order_acquire);
	if (H(r, SH_PASS) != r.pass || fail_next_header.exchange(false)) {
		fail(r, RD_FAILED_QUERY);
		return 0;
	}
	const uint64_t info = H(r, SH_INFO);
	const uint32_t row = info_row(info), kind = info_job_kind(info),
		       jb = info_job_buf(info) & 1;
	// the hand-over's self-check (UNACCOUNTED_MAX)
	const uint64_t taken_dev = H(r, SH_TAKEN);
	m->status_max(SW_UNACCOUNTED_MAX, taken_dev > r.copied ?
						  taken_dev - r.copied :
						  r.copied - taken_dev);
	const bool job = r.scanned && kind != JOB_NONE;
	const enqueued q =
		job ? enqueue_job(r, kind, jb, exiting, exit_keep) : enqueued{};
	r.copied += q.took;
	if (q.enq)
		m->publish_entries(r.prod);
	// what stays on the device: RETIRED buffers' slots not taken
	uint64_t done_after[2] = { H(r, SH_DONE0), H(r, SH_DONE1) };
	if (job)
		done_after[jb] += q.took;
	const uint64_t n_[2] = { H(r, SH_N0), H(r, SH_N1) };
	const uint64_t old_reserve = r.reserve;
	r.reserve = 0;
	for (uint32_t b = 0; b < 2; b++)
		if (info_state(info, b) == BS_RETIRED)
			r.reserve += n_[b] - done_after[b];
	const count_deltas d = take_deltas(r);
	store_status(r, row, q, d);
	if (q.enq)
		host_wake_consumers();
	note_pass(r, q.took, d.changed, kind, old_reserve);
	r.passes++;
	r.records += q.enq;
	state().passes.fetch_add(1, std::memory_order_relaxed);
	r.work_ns += thread_cpu_ns() - c0;
	trace_consume_end(r, q.took, q.enq, d.over + d.rows[CTR_FULL],
			  d.closed + d.rows[CTR_CLOSED]);
	return q.took;
}

// When r's next pass is due.
uint64_t due_ns(state_t &s, reg &r, uint64_t syncs)
{
	// the guard: no pass sooner than 4 x the last pass's CPU work (a fifth
	// of a core), but never later than when, at the rate the last pass
	// saw, half of E would be waiting since its switch launch (records
	// before CPU: a pass past that point grows the next pass's work and
	// the guard with it)
	const uint64_t guard_cpu = r.last_pass_ns + 4 * r.work_ns;
	uint64_t guard = guard_cpu;
	if (r.has_buffers && r.rate_took > 0 && r.rate_span_ns > 0) {
		const double fill = (double)(r.e / 2) * (double)r.rate_span_ns /
				    (double)r.rate_took;
		const uint64_t by_fill = r.launched_ns + (uint64_t)fill;
		if (by_fill < guard_cpu)
			guard = by_fill;
	}
	// 20 ms after a pass that saw the counts change, 200 ms after one
	// that did not (decided by the pass, not by the time since: at the
	// due time that is always 20 ms or more)
	uint64_t due =
		r.last_pass_ns + (r.last_changed ? s.busy_ns : s.idle_ns);
	// the record timer: records waiting in the open word, or moved in
	// the last 20 ms, while the queue has room for a seal (a pass that
	// cannot seal keeps the 20 / 200 ms cadence)
	const bool room =
		r.has_buffers && grants(r.qe, used(r), r.reserve, r.e);
	if (room && (r.last_left > 0 ||
		     r.last_moved_ns + s.busy_ns > r.last_pass_ns))
		due = std::min(due, r.last_pass_ns + s.period_ns);
	if (r.has_buffers && r.reserve > 0)
		due = std::min(due, r.next_rescan_ns);
	// a synchronize no pass was launched after, once a period (a held
	// shard cannot complete a pass: waiting for one to cover it would
	// keep the period for good)
	if (syncs > r.syncs_before)
		due = std::min(due, r.last_pass_ns + s.period_ns);
	trace_due(r, due, guard, guard_cpu, syncs, s);
	return std::max(due, guard);
}

// The pass's stream query (tests: a failure injected once).
CUresult query(reg &r)
{
	const CUresult q = cuStreamQuery(r.stream);
	if (q == CUDA_SUCCESS && fail_next_query.exchange(false))
		return CUDA_ERROR_UNKNOWN;
	return q;
}

// Waits for r's pass in flight (with the run mutex held); false at the
// deadline.
bool wait_pass(reg &r, uint64_t deadline_ns)
{
	for (;;) {
		const CUresult q = query(r);
		if (q == CUDA_SUCCESS)
			return true;
		if (q != CUDA_ERROR_NOT_READY) {
			fail(r, RD_FAILED_QUERY);
			return false;
		}
		if (now_ns() > deadline_ns)
			return false;
		struct timespec ts = { 0, 50000 };
		nanosleep(&ts, nullptr);
	}
}

// ------------------------------------------- the delivery thread

// One map's turn in the drain loop (run mutex held): its pass in flight
// consumed if done, the next one launched if due; next lowered to when
// the loop should look again.
void service_one(state_t &s, reg &r, uint64_t syncs, uint64_t &next)
{
	if (r.failed || r.block == 0)
		return;
	const uint64_t now = now_ns();
	if (r.in_flight) {
		const CUresult q = query(r);
		if (q == CUDA_ERROR_NOT_READY) {
			next = std::min(next, now + 50000);
			return;
		}
		if (q != CUDA_SUCCESS) {
			fail(r, RD_FAILED_QUERY);
			return;
		}
		consume(r, false, 0);
		if (r.failed)
			return;
	}
	const uint64_t due = due_ns(s, r, syncs);
	if (due <= now_ns()) {
		if (launch(s, r, flags_for(r, now_ns())))
			next = std::min(next, now_ns() + 50000);
	} else {
		next = std::min(next, due);
	}
}

void drain_loop()
{
	auto &s = state();
	s.running.store(true, std::memory_order_release);
	// nothing may leave the thread: an exception would end the host
	try {
		context_scope scope(s.ctx);
		while (!s.stop.load(std::memory_order_acquire)) {
			uint64_t next = now_ns() + s.idle_ns;
			{
				std::unique_lock<std::timed_mutex> g(
					s.run_mutex);
				if (s.exit_done)
					break;
				const std::vector<reg *> regs = regs_now(s);
				s.sync_pending.store(false,
						     std::memory_order_release);
				const uint64_t syncs = host_app_sync_count();
				for (reg *r : regs)
					service_one(s, *r, syncs, next);
			}
			const uint64_t now = now_ns();
			if (next > now) {
				std::unique_lock<std::mutex> lk(s.wake_mutex);
				s.wake.wait_for(
					lk, std::chrono::nanoseconds(next - now),
					[&] {
						return s.stop.load() ||
						       s.sync_pending.load();
					});
			}
		}
	} catch (const std::exception &e) {
		GPU_MAPS_ERROR("GPU record stream: the delivery stopped ({})",
			       e.what());
	} catch (...) {
		GPU_MAPS_ERROR("GPU record stream: the delivery stopped");
	}
	s.running.store(false, std::memory_order_release);
	std::lock_guard<std::mutex> lk(s.wake_mutex);
	s.wake.notify_all();
}

// ------------------------------------------- exit

// The exit passes of one map (run mutex held, context current).
void exit_passes(state_t &s, reg &r, uint64_t deadline_ns)
{
	if (r.failed || r.block == 0)
		return;
	if (r.in_flight) {
		if (!wait_pass(r, deadline_ns))
			return;
		consume(r, false, 0);
		if (r.failed)
			return;
	}
	if (!r.has_buffers) {
		// the counter rows' last sums
		if (launch(s, r, 0) && wait_pass(r, deadline_ns))
			consume(r, true, 0);
		return;
	}
	// row X: the open buffer sealed and closed; its records keep room
	// for the older pending buffer's
	if (!launch(s, r, SW_FINAL | SW_LATE_OK) || !wait_pass(r, deadline_ns))
		return;
	consume(r, true, r.reserve);
	for (int idle = 0; !r.failed && r.reserve > 0 && idle < 2 &&
			   now_ns() + 200 * MS < deadline_ns;) {
		if (!launch(s, r, SW_LATE_OK) || !wait_pass(r, deadline_ns))
			return;
		idle = consume(r, true, 0) == 0 ? idle + 1 : 0;
	}
	// the counting pass (switch kernel only)
	if (!launch(s, r, 0) || !wait_pass(r, deadline_ns))
		return;
	consume(r, true, 0);
	if (r.failed)
		return;
	r.map->status_add(SW_LOST_PENDING_AT_EXIT, r.reserve);
	r.map->status_store(SW_PENDING, 0);
	r.map->status_store(SW_EXIT_DELIVERY, 1);
	r.map->publish_status();
}

void exit_handler()
{
	auto &s = state();
	if (!owned_here())
		return;
	s.stop.store(true, std::memory_order_release);
	{
		std::unique_lock<std::mutex> lk(s.wake_mutex);
		s.wake.notify_all();
		s.wake.wait_for(lk, std::chrono::milliseconds(500), [&] {
			return !s.running.load(std::memory_order_acquire);
		});
	}
	// never join a thread stuck in the driver
	if (!s.running.load(std::memory_order_acquire) && s.thread.joinable())
		s.thread.join();
	std::unique_lock<std::timed_mutex> g(s.run_mutex, std::defer_lock);
	if (!g.try_lock_for(std::chrono::milliseconds(200)) || s.exit_done)
		return;
	s.exit_done = true;
	const std::vector<reg *> regs = regs_now(s);
	const uint64_t deadline =
		now_ns() + MS * env_ms("BPFTIME_GPU_REC_EXIT_MS", 1000, true);
	{
		context_scope scope(s.ctx);
		for (reg *r : regs)
			if (r->wait)
				wait_exit(s, *r, deadline);
		for (reg *r : regs) {
			exit_passes(s, *r, deadline);
			if (r->has_buffers &&
			    !r->map->release_producer((uint64_t)getpid(),
						      r->last_epoch))
				GPU_MAPS_WARN(
					"GPU record stream: the claim was not this process's at exit");
		}
	}
	trace_write();
	for (reg *r : regs)
		GPU_MAPS_INFO(
			"GPU record stream: {} passes, {} records enqueued{}",
			r->passes, r->records,
			r->has_buffers ? "" : " (counters only)");
}

// After the first registration: the thread, the exit handler, the
// synchronize listener.
void start_delivery(state_t &s)
{
	s.period_ns = MS * env_ms("BPFTIME_GPU_REC_PERIOD_MS", 5, true);
	s.busy_ns = MS * env_ms("BPFTIME_GPU_DELIVERY_BUSY_MS", 20, true);
	s.idle_ns = MS * env_ms("BPFTIME_GPU_DELIVERY_IDLE_MS", 200, true);
	gpu_maps_add_sync_listener(on_sync);
	host_at_exit(exit_handler);
	s.thread = std::thread(drain_loop);
}

// ------------------------------------------- a map's block

// What refuses a map in this process, settled before the claim so that a
// refused process never touches the owner's words: no current context, a
// context other than the delivery's (one per process: the reader module and
// the streams live in it), no reader module, staging whose host pointer is
// not its device pointer. Null when none does.
const char *refusal(state_t &s, CUcontext *cur)
{
	if (cuCtxGetCurrent(cur) != CUDA_SUCCESS || *cur == nullptr)
		return "no current context";
	{
		std::unique_lock<std::timed_mutex> run(s.run_mutex);
		if (s.ctx != nullptr && *cur != s.ctx)
			return "a context other than the delivery's";
		if (!load_module(s))
			return "no reader module";
	}
	uint8_t *probe = nullptr;
	CUdeviceptr dev = 0;
	const bool ok = cuMemAllocHost((void **)&probe, 4096) == CUDA_SUCCESS &&
			cuMemHostGetDevicePointer(&dev, probe, 0) ==
				CUDA_SUCCESS &&
			dev == (CUdeviceptr)(uintptr_t)probe &&
			!refuse_staging.load();
	if (probe)
		cuMemFreeHost(probe);
	return ok ? nullptr : "staging pointers differ";
}

// The block's size, its staging's, and the words set in it: the owner's
// full block (its epoch seeded after the last clean exit's: buffer 0's lap,
// and the count the first offer adds to), or a counters-only block (the
// word closed).
std::vector<std::pair<uint64_t, uint64_t>>
block_words(const reg &r, bool claimed, uint64_t seed, uint64_t *bytes,
	    uint64_t *stg_bytes)
{
	std::vector<std::pair<uint64_t, uint64_t>> words = {
		{ header_offset(HDR_MAGIC), MAGIC },
		{ header_offset(HDR_GEOMETRY), geometry_word(r.e, r.s) },
		{ header_offset(HDR_LAYOUT_FP), RECSTREAM_LAYOUT_FP },
	};
	if (claimed) {
		*bytes = device_bytes(r.e, r.s);
		*stg_bytes = staging_bytes(r.e, r.s);
		words.push_back({ rs_offset(RS_EPOCH), seed });
		words.push_back({ rs_offset(rs_ep(0)), seed });
	} else {
		*bytes = COUNTERS_ONLY_BYTES;
		*stg_bytes = STG_SLOTS_OFF;
		words.push_back({ header_offset(HDR_COUNTERS_ONLY), 1 });
		words.push_back({ WORD_OFF, W_CLOSED_WORD });
		words.push_back({ rs_offset(RS_CLOSED), 1 });
	}
	return words;
}

// Registers r for delivery (its block made); the first registration also
// records the owner process and the delivery's context. Returns whether
// this was the first.
bool register_block(state_t &s, reg *r, area_view &map, uint64_t seed,
		    CUcontext cur)
{
	std::unique_lock<std::timed_mutex> run(s.run_mutex);
	r->prod = map.producer_position();
	r->last_epoch = seed;
	r->last_pass_ns = now_ns();
	std::lock_guard<std::mutex> g(s.reg_mutex);
	const bool first = s.owner == 0;
	if (first) {
		s.owner = getpid();
		s.ctx = cur;
	}
	s.regs.push_back(r);
	return first;
}
} // namespace

CUdeviceptr find_block(const uint64_t *area_words, uint64_t generation,
		       uint64_t *packed)
{
	auto &s = state();
	std::lock_guard<std::mutex> g(s.reg_mutex);
	for (reg *r : s.regs)
		if (r->map->area_words() == area_words &&
		    r->generation == generation) {
			if (packed)
				*packed = r->block ? pack_map_info(r->e, r->s,
								   r->has_buffers) :
						     0;
			return r->block;
		}
	if (packed)
		*packed = 0;
	return 0;
}

CUdeviceptr find_wait_ctl(const uint64_t *area_words, uint64_t generation)
{
	auto &s = state();
	std::lock_guard<std::mutex> g(s.reg_mutex);
	for (reg *r : s.regs)
		if (r->map->area_words() == area_words &&
		    r->generation == generation)
			return r->block && r->wait ? r->wait->ctl : 0;
	return 0;
}

CUdeviceptr make_block(const area_view &area)
{
	// the area's view for this call (a registered block keeps a copy)
	area_view mv = area;
	area_view *map = &mv;
	auto &s = state();
	{
		std::lock_guard<std::mutex> g(s.reg_mutex);
		for (reg *r : s.regs)
			if (r->map->area_words() == map->area_words() &&
			    r->generation == map->generation())
				return r->block;
	}
	const uint64_t pid = (uint64_t)getpid();
	CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
	cuThreadExchangeStreamCaptureMode(&mode);
	reg *r = nullptr;
	uint64_t seed = 0;
	bool claimed = false;
	// refused: no block, the map's PRODUCERS_REFUSED (a map-level word),
	// the claim given back if it was taken; cached, so the map is not
	// tried again in this process
	auto refuse = [&](const char *why) -> CUdeviceptr {
		GPU_MAPS_ERROR("GPU record stream: map refused in this process ({})",
			       why);
		if (r != nullptr) {
			if (r->block)
				cuMemFree(r->block);
			if (r->staging)
				cuMemFreeHost(r->staging);
			if (r->stream)
				cuStreamDestroy(r->stream);
			r->block = 0;
			r->staging = nullptr;
			r->stream = nullptr;
			r->has_buffers = false;
		}
		if (claimed)
			map->release_producer(pid, seed - 1);
		map->status_add(SW_PRODUCERS_REFUSED, 1);
		cuThreadExchangeStreamCaptureMode(&mode);
		if (r != nullptr) {
			std::lock_guard<std::mutex> g(s.reg_mutex);
			s.regs.push_back(r);
		}
		return 0;
	};
	try {
		// the view first: a registered reg always has one
		area_view *view = new area_view(*map);
		r = new reg();
		r->map = view;
		r->generation = map->generation();
		r->e = map->entries();
		r->s = map->record_size();
		r->qe = map->queue_entries();
		CUcontext cur = nullptr;
		if (const char *why = refusal(s, &cur))
			return refuse(why);
		claimed = map->claim_producer(pid, &seed);
		r->has_buffers = claimed;
		int least = 0, greatest = 0;
		CUresult rc = cuCtxGetStreamPriorityRange(&least, &greatest);
		if (rc == CUDA_SUCCESS)
			rc = cuStreamCreateWithPriority(
				&r->stream, CU_STREAM_NON_BLOCKING, greatest);
		uint64_t bytes, stg_bytes;
		const auto words =
			block_words(*r, claimed, seed, &bytes, &stg_bytes);
		if (rc == CUDA_SUCCESS)
			rc = make_device(&r->block, bytes, r->stream, words);
		if (rc != CUDA_SUCCESS)
			return refuse("no device block");
		CUdeviceptr dev = 0;
		// not cleared: every staging word the host reads in a pass is
		// written by that pass's kernels first (the header by the switch
		// kernel's thread 0, the counter rows by its threads 1-64, the tags
		// of slots 0..n-1 by the scan), and nothing is read from a pass
		// whose kernels did not complete (the SH_PASS check). Clearing it
		// took about 20 ms per 100 MB at the stream's creation.
		rc = cuMemAllocHost((void **)&r->staging, stg_bytes);
		if (rc == CUDA_SUCCESS)
			rc = cuMemHostGetDevicePointer(&dev, r->staging, 0);
		if (rc != CUDA_SUCCESS ||
		    dev != (CUdeviceptr)(uintptr_t)r->staging)
			return refuse(rc != CUDA_SUCCESS ? "no staging" :
							   "staging pointers differ");
		if (claimed && map->has_overflow()) {
			std::unique_lock<std::timed_mutex> run(s.run_mutex);
			if (!setup_wait(s, *r))
				return refuse("no overflow channel");
		}
		const bool first = register_block(s, r, *map, seed, cur);
		note_block_made();
		if (first)
			start_delivery(s);
		// the drainer after the registration: the delivery's context is set
		if (r->wait)
			start_wait(r);
	} catch (const std::exception &e) {
		return refuse(e.what());
	} catch (...) {
		return refuse("an exception");
	}
	cuThreadExchangeStreamCaptureMode(&mode);
	GPU_MAPS_INFO(
		"GPU record stream: {} block of {} bytes at {:x} (E {}, S {}){}",
		r->has_buffers ? "a full" : "a counters-only",
		r->has_buffers ? device_bytes(r->e, r->s) : COUNTERS_ONLY_BYTES,
		(uint64_t)r->block, r->e, r->s,
		r->has_buffers ? ", this process owns the map" : "");
	return r->block;
}

void exit_now_for_test()
{
	exit_handler();
}

uint64_t passes_for_test()
{
	return state().passes.load(std::memory_order_relaxed);
}

void refuse_staging_for_test(bool refuse)
{
	refuse_staging.store(refuse);
}

void fail_next_query_for_test()
{
	fail_next_query.store(true);
}

void fail_next_header_for_test()
{
	fail_next_header.store(true);
}

uint64_t launches_for_test()
{
	return launches.load(std::memory_order_relaxed);
}
} // namespace bpftime_gpu_maps::recstream
