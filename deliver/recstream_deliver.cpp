#include "recstream_deliver.hpp"
#include "host_calls.hpp"
#include "gpu_maps_host.h"
#include "gpu_maps_log.hpp"
#include "recstream_ptx.h"
#include "recwait_ptx.h"
#include <cstdio>
#include <ctime>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace bpftime_recstream;

namespace bpftime_gpu_maps::recstream
{
namespace
{
using namespace bpftime_recstream;

using namespace bpftime_gpu_maps::detail; // the host calls (step X4: shared)

constexpr uint64_t MS = 1000000ull;

// Plan step P1: an opt-in per-pass trace (BPFTIME_GPU_REC_TRACE=<file>,
// written at exit). One entry per launched pass: the previous pass's
// counts and the due time (and the term that set it) that started this one.
struct trace_ent {
	uint64_t t, pass, flags, took, enq, used, reserve, work, cpu, due, why,
		syncs, dfull, dclosed;
};
std::vector<trace_ent> *trace_buf = nullptr;
bool trace_on()
{
	static const bool on = [] {
		const char *v = getenv("BPFTIME_GPU_REC_TRACE");
		if (v && *v) {
			trace_buf = new std::vector<trace_ent>();
			trace_buf->reserve(1 << 18);
			return true;
		}
		return false;
	}();
	return on;
}
uint64_t thread_cpu_ns()
{
	struct timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

// Trace-only test hook: BPFTIME_GPU_REC_TRACE_KICK=<pass>:<ms> spins the
// delivering thread for <ms> of CPU in that pass's consume (trace on only).
void trace_kick(uint64_t pass)
{
	static uint64_t kp = 0, kms = 0;
	static const bool init = [] {
		const char *v = getenv("BPFTIME_GPU_REC_TRACE_KICK");
		if (v && *v)
			sscanf(v, "%lu:%lu", &kp, &kms);
		return true;
	}();
	(void)init;
	if (kms == 0 || pass != kp)
		return;
	const uint64_t end = thread_cpu_ns() + kms * 1000000ull;
	while (thread_cpu_ns() < end) {
	}
}

uint64_t now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
		.count();
}

uint64_t env_ms(const char *name, uint64_t dflt)
{
	const char *v = getenv(name);
	if (!v || !*v)
		return dflt;
	const uint64_t x = strtoull(v, nullptr, 10);
	return x ? x : dflt;
}

// One map's block in this process, and its delivery.
// Wait-when-full mode (gpu_recwait_layout.h): the overflow channel of a map
// this process owns, and its drainer thread.
struct wait_t {
	CUdeviceptr ctl = 0;
	uint8_t *bell = nullptr, *data = nullptr; // pinned, device-mapped
	uint64_t round = 0, slot = 0, wait_ns = 0, s = 0;
	CUstream st = nullptr; // the flush kernel
	CUstream cst = nullptr; // the counters' copies
	uint64_t oprod = 0, round_no = 0, beat = 0;
	uint64_t *ctr = nullptr; // pinned: the counters' copy at exit
	std::thread th;
	std::atomic<bool> stop{ false }, running{ false };
};

struct reg {
	area_view *map = nullptr;
	wait_t *wait = nullptr;
	uint64_t generation = 0;
	CUdeviceptr block = 0; // 0: refused
	bool has_buffers = false;
	uint64_t e = 0, s = 0, qe = 0;
	uint8_t *staging = nullptr; // pinned; device pointer == this
	CUstream stream = nullptr;
	// the pass
	uint64_t pass = 0;
	bool in_flight = false;
	bool scanned = false;
	uint64_t syncs_before = 0;
	uint64_t launched_ns = 0;
	// the agent's own counts
	uint64_t prod = 0; // the queue position this owner writes next
	uint64_t copied = 0; // tags taken over, all passes
	uint64_t reserve = 0; // slots of RETIRED buffers not taken yet
	uint64_t prev_reserved = 0, prev_over = 0, prev_closed = 0;
	uint64_t prev_rows[NUM_CTR_ROWS] = {};
	uint64_t prev_faults = 0;
	uint64_t last_epoch = 0;
	uint64_t last_left = 0; // the COUNT the last pass left open
	bool last_changed = false; // the last pass saw a count change
	// the schedule
	uint64_t last_pass_ns = 0, last_moved_ns = 0, last_change_ns = 0;
	uint64_t work_ns = 0; // the last pass's CPU time on the delivering thread
	// the last pass's records and the time they came in (the fill bound)
	uint64_t rate_took = 0, rate_span_ns = 0;
	uint64_t prev_launched_ns = 0; // the pass before's switch launch
	uint64_t covered_syncs = 0;
	uint64_t rescan_gap_ns = 2 * MS, next_rescan_ns = 0;
	bool failed = false;
	uint64_t passes = 0, records = 0;
	// plan step P1 (trace only)
	uint64_t tr_cpu0 = 0, tr_took = 0, tr_enq = 0, tr_cpu = 0, tr_dfull = 0,
		 tr_dclosed = 0, tr_due = 0, tr_why = 0;
};

struct state_t {
	std::mutex reg_mutex; // the list and the cache
	std::timed_mutex run_mutex; // passes (the thread, the exit)
	std::vector<reg *> regs; // never freed (the exit may outlive them)
	pid_t owner = 0;
	CUcontext ctx = nullptr;
	CUmodule module = nullptr;
	CUfunction f_switch = nullptr, f_scan = nullptr;
	bool module_broken = false;
	CUmodule wmodule = nullptr; // the overflow's flush kernel
	CUfunction f_flush = nullptr;
	bool wmodule_broken = false;
	std::thread thread;
	std::mutex wake_mutex;
	std::condition_variable wake;
	std::atomic<bool> stop{ false };
	std::atomic<bool> sync_pending{ false };
	std::atomic<bool> running{ false };
	bool exit_done = false;
	std::atomic<uint64_t> passes{ 0 };
	uint64_t period_ns = 5 * MS, busy_ns = 20 * MS, idle_ns = 200 * MS;
};

state_t &state()
{
	// never destroyed: the exit handler and the thread may outlive
	// static destructors
	static auto *s = new state_t();
	return *s;
}

std::atomic<bool> refuse_staging{ false };
std::atomic<bool> fail_next_query{ false };
std::atomic<bool> fail_next_header{ false };
std::atomic<uint64_t> launches{ 0 };

bool owned_here()
{
	auto &s = state();
	return s.owner != 0 && s.owner == getpid();
}

struct context_scope {
	CUcontext prev = nullptr;
	CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
	explicit context_scope(CUcontext ctx)
	{
		cuCtxGetCurrent(&prev);
		cuCtxSetCurrent(ctx);
		// this thread's calls must not invalidate another thread's
		// global-mode capture
		cuThreadExchangeStreamCaptureMode(&mode);
	}
	~context_scope()
	{
		cuThreadExchangeStreamCaptureMode(&mode);
		cuCtxSetCurrent(prev);
	}
};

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

uint64_t used(reg &r)
{
	return r.prod - r.map->consumer_position();
}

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
		return false; // no further pass (STAGE1 section 4)
	const uint64_t t0 = now_ns();
	const uint64_t c0 = thread_cpu_ns();
	if (trace_on() && trace_buf->size() < trace_buf->capacity()) {
		trace_buf->push_back(trace_ent{
			t0, r.pass + 1, flags, r.tr_took, r.tr_enq, used(r), r.reserve,
			r.work_ns, r.tr_cpu, r.tr_due, r.tr_why,
			host_app_sync_count(), r.tr_dfull, r.tr_dclosed });
		r.tr_cpu0 = thread_cpu_ns();
	}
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

// The consume step of a pass whose stream query succeeded. exit_keep:
// entries kept for the older pending buffer's records (row X at exit);
// exiting: records without room are counted, not a violation. Returns
// the records taken.
uint64_t consume(reg &r, bool exiting, uint64_t exit_keep)
{
	const uint64_t c0 = thread_cpu_ns();
	if (trace_on())
		trace_kick(r.pass);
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
	uint64_t took = 0, enq = 0, no_room = 0, exit_drops = 0;
	if (r.scanned && kind != JOB_NONE &&
	    (uint64_t)(m->entry_at(1) - m->entry_at(0)) == slot_bytes(r.s) &&
	    r.qe > 1) {
		// B1: runs of slots, one copy each (enqueue_slots)
		const uint64_t nj = H(r, jb ? SH_N1 : SH_N0);
		const uint64_t ep = H(r, SH_JOB_EP);
		const uint64_t cons = m->consumer_position();
		const uint64_t u = r.prod - cons;
		const uint64_t room =
			r.qe > u + exit_keep ? r.qe - u - exit_keep : 0;
		const enqueue_counts c = enqueue_slots(
			(const uint8_t *)(r.staging + staging_tag_offset(r.s, 0)),
			nj < r.e ? nj : r.e, r.s, ep, kind == JOB_RESCAN,
			m->entry_at(0), r.qe, r.prod, room);
		took = c.took;
		enq = c.enq;
		(exiting ? exit_drops : no_room) += c.no_room;
		r.prod += c.enq;
	} else if (r.scanned && kind != JOB_NONE) {
		const uint64_t nj = H(r, jb ? SH_N1 : SH_N0);
		const uint64_t ep = H(r, SH_JOB_EP);
		const uint64_t cons = m->consumer_position();
		for (uint64_t i = 0; i < nj && i < r.e; i++) {
			const uint64_t tag = __atomic_load_n(
				(const uint64_t *)(r.staging +
						   staging_tag_offset(r.s, i)),
				__ATOMIC_RELAXED);
			if (tag == 0)
				continue;
			took++;
			const uint64_t u = r.prod - cons;
			const uint64_t room =
				r.qe > u + exit_keep ? r.qe - u - exit_keep : 0;
			if (room == 0) {
				(exiting ? exit_drops : no_room)++;
				continue;
			}
			m->write_entry(r.prod,
				       make_entry_header(ep, kind == JOB_RESCAN,
							 commit_words(tag), i),
				       r.staging + staging_payload_offset(r.s, i),
				       commit_words(tag));
			r.prod++;
			enq++;
		}
	}
	r.copied += took;
	if (enq)
		m->publish_entries(r.prod);
	// what stays on the device: RETIRED buffers' slots not taken
	uint64_t done_after[2] = { H(r, SH_DONE0), H(r, SH_DONE1) };
	if (r.scanned && kind != JOB_NONE)
		done_after[jb] += took;
	const uint64_t n_[2] = { H(r, SH_N0), H(r, SH_N1) };
	const uint64_t old_reserve = r.reserve;
	r.reserve = 0;
	for (uint32_t b = 0; b < 2; b++)
		if (info_state(info, b) == BS_RETIRED)
			r.reserve += n_[b] - done_after[b];
	// the device's cumulative counts, by differences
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
	uint64_t d_rows[NUM_CTR_ROWS];
	bool changed = false;
	for (uint32_t w = 0; w < NUM_CTR_ROWS; w++) {
		d_rows[w] = rows[w] - r.prev_rows[w];
		r.prev_rows[w] = rows[w];
		changed |= d_rows[w] != 0;
	}
	const uint64_t d_res = reserved - r.prev_reserved,
		       d_over = over - r.prev_over,
		       d_closed = closed - r.prev_closed,
		       d_faults = faults - r.prev_faults;
	const uint64_t left = H(r, SH_LEFT);
	changed |= d_res || d_over || d_closed || left != r.last_left;
	r.last_left = left;
	r.prev_reserved = reserved;
	r.prev_over = over;
	r.prev_closed = closed;
	r.prev_faults = faults;
	if (r.has_buffers) {
		m->status_add(SW_RESERVED, d_res);
		m->status_add(SW_DROP_FULL, d_over + d_rows[CTR_FULL]);
		m->status_add(SW_DROP_CLOSED, d_closed + d_rows[CTR_CLOSED]);
		m->status_add(SW_DROP_SIZE, d_rows[CTR_SIZE]);
		m->status_add(SW_DROP_ALIGN, d_rows[CTR_ALIGN]);
		m->status_add(SW_DROP_UNROUTED, d_rows[CTR_UNROUTED]);
		m->status_add(SW_DROP_NORING, d_rows[CTR_NORING]);
		m->status_add(SW_FAULTS, d_faults);
		m->status_add(SW_ENQUEUED, enq);
		m->status_add(SW_DROP_NO_ROOM, no_room);
		m->status_add(SW_DROP_EXIT_QUEUE_FULL, exit_drops);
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
		// a process without buffers: its counter rows, map level
		m->status_add(SW_DROP_NORING, d_rows[CTR_NORING]);
		m->status_add(SW_NORING_SIZE, d_rows[CTR_SIZE]);
		m->status_add(SW_NORING_ALIGN, d_rows[CTR_ALIGN]);
		m->status_add(SW_NORING_UNROUTED, d_rows[CTR_UNROUTED]);
		r.covered_syncs = r.syncs_before;
	}
	// DELIVERIES is the owner's count of passes
	if (r.has_buffers)
		m->publish_status();
	if (enq)
		host_wake_consumers();
	// the schedule
	const uint64_t now = now_ns();
	// the pass's records came in between the two switch launches
	if (r.prev_launched_ns > 0 && r.launched_ns > r.prev_launched_ns) {
		r.rate_took = took;
		r.rate_span_ns = r.launched_ns - r.prev_launched_ns;
	}
	r.last_pass_ns = now;
	if (took)
		r.last_moved_ns = now;
	if (changed)
		r.last_change_ns = now;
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
	r.passes++;
	r.records += enq;
	state().passes.fetch_add(1, std::memory_order_relaxed);
	r.work_ns += thread_cpu_ns() - c0;
	if (trace_on()) {
		r.tr_took = took;
		r.tr_enq = enq;
		r.tr_cpu = thread_cpu_ns() - r.tr_cpu0;
		r.tr_dfull = d_over + d_rows[CTR_FULL];
		r.tr_dclosed = d_closed + d_rows[CTR_CLOSED];
	}
	return took;
}

// When r's next pass is due.
uint64_t due_ns(state_t &s, reg &r, uint64_t syncs)
{
	// the guard: no pass sooner than 4 x the last pass's CPU work (a fifth
	// of a core), but never later than when, at the rate the last pass saw,
	// half of E would be waiting since its switch launch (records before CPU: a pass past that
	// point grows the next pass's work and the guard with it)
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
	if (trace_on()) {
		// 1 the cadence, 2 the record timer, 3 a rescan, 4 a sync, 5 the
		// guard, 6 the guard cut by the fill bound (the latest term that decided)
		uint64_t why = 1;
		const uint64_t base = r.last_pass_ns + (r.last_changed ? s.busy_ns : s.idle_ns);
		if (due < base)
			why = due == r.next_rescan_ns ? 3 : 2;
		if (syncs > r.syncs_before && due == r.last_pass_ns + s.period_ns)
			why = 4;
		if (guard > due)
			why = guard < guard_cpu ? 6 : 5;
		r.tr_due = std::max(due, guard);
		r.tr_why = why;
	}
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
				std::vector<reg *> regs;
				{
					std::lock_guard<std::mutex> l(
						s.reg_mutex);
					regs = s.regs;
				}
				s.sync_pending.store(false,
						     std::memory_order_release);
				const uint64_t syncs =
					host_app_sync_count();
				for (reg *r : regs) {
					if (r->failed || r->block == 0)
						continue;
					const uint64_t now = now_ns();
					if (r->in_flight) {
						const CUresult q = query(*r);
						if (q == CUDA_ERROR_NOT_READY) {
							next = std::min(
								next,
								now + 50000);
							continue;
						}
						if (q != CUDA_SUCCESS) {
							fail(*r,
							     RD_FAILED_QUERY);
							continue;
						}
						consume(*r, false, 0);
						if (r->failed)
							continue;
					}
					const uint64_t due =
						due_ns(s, *r, syncs);
					if (due <= now_ns()) {
						if (launch(s, *r,
							   flags_for(*r,
								     now_ns())))
							next = std::min(
								next,
								now_ns() +
									50000);
					} else {
						next = std::min(next, due);
					}
				}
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

// ------------------------------------------- wait-when-full mode
using namespace gpu_maps_recwait;

CUresult make_device(CUdeviceptr *out, uint64_t n, CUstream st,
		     const std::vector<std::pair<uint64_t, uint64_t>> &words);

uint64_t *bell_word(wait_t &w, uint64_t off)
{
	return (uint64_t *)(w.bell + off);
}

bool load_wait_module(state_t &s)
{
	if (s.f_flush)
		return true;
	if (s.wmodule_broken)
		return false;
	const char *fault = getenv("GPU_MAPS_RECWAIT_TEST_FAULT");
	CUresult r = cuModuleLoadData(&s.wmodule,
				      fault && *fault == '1' ?
					      RECWAIT_MODULE_PTX_FAULT1 :
					      RECWAIT_MODULE_PTX);
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.f_flush, s.wmodule,
					"gpu_maps_recwait_flush");
	if (r != CUDA_SUCCESS) {
		GPU_MAPS_ERROR("GPU record stream: the overflow module does not load ({})",
			       (int)r);
		s.wmodule_broken = true;
		s.f_flush = nullptr;
		return false;
	}
	return true;
}

bool wait_debug()
{
	static const bool on = getenv("GPU_MAPS_RECWAIT_DEBUG") != nullptr;
	return on;
}

// The device counters into the overflow status words, at exit only (the
// drainer makes no CUDA call: see wait_loop).
void refresh_counters(reg &r)
{
	wait_t &w = *r.wait;
	CUresult rc = cuMemcpyDtoHAsync(w.ctr, w.ctl + C_CTR, NUM_DC * 8, w.cst);
	if (rc == CUDA_SUCCESS) {
		own_sync_scope a;
		rc = cuStreamSynchronize(w.cst);
	}
	if (rc != CUDA_SUCCESS)
		return;
	const uint64_t *c = w.ctr;
	r.map->os_store(OS_FROM_HINT, c[DC_FROM_HINT]);
	r.map->os_store(OS_FROM_EMIT, c[DC_FROM_EMIT]);
	r.map->os_store(OS_WRITTEN, c[DC_WRITTEN]);
	r.map->os_store(OS_DROP_GONE, c[DC_DROP_GONE]);
	r.map->os_store(OS_WAITS, c[DC_WAITS]);
	r.map->os_store(OS_RINGS, c[DC_RINGS]);
	r.map->os_store(OS_FLUSHES, c[DC_FLUSHES]);
	r.map->os_store(OS_TIMEOUTS, c[DC_TIMEOUTS]);
}

void set_gone(reg &r)
{
	__atomic_store_n(bell_word(*r.wait, B_GONE), 1, __ATOMIC_RELEASE);
	r.map->os_store(OS_GONE, 1);
}

// A rung round of n bytes into the overflow queue, then the doorbell
// cleared. Waits for the consumer's room (the backpressure this mode is
// for); no progress for the wait bound: GONE, the rest of the round counted.
void drain_round(reg &r, uint64_t n_bytes)
{
	wait_t &w = *r.wait;
	area_view &m = *r.map;
	const uint64_t n = n_bytes / w.slot, oqe = m.overflow_entries();
	uint64_t copied = 0, dropped = 0;
	uint64_t last_cons = __atomic_load_n(m.overflow_word(OH_CONS_POS),
					     __ATOMIC_ACQUIRE);
	// the consumer's progress on either queue (a consumer busy with the
	// main queue is not gone)
	uint64_t last_main = m.consumer_position();
	auto publish = [&] {
		__atomic_store_n(m.overflow_word(OH_PROD_POS), w.oprod,
				 __ATOMIC_RELEASE);
		__atomic_store_n(bell_word(w, B_BEAT), ++w.beat,
				 __ATOMIC_RELEASE);
		host_wake_consumers();
	};
	for (uint64_t i = 0; i < n; i++) {
		if (w.oprod - last_cons >= oqe) {
			publish();
			const uint64_t t0 = now_ns();
			uint64_t since = t0;
			for (;;) {
				const uint64_t cons = __atomic_load_n(
					m.overflow_word(OH_CONS_POS),
					__ATOMIC_ACQUIRE);
				const uint64_t main_cons = m.consumer_position();
				const uint64_t t = now_ns();
				if (cons != last_cons || main_cons != last_main) {
					last_cons = cons;
					last_main = main_cons;
					since = t;
					__atomic_store_n(bell_word(w, B_BEAT),
							 ++w.beat,
							 __ATOMIC_RELEASE);
				}
				if (w.oprod - last_cons < oqe)
					break;
				if (t - since > w.wait_ns ||
				    __atomic_load_n(bell_word(w, B_GONE),
						    __ATOMIC_ACQUIRE) != 0) {
					set_gone(r);
					dropped = n - i;
					break;
				}
				usleep(50);
			}
			m.os_max(OS_WAIT_NS_MAX, now_ns() - t0);
			if (dropped)
				break;
		}
		const uint8_t *sl = w.data + i * w.slot;
		uint64_t words;
		std::memcpy(&words, sl, 8);
		if (words == 0 || words * 8 > w.s)
			words = w.s / 8; // never: the writer stores 1..S/8
		uint8_t *ent = m.overflow_entry_at(w.oprod);
		const uint64_t h = make_entry_header(w.round_no, false, words, i);
		std::memcpy(ent, &h, 8);
		std::memcpy(ent + 8, sl + 8, words * 8);
		if (words * 8 < w.s)
			std::memset(ent + 8 + words * 8, 0, w.s - words * 8);
		w.oprod++;
		copied++;
		if (copied % 4096 == 0)
			publish();
	}
	publish();
	m.os_add(OS_ENQUEUED, copied);
	m.os_add(OS_HOST_DROP_GONE, dropped);
	m.os_add(OS_ROUNDS, 1);
	w.round_no++;
	__atomic_store_n(bell_word(w, B_DIRTY), 0, __ATOMIC_RELAXED);
	__atomic_store_n(bell_word(w, B_DOORBELL), 0, __ATOMIC_RELEASE);
}

bool launch_flush(state_t &s, reg &r)
{
	CUdeviceptr ctl = r.wait->ctl;
	void *a[] = { &ctl };
	const CUresult rc = host_own_launch(s.f_flush, 1, 1, 1, 32, 1, 1, 0,
					    r.wait->st, a, nullptr);
	if (rc == CUDA_SUCCESS)
		r.map->os_add(OS_FLUSH_LAUNCHES, 1);
	return rc == CUDA_SUCCESS;
}

// The drainer: rung rounds at once (spinning for a millisecond after one,
// then 200 us sleeps). It makes no CUDA call while it runs: under a host
// that intercepts CUDA calls (NVBit) another thread's call waited for the
// running kernel (a copy's issue 9.6 s, a launch 9.5 s), whose writers wait
// for this thread. Partial rounds are flushed from the application's
// thread after its synchronizes (on_sync_wait) and at exit.
void wait_loop(reg *rp)
{
	auto &s = state();
	reg &r = *rp;
	wait_t &w = *r.wait;
	w.running.store(true, std::memory_order_release);
	try {
		context_scope scope(s.ctx); // before the application runs
		own_sync_scope own_thread;
		uint64_t last_ring = now_ns();
		while (!w.stop.load(std::memory_order_acquire)) {
			const uint64_t d = __atomic_load_n(
				bell_word(w, B_DOORBELL), __ATOMIC_ACQUIRE);
			if (d != 0) {
				if (wait_debug())
					GPU_MAPS_INFO("recwait: ring {} bytes at {}", d, now_ns() / 1000);
				drain_round(r, d);
				last_ring = now_ns();
				continue;
			}
			if (now_ns() - last_ring < MS)
				std::this_thread::yield();
			else
				usleep(200);
		}
	} catch (...) {
		GPU_MAPS_ERROR("GPU record stream: the overflow drainer stopped");
	}
	if (wait_debug())
		GPU_MAPS_INFO("recwait: drainer ends at {} (stop {})", now_ns() / 1000,
			      w.stop.load());
	w.running.store(false, std::memory_order_release);
}

// A flush of a partial round, if a writer opened one and no flush runs.
bool maybe_flush(state_t &s, reg &r)
{
	wait_t &w = *r.wait;
	if (__atomic_load_n(bell_word(w, B_DIRTY), __ATOMIC_ACQUIRE) == 0)
		return false;
	uint64_t idle = 0;
	if (!__atomic_compare_exchange_n(bell_word(w, B_FLUSHING), &idle, 1, false,
					 __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
		return false;
	if (launch_flush(s, r)) {
		if (wait_debug())
			GPU_MAPS_INFO("recwait: flush launched at {}", now_ns() / 1000);
		return true;
	}
	__atomic_store_n(bell_word(w, B_FLUSHING), 0, __ATOMIC_RELEASE);
	return false;
}

// After each application synchronize, on the application's thread (the
// host's listener): a partial round's flush, launched and not waited for.
void on_sync_wait()
{
	auto &s = state();
	std::vector<reg *> regs;
	{
		std::lock_guard<std::mutex> l(s.reg_mutex);
		regs = s.regs;
	}
	for (reg *r : regs)
		if (r->wait && r->wait->running.load(std::memory_order_acquire))
			maybe_flush(s, *r);
}

// The overflow channel of a map this process owns (a context current).
bool setup_wait(state_t &s, reg &r)
{
	if (!load_wait_module(s))
		return false;
	auto *w = new wait_t();
	r.wait = w;
	w->s = r.s;
	w->slot = slot_bytes(r.s);
	w->round = r.map->wait_round();
	w->wait_ns = r.map->wait_ns();
	w->oprod = __atomic_load_n(r.map->overflow_word(OH_PROD_POS),
				   __ATOMIC_ACQUIRE);
	CUdeviceptr bell_d = 0, data_d = 0;
	CUresult rc = cuMemAllocHost((void **)&w->bell, BELL_BYTES);
	if (rc == CUDA_SUCCESS) {
		std::memset(w->bell, 0, BELL_BYTES);
		rc = cuMemHostGetDevicePointer(&bell_d, w->bell, 0);
	}
	if (rc == CUDA_SUCCESS)
		rc = cuMemAllocHost((void **)&w->ctr, NUM_DC * 8);
	if (rc == CUDA_SUCCESS)
		rc = cuMemAllocHost((void **)&w->data, w->round);
	if (rc == CUDA_SUCCESS) {
		std::memset(w->data, 0, w->round);
		rc = cuMemHostGetDevicePointer(&data_d, w->data, 0);
	}
	int least = 0, greatest = 0;
	if (rc == CUDA_SUCCESS)
		rc = cuCtxGetStreamPriorityRange(&least, &greatest);
	if (rc == CUDA_SUCCESS)
		rc = cuStreamCreateWithPriority(&w->st, CU_STREAM_NON_BLOCKING,
						greatest);
	if (rc == CUDA_SUCCESS)
		rc = cuStreamCreateWithPriority(&w->cst, CU_STREAM_NON_BLOCKING,
						greatest);
	if (rc == CUDA_SUCCESS)
		rc = make_device(&w->ctl, CTL_BYTES, w->st,
				 { { C_DATA, (uint64_t)data_d },
				   { C_BELL, (uint64_t)bell_d },
				   { C_ROUND, w->round },
				   { C_SLOT, w->slot },
				   { C_WAIT_NS, w->wait_ns } });
	if (rc != CUDA_SUCCESS) {
		GPU_MAPS_ERROR("GPU record stream: no overflow channel ({})", (int)rc);
		return false;
	}
	GPU_MAPS_INFO(
		"GPU record stream: wait-when-full mode, overflow rounds of {} bytes ({} records), wait bound {} ms",
		w->round, w->round / w->slot, w->wait_ns / MS);
	return true;
}

// At exit: a last flush (its round drained by the still running drainer),
// then GONE, the drainer stopped, the counters final.
void wait_exit(state_t &s, reg &r, uint64_t deadline_ns)
{
	wait_t &w = *r.wait;
	if (wait_debug())
		GPU_MAPS_INFO("recwait: exit: dirty {} flushing {} doorbell {}",
			      *bell_word(w, B_DIRTY), *bell_word(w, B_FLUSHING),
			      *bell_word(w, B_DOORBELL));
	// a flush already running, or one launched now: its end clears FLUSHING
	maybe_flush(s, r);
	while (__atomic_load_n(bell_word(w, B_FLUSHING), __ATOMIC_ACQUIRE) != 0 &&
	       now_ns() < deadline_ns && w.running.load())
		usleep(100);
	// a round rung just now: drained before the drainer stops
	while (__atomic_load_n(bell_word(w, B_DOORBELL), __ATOMIC_ACQUIRE) != 0 &&
	       now_ns() < deadline_ns && w.running.load())
		usleep(100);
	set_gone(r);
	w.stop.store(true, std::memory_order_release);
	for (int i = 0; i < 2000 && w.running.load(); i++)
		usleep(100);
	if (!w.running.load() && w.th.joinable())
		w.th.join();
	refresh_counters(r);
	// records written into a round GONE kept from being rung: neither
	// enqueued nor dropped by the host (every writer is done at exit)
	const uint64_t written = r.map->os_load(OS_WRITTEN),
		       handled = r.map->os_load(OS_ENQUEUED) +
				 r.map->os_load(OS_HOST_DROP_GONE);
	r.map->os_store(OS_LOST_UNRUNG, written > handled ? written - handled : 0);
	if (written > handled)
		GPU_MAPS_WARN("GPU record stream: {} overflow records written into a round that was never rung (counted as lost)",
			      written - handled);
	r.map->os_store(OS_EXIT_DONE, 1);
}

void exit_handler()
{
	auto &s = state();
	if (wait_debug())
		GPU_MAPS_INFO("recwait: exit handler at {}", now_ns() / 1000);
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
	std::vector<reg *> regs;
	{
		std::lock_guard<std::mutex> l(s.reg_mutex);
		regs = s.regs;
	}
	const uint64_t deadline =
		now_ns() + MS * env_ms("BPFTIME_GPU_REC_EXIT_MS", 1000);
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
	if (trace_on()) {
		if (FILE *f = fopen(getenv("BPFTIME_GPU_REC_TRACE"), "w")) {
			fprintf(f, "t pass flags took enq used reserve work cpu due why syncs dfull dclosed\n");
			for (const trace_ent &e : *trace_buf)
				fprintf(f, "%lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu\n",
					e.t, e.pass, e.flags, e.took, e.enq, e.used, e.reserve,
					e.work, e.cpu, e.due, e.why, e.syncs, e.dfull, e.dclosed);
			fclose(f);
		}
	}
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
	s.period_ns = MS * env_ms("BPFTIME_GPU_REC_PERIOD_MS", 5);
	s.busy_ns = MS * env_ms("BPFTIME_GPU_DELIVERY_BUSY_MS", 20);
	s.idle_ns = MS * env_ms("BPFTIME_GPU_DELIVERY_IDLE_MS", 200);
	gpu_maps_add_sync_listener(on_sync); // step X4: one host slot, fanned out
	host_at_exit(exit_handler);
	s.thread = std::thread(drain_loop);
}

// Zeroed device memory of n bytes with header words set (on stream, then
// waited for as the agent's own synchronization).
CUresult make_device(CUdeviceptr *out, uint64_t n, CUstream st,
		     const std::vector<std::pair<uint64_t, uint64_t>> &words)
{
	CUresult r = cuMemAlloc(out, n);
	if (r == CUDA_SUCCESS)
		r = cuMemsetD8Async(*out, 0, n, st);
	for (auto &w : words)
		if (r == CUDA_SUCCESS)
			r = cuMemcpyHtoDAsync(*out + w.first, &w.second, 8, st);
	if (r == CUDA_SUCCESS) {
		own_sync_scope a;
		r = cuStreamSynchronize(st);
	}
	if (r != CUDA_SUCCESS && *out) {
		cuMemFree(*out);
		*out = 0;
	}
	return r;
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

// blocks made in this process (never unmade): the pre-waits do nothing at 0
static std::atomic<uint64_t> blocks_made{ 0 };
static std::atomic<uint64_t> prewaits[3];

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
		// what can refuse the map is settled before the claim, so a
		// refused process never touches the owner's words: the
		// delivery's context (one per process: the reader module and
		// the streams live in it), the reader module, staging whose
		// host pointer is its device pointer (STAGE1 section 5)
		CUcontext cur = nullptr;
		if (cuCtxGetCurrent(&cur) != CUDA_SUCCESS || cur == nullptr)
			return refuse("no current context");
		{
			std::unique_lock<std::timed_mutex> run(s.run_mutex);
			if (s.ctx != nullptr && cur != s.ctx)
				return refuse("a context other than the delivery's");
			if (!load_module(s))
				return refuse("no reader module");
		}
		{
			uint8_t *probe = nullptr;
			CUdeviceptr dev = 0;
			const bool ok =
				cuMemAllocHost((void **)&probe, 4096) ==
					CUDA_SUCCESS &&
				cuMemHostGetDevicePointer(&dev, probe, 0) ==
					CUDA_SUCCESS &&
				dev == (CUdeviceptr)(uintptr_t)probe &&
				!refuse_staging.load();
			if (probe)
				cuMemFreeHost(probe);
			if (!ok)
				return refuse("staging pointers differ");
		}
		claimed = map->claim_producer(pid, &seed);
		r->has_buffers = claimed;
		int least = 0, greatest = 0;
		CUresult rc = cuCtxGetStreamPriorityRange(&least, &greatest);
		if (rc == CUDA_SUCCESS)
			rc = cuStreamCreateWithPriority(
				&r->stream, CU_STREAM_NON_BLOCKING, greatest);
		const uint64_t geometry = geometry_word(r->e, r->s);
		std::vector<std::pair<uint64_t, uint64_t>> words = {
			{ header_offset(HDR_MAGIC), MAGIC },
			{ header_offset(HDR_GEOMETRY), geometry },
			{ header_offset(HDR_LAYOUT_FP), RECSTREAM_LAYOUT_FP },
		};
		uint64_t bytes, stg_bytes;
		if (claimed) {
			bytes = device_bytes(r->e, r->s);
			stg_bytes = staging_bytes(r->e, r->s);
			// the epoch after the last clean exit's: buffer 0's
			// lap, and the count the first offer adds to
			words.push_back({ rs_offset(RS_EPOCH), seed });
			words.push_back({ rs_offset(rs_ep(0)), seed });
		} else {
			bytes = COUNTERS_ONLY_BYTES;
			stg_bytes = STG_SLOTS_OFF;
			words.push_back({ header_offset(HDR_COUNTERS_ONLY), 1 });
			words.push_back({ WORD_OFF, W_CLOSED_WORD });
			words.push_back({ rs_offset(RS_CLOSED), 1 });
		}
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
		bool first = false;
		{
			std::unique_lock<std::timed_mutex> run(s.run_mutex);
			r->prod = map->producer_position();
			r->last_epoch = seed;
			r->last_pass_ns = r->last_change_ns = now_ns();
			std::lock_guard<std::mutex> g(s.reg_mutex);
			first = s.owner == 0;
			if (first) {
				s.owner = getpid();
				s.ctx = cur;
			}
			s.regs.push_back(r);
		}
		blocks_made.fetch_add(1, std::memory_order_release);
		if (first)
			start_delivery(s);
		// the drainer after the registration: the delivery's context is set
		if (r->wait) {
			static std::once_flag listener;
			std::call_once(listener, [] { gpu_maps_add_sync_listener(on_sync_wait); });
			r->wait->th = std::thread(wait_loop, r);
		}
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

void prewait_stream(CUstream stream)
{
	if (blocks_made.load(std::memory_order_acquire) == 0)
		return;
	prewaits[0].fetch_add(1, std::memory_order_relaxed);
	(void)cuStreamSynchronize(stream);
}

void prewait_context()
{
	if (blocks_made.load(std::memory_order_acquire) == 0)
		return;
	prewaits[1].fetch_add(1, std::memory_order_relaxed);
	(void)cuCtxSynchronize();
}

void prewait_async_copy(const void *host_dst, CUstream stream)
{
	if (blocks_made.load(std::memory_order_acquire) == 0)
		return;
	// pinned or managed memory is known to the driver; only an asynchronous
	// copy into pageable memory blocks the host (and holds launches)
	unsigned int type = 0;
	if (cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
				  (CUdeviceptr)host_dst) == CUDA_SUCCESS)
		return;
	prewaits[2].fetch_add(1, std::memory_order_relaxed);
	(void)cuStreamSynchronize(stream);
}

void prewait_counts(uint64_t out[3])
{
	for (int i = 0; i < 3; i++)
		out[i] = prewaits[i].load(std::memory_order_relaxed);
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
