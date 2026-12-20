// The delivery of the snapshot maps (model_deliver.hpp): the sum array, the
// per-thread array and the device hash map. One thread and one stream; a
// map is delivered when its schedule makes it due, by a snapshot kernel
// (model_snapshot_ptx.h) into pinned staging, then copied into the host's
// values.
#include "model_deliver.hpp"
#include "model_snapshot_ptx.h"
#include "deliver_common.hpp"
#include "gpu_devhash_layout.h"
#include "gpu_maps_log.hpp"
#include <algorithm>
#include <signal.h>
#include <time.h>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace bpftime_gpu_maps::model
{
using namespace bpftime_gpu_maps::detail;

namespace
{
// ------------------------------------------- the hash map's kernels

// The count read: one thread, ld.acquire.gpu of the block's reservation
// count into out.
CUresult launch_hash_count(CUfunction fn, CUstream stream, uint64_t block,
			   uint64_t out)
{
	uint64_t word = block + bpftime_devhash::ctl_offset(
					bpftime_devhash::CTL_COUNT);
	void *args[] = { &word, &out };
	return host_own_launch(
		fn, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr);
}

// The rows read of a delivery that skips the directory: rows 0 .. n - 1
// summed as the snapshot sums them, then the counters and the count, n + 8
// words into out.
CUresult launch_hash_rows(CUfunction fn, CUstream stream, uint64_t block,
			  uint64_t max_entries, uint64_t shards, uint64_t n,
			  uint64_t out)
{
	const bpftime_devhash::layout l =
		bpftime_devhash::layout_for(max_entries, shards);
	uint64_t r = l.r, rows = l.rows, single = l.single,
		 counters = l.counters,
		 count = bpftime_devhash::ctl_offset(bpftime_devhash::CTL_COUNT);
	void *args[] = { &block, &out,	  &n,	     &r,    &shards,
			 &rows,	 &single, &counters, &count };
	const uint64_t items = n + bpftime_devhash::NUM_COUNTERS + 1;
	const unsigned blocks =
		(unsigned)std::min<uint64_t>((items + 255) / 256, 1024);
	return host_own_launch(
		fn, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

// One launch of the hash snapshot over a block (generic address) into a
// staging buffer (a device-visible address).
CUresult launch_hash_snapshot(CUfunction fn, CUstream stream, uint64_t block,
			      uint64_t max_entries, uint64_t shards,
			      uint64_t staging)
{
	const bpftime_devhash::layout l =
		bpftime_devhash::layout_for(max_entries, shards);
	uint64_t slots = l.slots, r = l.r, dir = l.dir, rows = l.rows,
		 single = l.single, counters = l.counters,
		 count = bpftime_devhash::ctl_offset(bpftime_devhash::CTL_COUNT);
	void *args[] = { &block,  &staging, &slots,	&max_entries,
			 &r,	  &shards,  &dir,	&rows,
			 &single, &counters, &count };
	const uint64_t items = slots + bpftime_devhash::NUM_COUNTERS + 1;
	const unsigned blocks =
		(unsigned)std::min<uint64_t>((items + 255) / 256, 1024);
	return host_own_launch(
		fn, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

// ------------------------------------------- the registrations

// drain: the delivery thread; at_sync: in the application's thread, inside
// its synchronize call (BPFTIME_GPU_DELIVERY_AT_SYNC=1), every map whose
// last delivery does not cover the application's latest synchronization;
// exit: the exit handler, every map
enum class delivery_kind { drain, at_sync, exit };

// A map's delivery schedule: every busy_ns while its values change, else
// idle_ns; an application synchronization not yet covered makes it due
// sync_gap_ns after its last delivery.
struct schedule {
	uint64_t busy_ns = 0, idle_ns = 0, next_due_ns = 0, last_ns = 0;
	uint64_t sync_gap_ns = 0;
	uint64_t covered_syncs = 0;
	uint64_t deliveries = 0, ns_total = 0, ns_max = 0;

	// the periods in ms; the first delivery busy_ns from now
	void start(uint64_t busy_ms, uint64_t idle_ms, uint64_t sync_gap_ms)
	{
		busy_ns = MS * busy_ms;
		idle_ns = MS * idle_ms;
		sync_gap_ns = MS * sync_gap_ms;
		next_due_ns = now_ns() + busy_ns;
		last_ns = now_ns();
	}
	// when the map is due, with syncs the application's synchronizations
	uint64_t due(delivery_kind kind, uint64_t syncs) const
	{
		uint64_t due = next_due_ns;
		if (syncs != covered_syncs)
			due = std::min(due, kind == delivery_kind::at_sync ?
						    0 :
						    last_ns + sync_gap_ns);
		if (kind == delivery_kind::at_sync && syncs == covered_syncs)
			due = UINT64_MAX;
		return due;
	}
	// a delivery from t0 to t1 that covered syncs
	void record(uint64_t t0, uint64_t t1, uint64_t syncs, bool changed)
	{
		last_ns = t1;
		covered_syncs = syncs;
		next_due_ns = t1 + (changed ? busy_ns : idle_ns);
		deliveries++;
		ns_total += t1 - t0;
		ns_max = std::max(ns_max, t1 - t0);
	}
};

struct registered_map {
	array_view *map;
	CUdeviceptr device;
	uint64_t entries, shards, words_per_entry;
	uint64_t *staging = nullptr; // pinned host memory, snapshot output
	CUdeviceptr staging_device = 0;
	schedule sched;
};

// A device hash map: its block, its shards, pinned staging for the hash
// snapshot, and the companion's value words (null: none bound).
struct registered_hash {
	hash_target *map;
	CUdeviceptr block;
	uint64_t max_entries, shards;
	uint8_t *staging = nullptr;
	CUdeviceptr staging_device = 0;
	uint64_t staging_bytes = 0;
	uint64_t *companion = nullptr;
	bool dropped = false; // the claim was lost: no more deliveries
	schedule sched;
	uint64_t last_sum = 0;
	// The last full delivery left no claiming slot in the mirror
	// (full_known): the count read before its directory read, the live
	// (slot, row) pairs of the mirror then. A delivery that finds the
	// count unchanged reads only those rows (skipped: how many did).
	bool full_known = false;
	uint64_t full_count = 0;
	std::shared_ptr<const std::vector<std::pair<uint64_t, uint64_t>>>
		live_rows;
	uint64_t skipped = 0;
};

struct delivery_state {
	std::mutex reg_mutex; // the list
	std::timed_mutex run_mutex; // one delivery at a time
	std::vector<registered_map> maps;
	std::vector<registered_hash> hashes;
	pid_t owner = 0; // the process that registered (fork children skip)
	CUcontext ctx = nullptr;
	CUmodule module = nullptr;
	CUfunction fn = nullptr;
	CUstream stream = nullptr;
	bool broken = false;
	// the hash snapshot: a module of its own, its own warm-up and broken
	// flag, so a failure there leaves the arrays' deliveries alone
	CUmodule hash_module = nullptr;
	CUfunction hash_fn = nullptr;
	CUfunction hash_count_fn = nullptr;
	CUfunction hash_rows_fn = nullptr;
	bool hash_broken = false;
	std::thread thread;
	std::mutex wake_mutex;
	std::condition_variable wake;
	std::atomic<bool> stop{ false };
	std::atomic<bool> sync_pending{ false };
	std::atomic<bool> drain_running{ false };
	bool final_done = false;
	uint64_t deliveries = 0;
	uint64_t snapshot_ns_total = 0;
	uint64_t setup_ns = 0;
	uint64_t wait_timeouts = 0;
};

delivery_state &state()
{
	// never destroyed: the exit handler and the thread may outlive
	// static destructors
	static auto *s = new delivery_state();
	return *s;
}

bool owned_here()
{
	return is_this_process(state().owner);
}

// Tests: fail the hash module's load, fail a hash map's registration; the
// control for the count read: the count recorded at a full delivery read
// after its directory read.
std::atomic<bool> fail_hash_module_for_test{ false };
std::atomic<bool> count_after_snapshot_for_test{ false };
std::atomic<bool> fail_hash_registration_for_test{ false };

// nothing left to deliver: every kind broken or without maps
bool nothing_to_deliver(delivery_state &s)
{
	std::lock_guard<std::mutex> g(s.reg_mutex);
	return (s.broken || s.maps.empty()) &&
	       (s.hash_broken || s.hashes.empty());
}

// ------------------------------------------- set-up

// Waits for the delivery stream without blocking in the driver: polls
// cuStreamQuery (a successful query behaves as the synchronize, PTX ISA
// 8.9.4), gives up at the deadline or when told to stop.
CUresult wait_stream(delivery_state &s, uint64_t deadline_ns, bool stoppable)
{
	for (;;) {
		CUresult r = cuStreamQuery(s.stream);
		if (r != CUDA_ERROR_NOT_READY)
			return r;
		if ((stoppable && s.stop.load(std::memory_order_acquire)) ||
		    now_ns() > deadline_ns) {
			s.wait_timeouts++;
			return CUDA_ERROR_NOT_READY;
		}
		struct timespec ts = { 0, 50000 };
		nanosleep(&ts, nullptr);
	}
}

// The end of a module's set-up: on a failure the error logged and the kind
// broken, except when the warm-up only ran late (then its function is kept
// and the set-up counts as done).
bool setup_result(CUresult r, const char *what, bool &broken, CUfunction &fn)
{
	if (r == CUDA_SUCCESS)
		return true;
	GPU_MAPS_ERROR("GPU map delivery: cannot set up {}({})", what, (int)r);
	if (r != CUDA_ERROR_NOT_READY)
		broken = true;
	fn = r == CUDA_ERROR_NOT_READY ? fn : nullptr;
	return false;
}

// The arrays' snapshot module and the stream (with run_mutex held, the
// context current and relaxed capture mode).
bool prepare_locked(delivery_state &s, uint64_t deadline_ns, bool stoppable)
{
	if (s.broken)
		return false;
	if (s.fn)
		return true;
	CUresult r = cuModuleLoadData(&s.module, snapshot_ptx);
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.fn, s.module,
					"bpftime_model_snapshot");
	if (r == CUDA_SUCCESS && !s.stream)
		r = cuStreamCreate(&s.stream, CU_STREAM_NON_BLOCKING);
	if (r == CUDA_SUCCESS) {
		// the first launch compiles the PTX (lazy loading): here, so
		// that it counts as set-up
		CUdeviceptr none = 0;
		uint64_t zero = 0, one = 1;
		void *args[] = { &none, &none, &zero, &one, &one };
		r = host_own_launch(
			s.fn, 1, 1, 1, 32, 1, 1, 0, s.stream, args, nullptr);
		if (r == CUDA_SUCCESS)
			r = wait_stream(s, deadline_ns, stoppable);
	}
	return setup_result(r, "", s.broken, s.fn);
}

// The hash maps' module and the stream (with run_mutex held, the context
// current and relaxed capture mode).
bool prepare_hash_locked(delivery_state &s, uint64_t deadline_ns,
			 bool stoppable)
{
	if (s.hash_broken)
		return false;
	if (s.hash_fn)
		return true;
	CUresult r = fail_hash_module_for_test.load() ?
			     CUDA_ERROR_INVALID_IMAGE :
			     cuModuleLoadData(&s.hash_module, hash_snapshot_ptx);
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.hash_fn, s.hash_module,
					"bpftime_model_hash_snapshot");
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.hash_count_fn, s.hash_module,
					"bpftime_model_hash_count");
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&s.hash_rows_fn, s.hash_module,
					"bpftime_model_hash_rows");
	if (r == CUDA_SUCCESS && !s.stream)
		r = cuStreamCreate(&s.stream, CU_STREAM_NON_BLOCKING);
	// the first launch compiles the PTX (lazy loading): on a small block
	// of its own, so that it counts as set-up
	CUdeviceptr wb = 0, ws = 0;
	if (r == CUDA_SUCCESS) {
		const bpftime_devhash::layout l =
			bpftime_devhash::layout_for(1, 32);
		r = cuMemAlloc(&wb, l.total);
		if (r == CUDA_SUCCESS)
			r = cuMemsetD8Async(wb, 0, l.total, s.stream);
		if (r == CUDA_SUCCESS)
			r = cuMemAlloc(&ws,
				       bpftime_devhash::staging_for(1).total);
		if (r == CUDA_SUCCESS)
			r = launch_hash_snapshot(s.hash_fn, s.stream, wb, 1, 32,
						 ws);
		if (r == CUDA_SUCCESS)
			r = wait_stream(s, deadline_ns, stoppable);
	}
	if (r != CUDA_ERROR_NOT_READY) {
		if (wb)
			cuMemFree(wb);
		if (ws)
			cuMemFree(ws);
	}
	return setup_result(r, "the hash snapshot ", s.hash_broken, s.hash_fn);
}

// ------------------------------------------- one delivery

// One delivery over the maps (deliver_locked): what every map's step needs,
// and the time the next map is due.
struct delivery_pass {
	delivery_state &s;
	delivery_kind kind;
	uint64_t deadline_ns;
	uint64_t t0; // the delivery's start
	uint64_t syncs; // the application's synchronizations, read after t0
	int *delivered;
	uint64_t next_due = UINT64_MAX;
	uint64_t t_launch = 0, t_wait = 0, t_copy = 0; // the arrays'

	bool at_exit() const
	{
		return kind == delivery_kind::exit;
	}
	CUresult wait()
	{
		return wait_stream(s, deadline_ns, kind == delivery_kind::drain);
	}
	// false when the map is not due now (at exit every map is)
	bool due_now(const schedule &sched)
	{
		const uint64_t due = sched.due(kind, syncs);
		if (!at_exit() && due > t0) {
			next_due = std::min(next_due, due);
			return false;
		}
		return true;
	}
};

// done: delivered or not due; not_ready: stopped or late (the delivery
// ends, nothing more is delivered now); failed: this kind of map is broken
// (the other kind still goes)
enum class step { done, not_ready, failed };

// The snapshot of a sum array or per-thread array (m: a copy of the
// registration s.maps[mi]) into its host values.
step deliver_array(delivery_pass &p, size_t mi, registered_map &m)
{
	if (!p.due_now(m.sched))
		return step::done;
	const uint64_t m0 = now_ns();
	bool changed = false;
	uint64_t n = m.entries * m.words_per_entry;
	void *args[] = { &m.device, &m.staging_device, &n, &m.words_per_entry,
			 &m.shards };
	unsigned blocks = (unsigned)std::min<uint64_t>((n + 255) / 256, 1024);
	uint64_t a = now_ns();
	CUresult r = host_own_launch(p.s.fn, blocks, 1, 1, 256, 1, 1, 0,
				     p.s.stream, args, nullptr);
	uint64_t b = now_ns();
	if (r == CUDA_SUCCESS)
		r = p.wait();
	p.t_launch += b - a;
	p.t_wait += now_ns() - b;
	if (r == CUDA_ERROR_NOT_READY)
		return step::not_ready;
	if (r != CUDA_SUCCESS) {
		GPU_MAPS_ERROR("GPU map delivery: snapshot failed ({})", (int)r);
		p.s.broken = true;
		return step::failed;
	}
	uint64_t *dst = m.map->host_words();
	uint64_t c0 = now_ns();
	for (uint64_t i = 0; i < n; i++) {
		uint64_t v = m.staging[i];
		if (__atomic_load_n(&dst[i], __ATOMIC_RELAXED) != v) {
			__atomic_store_n(&dst[i], v, __ATOMIC_RELAXED);
			changed = true;
		}
	}
	p.t_copy += now_ns() - c0;
	auto *map = m.map;
	if (!p.at_exit())
		__atomic_store_n(map->status_word(GPU_MODEL_STATUS_SYNCS_COVERED),
				 p.syncs, __ATOMIC_RELAXED);
	if (p.at_exit())
		__atomic_store_n(map->status_word(GPU_MODEL_STATUS_EXIT_DELIVERY),
				 1, __ATOMIC_RELAXED);
	__atomic_fetch_add(map->status_word(GPU_MODEL_STATUS_DELIVERIES), 1,
			   __ATOMIC_RELEASE);
	if (p.delivered)
		(*p.delivered)++;
	const uint64_t m1 = now_ns();
	{
		std::lock_guard<std::mutex> g(p.s.reg_mutex);
		auto &sm = p.s.maps[mi];
		sm.sched.record(m0, m1, p.syncs, changed);
		p.next_due = std::min(p.next_due, sm.sched.next_due_ns);
	}
	return step::done;
}

// What a hash map's device reads gave (read_hash).
struct hash_read {
	uint64_t count = 0; // the count read first
	uint64_t recorded = 0; // the count recorded with a full delivery
	uint64_t n = 0; // the rows a skipped delivery read
	bool skip = false; // only the known rows read
	const uint64_t *rows_out = nullptr; // a skipped delivery's words
};

// The count is read first (an acquire, in a kernel of its own): a claim
// whose add it includes made its slot non-empty before, and the directory
// read (a later kernel of the stream) sees it. With the count unchanged
// since a full delivery that left no claiming slot, no key came live since:
// only the known rows are read. Otherwise the full snapshot.
CUresult read_hash(delivery_pass &p, registered_hash &h, hash_read &rd)
{
	const bpftime_devhash::staging_layout stl =
		bpftime_devhash::staging_for(h.max_entries);
	uint64_t *const count_first = (uint64_t *)(h.staging + stl.total);
	rd.rows_out = (const uint64_t *)(h.staging + stl.total + 8);
	const uint64_t count_first_dev = h.staging_device + stl.total;
	const uint64_t rows_dev = h.staging_device + stl.total + 8;
	const bool count_after = count_after_snapshot_for_test.load();
	CUresult r = launch_hash_count(p.s.hash_count_fn, p.s.stream, h.block,
				       count_first_dev);
	if (r == CUDA_SUCCESS)
		r = p.wait();
	if (r == CUDA_SUCCESS) {
		rd.count = __atomic_load_n(count_first, __ATOMIC_RELAXED);
		rd.recorded = rd.count;
		rd.skip = h.full_known && h.live_rows &&
			  rd.count == h.full_count;
		if (!count_after)
			h.map->delivery_count_read_hook(rd.count);
	}
	rd.n = std::min(rd.count, h.max_entries);
	if (r == CUDA_SUCCESS && rd.skip) {
		r = launch_hash_rows(p.s.hash_rows_fn, p.s.stream, h.block,
				     h.max_entries, h.shards, rd.n, rows_dev);
		if (r == CUDA_SUCCESS)
			r = p.wait();
	} else if (r == CUDA_SUCCESS) {
		r = launch_hash_snapshot(p.s.hash_fn, p.s.stream, h.block,
					 h.max_entries, h.shards,
					 h.staging_device);
		if (r == CUDA_SUCCESS)
			r = p.wait();
		// the control (tests only): the recorded count read after the
		// directory read
		if (r == CUDA_SUCCESS && count_after) {
			h.map->delivery_count_read_hook(rd.count);
			r = launch_hash_count(p.s.hash_count_fn, p.s.stream,
					      h.block, count_first_dev);
			if (r == CUDA_SUCCESS)
				r = p.wait();
			if (r == CUDA_SUCCESS)
				rd.recorded = __atomic_load_n(count_first,
							      __ATOMIC_RELAXED);
		}
	}
	return r;
}

// A device hash map's delivery (h: a copy of the registration s.hashes[hi])
// into its mirror.
step deliver_hash(delivery_pass &p, size_t hi, registered_hash &h)
{
	if (h.dropped)
		return step::done;
	if (!p.due_now(h.sched))
		return step::done;
	const uint64_t m0 = now_ns();
	// (bpftime's target brackets the call: it takes a process-local mutex
	// and makes system calls, no probe of this thread may run)
	if (!h.map->still_holds_claim()) {
		GPU_MAPS_ERROR(
			"GPU map delivery: this process no longer holds the device hash map's claim; it stops delivering it");
		std::lock_guard<std::mutex> g(p.s.reg_mutex);
		p.s.hashes[hi].dropped = true;
		return step::done;
	}
	hash_read rd;
	const CUresult r = read_hash(p, h, rd);
	if (r == CUDA_ERROR_NOT_READY)
		return step::not_ready;
	if (r != CUDA_SUCCESS) {
		GPU_MAPS_ERROR("GPU map delivery: hash snapshot failed ({})",
			       (int)r);
		p.s.hash_broken = true;
		return step::failed;
	}
	// the words read, summed (a change makes the map busy), applied
	uint64_t sum = 0;
	bool clean = false;
	std::shared_ptr<std::vector<std::pair<uint64_t, uint64_t>>> live;
	if (rd.skip) {
		for (uint64_t i = 0; i < rd.n + bpftime_devhash::NUM_COUNTERS + 1;
		     i++)
			sum = sum * 0x100000001b3ull + rd.rows_out[i];
		h.map->apply_rows(*h.live_rows, rd.rows_out, rd.n,
				  rd.rows_out + rd.n);
	} else {
		const uint64_t words =
			bpftime_devhash::staging_for(h.max_entries).total / 8;
		for (uint64_t i = 0; i < words; i++)
			sum = sum * 0x100000001b3ull +
			      ((const uint64_t *)h.staging)[i];
		h.map->apply_delivery(h.staging);
		live = std::make_shared<
			std::vector<std::pair<uint64_t, uint64_t>>>();
		clean = h.map->mirror_live_rows(*live);
	}
	auto *map = h.map;
	if (!p.at_exit())
		__atomic_store_n(map->status_word(DEVHASH_STATUS_SYNCS_COVERED),
				 p.syncs, __ATOMIC_RELAXED);
	else
		__atomic_store_n(map->status_word(DEVHASH_STATUS_EXIT_DELIVERY),
				 1, __ATOMIC_RELAXED);
	map->finish_delivery();
	if (h.companion)
		for (uint64_t w = 0; w < DEVHASH_STATUS_WORDS; w++)
			__atomic_store_n(h.companion + w,
					 __atomic_load_n(map->status_word(w),
							 __ATOMIC_RELAXED),
					 __ATOMIC_RELAXED);
	if (p.delivered)
		(*p.delivered)++;
	const uint64_t m1 = now_ns();
	{
		std::lock_guard<std::mutex> g(p.s.reg_mutex);
		auto &sh = p.s.hashes[hi];
		const bool changed = sum != sh.last_sum;
		sh.last_sum = sum;
		sh.sched.record(m0, m1, p.syncs, changed);
		p.next_due = std::min(p.next_due, sh.sched.next_due_ns);
		if (rd.skip) {
			sh.skipped++;
		} else {
			sh.full_known = clean;
			sh.full_count = rd.recorded;
			sh.live_rows = live;
		}
	}
	return step::done;
}

// One delivery of every map that is due (all of them at exit); returns the
// time the next one is due. The application's synchronization count is
// read before each snapshot is enqueued: everything of the kernels those
// synchronizations waited for happens before the snapshot's reads (PTX ISA
// 8.9.4: completion of a stream's last task synchronizes with the return of
// its synchronize; the hook's count increment follows that return; the
// drain thread reads the count before the call that enqueues the snapshot,
// whose start synchronizes with the snapshot's start).
uint64_t deliver_locked(delivery_state &s, delivery_kind kind,
			uint64_t deadline_ns, int *delivered)
{
	std::vector<registered_map> maps;
	std::vector<registered_hash> hashes;
	{
		std::lock_guard<std::mutex> g(s.reg_mutex);
		if (!s.broken)
			maps = s.maps;
		if (!s.hash_broken)
			hashes = s.hashes;
	}
	if (maps.empty() && hashes.empty())
		return now_ns() + 200 * MS;
	if (!maps.empty() && !s.fn) {
		const uint64_t t = now_ns();
		if (!prepare_locked(s, deadline_ns,
				    kind == delivery_kind::drain)) {
			if (!s.broken)
				return now_ns() + 20 * MS;
			maps.clear(); // the hash maps still go
		}
		s.setup_ns += now_ns() - t;
	}
	const uint64_t t0 = now_ns();
	delivery_pass p{ s, kind, deadline_ns, t0, host_app_sync_count(),
			 delivered };
	for (size_t mi = 0; mi < maps.size(); mi++) {
		const step st = deliver_array(p, mi, maps[mi]);
		if (st == step::not_ready)
			return UINT64_MAX;
		if (st == step::failed)
			break; // the hash maps still go
	}
	if (!hashes.empty() && !s.hash_fn) {
		const uint64_t t = now_ns();
		if (!prepare_hash_locked(s, deadline_ns,
					 kind == delivery_kind::drain))
			hashes.clear();
		s.setup_ns += now_ns() - t;
	}
	for (size_t hi = 0; hi < hashes.size(); hi++) {
		const step st = deliver_hash(p, hi, hashes[hi]);
		if (st == step::not_ready)
			return UINT64_MAX;
		if (st == step::failed)
			break;
	}
	s.deliveries++;
	const uint64_t took = now_ns() - t0;
	s.snapshot_ns_total += took;
	if (s.deliveries <= 3 || p.at_exit() || took > 20 * MS)
		GPU_MAPS_INFO(
			"GPU map delivery {}{}: {} us (launch {}, wait {}, copy {}), {} application syncs covered",
			s.deliveries, p.at_exit() ? " (exit)" : "", took / 1000,
			p.t_launch / 1000, p.t_wait / 1000, p.t_copy / 1000,
			p.syncs);
	return p.next_due;
}

// ------------------------------------------- when deliveries run

// One delivery of kind on the calling thread, with the delivery's context,
// bounded by a second; final: no delivery after this one.
int deliver_here(delivery_kind kind, bool final)
{
	auto &s = state();
	context_scope scope(s.ctx);
	std::unique_lock<std::timed_mutex> g(s.run_mutex);
	if (s.final_done)
		return 0;
	int n = 0;
	deliver_locked(s, kind, now_ns() + 1000 * MS, &n);
	if (final)
		s.final_done = true;
	return n;
}

// In the application's synchronize call (opt-in): the delivery completes
// inside it, so the latest synchronization is covered before the call
// returns to the application (inside main).
int deliver_in_sync_call()
{
	auto &s = state();
	if (!s.ctx || !owned_here() || s.final_done || nothing_to_deliver(s))
		return 0;
	return deliver_here(delivery_kind::at_sync, false);
}

bool deliver_at_sync()
{
	static const bool on = [] {
		const char *v = getenv("BPFTIME_GPU_DELIVERY_AT_SYNC");
		return v && *v && strcmp(v, "0") != 0;
	}();
	return on;
}

// The application's synchronizations (the host's listener): wake the drain
// thread so that a delivery covers them, one wake per batch of syncs (or,
// opted in, deliver inside the synchronize call).
void on_app_sync()
{
	auto &s = state();
	if (deliver_at_sync()) {
		deliver_in_sync_call();
		return;
	}
	if (!s.sync_pending.exchange(true, std::memory_order_acq_rel)) {
		std::lock_guard<std::mutex> lk(s.wake_mutex);
		s.wake.notify_all();
	}
}

void drain_loop()
{
	auto &s = state();
	s.drain_running.store(true, std::memory_order_release);
	{
		context_scope scope(s.ctx);
		uint64_t due = now_ns() + 20 * MS;
		// with deliveries in the synchronize calls the thread only
		// keeps the periodic ones
		while (!s.stop.load(std::memory_order_acquire)) {
			{
				const uint64_t now = now_ns();
				const uint64_t wait_ns =
					due > now ? std::min<uint64_t>(
							    due - now, 1000 * MS) :
						    0;
				std::unique_lock<std::mutex> lk(s.wake_mutex);
				s.wake.wait_for(
					lk, std::chrono::nanoseconds(wait_ns),
					[&] {
						return s.stop.load() ||
						       s.sync_pending.load();
					});
			}
			if (s.stop.load(std::memory_order_acquire))
				break;
			s.sync_pending.store(false, std::memory_order_release);
			std::unique_lock<std::timed_mutex> g(s.run_mutex);
			if (s.final_done || nothing_to_deliver(s))
				break;
			due = deliver_locked(s, delivery_kind::drain,
					     UINT64_MAX, nullptr);
		}
	}
	s.drain_running.store(false, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(s.wake_mutex);
		s.wake.notify_all();
	}
}

// At exit (atexit): best effort only. CUDA calls after main are undefined
// by the programming guide ("using any of these interfaces ... during
// program initiation or termination after main will result in undefined
// behavior"), so the documented content of a map is that of the last
// in-process delivery (status SYNCS_COVERED); this one sets EXIT_DELIVERY.
// Bounded: at most about a second, and nothing at all in a fork child.
void final_delivery_at_exit()
{
	auto &s = state();
	if (!owned_here())
		return;
	const uint64_t syncs = host_app_sync_count();
	const uint64_t after = host_launches_since_last_sync();
	{
		auto stamp = [&](auto &list, uint64_t syncs_word,
				 uint64_t after_word) {
			for (auto &m : list) {
				__atomic_store_n(m.map->status_word(syncs_word),
						 syncs, __ATOMIC_RELEASE);
				__atomic_store_n(m.map->status_word(after_word),
						 after, __ATOMIC_RELEASE);
			}
		};
		std::lock_guard<std::mutex> g(s.reg_mutex);
		stamp(s.maps, GPU_MODEL_STATUS_SYNCS_AT_EXIT,
		      GPU_MODEL_STATUS_LAUNCHES_AFTER_LAST_SYNC);
		stamp(s.hashes, DEVHASH_STATUS_SYNCS_AT_EXIT,
		      DEVHASH_STATUS_LAUNCHES_AFTER_LAST_SYNC);
	}
	s.stop.store(true, std::memory_order_release);
	{
		std::unique_lock<std::mutex> lk(s.wake_mutex);
		s.wake.notify_all();
		s.wake.wait_for(lk, std::chrono::milliseconds(500), [&] {
			return !s.drain_running.load(std::memory_order_acquire);
		});
	}
	// never join: a thread stuck in the driver would hold the exit
	if (!s.drain_running.load(std::memory_order_acquire) &&
	    s.thread.joinable())
		s.thread.join();
	int n = 0;
	{
		std::unique_lock<std::timed_mutex> g(s.run_mutex,
						     std::defer_lock);
		if (s.ctx && g.try_lock_for(std::chrono::milliseconds(200))) {
			context_scope scope(s.ctx);
			if (!s.final_done && !nothing_to_deliver(s))
				deliver_locked(s, delivery_kind::exit,
					       now_ns() + 1000 * MS, &n);
			s.final_done = true;
		}
	}
	GPU_MAPS_INFO(
		"GPU map delivery: exit delivery of {} maps; {} deliveries in all, {} us of snapshots, {} us of set-up, {} waits given up, {} application syncs",
		n, s.deliveries, s.snapshot_ns_total / 1000, s.setup_ns / 1000,
		s.wait_timeouts, syncs);
	std::lock_guard<std::mutex> g(s.reg_mutex);
	for (auto &m : s.maps)
		GPU_MAPS_INFO(
			"GPU map delivery: map ({} words, {} shards): {} deliveries, {} us in all, longest {} us, syncs covered {}",
			m.entries * m.words_per_entry, m.shards,
			m.sched.deliveries, m.sched.ns_total / 1000,
			m.sched.ns_max / 1000, m.sched.covered_syncs);
	for (auto &h : s.hashes)
		GPU_MAPS_INFO(
			"GPU map delivery: device hash map ({} entries, {} shards): {} deliveries, {} us in all, longest {} us, syncs covered {}, {} skipped the directory{}",
			h.max_entries, h.shards, h.sched.deliveries,
			h.sched.ns_total / 1000, h.sched.ns_max / 1000,
			h.sched.covered_syncs, h.skipped,
			h.dropped ? " (dropped: the claim was lost)" : "");
}

// The delivery thread and the exit handler, at the first registration.
void start_delivery(delivery_state &s)
{
	if (!s.ctx) {
		GPU_MAPS_ERROR(
			"GPU map delivery: no current context at registration");
		return;
	}
	gpu_maps_add_sync_listener(on_app_sync);
	host_at_exit(final_delivery_at_exit);
	s.thread = std::thread(drain_loop);
}

// Adds a registration (push, under the list's lock); the first one also
// records the owner process and the current context, and starts the
// delivery.
template <class Push>
void add_registration(delivery_state &s, Push push)
{
	bool first;
	{
		std::lock_guard<std::mutex> g(s.reg_mutex);
		first = s.maps.empty() && s.hashes.empty();
		if (first) {
			s.owner = getpid();
			if (cuCtxGetCurrent(&s.ctx) != CUDA_SUCCESS)
				s.ctx = nullptr;
		}
		push();
	}
	if (first)
		start_delivery(s);
}

void register_device_array(array_view *map, CUdeviceptr device,
			   uint64_t entries, uint64_t shards,
			   uint64_t words_per_entry)
{
	auto &s = state();
	registered_map m{ map, device, entries, shards, words_per_entry };
	// a sum map is small: every 20 ms while it changes, else 200 ms; a
	// per-thread map is the size of the grid: every 1 s, else 2 s. A
	// synchronization not yet covered: a delivery at most the gap after
	// the previous one.
	const bool big = map->is_per_thread();
	m.sched.start(env_ms(big ? "BPFTIME_GPU_DELIVERY_PERTHREAD_BUSY_MS" :
				   "BPFTIME_GPU_DELIVERY_BUSY_MS",
			     big ? 1000 : 20, false),
		      env_ms(big ? "BPFTIME_GPU_DELIVERY_PERTHREAD_IDLE_MS" :
				   "BPFTIME_GPU_DELIVERY_IDLE_MS",
			     big ? 2000 : 200, false),
		      env_ms("BPFTIME_GPU_DELIVERY_SYNC_GAP_MS", big ? 1000 : 2,
			     false));
	uint64_t bytes = entries * words_per_entry * 8;
	if (cuMemAllocHost((void **)&m.staging, bytes) != CUDA_SUCCESS ||
	    cuMemHostGetDevicePointer(&m.staging_device, m.staging, 0) !=
		    CUDA_SUCCESS) {
		GPU_MAPS_ERROR(
			"GPU map delivery: no staging buffer of {} bytes: the map is not delivered",
			bytes);
		return;
	}
	add_registration(s, [&] { s.maps.push_back(m); });
}
} // namespace

bool register_device_hash(hash_target *map, CUdeviceptr block,
			  uint64_t max_entries, uint64_t shards,
			  uint64_t *companion)
{
	auto &s = state();
	if (fail_hash_registration_for_test.load())
		return false;
	registered_hash h{};
	h.map = map;
	h.block = block;
	h.max_entries = max_entries;
	h.shards = shards;
	h.companion = companion;
	// as a sum map: every 20 ms while it changes, else 200 ms
	h.sched.start(env_ms("BPFTIME_GPU_DELIVERY_BUSY_MS", 20, false),
		      env_ms("BPFTIME_GPU_DELIVERY_IDLE_MS", 200, false),
		      env_ms("BPFTIME_GPU_DELIVERY_SYNC_GAP_MS", 2, false));
	// the snapshot's staging, then the count read first and a skipped
	// delivery's rows read (max_entries rows, the counters and the count)
	h.staging_bytes = bpftime_devhash::staging_for(max_entries).total + 8 +
			  (max_entries + bpftime_devhash::NUM_COUNTERS + 1) * 8;
	if (cuMemAllocHost((void **)&h.staging, h.staging_bytes) !=
		    CUDA_SUCCESS ||
	    cuMemHostGetDevicePointer(&h.staging_device, h.staging, 0) !=
		    CUDA_SUCCESS) {
		GPU_MAPS_ERROR(
			"GPU map delivery: no staging buffer of {} bytes for a device hash map",
			h.staging_bytes);
		if (h.staging)
			cuMemFreeHost(h.staging);
		return false;
	}
	try {
		add_registration(s, [&] { s.hashes.push_back(h); });
	} catch (...) {
		// no thread (or no room): the copy rolls back, so nothing may
		// keep delivering its block
		{
			std::lock_guard<std::mutex> g(s.reg_mutex);
			for (size_t i = s.hashes.size(); i-- > 0;)
				if (s.hashes[i].map == map &&
				    s.hashes[i].block == block) {
					s.hashes.erase(s.hashes.begin() + i);
					break;
				}
		}
		cuMemFreeHost(h.staging);
		throw;
	}
	return true;
}

size_t registered_hash_count_for_test()
{
	auto &s = state();
	std::lock_guard<std::mutex> g(s.reg_mutex);
	return s.hashes.size();
}

void set_devhash_count_after_snapshot_for_test(bool on)
{
	count_after_snapshot_for_test.store(on);
}

uint64_t devhash_skipped_deliveries_for_test()
{
	auto &s = state();
	std::lock_guard<std::mutex> g(s.reg_mutex);
	uint64_t n = 0;
	for (auto &h : s.hashes)
		n += h.skipped;
	return n;
}

void set_devhash_delivery_failures_for_test(bool module, bool registration)
{
	fail_hash_module_for_test.store(module);
	fail_hash_registration_for_test.store(registration);
}

int deliver_now(bool final)
{
	auto &s = state();
	if (!s.ctx || !owned_here())
		return 0;
	return deliver_here(final ? delivery_kind::exit : delivery_kind::drain,
			    final);
}

const char *hash_snapshot_ptx_for_test()
{
	return hash_snapshot_ptx;
}

bool hash_snapshot_for_test(uint64_t block, uint64_t max_entries,
			    uint64_t shards, uint64_t staging)
{
	CUmodule m = nullptr;
	CUfunction fn = nullptr;
	CUresult r = cuModuleLoadData(&m, hash_snapshot_ptx);
	if (r == CUDA_SUCCESS)
		r = cuModuleGetFunction(&fn, m, "bpftime_model_hash_snapshot");
	if (r == CUDA_SUCCESS)
		r = launch_hash_snapshot(fn, nullptr, block, max_entries,
					 shards, staging);
	if (r == CUDA_SUCCESS)
		r = cuCtxSynchronize();
	if (m != nullptr)
		cuModuleUnload(m);
	return r == CUDA_SUCCESS;
}

// ------------------------------------------- device copies

CUdeviceptr device_array_copy(const array_view &view)
{
	// (bpftime's caller returns 0 in its server first: it never runs GPU code)
	array_view mv = view;
	array_view *map = &mv;
	// one device copy per map per process; the handler holds a reference
	// on the map for this process (bpf_map_handler::
	// get_gpu_map_extra_buffer), so the object is never freed under the
	// delivery and its address is never reused meanwhile
	static std::mutex mu;
	struct made_copy {
		const void *map;
		CUdeviceptr device;
		uint64_t shards;
	};
	static std::vector<made_copy> made;
	std::lock_guard<std::mutex> g(mu);
	for (auto &mc : made)
		if (mc.map == map->key())
			return mc.device;
	// one delivering process per map: the first agent owns it; another
	// one's programs get NULL (its adds would never be delivered)
	{
		uint64_t mine = (uint64_t)getpid();
		uint64_t *owner = map->status_word(GPU_MODEL_STATUS_OWNER_PID);
		uint64_t cur = __atomic_load_n(owner, __ATOMIC_ACQUIRE);
		while (cur != mine) {
			if (cur != 0 && kill((pid_t)cur, 0) == 0) {
				GPU_MAPS_ERROR(
					"GPU device array map: delivered by process {}; this process ({}) gets no device copy (its lookups return NULL)",
					cur, mine);
				return 0;
			}
			if (__atomic_compare_exchange_n(owner, &cur, mine,
							false, __ATOMIC_ACQ_REL,
							__ATOMIC_ACQUIRE))
				break;
		}
	}
	uint64_t s = 1;
	if (!map->is_per_thread()) {
		s = device_shards();
		map->set_shards(s);
	}
	uint64_t bytes = map->get_max_entries() * s * map->get_thread_count() *
			 map->get_value_size();
	CUdeviceptr d = 0;
	CUstream zs = nullptr;
	// zeroed on a stream of our own, waited for before the address is
	// published: no later work can see the allocation's old contents
	// (relaxed capture mode: this may run on an application thread)
	CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
	cuThreadExchangeStreamCaptureMode(&mode);
	CUresult r = cuMemAlloc(&d, bytes);
	if (r == CUDA_SUCCESS)
		r = cuStreamCreate(&zs, CU_STREAM_NON_BLOCKING);
	if (r == CUDA_SUCCESS)
		r = cuMemsetD8Async(d, 0, bytes, zs);
	if (r == CUDA_SUCCESS)
		r = own_stream_sync(zs);
	if (zs)
		cuStreamDestroy(zs);
	cuThreadExchangeStreamCaptureMode(&mode);
	if (r != CUDA_SUCCESS) {
		GPU_MAPS_ERROR(
			"GPU device array map: cannot allocate and zero {} bytes ({})",
			bytes, (int)r);
		if (d)
			cuMemFree(d);
		return 0;
	}
	GPU_MAPS_INFO(
		"GPU device array map ({}): {} bytes of device memory at {:x}, {} shards",
		map->is_per_thread() ? "1532" : "1531", bytes, (uintptr_t)d, s);
	made.push_back({ map->key(), d, s });
	register_device_array(new array_view(*map), d, map->get_max_entries(), s,
			      map->get_thread_count() * map->get_value_size() / 8);
	return d;
}

namespace
{
using bpftime_gpu_maps::hash::devhash_image;
std::atomic<bool> fail_hash_copy_for_test{ false };

// The block a device copy starts from: the image's headers in the
// directory, each live slot's value in shard 0 of its row (or its single
// word), the count, the counters' totals in shard 0.
std::vector<uint64_t> block_of(const bpftime_devhash::layout &l,
			       const devhash_image &img)
{
	std::vector<uint64_t> b(l.total / 8, 0);
	for (uint64_t s = 0; s < l.slots; s++) {
		const uint64_t h = img.headers[s];
		b[bpftime_devhash::slot_offset(l, s) / 8] = h;
		if (bpftime_devhash::state_of(h) == bpftime_devhash::ST_LIVE &&
		    bpftime_devhash::row_of(h) < l.max_entries)
			b[bpftime_devhash::value_offset(
				  l, bpftime_devhash::row_of(h), 0) /
			  8] = img.values[s];
	}
	// the geometry for anyone reading a dump (the device code takes it
	// as arguments)
	b[bpftime_devhash::ctl_offset(bpftime_devhash::CTL_MAGIC) / 8] =
		bpftime_devhash::MAGIC;
	b[bpftime_devhash::ctl_offset(bpftime_devhash::CTL_MAX_ENTRIES) / 8] =
		l.max_entries;
	b[bpftime_devhash::ctl_offset(bpftime_devhash::CTL_SLOTS) / 8] = l.slots;
	b[bpftime_devhash::ctl_offset(bpftime_devhash::CTL_R) / 8] = l.r;
	b[bpftime_devhash::ctl_offset(bpftime_devhash::CTL_SHARDS) / 8] =
		l.shards;
	b[bpftime_devhash::ctl_offset(bpftime_devhash::CTL_COUNT) / 8] =
		img.count;
	for (uint32_t c = 0; c < bpftime_devhash::NUM_COUNTERS; c++)
		b[bpftime_devhash::counter_offset(l, c, 0) / 8] = img.counters[c];
	return b;
}
} // namespace

void set_hash_copy_failure_for_test(bool fail)
{
	fail_hash_copy_for_test.store(fail);
}

CUdeviceptr make_hash_block(bpftime_gpu_maps::hash::mirror_view &map,
			    const bpftime_gpu_maps::hash::devhash_image &img,
			    bool first, hash_target *target, uint64_t *companion,
			    uint64_t *shards_out, const char **why)
{
	const uint64_t max = map.get_max_entries();
	CUdeviceptr block = 0;
	CUstream st = nullptr;
	bool mirror_seeded = false;
	auto roll_back = [&](const char *w) -> CUdeviceptr {
		if (why)
			*why = w;
		if (block)
			cuMemFree(block);
		if (st)
			cuStreamDestroy(st);
		if (mirror_seeded)
			map.reset_mirror();
		block = 0;
		st = nullptr;
		mirror_seeded = false;
		return 0;
	};
	try {
		const uint64_t shards = device_shards();
		if (!bpftime_devhash::geometry_valid(max, shards))
			return roll_back("geometry");
		const bpftime_devhash::layout l =
			bpftime_devhash::layout_for(max, shards);
		const std::vector<uint64_t> host = block_of(l, img);
		// on a stream of our own, waited for before the base is
		// published (relaxed capture mode: this may run on an
		// application thread)
		CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
		cuThreadExchangeStreamCaptureMode(&mode);
		CUresult r = fail_hash_copy_for_test.load() ?
				     CUDA_ERROR_OUT_OF_MEMORY :
				     cuMemAlloc(&block, l.total);
		if (r == CUDA_SUCCESS)
			r = cuStreamCreate(&st, CU_STREAM_NON_BLOCKING);
		if (r == CUDA_SUCCESS)
			r = cuMemcpyHtoDAsync(block, host.data(), l.total, st);
		if (r == CUDA_SUCCESS)
			r = own_stream_sync(st);
		cuThreadExchangeStreamCaptureMode(&mode);
		if (r != CUDA_SUCCESS)
			return roll_back("the copy failed");
		cuStreamDestroy(st);
		st = nullptr;
		if (first) {
			// the mirror before any delivery writes it
			map.seed_mirror(img);
			mirror_seeded = true;
		}
		if (!register_device_hash(target, block, max, shards, companion))
			return roll_back("registration failed");
		if (shards_out)
			*shards_out = shards;
		return block;
	} catch (...) {
		roll_back("an exception");
		throw;
	}
}
} // namespace bpftime_gpu_maps::model
