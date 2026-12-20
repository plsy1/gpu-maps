#ifndef GPU_MAPS_RECSTREAM_INTERNAL_HPP
#define GPU_MAPS_RECSTREAM_INTERNAL_HPP
// The record streams' delivery inside the layer: the state the delivery
// (recstream_deliver.cpp), the wait-when-full channel (recstream_wait.cpp),
// the per-pass trace (recstream_trace.cpp) and the pre-waits (prewait.cpp)
// share. Not for hosts.
#include "recstream_deliver.hpp"
#include "deliver_common.hpp"
#include "gpu_recstream_layout.h"
#include "cuda.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <time.h>
#include <vector>

namespace bpftime_gpu_maps::recstream::internal
{
using namespace bpftime_recstream;
using namespace bpftime_gpu_maps::detail;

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

// The per-pass trace's values of one map (recstream_trace.cpp).
struct trace_vals {
	uint64_t cpu0 = 0, took = 0, enq = 0, cpu = 0, dfull = 0, dclosed = 0,
		 due = 0, why = 0;
};

// One map's block in this process, and its delivery.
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
	uint64_t last_pass_ns = 0, last_moved_ns = 0;
	uint64_t work_ns = 0; // the last pass's CPU time on the delivering thread
	// the last pass's records and the time they came in (the fill bound)
	uint64_t rate_took = 0, rate_span_ns = 0;
	uint64_t prev_launched_ns = 0; // the pass before's switch launch
	uint64_t covered_syncs = 0;
	uint64_t rescan_gap_ns = 2 * MS, next_rescan_ns = 0;
	bool failed = false;
	uint64_t passes = 0, records = 0;
	trace_vals tr;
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

state_t &state();
// the entries in r's queue (written, not yet consumed)
inline uint64_t used(reg &r)
{
	return r.prod - r.map->consumer_position();
}
// this thread's CPU time
inline uint64_t thread_cpu_ns()
{
	struct timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
// The registrations, copied under the list's lock.
std::vector<reg *> regs_now(state_t &s);
// Zeroed device memory of n bytes with header words set (on stream, then
// waited for as the layer's own synchronization).
CUresult make_device(CUdeviceptr *out, uint64_t n, CUstream st,
		     const std::vector<std::pair<uint64_t, uint64_t>> &words);

// ---- the wait-when-full channel (recstream_wait.cpp)
// The overflow channel of a map this process owns (a context current, the
// run mutex held); false when it cannot be made.
bool setup_wait(state_t &s, reg &r);
// The drainer thread of r's channel (after the registration).
void start_wait(reg *r);
// At exit, before the exit passes: the last partial round, then the
// drainer stopped and the counters final.
void wait_exit(state_t &s, reg &r, uint64_t deadline_ns);

// ---- the per-pass trace (recstream_trace.cpp; BPFTIME_GPU_REC_TRACE)
bool trace_on();
// at a pass's launch, before the kernels: one entry
void trace_launch(reg &r, uint64_t t0, uint32_t flags);
// at the start of a pass's consume step: the test hook's spin
void trace_consume_start(reg &r);
// at its end: the pass's counts and CPU time
void trace_consume_end(reg &r, uint64_t took, uint64_t enq, uint64_t dfull,
		       uint64_t dclosed);
// the due time and the term that decided it (due_ns)
void trace_due(reg &r, uint64_t due, uint64_t guard, uint64_t guard_cpu,
	       uint64_t syncs, const state_t &s);
// at exit: the entries into the trace file
void trace_write();

// ---- the pre-waits (prewait.cpp)
// a block was made in this process (the pre-waits do nothing before)
void note_block_made();
} // namespace bpftime_gpu_maps::recstream::internal
#endif
