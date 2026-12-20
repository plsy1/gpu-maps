// The record streams' per-pass trace, opt-in: BPFTIME_GPU_REC_TRACE=<file>,
// written at exit. One entry per launched pass: the previous pass's counts
// and the due time (and the term that set it) that started this one.
#include "recstream_internal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace bpftime_gpu_maps::recstream::internal
{
namespace
{
struct trace_ent {
	uint64_t t, pass, flags, took, enq, used, reserve, work, cpu, due, why,
		syncs, dfull, dclosed;
};
std::vector<trace_ent> *trace_buf = nullptr;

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
} // namespace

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

void trace_launch(reg &r, uint64_t t0, uint32_t flags)
{
	if (!trace_on() || trace_buf->size() >= trace_buf->capacity())
		return;
	trace_buf->push_back(trace_ent{ t0, r.pass + 1, flags, r.tr.took,
					r.tr.enq, used(r), r.reserve, r.work_ns,
					r.tr.cpu, r.tr.due, r.tr.why,
					host_app_sync_count(), r.tr.dfull,
					r.tr.dclosed });
	r.tr.cpu0 = thread_cpu_ns();
}

void trace_consume_start(reg &r)
{
	if (trace_on())
		trace_kick(r.pass);
}

void trace_consume_end(reg &r, uint64_t took, uint64_t enq, uint64_t dfull,
		       uint64_t dclosed)
{
	if (!trace_on())
		return;
	r.tr.took = took;
	r.tr.enq = enq;
	r.tr.cpu = thread_cpu_ns() - r.tr.cpu0;
	r.tr.dfull = dfull;
	r.tr.dclosed = dclosed;
}

void trace_due(reg &r, uint64_t due, uint64_t guard, uint64_t guard_cpu,
	       uint64_t syncs, const state_t &s)
{
	if (!trace_on())
		return;
	// 1 the cadence, 2 the record timer, 3 a rescan, 4 a sync, 5 the
	// guard, 6 the guard cut by the fill bound (the latest term that decided)
	uint64_t why = 1;
	const uint64_t base =
		r.last_pass_ns + (r.last_changed ? s.busy_ns : s.idle_ns);
	if (due < base)
		why = due == r.next_rescan_ns ? 3 : 2;
	if (syncs > r.syncs_before && due == r.last_pass_ns + s.period_ns)
		why = 4;
	if (guard > due)
		why = guard < guard_cpu ? 6 : 5;
	r.tr.due = std::max(due, guard);
	r.tr.why = why;
}

void trace_write()
{
	if (!trace_on())
		return;
	if (FILE *f = fopen(getenv("BPFTIME_GPU_REC_TRACE"), "w")) {
		fprintf(f, "t pass flags took enq used reserve work cpu due why syncs dfull dclosed\n");
		for (const trace_ent &e : *trace_buf)
			fprintf(f, "%lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu\n",
				e.t, e.pass, e.flags, e.took, e.enq, e.used,
				e.reserve, e.work, e.cpu, e.due, e.why, e.syncs,
				e.dfull, e.dclosed);
		fclose(f);
	}
}
} // namespace bpftime_gpu_maps::recstream::internal
