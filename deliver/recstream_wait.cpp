// The record streams' wait-when-full mode (gpu_recwait_layout.h), host
// side: a map's overflow channel, its drainer thread, the flushes of
// partial rounds and the channel's end at exit.
#include "recstream_internal.hpp"
#include "gpu_maps_host.h"
#include "gpu_maps_log.hpp"
#include "gpu_recwait_layout.h"
#include "recwait_ptx.h"
#include <cstring>
#include <unistd.h>

namespace bpftime_gpu_maps::recstream::internal
{
using namespace gpu_maps_recwait;

namespace
{

uint64_t *bell_word(wait_t &w, uint64_t off)
{
	return (uint64_t *)(w.bell + off);
}

// The flush kernel's module, once per process. Tests:
// GPU_MAPS_RECWAIT_TEST_FAULT=1 loads the build with the broken flush.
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

// The device counters into the overflow status words, at exit only (the
// drainer makes no CUDA call: see wait_loop).
void refresh_counters(reg &r)
{
	wait_t &w = *r.wait;
	CUresult rc = cuMemcpyDtoHAsync(w.ctr, w.ctl + C_CTR, NUM_DC * 8, w.cst);
	if (rc == CUDA_SUCCESS)
		rc = own_stream_sync(w.cst);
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

// Waits for room in the overflow queue (the backpressure this mode is for)
// after publishing what is there; the consumer's progress on either queue
// counts (a consumer busy with the main queue is not gone). False when no
// progress came for the wait bound, or the channel is GONE: then GONE.
bool wait_for_room(reg &r, uint64_t &last_cons, uint64_t &last_main,
		   uint64_t oqe)
{
	wait_t &w = *r.wait;
	area_view &m = *r.map;
	const uint64_t t0 = now_ns();
	uint64_t since = t0;
	bool room = true;
	for (;;) {
		const uint64_t cons = m.overflow_consumer_position();
		const uint64_t main_cons = m.consumer_position();
		const uint64_t t = now_ns();
		if (cons != last_cons || main_cons != last_main) {
			last_cons = cons;
			last_main = main_cons;
			since = t;
			__atomic_store_n(bell_word(w, B_BEAT), ++w.beat,
					 __ATOMIC_RELEASE);
		}
		if (w.oprod - last_cons < oqe)
			break;
		if (t - since > w.wait_ns ||
		    __atomic_load_n(bell_word(w, B_GONE), __ATOMIC_ACQUIRE) !=
			    0) {
			set_gone(r);
			room = false;
			break;
		}
		usleep(50);
	}
	m.os_max(OS_WAIT_NS_MAX, now_ns() - t0);
	return room;
}

// A rung round of n bytes into the overflow queue, then the doorbell
// cleared. No progress for the wait bound: GONE, the rest of the round
// counted.
void drain_round(reg &r, uint64_t n_bytes)
{
	wait_t &w = *r.wait;
	area_view &m = *r.map;
	const uint64_t n = n_bytes / w.slot, oqe = m.overflow_entries();
	uint64_t copied = 0, dropped = 0;
	uint64_t last_cons = m.overflow_consumer_position();
	uint64_t last_main = m.consumer_position();
	auto publish = [&] {
		m.publish_overflow_entries(w.oprod);
		__atomic_store_n(bell_word(w, B_BEAT), ++w.beat,
				 __ATOMIC_RELEASE);
		host_wake_consumers();
	};
	for (uint64_t i = 0; i < n; i++) {
		if (w.oprod - last_cons >= oqe) {
			publish();
			if (!wait_for_room(r, last_cons, last_main, oqe)) {
				dropped = n - i;
				break;
			}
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
	if (launch_flush(s, r))
		return true;
	__atomic_store_n(bell_word(w, B_FLUSHING), 0, __ATOMIC_RELEASE);
	return false;
}

// After each application synchronize, on the application's thread (the
// host's listener): a partial round's flush, launched and not waited for.
void on_sync_wait()
{
	auto &s = state();
	for (reg *r : regs_now(s))
		if (r->wait && r->wait->running.load(std::memory_order_acquire))
			maybe_flush(s, *r);
}
} // namespace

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
	w->oprod = r.map->overflow_producer_position();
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

void start_wait(reg *r)
{
	static std::once_flag listener;
	std::call_once(listener,
		       [] { gpu_maps_add_sync_listener(on_sync_wait); });
	r->wait->th = std::thread(wait_loop, r);
}

// A last flush (its round drained by the still running drainer), then
// GONE, the drainer stopped, the counters final.
void wait_exit(state_t &s, reg &r, uint64_t deadline_ns)
{
	wait_t &w = *r.wait;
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
} // namespace bpftime_gpu_maps::recstream::internal
