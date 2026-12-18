// libgpu_maps_stream_c.so (gpu_maps_c.h): a record stream in a host's own
// process. The area is formatted as bpftime's map object formats it
// (runtime/src/bpf_map/gpu/nv_gpu_record_stream_map.cpp), then the device
// block and the delivery come from gpu_maps/deliver.
#include <sys/mman.h>
#include "gpu_maps_c.h"
#include "gpu_maps_host.h"
#include "gpu_maps_log.hpp"
#include "recstream_deliver.hpp"
#include "model_deliver.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>

using namespace bpftime_recstream;
using namespace bpftime_gpu_maps::recstream;

struct gpu_maps_c_stream {
	void *area;
	uint64_t e, s, slot, qe;
	area_view view() const
	{
		return area_view(area, e, s, slot, qe);
	}
};

// record streams opened in this process (none is ever closed): the pre-waits below
// do nothing while it is zero
static std::atomic<uint64_t> g_streams{ 0 };

static struct gpu_maps_c_stream *
stream_open(uint64_t record_bytes, uint64_t min_entries, uint64_t max_mb,
	    uint64_t round_bytes, uint64_t wait_ms, uint64_t *base,
	    uint64_t *packed, uint64_t *ctl)
{
	try {
		if (min_entries == 0)
			min_entries = DEFAULT_MIN_ENTRIES;
		if (max_mb == 0 || max_mb > (uint64_t(1) << 20))
			max_mb = DEFAULT_MAX_MB;
		const geometry g = geometry_for(4, record_bytes, 1, min_entries,
						max_mb << 20);
		if (g.err != GEO_OK) {
			GPU_MAPS_ERROR("GPU record stream: a declaration the geometry refuses (record {} bytes)",
				       record_bytes);
			return nullptr;
		}
		const bool wait = round_bytes != 0;
		const uint64_t round =
			wait ? gpu_maps_recwait::round_bytes_for(round_bytes, g.slot) : 0;
		const uint64_t bytes =
			shared_bytes(g.e, g.s) +
			(wait ? gpu_maps_recwait::overflow_area_bytes(round, g.slot) : 0);
		// an anonymous private mapping: zero-filled by the kernel (mmap(2)),
		// each page only when first touched, so a large queue costs nothing
		// up front (clearing it took about 20 ms per 200 MB). Like before,
		// the area is never freed (the delivery may hold it until exit).
		void *area = mmap(nullptr, (bytes + 4095) / 4096 * 4096,
				  PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
				  -1, 0);
		if (area == MAP_FAILED)
			return nullptr;
		uint64_t *w = (uint64_t *)area;
		w[MH_MAGIC] = AREA_MAGIC;
		w[MH_GEOMETRY] = geometry_word(g.e, g.s);
		w[MH_E] = g.e;
		w[MH_S] = g.s;
		w[MH_QE] = g.qe;
		w[MH_LOWERED] = g.lowered ? 1 : 0;
		{
			std::random_device rd;
			w[MH_GENERATION] = ((uint64_t)rd() << 32 | rd()) | 1;
		}
		auto *st = new gpu_maps_c_stream{ area, g.e, g.s, g.slot, g.qe };
		g_streams.fetch_add(1, std::memory_order_release);
		st->view().status_store(SW_GEOMETRY, geometry_word(g.e, g.s));
		if (wait)
			st->view().format_overflow(
				round, (wait_ms ? wait_ms : gpu_maps_recwait::DEFAULT_WAIT_NS /
								    1000000) *
					       1000000ull);
		GPU_MAPS_INFO(
			"GPU record stream (host's own): record {} bytes, E={}{}, queue {} entries, {} bytes",
			record_bytes, g.e,
			g.lowered ? " (floor lowered to the byte cap)" : "", g.qe,
			bytes);
		const CUdeviceptr block = make_block(st->view());
		uint64_t pk = 0;
		find_block((const uint64_t *)area, w[MH_GENERATION], &pk);
		if (block == 0)
			return nullptr; // the area stays (the delivery may hold it)
		if (base)
			*base = (uint64_t)block;
		if (packed)
			*packed = pk;
		if (ctl) {
			*ctl = wait ? (uint64_t)find_wait_ctl((const uint64_t *)area,
							      w[MH_GENERATION]) :
				      0;
			if (wait && *ctl == 0)
				return nullptr;
		}
		return st;
	} catch (...) {
		return nullptr;
	}
}

extern "C" struct gpu_maps_c_stream *
gpu_maps_c_stream_open(uint64_t record_bytes, uint64_t min_entries,
		       uint64_t max_mb, uint64_t *base, uint64_t *packed)
{
	return stream_open(record_bytes, min_entries, max_mb, 0, 0, base,
			   packed, nullptr);
}

extern "C" struct gpu_maps_c_stream *
gpu_maps_c_stream_open_wait(uint64_t record_bytes, uint64_t min_entries,
			    uint64_t max_mb, uint64_t round_bytes,
			    uint64_t wait_ms, uint64_t *base, uint64_t *packed,
			    uint64_t *ctl)
{
	if (round_bytes == 0)
		round_bytes = gpu_maps_recwait::DEFAULT_ROUND_BYTES;
	return stream_open(record_bytes, min_entries, max_mb, round_bytes,
			   wait_ms, base, packed, ctl);
}

extern "C" void gpu_maps_c_set_host(const struct gpu_maps_host *host)
{
	gpu_maps_set_host(host);
}

extern "C" int64_t
gpu_maps_c_stream_poll(struct gpu_maps_c_stream *s,
		       int (*fn)(void *, const struct gpu_maps_c_batch *),
		       void *ctx, uint64_t max_records)
{
	struct thunk {
		int (*fn)(void *, const struct gpu_maps_c_batch *);
		void *ctx;
	} t{ fn, ctx };
	return s->view().poll_batches(
		(uint64_t)getpid(),
		[](void *p, const record_batch *b) -> int {
			auto *t = (thunk *)p;
			gpu_maps_c_batch c{ b->epoch,	 b->first_idx, b->count,
					    b->rec_bytes, b->flags,	b->data };
			return t->fn(t->ctx, &c);
		},
		&t, max_records);
}

extern "C" uint64_t gpu_maps_c_stream_slot_bytes(struct gpu_maps_c_stream *s)
{
	return s->slot;
}

extern "C" uint64_t gpu_maps_c_stream_entries(struct gpu_maps_c_stream *s)
{
	return s->e;
}

extern "C" uint64_t gpu_maps_c_stream_status(struct gpu_maps_c_stream *s,
					     uint32_t w)
{
	if (w == GPU_MAPS_C_DROPS)
		return s->view().drops_and_losses();
	if (w >= GPU_MAPS_C_WAIT_STATUS) {
		area_view v = s->view();
		if (!v.has_overflow() ||
		    w - GPU_MAPS_C_WAIT_STATUS >= gpu_maps_recwait::NUM_OS)
			return 0;
		return v.os_load(w - GPU_MAPS_C_WAIT_STATUS);
	}
	(void)__atomic_load_n(s->view().area_words() + PH_STATUS + SW_DELIVERIES,
			      __ATOMIC_ACQUIRE);
	return s->view().status_load(w);
}

// ---- step X4: the sum array and the per-thread array in a host's process
struct gpu_maps_c_array {
	uint64_t *data;
	uint8_t *status;
	uint64_t shards;
	uint64_t value_size, max_entries, threads;
	bool per_thread;
	bpftime_gpu_maps::model::array_view view()
	{
		return bpftime_gpu_maps::model::array_view(
			data, status, &shards, value_size, max_entries, threads,
			per_thread);
	}
};

extern "C" struct gpu_maps_c_array *
gpu_maps_c_array_open(uint64_t value_size, uint64_t max_entries,
		      uint64_t threads, int per_thread, uint64_t *base,
		      uint64_t *shards)
{
	try {
		if (value_size == 0 || value_size % 8 != 0 || max_entries == 0)
			return nullptr;
		const uint64_t tc = per_thread ? threads : 1;
		auto *a = new gpu_maps_c_array{};
		a->value_size = value_size;
		a->max_entries = max_entries;
		a->threads = tc;
		a->per_thread = per_thread != 0;
		a->data = (uint64_t *)std::calloc(max_entries * tc,
						  value_size);
		a->status = (uint8_t *)std::calloc(
			bpftime_gpu_maps::model::GPU_MODEL_STATUS_WORDS,
			tc * value_size);
		if (!a->data || !a->status)
			return nullptr;
		const CUdeviceptr d =
			bpftime_gpu_maps::model::device_array_copy(a->view());
		if (d == 0)
			return nullptr;
		if (base)
			*base = (uint64_t)d;
		if (shards)
			*shards = a->per_thread ? 1 : a->shards;
		return a;
	} catch (...) {
		return nullptr;
	}
}

extern "C" const uint64_t *gpu_maps_c_array_values(struct gpu_maps_c_array *a)
{
	(void)__atomic_load_n(
		a->view().status_word(
			bpftime_gpu_maps::model::GPU_MODEL_STATUS_DELIVERIES),
		__ATOMIC_ACQUIRE);
	return a->data;
}

extern "C" uint64_t gpu_maps_c_array_status(struct gpu_maps_c_array *a,
					    uint32_t w)
{
	return __atomic_load_n(a->view().status_word(w), __ATOMIC_ACQUIRE);
}

// ---- step X5: a device hash map in a host's process (one owner)
struct gpu_maps_c_hash {
	uint64_t *mhdr, *mval, *status;
	uint64_t max_entries, slots;
	uint32_t log_slots;
	bpftime_gpu_maps::hash::mirror_view view()
	{
		return bpftime_gpu_maps::hash::mirror_view(
			mhdr, mval, status, max_entries, slots, log_slots);
	}
};

extern "C" struct gpu_maps_c_hash *
gpu_maps_c_hash_open(uint64_t max_entries, uint64_t *base, uint64_t *shards)
{
	try {
		auto *h = new gpu_maps_c_hash{};
		h->max_entries = max_entries;
		h->slots = bpftime_devhash::slots_for(max_entries);
		h->log_slots = bpftime_devhash::log_slots_for(max_entries);
		h->mhdr = (uint64_t *)std::calloc(h->slots, 8);
		h->mval = (uint64_t *)std::calloc(h->slots, 8);
		h->status = (uint64_t *)std::calloc(
			bpftime_gpu_maps::model::DEVHASH_STATUS_WORDS, 8);
		if (!h->mhdr || !h->mval || !h->status)
			return nullptr;
		bpftime_gpu_maps::hash::devhash_image img;
		img.headers.assign(h->slots, 0);
		img.values.assign(h->slots, 0);
		auto v = h->view();
		auto *t = new bpftime_gpu_maps::model::mirror_hash_target(v);
		uint64_t sh = 0;
		const char *why = nullptr;
		const CUdeviceptr b = bpftime_gpu_maps::model::make_hash_block(
			v, img, true, t, nullptr, &sh, &why);
		if (b == 0) {
			GPU_MAPS_ERROR("device hash map: no device copy ({})",
				       why ? why : "?");
			return nullptr;
		}
		if (base)
			*base = (uint64_t)b;
		if (shards)
			*shards = sh;
		return h;
	} catch (...) {
		return nullptr;
	}
}

extern "C" uint64_t gpu_maps_c_hash_entries(struct gpu_maps_c_hash *h,
					    uint32_t *keys, uint64_t *values,
					    uint64_t max)
{
	auto v = h->view();
	uint64_t n = 0;
	for (uint64_t s = 0; s < h->slots && n < max; s++) {
		const uint64_t hd = v.mirror_header(s);
		if (bpftime_devhash::state_of(hd) != bpftime_devhash::ST_LIVE)
			continue;
		keys[n] = bpftime_devhash::key_of(hd);
		values[n] = v.mirror_value(s);
		n++;
	}
	return n;
}

extern "C" uint64_t gpu_maps_c_hash_status(struct gpu_maps_c_hash *h,
					   uint32_t w)
{
	return __atomic_load_n(h->status + w, __ATOMIC_ACQUIRE);
}

/*
 * Pre-waits (gpu/pw-20261218). An application call that blocks the host until
 * the GPU has run the work queued before it (a synchronous copy, cudaFree,
 * cudaFreeHost, an asynchronous copy to pageable memory) holds every other
 * thread's kernel launch in the context until it returns, so the delivery,
 * which launches kernels, stalls for as long as the application waits. Waiting
 * first with a call that does not hold launches (a stream or context
 * synchronization), then letting the original call run, removes the hold; the
 * original call then finds the work done. The host calls these just before
 * the original call; they do nothing while no record stream is open.
 */
static std::atomic<uint64_t> g_prewaits[3];

extern "C" void gpu_maps_c_prewait_stream(void *stream)
{
	if (g_streams.load(std::memory_order_acquire) == 0)
		return;
	g_prewaits[0].fetch_add(1, std::memory_order_relaxed);
	(void)cuStreamSynchronize((CUstream)stream);
}

extern "C" void gpu_maps_c_prewait_context(void)
{
	if (g_streams.load(std::memory_order_acquire) == 0)
		return;
	g_prewaits[1].fetch_add(1, std::memory_order_relaxed);
	(void)cuCtxSynchronize();
}

extern "C" void gpu_maps_c_prewait_async_copy(const void *host_dst,
					      void *stream)
{
	if (g_streams.load(std::memory_order_acquire) == 0)
		return;
	// pinned or managed memory is known to the driver; only an asynchronous
	// copy into pageable memory blocks the host (and holds launches)
	unsigned int type = 0;
	if (cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
				  (CUdeviceptr)host_dst) == CUDA_SUCCESS)
		return;
	g_prewaits[2].fetch_add(1, std::memory_order_relaxed);
	(void)cuStreamSynchronize((CUstream)stream);
}

extern "C" void gpu_maps_c_prewait_counts(uint64_t out[3])
{
	for (int i = 0; i < 3; i++)
		out[i] = g_prewaits[i].load(std::memory_order_relaxed);
}
