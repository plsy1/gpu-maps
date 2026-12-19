// gpu-maps device functions for hosts whose probe code is CUDA C, compiled by
// nvcc (for example NVBit's inject functions). The same operations as the PTX
// emitters (emit/gpu_maps_emit.cpp) with the same arithmetic; the record
// stream's device functions come from layout/recstream/recstream.cu itself.
// Build with --expt-relaxed-constexpr and -I<gpu-maps>/layout.
//
// The host side (capi/gpu_maps_c.h) gives the arguments:
//   sum array (1531)        gpu_maps_c_array_open(.., per_thread 0, &base, &shards)
//   per-thread array (1532) gpu_maps_c_array_open(.., per_thread 1, &base, ..)
//   record stream (1534)    gpu_maps_c_stream_open(.., &base, &packed), then
//                           geom = gpu_maps_c_record_geom(packed, record_bytes)
#ifndef GPU_MAPS_DEVICE_CUH
#define GPU_MAPS_DEVICE_CUH

#include <stdint.h>
#include "recstream/recstream.cu"
#include "recwait/recwait.cu"

namespace gpu_maps_dev
{
// The sum array's slot of key for the calling thread: shard (SM group, lane)
// of the key's row, as sum_lookup; 0 for a key outside the map.
__device__ __forceinline__ uint64_t sum_slot(uint64_t base, uint64_t value_size,
					     uint64_t max_entries, uint64_t shards,
					     uint32_t key)
{
	if (key >= max_entries)
		return 0;
	uint32_t smid, lane;
	asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
	asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
	const uint32_t shard = ((smid & (uint32_t)((shards >> 5) - 1)) << 5) | lane;
	if (max_entries * shards <= (1ull << 32))
		return base + (uint64_t)(key * (uint32_t)shards + shard) * value_size;
	return base + ((uint64_t)key * shards + shard) * value_size;
}

// The per-thread array's slot of key for the calling thread (the thread's
// number across the grid, as device_array_lookup); 0 for a thread or key
// outside the map.
__device__ __forceinline__ uint64_t array_slot(uint64_t base, uint64_t value_size,
					       uint64_t max_entries, uint64_t threads,
					       uint32_t key)
{
	const uint32_t in_block =
		(threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
	const uint32_t size = blockDim.x * blockDim.y * blockDim.z;
	const uint64_t block =
		(uint64_t)(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
	const uint64_t thread = block * size + in_block;
	if (key >= max_entries || thread >= threads)
		return 0;
	return base + ((uint64_t)key * threads + thread) * value_size;
}

// Adds v to the 8-byte value at a slot (no result), as slot_add_u64.
__device__ __forceinline__ void slot_add(uint64_t slot, uint64_t v)
{
	uint64_t g;
	asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(slot));
	asm volatile("red.global.add.u64 [%0], %1;" ::"l"(g), "l"(v) : "memory");
}

// The emit's W2-W4 inline: the same protocol as __bpftime_recstream_emit after
// its W1 (the caller's hint is the only W1): W2 the acq_rel add that reserves
// the slot (closed, or the index at or past CAP: counted by the word itself),
// W3 the record's words stored weak into the slot, W4 the release store of the
// commit. Under a host's register cap (NVBit's 24) the call of the emit and the
// record copied through local memory cost about 47 local-memory operations
// against 16 inline, and the inline form matched NVBit's channel
// (results gpu/nw-20261218); PTX hosts keep the call (no gain, gpu/iw-20261218).
__device__ __forceinline__ int64_t emit_inline(uint64_t g, uint64_t geom,
						const void *rec)
{
	using namespace bpftime_recstream;
	using namespace recstream_impl;
	const uint64_t cap = geom_cap(geom);
#if BPFTIME_RECSTREAM_FAULT == 1
	// tests only, as the emit's control 1: W2 as a relaxed load and a later
	// relaxed store (reservations lost, slots handed out twice)
	const uint64_t o = ld_relaxed(g + WORD_OFF);
	st_relaxed(g + WORD_OFF, o + W_ADD);
#else
	const uint64_t o = atom_add_acq_rel(g + WORD_OFF, W_ADD);
#endif
	if (is_closed(o))
		return RET_EAGAIN;
	const uint64_t i = count_of(o);
	if (i >= cap)
		return RET_ENOSPC;
	const uint64_t words = geom_rec_words(geom);
	const uint64_t slot =
		g + slot_offset(cap, geom_s_words(geom) * 8, (uint32_t)buf_of(o), i);
	const uint64_t *src = (const uint64_t *)rec;
	for (uint64_t k = 0; k < words; k++)
		st_weak(slot + 8 + 8 * k, src[k]);
	st_release(slot, make_commit(lap_of(o), words, i));
	return RET_OK;
}

// W2-W4 of record_output_words with the words by value: reserve (acq_rel add), store the
// words weak from registers, release the commit. Shared by record_output_words and
// record_output_wait_words.
template <int N>
__device__ __forceinline__ int64_t emit_words(uint64_t g, uint64_t geom, const uint64_t (&w)[N])
{
	using namespace bpftime_recstream;
	using namespace recstream_impl;
	const uint64_t cap = geom_cap(geom);
#if BPFTIME_RECSTREAM_FAULT == 1
	const uint64_t o = ld_relaxed(g + WORD_OFF);
	st_relaxed(g + WORD_OFF, o + W_ADD);
#else
	const uint64_t o = atom_add_acq_rel(g + WORD_OFF, W_ADD);
#endif
	if (is_closed(o))
		return RET_EAGAIN;
	const uint64_t i = count_of(o);
	if (i >= cap)
		return RET_ENOSPC;
	const uint64_t slot =
		g + slot_offset(cap, geom_s_words(geom) * 8, (uint32_t)buf_of(o), i);
#pragma unroll
	for (int k = 0; k < N; k++)
		st_weak(slot + 8 + 8 * k, w[k]);
	st_release(slot, make_commit(lap_of(o), N, i));
	return RET_OK;
}

// record_output with the record as N 64-bit words passed by value (N fixed at
// compile time, as geom's record words): an nvcc-compiled probe keeps them in
// registers. A record built in a struct and passed by pointer is read here as
// 64-bit words, which keeps the struct in local memory (NVBit block_sched:
// 6.5 against 8.3 t/s, results gpu/nw-20261218). 0 written; -28 no room
// (counted); -11 the stream is closed (counted).
template <int N>
__device__ __forceinline__ int64_t record_output_words(uint64_t base, uint64_t geom,
							const uint64_t (&w)[N])
{
	using namespace bpftime_recstream;
	using namespace recstream_impl;
	const uint64_t g = to_global(base);
	const uint64_t v = ld_relaxed(g + WORD_OFF);
	const bool closed = (v & W_CLOSED) != 0;
	const uint64_t cap = geom_cap(geom);
	if (closed || (v >> W_COUNT_SHIFT) >= cap) {
		uint32_t smid;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		red_add(g + counter_offset(closed ? CTR_CLOSED : CTR_FULL, 0) +
				(uint64_t)(smid & (CTR_SM_GROUPS - 1)) * CTR_LANES * 8,
			1);
		return closed ? RET_EAGAIN : RET_ENOSPC;
	}
	return emit_words(g, geom, w);
}

// One record of the stream (rec: 8-aligned, the record's bytes as geom
// says). 0 written; -28 no room (counted); -11 the stream is closed
// (counted). The closed/full check is inline, as record_output's.
__device__ __forceinline__ int64_t record_output(uint64_t base, uint64_t geom,
						 const void *rec)
{
	using namespace bpftime_recstream;
	const uint64_t g = recstream_impl::to_global(base);
	const uint64_t w = recstream_impl::ld_relaxed(g + WORD_OFF);
	const bool closed = (w & W_CLOSED) != 0;
	if (closed || (w >> W_COUNT_SHIFT) >= geom_cap(geom)) {
		uint32_t smid;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		recstream_impl::red_add(g + counter_offset(closed ? CTR_CLOSED : CTR_FULL, 0) +
						(uint64_t)(smid & (CTR_SM_GROUPS - 1)) * CTR_LANES * 8,
					1);
		return closed ? RET_EAGAIN : RET_ENOSPC;
	}
	return emit_inline(g, geom, rec);
}
// record_output on a stream in wait-when-full mode (ctl from
// gpu_maps_c_stream_open_wait): a record the stream has no room for goes to
// the overflow channel, which waits while the host falls behind instead of
// dropping. 0 written; -11 dropped (the stream closed at exit, or the
// overflow given up: its consumer stopped).
__device__ __forceinline__ int64_t record_output_wait(uint64_t base, uint64_t geom,
						      uint64_t ctl, const void *rec)
{
	using namespace bpftime_recstream;
	const uint64_t g = recstream_impl::to_global(base);
	const uint64_t w = recstream_impl::ld_relaxed(g + WORD_OFF);
	const uint64_t words = geom_rec_words(geom);
	if ((w & W_CLOSED) != 0) {
		uint32_t smid;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		recstream_impl::red_add(g + counter_offset(CTR_CLOSED, 0) +
						(uint64_t)(smid & (CTR_SM_GROUPS - 1)) * CTR_LANES * 8,
					1);
		return RET_EAGAIN;
	}
	if ((w >> W_COUNT_SHIFT) >= geom_cap(geom))
		return (int64_t)recwait_impl::__gpu_maps_recwait_put(ctl, words, (uint64_t)rec,
						       gpu_maps_recwait::FROM_HINT);
	const int64_t r = emit_inline(g, geom, rec);
	if (r == RET_ENOSPC)
		return (int64_t)recwait_impl::__gpu_maps_recwait_put(ctl, words, (uint64_t)rec,
						       gpu_maps_recwait::FROM_EMIT);
	return r;
}

// The overflow branch of record_output_wait_words, kept out of the writer: the
// record array whose address the overflow call takes lives in this frame, not
// the writer's, so the writer's fast path saves no more registers than
// record_output_words (NVBit block_sched: hotspot +5.8% over drop mode with it
// in the writer, results gpu/ww-20261219).
template <int N>
struct words_by_value {
	uint64_t v[N];
};
template <int N>
__device__ __noinline__ int64_t wait_overflow_words(uint64_t ctl, words_by_value<N> r,
						    uint64_t from)
{
	uint64_t rec[N];
#pragma unroll
	for (int k = 0; k < N; k++)
		rec[k] = r.v[k];
	return (int64_t)recwait_impl::__gpu_maps_recwait_put(ctl, N, (uint64_t)rec, from);
}

// record_output_wait with the record as N 64-bit words passed by value, as
// record_output_words: the words stay in registers on the stream's path; only a
// record that goes to the overflow channel is copied to local memory for it.
// 0 written; -11 dropped (the stream closed at exit, or the overflow given up).
template <int N>
__device__ __forceinline__ int64_t record_output_wait_words(uint64_t base, uint64_t geom,
							     uint64_t ctl, const uint64_t (&w)[N])
{
	using namespace bpftime_recstream;
	const uint64_t g = recstream_impl::to_global(base);
	const uint64_t v = recstream_impl::ld_relaxed(g + WORD_OFF);
	if ((v & W_CLOSED) != 0) {
		uint32_t smid;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		recstream_impl::red_add(g + counter_offset(CTR_CLOSED, 0) +
						(uint64_t)(smid & (CTR_SM_GROUPS - 1)) * CTR_LANES * 8,
					1);
		return RET_EAGAIN;
	}
	uint64_t from = gpu_maps_recwait::FROM_HINT;
	if ((v >> W_COUNT_SHIFT) < geom_cap(geom)) {
		const int64_t r = emit_words(g, geom, w);
		if (r != RET_ENOSPC)
			return r;
		from = gpu_maps_recwait::FROM_EMIT;
	}
	words_by_value<N> r;
#pragma unroll
	for (int k = 0; k < N; k++)
		r.v[k] = w[k];
	return wait_overflow_words<N>(ctl, r, from);
}
} // namespace gpu_maps_dev

#endif
