// gpu-maps device functions for hosts whose probe code is CUDA C, compiled by
// nvcc (for example NVBit's inject functions). The same operations as the PTX
// emitters (emit/gpu_maps_emit.cpp) with the same arithmetic; the record
// stream's device functions come from layout/recstream/recstream.cu itself.
// Build with --expt-relaxed-constexpr and -I<gpu-maps>/layout.
//
// The host side (capi/gpu_maps_c.h) gives the arguments:
//   sum array (1531)        gpu_maps_c_array_open(.., per_thread 0, &base, &shards)
//   per-thread array (1532) gpu_maps_c_array_open(.., per_thread 1, &base, ..)
//   device hash map (1533)  gpu_maps_c_hash_open(max_entries, &base, &shards), then
//                           geom = make_hash_geom(base, max_entries, shards)
//   record stream (1534)    gpu_maps_c_stream_open(.., &base, &packed), then
//                           geom = gpu_maps_c_record_geom(packed, record_bytes)
#ifndef GPU_MAPS_DEVICE_CUH
#define GPU_MAPS_DEVICE_CUH

#include <stdint.h>
#include "recstream/recstream.cu"
#include "recwait/recwait.cu"
#include "devhash/devhash.cu"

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
	const uint32_t sm = gpu_maps_ptx::smid(), lane = gpu_maps_ptx::laneid();
	const uint32_t shard = ((sm & (uint32_t)((shards >> 5) - 1)) << 5) | lane;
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

// ------------------------------------------- the device hash map (1533)

// What a lookup needs, from the map's base, max_entries and shards (the
// layout's offsets of the directory, the sharded rows and the single words;
// r; log2 of the slots): make it once, on the host or the device, and keep
// it.
struct hash_geom {
	uint64_t base, max_entries, shards;
	uint64_t dir, rows, single; // offsets from base
	uint64_t r; // rows below r are sharded, rows from r on single words
	uint32_t log_slots;
};
__host__ __device__ inline hash_geom make_hash_geom(uint64_t base, uint64_t max_entries,
						    uint64_t shards)
{
	const bpftime_devhash::layout l = bpftime_devhash::layout_for(max_entries, shards);
	return hash_geom{ base, max_entries, shards, l.dir, l.rows, l.single, l.r, l.log_slots };
}

// The calling thread's address of key's value (8 bytes), as the emitter's
// hash_lookup: the key's home slot and one relaxed load of its header; live
// with key: the thread's (SM group, lane) shard of the row below r, the row's
// single word from r on; empty: 0; anything else (another key, a claim in
// flight, refused, opaque): the device functions' walk. 0: the key absent,
// its claim in flight, refused, or no device copy.
__device__ __forceinline__ uint64_t hash_slot(const hash_geom &h, uint32_t key)
{
	namespace dh = bpftime_devhash;
	if (h.base == 0)
		return 0;
	const uint64_t home = ((uint64_t(key) ^ dh::SEED) * dh::HASH_MUL) >> (64 - h.log_slots);
	const uint64_t hd =
		gpu_maps_ptx::ld_relaxed(gpu_maps_ptx::to_global(h.base + h.dir + home * 8));
	if ((hd & dh::STATE_MASK) == dh::ST_LIVE && (uint32_t)(hd >> dh::KEY_SHIFT) == key) {
		const uint32_t row = (uint32_t)(hd >> dh::ROW_SHIFT) & (uint32_t)dh::ROW_MASK;
		if (h.r < h.max_entries && row >= (uint32_t)h.r)
			return h.base + h.single + (uint64_t)(row - (uint32_t)h.r) * 8;
		const uint32_t shard =
			((gpu_maps_ptx::smid() & (uint32_t)(h.shards / 32 - 1)) << 5) |
			gpu_maps_ptx::laneid();
		return h.base + h.rows + (uint64_t)(row * (uint32_t)h.shards + shard) * 8;
	}
	if ((hd & dh::STATE_MASK) == dh::ST_EMPTY)
		return 0;
	return devhash_impl::__bpftime_devhash_lookup(h.base, key, h.max_entries, h.shards);
}

// Inserts key with value added into the caller's shard (BPF_NOEXIST): 0
// inserted; -17 the key exists (or another thread's insert of it did not
// finish within the bound); -7 the map is full (the key is refused from then
// on); -1 no device copy. A call of the device functions: rare (once per key).
__device__ __forceinline__ int64_t hash_insert(const hash_geom &h, uint32_t key, uint64_t value)
{
	uint64_t v = value;
	return (int64_t)devhash_impl::__bpftime_devhash_insert(h.base, key, (uint64_t)&v,
							       1 /* BPF_NOEXIST */,
							       h.max_entries, h.shards);
}

// Adds v to key's value, inserting the key (with v) when it is absent: the
// counting pattern. 0 done; -7 the map is full; -17 another thread's insert
// of key did not finish within the bound (v not added); -1 no device copy.
__device__ __forceinline__ int64_t hash_add(const hash_geom &h, uint32_t key, uint64_t v)
{
	uint64_t slot = hash_slot(h, key);
	if (slot == 0) {
		const int64_t r = hash_insert(h, key, v);
		if (r != -17)
			return r;
		slot = hash_slot(h, key);
		if (slot == 0)
			return -17;
	}
	slot_add(slot, v);
	return 0;
}

// ------------------------------------------- the record stream (1534)

// One count on a refusal row of the stream at g, on the SM group's word: the
// address of recstream.cu's count_row, in the form whose machine code the
// NVBit measurements were taken with.
__device__ __forceinline__ void count_refusal(uint64_t g, uint32_t row)
{
	using namespace bpftime_recstream;
	recstream_impl::red_add(g + counter_offset(row, 0) +
					(uint64_t)(gpu_maps_ptx::smid() & (CTR_SM_GROUPS - 1)) *
						CTR_LANES * 8,
				1);
}

// The emit's W2-W4 inline: the same protocol as __bpftime_recstream_emit after
// its W1 (the caller's hint is the only W1): W2 the acquire add that reserves
// the slot (closed, or the index at or past CAP: counted by the word itself),
// W3 the record's words stored weak into the slot (store(slot), the words
// after the commit word), W4 the release store of the commit. Under a host's
// register cap (NVBit's 24) the call of the emit and the record copied
// through local memory cost about 47 local-memory operations against 16
// inline, and the inline form matched NVBit's channel; PTX hosts keep the
// call (inlining it there gained nothing). store(slot) returns the words it
// stored. 0 written; -28 no room; -11 closed.
template <class Store>
__device__ __forceinline__ int64_t emit_reserved(uint64_t g, uint64_t geom, Store store)
{
	using namespace bpftime_recstream;
	using namespace recstream_impl;
	const uint64_t cap = geom_cap(geom);
	const uint64_t o = reserve(g + WORD_OFF);
	if (is_closed(o))
		return RET_EAGAIN;
	const uint64_t i = count_of(o);
	if (i >= cap)
		return RET_ENOSPC;
	const uint64_t slot =
		g + slot_offset(cap, geom_s_words(geom) * 8, (uint32_t)buf_of(o), i);
	const uint64_t words = store(slot);
	st_release(slot, make_commit(lap_of(o), words, i));
	return RET_OK;
}

// W2-W4 for a record at rec (8-aligned, geom's record words).
__device__ __forceinline__ int64_t emit_inline(uint64_t g, uint64_t geom,
						const void *rec)
{
	return emit_reserved(g, geom, [&](uint64_t slot) -> uint64_t {
		const uint64_t words = bpftime_recstream::geom_rec_words(geom);
		const uint64_t *src = (const uint64_t *)rec;
		for (uint64_t k = 0; k < words; k++)
			recstream_impl::st_weak(slot + 8 + 8 * k, src[k]);
		return words;
	});
}

// W2-W4 for a record of N words passed by value: stored weak from registers.
template <int N>
__device__ __forceinline__ int64_t emit_words(uint64_t g, uint64_t geom, const uint64_t (&w)[N])
{
	return emit_reserved(g, geom, [&](uint64_t slot) -> uint64_t {
#pragma unroll
		for (int k = 0; k < N; k++)
			recstream_impl::st_weak(slot + 8 + 8 * k, w[k]);
		return N;
	});
}

// Drop mode: the hint (W1: the stream's word, loaded relaxed; a closed
// stream, or one whose count is at its cap, is counted on its row, CLOSED or
// FULL, and refused, -11 or -28), then emit(g) for W2-W4.
template <class Emit>
__device__ __forceinline__ int64_t drop_mode_output(uint64_t base, uint64_t geom, Emit emit)
{
	using namespace bpftime_recstream;
	const uint64_t g = recstream_impl::to_global(base);
	const uint64_t v = recstream_impl::ld_relaxed(g + WORD_OFF);
	const bool closed = (v & W_CLOSED) != 0;
	const uint64_t cap = geom_cap(geom);
	if (closed || (v >> W_COUNT_SHIFT) >= cap) {
		count_refusal(g, closed ? CTR_CLOSED : CTR_FULL);
		return closed ? RET_EAGAIN : RET_ENOSPC;
	}
	return emit(g);
}

// One record of the stream (rec: 8-aligned, the record's bytes as geom
// says). 0 written; -28 no room (counted); -11 the stream is closed
// (counted).
__device__ __forceinline__ int64_t record_output(uint64_t base, uint64_t geom,
						 const void *rec)
{
	return drop_mode_output(base, geom,
				[&](uint64_t g) { return emit_inline(g, geom, rec); });
}

// record_output with the record as N 64-bit words passed by value (N fixed at
// compile time, as geom's record words): an nvcc-compiled probe keeps them in
// registers. A record built in a struct and passed by pointer is read here as
// 64-bit words, which keeps the struct in local memory (NVBit block_sched:
// 6.5 against 8.3 t/s). 0 written; -28 no room (counted); -11 the stream is
// closed (counted).
template <int N>
__device__ __forceinline__ int64_t record_output_words(uint64_t base, uint64_t geom,
							const uint64_t (&w)[N])
{
	return drop_mode_output(base, geom,
				[&](uint64_t g) { return emit_words(g, geom, w); });
}

// The hint in wait mode, for a closed stream (the word v has W_CLOSED): one
// count on CLOSED; the caller refuses (-11).
__device__ __forceinline__ bool closed_at_hint(uint64_t g, uint64_t v)
{
	using namespace bpftime_recstream;
	if ((v & W_CLOSED) == 0)
		return false;
	count_refusal(g, CTR_CLOSED);
	return true;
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
	if (closed_at_hint(g, w))
		return RET_EAGAIN;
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
// in the writer).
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
	if (closed_at_hint(g, v))
		return RET_EAGAIN;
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
