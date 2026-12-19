// The record stream's GPU functions (BPF_MAP_TYPE_GPU_RECORD_STREAM_MAP,
// 1534, stage one; results gpu/rec-design-20261129, STAGE1.md section 3 and
// designs/DESIGN-v2.md 3.2-3.3), on the block layout of
// ../gpu_recstream_layout.h.
//
// Shipped as ../recstream_ptx.h (make -C gpu_maps/layout/recstream):
// the routing pass puts this text at the start of a patched module that
// calls these functions; it is never part of the shared trampoline, which
// stays sm_61-legal. Three functions, u64 parameters and results:
//   __bpftime_recstream_emit(base, geom, ptr)
//     one bpf_perf_event_output of the record at ptr (a generic address,
//     8-aligned: the routing pass decides that), geom = make_geom(CAP, S / 8,
//     record words). 0 reserved and committed; -28 no slot (the word's
//     overshoot, or the FULL row); -11 the word is closed (the word, or the
//     CLOSED row); -95 no block (not reached: the pass throws instead)
//   __bpftime_recstream_count(base, row)
//     one count in a refusal row decided at patch time: SIZE -7, ALIGN -14,
//     NORING -105, UNROUTED -95 (any other row: -22, nothing counted)
//   __bpftime_recstream_layout_fp()
//     the layout fingerprint this text was built with
//
// The writer (SPEC 3.2 with NSH = 1): W1 a strong relaxed load of the word,
// a hint only (closed: F2; COUNT >= CAP: F1); W2 atom.acquire add of 0x40,
// which selects the buffer and reserves the slot in one read-modify-write
// (closed or i >= CAP: counted by the word itself; acquire only: it orders
// this lap's stores after the scan that freed the slot, through the switch's
// acq_rel exchange; nothing reads through a release on the word, whose
// readers use only its values, and the record is published by W4); W3 the record's words,
// generic 8-byte loads from the caller, weak 8-byte stores into the slot this
// thread alone holds in this lap; W4 the commit word with st.release. F1 and
// F2 are one red.relaxed each on their counter row's word of the SM group
// (counter_shard_sm; plan step S6), and so are __bpftime_recstream_count's
// rows. Every attempt performs exactly one count: W2's add or one counter add.
// The routing pass puts W1 (the hint, F1, F2) inline before the emit call
// (rec_output); emit keeps its own W1 for the word filling or closing between
// the two.
//
// Controls for the tests (BPFTIME_RECSTREAM_FAULT): 1 W2 as a relaxed load
// and a later relaxed store (reservations lost and slots handed out twice);
// 2 F1 returns without counting; 3 counts on the (SM, lane) slot instead of
// the SM group's word. BPFTIME_RECSTREAM_TEST_NO_HINT (tests
// only): no W1, every attempt reaches W2, as a hint read before the word
// filled or closed (C3's stale hint). BPFTIME_RECSTREAM_TEST_STALL (tests
// only): the first writer of a chosen slot of a chosen buffer (up to two
// stalls, HDR_TEST_STALL) returns after W3 without W4 and leaves its slot
// and commit word in that stall's HDR_TEST_SLOT and HDR_TEST_COMMIT; the
// test commits it later from another kernel, as a writer stalled between W3
// and W4 would (a kernel that never ends would hold the stream of every
// kernel queued behind it).
#include <cstdint>
#ifndef __NVCC__
// clang without CUDA's headers (the shipped PTX); nvcc (a host that compiles
// its probes, device/gpu_maps.cuh) has these already
#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#endif
#include "../gpu_recstream_layout.h"

#ifndef BPFTIME_RECSTREAM_FAULT
#define BPFTIME_RECSTREAM_FAULT 0
#endif

namespace recstream_impl
{
using namespace bpftime_recstream;
typedef uint64_t u64;
typedef uint32_t u32;

// ----------------------------------------------------------- PTX forms
static __device__ __forceinline__ u64 to_global(u64 p)
{
	u64 g;
	asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(p));
	return g;
}
static __device__ __forceinline__ u64 ld_relaxed(u64 a)
{
	u64 v;
	asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];"
		     : "=l"(v)
		     : "l"(a)
		     : "memory");
	return v;
}
static __device__ __forceinline__ u64 atom_add_acquire(u64 a, u64 v)
{
	u64 o;
	asm volatile("atom.acquire.gpu.global.add.u64 %0, [%1], %2;"
		     : "=l"(o)
		     : "l"(a), "l"(v)
		     : "memory");
	return o;
}
#ifdef BPFTIME_RECSTREAM_TEST_STALL
static __device__ __forceinline__ u64 cas_relaxed(u64 a, u64 cmp, u64 nv)
{
	u64 o;
	asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;"
		     : "=l"(o)
		     : "l"(a), "l"(cmp), "l"(nv)
		     : "memory");
	return o;
}
#endif
#if BPFTIME_RECSTREAM_FAULT == 1 || defined(BPFTIME_RECSTREAM_TEST_STALL)
static __device__ __forceinline__ void st_relaxed(u64 a, u64 v)
{
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
#endif
static __device__ __forceinline__ void red_add(u64 a, u64 v)
{
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(a),
		     "l"(v)
		     : "memory");
}
static __device__ __forceinline__ void st_release(u64 a, u64 v)
{
	asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
// W3: the caller's record (generic: a frame slot of the probe) and the slot
// (global), plain 8-byte accesses.
static __device__ __forceinline__ u64 ld_generic(u64 a)
{
	u64 v;
	asm volatile("ld.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ void st_weak(u64 a, u64 v)
{
	asm volatile("st.global.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ u32 smid()
{
	u32 r;
	asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
	return r;
}
static __device__ __forceinline__ u32 laneid()
{
	u32 r;
	asm volatile("mov.u32 %0, %%laneid;" : "=r"(r));
	return r;
}
static __device__ __forceinline__ void count_row(u64 g, u32 row)
{
#if BPFTIME_RECSTREAM_FAULT == 3
	red_add(g + counter_offset(row, counter_shard(smid(), laneid())), 1);
#else
	red_add(g + counter_offset(row, counter_shard_sm(smid())), 1);
#endif
}
} // namespace recstream_impl

using namespace recstream_impl;

extern "C" __device__ __noinline__ u64 __bpftime_recstream_emit(u64 base,
								u64 geom,
								u64 ptr)
{
	if (base == 0)
		return (u64)RET_EOPNOTSUPP;
	const u64 g = to_global(base);
	const u64 cap = geom_cap(geom);
	const u64 wa = g + WORD_OFF;
#ifndef BPFTIME_RECSTREAM_TEST_NO_HINT
	// W1: the hint
	const u64 v = ld_relaxed(wa);
	if (is_closed(v)) {
		count_row(g, CTR_CLOSED); // F2
		return (u64)RET_EAGAIN;
	}
	if (count_of(v) >= cap) {
#if BPFTIME_RECSTREAM_FAULT != 2
		count_row(g, CTR_FULL); // F1
#endif
		return (u64)RET_ENOSPC;
	}
#endif
	// W2: select the buffer and reserve the slot
#if BPFTIME_RECSTREAM_FAULT == 1
	const u64 o = ld_relaxed(wa);
	st_relaxed(wa, o + W_ADD);
#else
	const u64 o = atom_add_acquire(wa, W_ADD);
#endif
	if (is_closed(o))
		return (u64)RET_EAGAIN;
	const u64 i = count_of(o);
	if (i >= cap)
		return (u64)RET_ENOSPC;
	// W3: the record's words into the slot
	const u64 words = geom_rec_words(geom);
	const u64 slot =
		g + slot_offset(cap, geom_s_words(geom) * 8, (u32)buf_of(o), i);
	for (u64 k = 0; k < words; k++)
		st_weak(slot + 8 + 8 * k, ld_generic(ptr + 8 * k));
#ifdef BPFTIME_RECSTREAM_TEST_STALL
	// tests only: the first writer of a stall's slot and buffer (any lap)
	// stops here, between W3 and W4; its W4 is left to a later kernel
	for (u32 k = 0; k < TEST_STALLS; k++) {
		const u64 key = test_stall_key(buf_of(o), i);
		const u64 sa =
			g + header_offset(HDR_TEST_STALL + TEST_STALL_STRIDE * k);
		if (ld_relaxed(sa) == key && cas_relaxed(sa, key, 0) == key) {
			st_relaxed(g + header_offset(HDR_TEST_SLOT +
						     TEST_STALL_STRIDE * k),
				   slot);
			st_relaxed(g + header_offset(HDR_TEST_COMMIT +
						     TEST_STALL_STRIDE * k),
				   make_commit(lap_of(o), words, i));
			return (u64)RET_OK;
		}
	}
#endif
	// W4: the commit
	st_release(slot, make_commit(lap_of(o), words, i));
	return (u64)RET_OK;
}

extern "C" __device__ __noinline__ u64 __bpftime_recstream_count(u64 base,
								 u64 row)
{
	const u64 ret = row == CTR_SIZE	    ? (u64)RET_E2BIG :
			row == CTR_ALIGN    ? (u64)RET_EFAULT :
			row == CTR_NORING   ? (u64)RET_ENOBUFS :
			row == CTR_UNROUTED ? (u64)RET_EOPNOTSUPP :
					      (u64)(int64_t)-22;
	if (base == 0 || (row != CTR_SIZE && row != CTR_ALIGN &&
			  row != CTR_NORING && row != CTR_UNROUTED))
		return ret;
	count_row(to_global(base), (u32)row);
	return ret;
}

extern "C" __device__ __noinline__ u64 __bpftime_recstream_layout_fp()
{
	return RECSTREAM_LAYOUT_FP;
}
