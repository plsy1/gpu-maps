// The record stream's reader kernels (1534, stage one; results
// gpu/rec-design-20261129, STAGE1.md section 4, designs/DESIGN-v2.md
// 4.3-4.5), on the block layout of ../gpu_recstream_layout.h.
//
// Shipped as a whole module in ../recstream_ptx.h (RECSTREAM_READER_PTX),
// loaded by the agent with cuModuleLoadData beside the application's modules.
// A pass is the switch kernel, then the scan kernel when the pass has grant,
// late_ok or final set, on the delivery's own stream; one pass in flight.
//
// bpftime_rec_switch(block, staging, pass, flags, cap, s): 96 threads.
//   Thread 0 owns the shard: the quiet test (a RETIRED buffer whose done
//   equals its n becomes FREE), the peek of the word, the first matching row
//   of STAGE1's table (X, S, E, H, B, C), its action on the word (every seal
//   and close one atom.acq_rel exchange, whose old value is the authority for
//   every count; a CLAMP one relaxed compare-and-swap), its bookkeeping, the
//   job words, the staging header. Threads 1-64 sum the 32 lane words of one
//   (counter row, SM group) into staging. Every reader-state access is a
//   strong relaxed .gpu access (done's store of 0 must be: SPEC 5.2).
// bpftime_rec_scan(block, staging, pass, cap, s): T threads, any grid,
//   striding by T over the job's slots (SPEC 4.4; one thread per slot when
//   T >= n). A job runs only if job_pass is this pass. Slot i < n[job_buf]:
//   acquire the commit word; this lap's and this slot's: copy the record
//   words to staging (the warp copies its valid slots' words together,
//   neighbouring lanes on neighbouring words, between two bar.warp.syncs),
//   take the slot with a relaxed compare-and-swap to 0, tag it; 0: tag 0,
//   never wait; another lap's commit: CHAIN_FAULT; anything
//   else: TAG_MISMATCH; a failed take: TAKE_FAULT (all three must stay 0).
//   The takes are counted into done[b] and taken once per warp and round (a
//   ballot over the warp's lanes; every thread runs the same rounds), after
//   every lane's take: only a later pass's switch kernel reads them, after
//   this kernel has ended.
// The staging header shows the state after the row (see the layout header's
// SH_ words); its fault counts are those of earlier passes' scans.
//
// bpftime_rec_reader_layout_fp: RECSTREAM_LAYOUT_FP as this module was built
// (the agent compares it with its own before using the module).
//
// Controls for the tests (BPFTIME_RECSTREAM_READER_FAULT): 1 no quiet test
// (a RETIRED buffer is freed whatever done is); 2 every exchange of the word
// (seal, close, harvest) as a load, a pause and a store; 3 the CLAMP as a
// pause and a store.
#include <__clang_cuda_builtin_vars.h>
#include <cstdint>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(n) __attribute__((launch_bounds(n)))
#include "../gpu_recstream_layout.h"

#ifndef BPFTIME_RECSTREAM_READER_FAULT
#define BPFTIME_RECSTREAM_READER_FAULT 0
#endif

namespace recstream_reader
{
using namespace bpftime_recstream;
typedef uint64_t u64;
typedef uint32_t u32;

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
static __device__ __forceinline__ void st_relaxed(u64 a, u64 v)
{
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
static __device__ __forceinline__ u64 ld_acquire(u64 a)
{
	u64 v;
	asm volatile("ld.acquire.gpu.global.b64 %0, [%1];"
		     : "=l"(v)
		     : "l"(a)
		     : "memory");
	return v;
}
static __device__ __forceinline__ u64 exch_acq_rel(u64 a, u64 v)
{
	u64 o;
#if BPFTIME_RECSTREAM_READER_FAULT == 2
	asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];"
		     : "=l"(o)
		     : "l"(a)
		     : "memory");
	asm volatile("nanosleep.u32 20000;" ::: "memory");
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
#else
	asm volatile("atom.acq_rel.gpu.global.exch.b64 %0, [%1], %2;"
		     : "=l"(o)
		     : "l"(a), "l"(v)
		     : "memory");
#endif
	return o;
}
static __device__ __forceinline__ u64 cas_relaxed(u64 a, u64 cmp, u64 nv)
{
	u64 o;
	asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;"
		     : "=l"(o)
		     : "l"(a), "l"(cmp), "l"(nv)
		     : "memory");
	return o;
}
// the CLAMP's compare-and-swap (control 3: a pause and a plain store)
static __device__ __forceinline__ u64 clamp_cas(u64 a, u64 cmp, u64 nv)
{
#if BPFTIME_RECSTREAM_READER_FAULT == 3
	asm volatile("nanosleep.u32 20000;" ::: "memory");
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(nv)
		     : "memory");
	return cmp;
#else
	return cas_relaxed(a, cmp, nv);
#endif
}
static __device__ __forceinline__ void red_add(u64 a, u64 v)
{
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(a),
		     "l"(v)
		     : "memory");
}
// the payload and staging: plain 8-byte accesses
static __device__ __forceinline__ u64 ld_weak(u64 a)
{
	u64 v;
	asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ void st_weak(u64 a, u64 v)
{
	asm volatile("st.global.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}

static __device__ __forceinline__ u32 popc(u32 v)
{
	return (u32)__builtin_popcount(v);
}

struct reader_state {
	u64 g;
	__device__ u64 get(u32 w) const
	{
		return ld_relaxed(g + rs_offset(w));
	}
	__device__ void set(u32 w, u64 v) const
	{
		st_relaxed(g + rs_offset(w), v);
	}
	__device__ void add(u32 w, u64 v) const
	{
		if (v)
			set(w, get(w) + v);
	}
};
} // namespace recstream_reader

using namespace recstream_reader;

extern "C" __device__ u64 bpftime_rec_reader_layout_fp = RECSTREAM_LAYOUT_FP;

extern "C" __global__ void __launch_bounds__(96)
	bpftime_rec_switch(u64 block, u64 staging, u64 pass, u32 flags, u64 cap,
			   u64 s)
{
	(void)s;
	const u64 g = to_global(block);
	const u64 st = to_global(staging);
	const u32 t = threadIdx.x;
	if (t >= 1 && t <= NUM_CTR_ROWS * CTR_SM_GROUPS) {
		const u32 row = (t - 1) / CTR_SM_GROUPS,
			  grp = (t - 1) % CTR_SM_GROUPS;
		u64 sum = 0;
		for (u32 lane = 0; lane < CTR_LANES; lane++)
			sum += ld_relaxed(g + counter_offset(row, grp * CTR_LANES +
								  lane));
		st_weak(st + staging_counter_offset(row, grp), sum);
		return;
	}
	if (t != 0)
		return;
	const reader_state r{ g };
	const bool grant = flags & SW_GRANT, late_ok = flags & SW_LATE_OK,
		   final = flags & SW_FINAL;
	// 1. the quiet test
	u64 state[2], n[2], done[2];
	for (u32 b = 0; b < 2; b++) {
		state[b] = r.get(rs_state(b));
		n[b] = r.get(rs_n(b));
		done[b] = r.get(rs_done(b));
#if BPFTIME_RECSTREAM_READER_FAULT == 1
		if (state[b] == BS_RETIRED) {
#else
		if (state[b] == BS_RETIRED && done[b] == n[b]) {
#endif
			state[b] = BS_FREE;
			r.set(rs_state(b), BS_FREE);
		}
	}
	// 2. decide and act
	const u64 wa = g + WORD_OFF;
	u64 open = r.get(RS_OPEN), closed = r.get(RS_CLOSED);
	const u32 A = (u32)(open & 1), O = 1 - A;
	const u64 peek = ld_relaxed(wa);
	const u64 c = count_of(peek);
	u32 row;
	if (closed)
		row = ROW_C;
	else if (final)
		row = ROW_X;
	else if (state[O] == BS_FREE && c > 0 && grant)
		row = ROW_S;
	else if (c == 0)
		row = ROW_E;
	else if (state[O] == BS_FREE)
		row = ROW_H;
	else
		row = ROW_B;
	u32 job_kind = JOB_NONE;
	u32 job_buf = (u32)r.get(RS_JOB_BUF);
	u64 left = 0, over = 0, closed_cur = 0, reserved = 0, seals = 0;
	bool clamp_tried = false, clamp_ok = false;
	auto seal_a = [&](u64 old) {
		const u64 cnt = count_of(old);
		const u64 na = cnt < cap ? cnt : cap;
		n[A] = na;
		reserved += na;
		over += cnt - na;
		state[A] = BS_RETIRED;
		done[A] = 0;
		seals++;
		r.set(rs_n(A), na);
		r.set(rs_done(A), 0); // a strong store (SPEC 5.2)
		r.set(rs_state(A), BS_RETIRED);
	};
	switch (row) {
	case ROW_X: {
		const u64 old = exch_acq_rel(wa, W_CLOSED_WORD);
		seal_a(old);
		closed = 1;
		r.set(RS_CLOSED, 1);
		if (n[A] > 0) {
			job_kind = JOB_FIRST;
			job_buf = A;
		}
		break;
	}
	case ROW_S: {
		const u64 lap = r.get(rs_lap(O)) + 1;
		const u64 old = exch_acq_rel(wa, make_word(0, lap, false, O));
		seal_a(old);
		// the offer of O
		const u64 epoch = r.get(RS_EPOCH) + 1;
		r.set(rs_lap(O), lap);
		r.set(rs_state(O), BS_ACTIVE);
		state[O] = BS_ACTIVE;
		r.set(RS_EPOCH, epoch);
		r.set(rs_ep(O), epoch);
		open = O;
		r.set(RS_OPEN, O);
		job_kind = JOB_FIRST;
		job_buf = A;
		break;
	}
	case ROW_E:
		if (state[O] == BS_RETIRED && late_ok) {
			job_kind = JOB_RESCAN;
			job_buf = O;
		}
		break;
	case ROW_H:
	case ROW_B:
		left = c;
		if (c > cap) {
			clamp_tried = true;
			if (clamp_cas(wa, peek, with_count(peek, cap)) == peek) {
				clamp_ok = true;
				over += c - cap;
				left = cap;
			}
		}
		if (row == ROW_B && late_ok) {
			job_kind = JOB_RESCAN;
			job_buf = O;
		}
		break;
	case ROW_C:
		if (c > 0) {
			const u64 old = exch_acq_rel(wa, W_CLOSED_WORD);
			closed_cur += count_of(old);
		}
		if (late_ok) {
			const bool p0 = state[0] == BS_RETIRED,
				   p1 = state[1] == BS_RETIRED;
			if (p0 || p1) {
				job_kind = JOB_RESCAN;
				job_buf = p0 && p1 ? 1 - (job_buf & 1) :
					  p0	   ? 0 :
						     1;
			}
		}
		break;
	}
	r.add(RS_RESERVED, reserved);
	r.add(RS_OVER, over);
	r.add(RS_CLOSED_CUR, closed_cur);
	r.add(RS_SEALS, seals);
	// 3. publish: the job words, then the staging header
	r.set(RS_JOB_PASS, pass);
	r.set(RS_JOB_KIND, job_kind);
	r.set(RS_JOB_BUF, job_buf);
	auto put = [&](u32 w, u64 v) { st_weak(st + staging_header_offset(w), v); };
	put(SH_PASS, pass);
	put(SH_INFO, info_word(row, job_kind, job_buf, (u32)open, (u32)closed,
			       (u32)state[0], (u32)state[1], clamp_tried,
			       clamp_ok));
	put(SH_JOB_LAP, r.get(rs_lap(job_buf)));
	put(SH_JOB_EP, r.get(rs_ep(job_buf)));
	put(SH_N0, n[0]);
	put(SH_N1, n[1]);
	put(SH_DONE0, done[0]);
	put(SH_DONE1, done[1]);
	put(SH_LEFT, left);
	put(SH_RESERVED, r.get(RS_RESERVED));
	put(SH_OVER, r.get(RS_OVER));
	put(SH_CLOSED_CUR, r.get(RS_CLOSED_CUR));
	put(SH_SEALS, r.get(RS_SEALS));
	put(SH_TAKEN, r.get(RS_TAKEN));
	put(SH_EPOCH, r.get(RS_EPOCH));
	put(SH_PEEK, peek);
	for (u32 k = 0; k < 3; k++)
		st_weak(st + staging_fault_offset(k),
			ld_relaxed(g + header_offset(HDR_TAKE_FAULT + k)));
}

extern "C" __global__ void __launch_bounds__(256)
	bpftime_rec_scan(u64 block, u64 staging, u64 pass, u64 cap, u64 s)
{
	const u64 g = to_global(block);
	const u64 st = to_global(staging);
	const reader_state r{ g };
	// the job: the same for every thread (the switch kernel has ended)
	u64 n = 0, L = 0;
	u32 b = 0;
	if (r.get(RS_JOB_PASS) == pass && r.get(RS_JOB_KIND) != JOB_NONE) {
		b = (u32)(r.get(RS_JOB_BUF) & 1);
		n = r.get(rs_n(b));
		n = n < cap ? n : cap;
		L = r.get(rs_lap(b)) & W_LAP_MASK;
	}
	const u64 T = (u64)gridDim.x * blockDim.x;
	const u64 t0 = (u64)blockIdx.x * blockDim.x + threadIdx.x;
	// the lanes this warp has (the block's last warp may be partial)
	const u32 warp0 = threadIdx.x & ~31u;
	const u32 lanes = blockDim.x - warp0 < 32 ? blockDim.x - warp0 : 32;
	const u32 warp_mask = lanes == 32 ? 0xffffffffu : (1u << lanes) - 1;
	const u32 lane = threadIdx.x & 31;
	const u32 wps = (u32)(s / 8); // payload words a slot holds
	for (u64 base = 0; base < n; base += T) {
		const u64 i = base + t0;
		const u64 i0 = i - lane; // the warp's first slot
		u32 took = 0, w = 0, ok = 0;
		u64 x = 0;
		if (i < n) {
			x = ld_acquire(g + slot_offset(cap, s, b, i)); // the commit word
			const u64 cw = commit_words(x);
			if (x == make_commit(L, cw, i) && cw >= 1 && cw <= wps) {
				ok = 1;
				w = (u32)cw;
			}
		}
		// the warp copies its valid slots' words together, neighbouring
		// lanes on neighbouring words: each lane's acquire is ordered
		// before the other lanes' loads by bar.warp.sync (memory ordering
		// among the threads taking part, PTX ISA), and every copy before
		// any lane's take by the second one
		const u32 okm = __nvvm_vote_ballot_sync(warp_mask, ok != 0);
		__nvvm_bar_warp_sync(warp_mask);
		if (okm != 0) {
			const u32 words = lanes * wps;
			for (u32 q0 = 0; q0 < words; q0 += lanes) { // the warp's lanes, not 32
				const u32 q = q0 + lane;
				const u32 sl = q < words ? q / wps : 0;
				const u32 ws = (u32)__nvvm_shfl_sync_idx_i32(warp_mask, (int)w, (int)sl, 0x1f);
				const u32 k = q % wps + 1;
				if (q < words && ((okm >> sl) & 1) && k <= ws)
					st_weak(st + staging_tag_offset(s, i0 + sl) + 8 * k,
						ld_weak(g + slot_offset(cap, s, b, i0 + sl) + 8 * k));
			}
		}
		__nvvm_bar_warp_sync(warp_mask);
		if (i < n) {
			const u64 slot = g + slot_offset(cap, s, b, i);
			const u64 tag = st + staging_tag_offset(s, i);
			if (ok) {
				if (cas_relaxed(slot, x, 0) == x) {
					st_weak(tag, x);
					took = 1;
				} else {
					st_weak(tag, 0);
					red_add(g + header_offset(HDR_TAKE_FAULT), 1);
				}
			} else {
				st_weak(tag, 0);
				if (x != 0) {
					const bool other_lap =
						is_committed(x) &&
						commit_lap(x) != L;
					red_add(g + header_offset(
							    other_lap ?
								    HDR_CHAIN_FAULT :
								    HDR_TAG_MISMATCH),
						1);
				}
			}
		}
		// count the takes once per warp, after every lane's take
		const u32 mask = __nvvm_vote_ballot_sync(warp_mask, took != 0);
		if ((threadIdx.x & 31) == 0 && mask != 0) {
			const u64 nt = popc(mask);
			red_add(g + rs_offset(rs_done(b)), nt);
			red_add(g + rs_offset(RS_TAKEN), nt);
		}
	}
}
