// The record stream's overflow channel (wait-when-full mode; layout and
// protocol: ../gpu_recwait_layout.h). Shipped as ../recwait_ptx.h
// (make -C layout/recwait): RECWAIT_PTX, the writer for a patched module's
// start (maps in the mode only), and RECWAIT_MODULE_PTX, the flush kernel's
// module the host loads. probes compiled by nvcc include this file through
// device/gpu_maps.cuh.
//
//   __gpu_maps_recwait_put(ctl, words, ptr, from): one record of `words`
//     8-byte words at the generic, 8-aligned ptr. 0 written; -11 dropped
//     (GONE); -95 no channel.
//   gpu_maps_recwait_flush(ctl): one thread; seals a non-empty round that no
//     writer has crossed, rings it and reopens it after the host's answer.
//
// Memory order: a writer reserves with an acquire add on HEAD, stores its
// record, then its release add on TAIL (gpu); the crossing writer (or the
// flush) acquires TAIL, then rings with a system-scope release store; the
// host acquires the doorbell before reading the data, and clears it with a
// release store after; the crosser acquires the clear, then stores TAIL 0 and
// releases HEAD 0 (the reopen), which the next reservation acquires.
//
// Bounds: every wait ends (CUDA guarantees eventual progress only inside a
// thread-block cluster). The crosser waits for the writers inside its round
// at most the bound; a writer waits for the reopen at most twice the bound
// without host progress (BEAT); either sets GONE at its bound (DC_TIMEOUTS).
#include <cstdint>
#ifndef __NVCC__
#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#endif
#include "../gpu_recwait_layout.h"

#ifndef GPU_MAPS_RECWAIT_FAULT
#define GPU_MAPS_RECWAIT_FAULT 0 // tests: 1 = the crosser never rings; 2 = one writer never publishes
#endif

namespace recwait_impl
{
using namespace gpu_maps_recwait;
typedef uint64_t u64;

static __device__ __forceinline__ u64 g(u64 p)
{
	u64 r;
	asm("cvta.to.global.u64 %0, %1;" : "=l"(r) : "l"(p));
	return r;
}
static __device__ __forceinline__ u64 ld_c(u64 a) // constants of the block
{
	u64 v;
	asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ u64 ld_acq_gpu(u64 a)
{
	u64 v;
	asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ u64 ld_rlx_sys(u64 a)
{
	u64 v;
	asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ u64 ld_acq_sys(u64 a)
{
	u64 v;
	asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ void st_rlx_sys(u64 a, u64 v)
{
	asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ void st_rel_sys(u64 a, u64 v)
{
	asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ void st_rlx_gpu(u64 a, u64 v)
{
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ void st_rel_gpu(u64 a, u64 v)
{
	asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
// HEAD's reservation: acquire, so a writer's stores into a reused round come
// after the host's reads of it (the host's release clear, the crosser's
// acquire of it, then its release of HEAD 0 that this add reads from)
static __device__ __forceinline__ u64 add_acq_gpu(u64 a, u64 v)
{
	u64 o;
	asm volatile("atom.acquire.gpu.global.add.u64 %0, [%1], %2;" : "=l"(o) : "l"(a), "l"(v) : "memory");
	return o;
}
static __device__ __forceinline__ void red_rel_gpu(u64 a, u64 v)
{
	asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ void red_rlx(u64 a, u64 v)
{
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ u64 cas_rlx_gpu(u64 a, u64 cmp, u64 nv)
{
	u64 o;
	asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(o) : "l"(a), "l"(cmp), "l"(nv) : "memory");
	return o;
}
static __device__ __forceinline__ u64 ld_gen(u64 a)
{
	u64 v;
	asm volatile("ld.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ void st_g(u64 a, u64 v)
{
	asm volatile("st.global.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ u64 now()
{
	u64 t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}
static __device__ __forceinline__ void pause(unsigned ns)
{
	asm volatile("nanosleep.u32 %0;" ::"r"(ns));
}

// The ring and the wait for the host's answer by the round's owner (the
// crossing writer or the flush), n > 0 bytes in the round; then the
// reopen. false: GONE (seen, or set here at the bound), the round stays
// sealed.
static __device__ __forceinline__ bool give_up(u64 c, u64 bell)
{
	st_rlx_sys(bell + B_GONE, 1);
	red_rlx(c + dc_offset(DC_TIMEOUTS), 1);
	return false;
}
static __device__ __forceinline__ bool ring_round(u64 c, u64 bell, u64 n)
{
	const u64 bound = ld_c(c + C_WAIT_NS);
	// the writers inside the round: short, but bounded (a writer that does
	// not progress leaves its round unrung: GONE, the round counted at exit)
	u64 t0 = now();
	while (ld_acq_gpu(c + C_TAIL) != n) {
		if (ld_rlx_sys(bell + B_GONE) != 0)
			return false;
		if (now() - t0 > bound)
			return give_up(c, bell);
		pause(32);
	}
#if GPU_MAPS_RECWAIT_FAULT != 1
	st_rel_sys(bell + B_DOORBELL, n);
#endif
	red_rlx(c + dc_offset(DC_RINGS), 1);
	t0 = now();
	u64 beat = ld_rlx_sys(bell + B_BEAT);
	while (ld_acq_sys(bell + B_DOORBELL) != 0 ||
	       GPU_MAPS_RECWAIT_FAULT == 1) {
		if (ld_rlx_sys(bell + B_GONE) != 0)
			return false;
		const u64 b = ld_rlx_sys(bell + B_BEAT);
		if (b != beat) {
			beat = b; // the host is draining: the bound restarts
			t0 = now();
		} else if (now() - t0 > bound) {
			st_rlx_sys(bell + B_GONE, 1);
			return false;
		}
		pause(256);
	}
	st_rlx_gpu(c + C_TAIL, 0);
	st_rel_gpu(c + C_HEAD, 0);
	return true;
}

// C linkage inside the namespace: no using-directive at file scope, so this
// text can sit beside recstream.cu's in one translation unit
extern "C" __device__ __noinline__ u64 __gpu_maps_recwait_put(u64 ctl, u64 words,
							      u64 ptr, u64 from)
{
	if (ctl == 0)
		return (u64)gpu_maps_recwait::RET_EOPNOTSUPP;
	const u64 c = g(ctl);
	const u64 bell = g(ld_c(c + C_BELL));
	red_rlx(c + dc_offset(from == FROM_HINT ? DC_FROM_HINT : DC_FROM_EMIT), 1);
	if (ld_rlx_sys(bell + B_GONE) != 0) {
		red_rlx(c + dc_offset(DC_DROP_GONE), 1);
		return (u64)gpu_maps_recwait::RET_EAGAIN;
	}
	const u64 data = g(ld_c(c + C_DATA));
	const u64 round = ld_c(c + C_ROUND);
	const u64 slot = ld_c(c + C_SLOT);
	bool waited = false;
	for (;;) {
		const u64 cur = add_acq_gpu(c + C_HEAD, slot);
		if (cur + slot <= round) {
#if GPU_MAPS_RECWAIT_FAULT == 2
			// tests: the first writer of the second slot of the first
			// round never publishes (a writer that does not progress)
			if (cur == slot && !waited && ld_c(c + C_STALLED) == 0 &&
			    cas_rlx_gpu(c + C_STALLED, 0, 1) == 0)
				return (u64)gpu_maps_recwait::RET_OK;
#endif
			if (cur == 0)
				st_rlx_sys(bell + B_DIRTY, 1);
			const u64 s = data + cur;
			for (u64 k = 0; k < words; k++)
				st_g(s + 8 + 8 * k, ld_gen(ptr + 8 * k));
			st_g(s, words);
			red_rel_gpu(c + C_TAIL, slot);
			red_rlx(c + dc_offset(DC_WRITTEN), 1);
			if (waited)
				red_rlx(c + dc_offset(DC_WAITS), 1);
			return (u64)gpu_maps_recwait::RET_OK;
		}
		waited = true;
		if (cur <= round) {
			// the crossing writer: this round is ours to ring
			if (!ring_round(c, bell, cur)) {
				red_rlx(c + dc_offset(DC_DROP_GONE), 1);
				return (u64)gpu_maps_recwait::RET_EAGAIN;
			}
			continue;
		}
		// past the end: wait for the reopen, at most twice the bound
		// without the host's progress (the crosser's own waits come first)
		const u64 bound = ld_c(c + C_WAIT_NS);
		u64 t0 = now(), beat = ld_rlx_sys(bell + B_BEAT);
		while (ld_c(c + C_HEAD) > round) {
			bool gone = ld_rlx_sys(bell + B_GONE) != 0;
			if (!gone) {
				const u64 b = ld_rlx_sys(bell + B_BEAT);
				if (b != beat) {
					beat = b;
					t0 = now();
				} else if (now() - t0 > 2 * bound) {
					give_up(c, bell);
					gone = true;
				}
			}
			if (gone) {
				red_rlx(c + dc_offset(DC_DROP_GONE), 1);
				return (u64)gpu_maps_recwait::RET_EAGAIN;
			}
			pause(256);
		}
	}
}

#ifdef GPU_MAPS_RECWAIT_MODULE
// the host's module only (RECWAIT_MODULE_PTX)
extern "C" __global__ void gpu_maps_recwait_flush(u64 ctl)
{
	if (threadIdx.x != 0 || ctl == 0)
		return;
	const u64 c = g(ctl);
	const u64 bell = g(ld_c(c + C_BELL));
	const u64 round = ld_c(c + C_ROUND);
	for (;;) {
		const u64 h = ld_c(c + C_HEAD);
		if (h == 0 || h > round)
			break; // empty, or a crosser owns the round
		if (cas_rlx_gpu(c + C_HEAD, h, round + 1) == h) {
			red_rlx(c + dc_offset(DC_FLUSHES), 1);
			ring_round(c, bell, h);
			break;
		}
	}
	st_rel_sys(bell + B_FLUSHING, 0);
}

extern "C" __device__ uint64_t gpu_maps_recwait_layout_fp = 0x7265637761697431ull; // "recwait1"
#endif
} // namespace recwait_impl
