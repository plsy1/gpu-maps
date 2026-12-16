// Test kernels for the record stream's GPU functions (tests only: shipped as
// ../recstream_test_ptx.h, one whole module per build of recstream.cu).
//
// recstream_k_writers: thread t makes per_thread attempts, attempt
// a = first + t * per_thread + k, with a record of rec_words words, word 0 =
// a and word j = record_word(a, j), from a local array (a generic address of
// the thread's frame, as a probe's record), sleep_ns apart by the global
// timer (nanosleep may wake at once), the first after t * sleep_ns /
// n_threads, so the threads' attempts spread evenly over time; it stores each
// attempt's outcome at outcomes[a], counts the outcomes and, last, itself in
// H_THREADS.
// recstream_k_count: each thread calls __bpftime_recstream_count(block, row)
// once and stores the result. recstream_k_emit: one call with the given
// arguments (base 0 included). recstream_k_fp: the layout fingerprint.
// recstream_k_late_commit: the W4 the STALL build left out at stall k, if
// any (launched after the stalled writer's kernel has ended).
#include "recstream.cu"
// as CUDA's headers define it (built here without them)
#define __launch_bounds__(n) __attribute__((launch_bounds(n)))

namespace recstream_harness
{
using namespace recstream_impl;

struct wparams {
	u64 block; // the device block (generic address)
	u64 geom; // make_geom(CAP, S / 8, rec_words)
	u64 hctl; // harness counters, H_*
	u64 outcomes; // one byte per attempt, indexed by the attempt
	u64 first; // the first attempt of this launch
	u32 n_threads, per_thread;
	u32 sleep_ns; // between a thread's attempts (0: none)
	u32 pad;
};

// outcome codes
enum : u32 { OC_NONE = 0, OC_OK = 1, OC_ENOSPC = 2, OC_EAGAIN = 3, OC_OTHER = 4 };
enum : u32 { H_OK = 0, H_ENOSPC, H_EAGAIN, H_OTHER, H_N };
enum : u32 { H_THREADS = H_N, H_WORDS }; // threads finished

// A payload word the checker can recompute (never 0).
static __device__ __forceinline__ u64 record_word(u64 a, u32 j)
{
	return a * 0x9e3779b97f4a7c15ull + j * 0x632be59bd9b4e019ull + 1;
}
static __device__ __forceinline__ u64 globaltimer()
{
	u64 t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}
// at least ns nanoseconds
static __device__ __forceinline__ void pause_ns(u64 ns)
{
	const u64 t0 = globaltimer();
	while (globaltimer() - t0 < ns)
		asm volatile("nanosleep.u32 1000;" ::: "memory");
}
static __device__ __forceinline__ void hadd(u64 hctl, u32 i, u64 v)
{
	red_add(to_global(hctl) + 8ull * i, v);
}
} // namespace recstream_harness

using namespace recstream_harness;

extern "C" __global__ void __launch_bounds__(256)
	recstream_k_writers(wparams p)
{
	const u32 t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= p.n_threads)
		return;
	const u32 words = (u32)geom_rec_words(p.geom);
	u64 rec[MAX_RECORD_WORDS];
	u64 n[H_N] = {};
	if (p.sleep_ns > 0)
		pause_ns((u64)p.sleep_ns * t / p.n_threads);
	for (u32 k = 0; k < p.per_thread; k++) {
		const u64 a = p.first + (u64)t * p.per_thread + k;
		if (k > 0 && p.sleep_ns > 0)
			pause_ns(p.sleep_ns);
		rec[0] = a;
		for (u32 j = 1; j < words; j++)
			rec[j] = record_word(a, j);
		const u64 r = __bpftime_recstream_emit(p.block, p.geom, (u64)rec);
		const u32 oc = r == (u64)RET_OK	    ? (u32)OC_OK :
			       r == (u64)RET_ENOSPC ? (u32)OC_ENOSPC :
			       r == (u64)RET_EAGAIN ? (u32)OC_EAGAIN :
						      (u32)OC_OTHER;
		*(volatile unsigned char *)(p.outcomes + a) = (unsigned char)oc;
		n[oc - 1]++;
	}
	for (u32 i = 0; i < H_N; i++)
		if (n[i])
			hadd(p.hctl, i, n[i]);
	hadd(p.hctl, H_THREADS, 1);
}

extern "C" __global__ void recstream_k_count(u64 block, u64 row, u32 n_threads,
					     u64 out)
{
	const u32 t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= n_threads)
		return;
	((volatile u64 *)out)[t] = __bpftime_recstream_count(block, row);
}

extern "C" __global__ void recstream_k_emit(u64 block, u64 geom, u64 out)
{
	u64 rec[2] = { 7, 8 };
	((volatile u64 *)out)[0] =
		__bpftime_recstream_emit(block, geom, (u64)rec);
}

extern "C" __global__ void recstream_k_late_commit(u64 block, u32 k)
{
	const u64 g = to_global(block);
	const u32 d = TEST_STALL_STRIDE * (k % TEST_STALLS);
	const u64 slot = ld_relaxed(g + header_offset(HDR_TEST_SLOT + d));
	if (slot != 0)
		st_release(slot,
			   ld_relaxed(g + header_offset(HDR_TEST_COMMIT + d)));
}

extern "C" __global__ void recstream_k_fp(u64 out)
{
	((volatile u64 *)out)[0] = __bpftime_recstream_layout_fp();
}
