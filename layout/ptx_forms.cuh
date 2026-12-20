// The PTX instructions the device sources use, one inline wrapper per exact
// form (recstream/recstream.cu, recstream/recstream_reader.cu,
// devhash/devhash.cu, recwait/recwait.cu). Names: the operation and its
// order (relaxed, acquire, release, acq_rel), gpu scope unless _sys; 8-byte
// accesses to global addresses unless said otherwise. Forms that differ in
// any way (st.global.b64 against st.global.u64, nanosleep with or without
// the memory clobber) are separate wrappers, so each source's PTX is what
// its own wrappers gave.
//
// Also the definitions clang needs to compile these sources without CUDA's
// headers (the shipped PTX); nvcc (a host that compiles its probes,
// device/gpu_maps.cuh) has them already.
#ifndef GPU_MAPS_PTX_FORMS_CUH
#define GPU_MAPS_PTX_FORMS_CUH

#include <cstdint>
#ifndef __NVCC__
#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(n) __attribute__((launch_bounds(n)))
#endif

namespace gpu_maps_ptx
{
typedef uint64_t u64;
typedef uint32_t u32;

// a generic address as a global one
static __device__ __forceinline__ u64 to_global(u64 p)
{
	u64 g;
	asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(p));
	return g;
}

// ---- loads
static __device__ __forceinline__ u64 ld_relaxed(u64 a)
{
	u64 v;
	asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];"
		     : "=l"(v)
		     : "l"(a)
		     : "memory");
	return v;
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
static __device__ __forceinline__ u64 ld_relaxed_sys(u64 a)
{
	u64 v;
	asm volatile("ld.relaxed.sys.global.b64 %0, [%1];"
		     : "=l"(v)
		     : "l"(a)
		     : "memory");
	return v;
}
static __device__ __forceinline__ u64 ld_acquire_sys(u64 a)
{
	u64 v;
	asm volatile("ld.acquire.sys.global.b64 %0, [%1];"
		     : "=l"(v)
		     : "l"(a)
		     : "memory");
	return v;
}
// weak: a global address (ld.global.u64), or a generic one (ld.u64)
static __device__ __forceinline__ u64 ld_weak(u64 a)
{
	u64 v;
	asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}
static __device__ __forceinline__ u64 ld_generic(u64 a)
{
	u64 v;
	asm volatile("ld.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
	return v;
}

// ---- stores
static __device__ __forceinline__ void st_relaxed(u64 a, u64 v)
{
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
static __device__ __forceinline__ void st_release(u64 a, u64 v)
{
	asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
static __device__ __forceinline__ void st_relaxed_sys(u64 a, u64 v)
{
	asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
static __device__ __forceinline__ void st_release_sys(u64 a, u64 v)
{
	asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(a), "l"(v)
		     : "memory");
}
// weak: st.global.u64 (the record stream's and the overflow's slots), or
// st.global.b64 (the hash map's)
static __device__ __forceinline__ void st_weak(u64 a, u64 v)
{
	asm volatile("st.global.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
static __device__ __forceinline__ void st_weak_b64(u64 a, u64 v)
{
	asm volatile("st.global.b64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}

// ---- read-modify-writes
static __device__ __forceinline__ u64 atom_add_relaxed(u64 a, u64 v)
{
	u64 o;
	asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
		     : "=l"(o)
		     : "l"(a), "l"(v)
		     : "memory");
	return o;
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
static __device__ __forceinline__ u64 atom_add_acq_rel(u64 a, u64 v)
{
	u64 o;
	asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
		     : "=l"(o)
		     : "l"(a), "l"(v)
		     : "memory");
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
// reductions (no result)
static __device__ __forceinline__ void red_add(u64 a, u64 v)
{
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(a),
		     "l"(v)
		     : "memory");
}
static __device__ __forceinline__ void red_add_release(u64 a, u64 v)
{
	asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(a),
		     "l"(v)
		     : "memory");
}
static __device__ __forceinline__ void red_max(u64 a, u64 v)
{
	asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" ::"l"(a),
		     "l"(v)
		     : "memory");
}

// ---- special registers and sleeping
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
static __device__ __forceinline__ u64 globaltimer()
{
	u64 t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}
// nanosleep without a clobber (the overflow's waits), and with the memory
// clobber (the hash map's: loads after it are not moved before it)
static __device__ __forceinline__ void sleep_ns(unsigned ns)
{
	asm volatile("nanosleep.u32 %0;" ::"r"(ns));
}
static __device__ __forceinline__ void sleep_ns_fence(u32 ns)
{
	asm volatile("nanosleep.u32 %0;" ::"r"(ns) : "memory");
}
} // namespace gpu_maps_ptx
#endif
