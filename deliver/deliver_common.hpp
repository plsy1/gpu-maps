#ifndef GPU_MAPS_DELIVER_COMMON_HPP
#define GPU_MAPS_DELIVER_COMMON_HPP
// What both deliveries use: the snapshot maps' (model_deliver.cpp) and the
// record streams' (recstream_deliver.cpp).
#include "host_calls.hpp"
#include "cuda.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <sys/types.h>
#include <unistd.h>

namespace bpftime_gpu_maps::detail
{
constexpr uint64_t MS = 1000000ull; // nanoseconds

inline uint64_t now_ns()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
		.count();
}

// An environment value in milliseconds; dflt when unset or empty. A value
// of 0 is 0 ms, unless zero_is_default (the record streams' rule: 0 gives
// the default there).
inline uint64_t env_ms(const char *name, uint64_t dflt, bool zero_is_default)
{
	const char *v = getenv(name);
	if (!v || !*v)
		return dflt;
	const uint64_t x = strtoull(v, nullptr, 10);
	return x == 0 && zero_is_default ? dflt : x;
}

// The delivery's context current on this thread, in relaxed stream capture
// mode (this thread's calls must not invalidate another thread's
// global-mode capture); both restored when the scope ends.
struct context_scope {
	CUcontext prev = nullptr;
	CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
	explicit context_scope(CUcontext ctx)
	{
		cuCtxGetCurrent(&prev);
		cuCtxSetCurrent(ctx);
		cuThreadExchangeStreamCaptureMode(&mode);
	}
	~context_scope()
	{
		cuThreadExchangeStreamCaptureMode(&mode);
		cuCtxSetCurrent(prev);
	}
	context_scope(const context_scope &) = delete;
	context_scope &operator=(const context_scope &) = delete;
};

// Whether the process that registered (owner) is this one: a fork child
// delivers nothing.
inline bool is_this_process(pid_t owner)
{
	return owner != 0 && owner == getpid();
}

// The shards of a sum array or a device hash map on the current context's
// device: its SM count rounded up to a power of two, times 32 lanes (the
// shard of a thread is (SM & (slots - 1)) x 32 + lane).
inline uint64_t device_shards()
{
	CUdevice dev = 0;
	int sms = 0;
	if (cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
	    cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
				 dev) != CUDA_SUCCESS ||
	    sms <= 0)
		sms = 1;
	uint64_t pow2 = 1;
	while (pow2 < (uint64_t)sms)
		pow2 <<= 1;
	return pow2 * 32;
}

// Waits for the layer's own work on stream st, as the layer's own
// synchronization (the host does not count it as the application's).
inline CUresult own_stream_sync(CUstream st)
{
	own_sync_scope own;
	return cuStreamSynchronize(st);
}
} // namespace bpftime_gpu_maps::detail
#endif
