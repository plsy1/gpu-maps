#ifndef BPFTIME_GPU_MAPS_HOST_CALLS_HPP
#define BPFTIME_GPU_MAPS_HOST_CALLS_HPP
// The host's calls (gpu_maps_host.h) with their defaults, for the layer's
// deliveries (step X4: shared by the record stream's and the arrays').
#include "gpu_maps_host.h"
#include "cuda.h"
#include <cstdint>
#include <cstdlib>

namespace bpftime_gpu_maps::detail
{
inline uint64_t host_app_sync_count()
{
	const gpu_maps_host *h = gpu_maps_get_host();
	return h->app_sync_count ? h->app_sync_count(h->ctx) : 0;
}

inline uint64_t host_launches_since_last_sync()
{
	const gpu_maps_host *h = gpu_maps_get_host();
	return h->launches_since_last_sync ?
		       h->launches_since_last_sync(h->ctx) :
		       UINT64_MAX;
}

inline CUresult host_own_launch(CUfunction f, unsigned int grid_x,
				unsigned int grid_y, unsigned int grid_z,
				unsigned int block_x, unsigned int block_y,
				unsigned int block_z, unsigned int shared,
				CUstream stream, void **params, void **extra)
{
	const gpu_maps_host *h = gpu_maps_get_host();
	if (h->own_launch)
		return (CUresult)h->own_launch(h->ctx, (void *)f, grid_x, grid_y,
					       grid_z, block_x, block_y,
					       block_z, shared, (void *)stream,
					       params, extra);
	return cuLaunchKernel(f, grid_x, grid_y, grid_z, block_x, block_y,
			      block_z, shared, stream, params, extra);
}

struct own_sync_scope {
	own_sync_scope()
	{
		const gpu_maps_host *h = gpu_maps_get_host();
		if (h->own_sync_begin)
			h->own_sync_begin(h->ctx);
	}
	~own_sync_scope()
	{
		const gpu_maps_host *h = gpu_maps_get_host();
		if (h->own_sync_end)
			h->own_sync_end(h->ctx);
	}
};

inline void host_wake_consumers()
{
	const gpu_maps_host *h = gpu_maps_get_host();
	if (h->wake_consumers)
		h->wake_consumers(h->ctx);
}

inline void host_at_exit(void (*fn)())
{
	const gpu_maps_host *h = gpu_maps_get_host();
	if (h->at_exit)
		h->at_exit(h->ctx, fn);
	else
		atexit(fn);
}
} // namespace bpftime_gpu_maps::detail
#endif
