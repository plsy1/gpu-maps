#ifndef BPFTIME_GPU_MAPS_HOST_H
#define BPFTIME_GPU_MAPS_HOST_H
/* The interface a host of the map model implements (plan
 * gpu/extract-plan-20261214, section 3; step X2: what the record stream's
 * delivery calls). C-callable: a struct of function pointers and a context.
 * Any pointer may be null; the default applies:
 *   log                    none
 *   wake_consumers         none
 *   own_launch             cuLaunchKernel
 *   own_sync_begin / _end  none
 *   app_sync_count         0
 *   set_app_sync_listener  none (deliveries follow the period only)
 *   at_exit                atexit
 *   launches_since_last_sync  UINT64_MAX (never reads as "none after the
 *                          last synchronization")
 * Set once, before the layer's first device block (gpu_maps_set_host); the
 * layer reads it without a lock afterwards. */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum gpu_maps_log_level {
	GPU_MAPS_LOG_INFO = 2,
	GPU_MAPS_LOG_WARN = 3,
	GPU_MAPS_LOG_ERROR = 4,
};

struct gpu_maps_host {
	void *ctx;
	/* One preformatted diagnostic line with its source file and line.
	 * Never the application's standard streams unless the host chose so. */
	void (*log)(void *ctx, int level, const char *file, int line,
		    const char *text);
	/* After entries were published to a queue: wake its consumer. */
	void (*wake_consumers)(void *ctx);
	/* A launch of the layer's own kernels (CUfunction, CUstream as
	 * pointers; returns a CUresult): the host's launch hook passes it
	 * straight to the driver. */
	int (*own_launch)(void *ctx, void *f, unsigned grid_x, unsigned grid_y,
			  unsigned grid_z, unsigned block_x, unsigned block_y,
			  unsigned block_z, unsigned shared, void *stream,
			  void **params, void **extra);
	/* Brackets the layer's own synchronous CUDA calls, so the host does
	 * not count them as the application's synchronizations; per thread,
	 * nested. The wait-when-full mode's drainer thread holds it for its
	 * whole life: a host that intercepts CUDA calls must let every call
	 * made under it through at once (application kernels may be waiting
	 * for that thread). */
	void (*own_sync_begin)(void *ctx);
	void (*own_sync_end)(void *ctx);
	/* The application's synchronizations so far, and a function the
	 * host calls after each one. */
	uint64_t (*app_sync_count)(void *ctx);
	void (*set_app_sync_listener)(void *ctx, void (*listener)(void));
	/* Registers the layer's exit delivery (called at the first block). */
	void (*at_exit)(void *ctx, void (*fn)(void));
	/* Probed launches the host noted after the application's last
	 * synchronization (step X4; the arrays' LAUNCHES_AFTER_LAST_SYNC). */
	uint64_t (*launches_since_last_sync)(void *ctx);
};

void gpu_maps_set_host(const struct gpu_maps_host *host);
/* The layer's deliveries each add a listener here; the layer registers one
 * dispatcher with the host (set_app_sync_listener) at the first one, so the
 * host keeps a single slot (step X4). */
void gpu_maps_add_sync_listener(void (*fn)(void));
const struct gpu_maps_host *gpu_maps_get_host(void);

#ifdef __cplusplus
}
#endif
#endif
