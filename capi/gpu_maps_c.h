#ifndef BPFTIME_GPU_MAPS_C_H
#define BPFTIME_GPU_MAPS_C_H
/* The map model's C interface, for hosts in C. Two libraries:
 *   libgpu_maps_emit_c.so    the PTX emitters and the device functions' PTX
 *                            (no CUDA: a host's patcher can load it alone)
 *   libgpu_maps_stream_c.so  the maps in the host's process: record streams
 *                            (area, device block, delivery, batch poll,
 *                            status), sum and per-thread arrays, device hash
 *                            maps, and the pre-waits
 * Set the host interface (gpu_maps_c_set_host, a gpu_maps_host of
 * gpu_maps_host.h) before opening a map. */
#include <stdint.h>
#include "gpu_maps_version.h"

#ifdef __cplusplus
extern "C" {
#endif
/* the libraries are built with hidden visibility: these are their exports */
#if defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

/* ---- libgpu_maps_emit_c.so */
/* The PTX of one record output on a stream with this device block and
 * packed info: the record's generic address is in register ptr, the result
 * goes to register ret; n numbers the labels (unique per function); ptr_ok:
 * the host placed the record in an 8-aligned buffer. *emitted: 1 for the
 * emit, 0 for a counted refusal. Free the text with gpu_maps_c_free. */
char *gpu_maps_c_record_output(uint64_t base, uint64_t packed, int fd, int n,
			       int64_t size, int ptr_ok, const char *ptr,
			       const char *ret, int *emitted);
void gpu_maps_c_free(char *text);
/* For probe code compiled by nvcc (device/gpu_maps.cuh): the geom argument of
 * gpu_maps_dev::record_output for records of record_bytes on a stream with
 * this packed info (what gpu_maps_c_stream_open hands back), or 0 when the
 * stream refuses the size (not a multiple of 8, or past its value size). */
uint64_t gpu_maps_c_record_geom(uint64_t packed, uint64_t record_bytes);
/* The same on a stream in wait-when-full mode (gpu_maps_c_stream_open_wait's
 * ctl): a record the stream has no room for goes to the overflow channel;
 * put gpu_maps_c_recwait_ptx() once before the module's first function too
 * (after gpu_maps_c_recstream_ptx()) when an output was emitted. */
char *gpu_maps_c_record_output_wait(uint64_t base, uint64_t packed, uint64_t ctl,
				    int fd, int n, int64_t size, int ptr_ok,
				    const char *ptr, const char *ret, int *emitted);
const char *gpu_maps_c_recwait_ptx(void);
/* The device functions record output calls, to put once before a patched
 * module's first function (needs sm_70 or later). */
const char *gpu_maps_c_recstream_ptx(void);

/* The sum array (1531) and the per-thread array (1532). A lookup
 * of key register (or immediate) key writes the slot's address into ret
 * (0 for a key or thread outside the map); slot_add adds value (a register
 * or immediate) to it (dest: a register for the old value, or NULL/"" for
 * none). n numbers labels and registers (unique per function). Free each
 * text with gpu_maps_c_free. */
char *gpu_maps_c_sum_lookup(uint64_t base, uint64_t value_size,
			    uint64_t max_entries, uint64_t shards, int n,
			    const char *key, const char *ret);
char *gpu_maps_c_array_lookup(uint64_t base, uint64_t value_size,
			      uint64_t max_entries, uint64_t threads, int n,
			      const char *key, const char *ret);
char *gpu_maps_c_slot_add(const char *addr, const char *value,
			  const char *dest, int n);

/* The device hash map (1533). A lookup of key (a register or an
 * immediate, 32 bits) writes the value's address (or 0) into ret; an update
 * inserts key with value (BPF_NOEXIST: flags 1) and writes the result into
 * ret. The device functions (gpu_maps_c_devhash_ptx) go once before a patched
 * module's first function when a lookup or update was emitted. */
char *gpu_maps_c_hash_lookup(uint64_t base, uint64_t max_entries,
			     uint64_t shards, int n, const char *key,
			     const char *ret);
char *gpu_maps_c_hash_update(uint64_t base, uint64_t max_entries,
			     uint64_t shards, int n, const char *key,
			     const char *value, const char *flags,
			     const char *ret);
const char *gpu_maps_c_devhash_ptx(void);

/* ---- libgpu_maps_stream_c.so */
struct gpu_maps_host;
void gpu_maps_c_set_host(const struct gpu_maps_host *host);
/* Pre-waits before an application call that would hold other threads' kernel
 * launches until it returns; the host calls one just before
 * the original call. Synchronous copies: the stream the call runs on
 * (CU_STREAM_LEGACY, or CU_STREAM_PER_THREAD for the per-thread forms); frees
 * (cuMemFree, cuMemFreeHost): the context; an asynchronous copy to host memory:
 * the copy's destination and stream (waits only when it is pageable). They do
 * nothing until a record stream block is made in the process; counts: stream,
 * context, async. */
void gpu_maps_c_prewait_stream(void *stream);
void gpu_maps_c_prewait_context(void);
void gpu_maps_c_prewait_async_copy(const void *host_dst, void *stream);
void gpu_maps_c_prewait_counts(uint64_t out[3]);
struct gpu_maps_c_stream;
struct gpu_maps_c_batch {
	uint64_t epoch;
	uint32_t first_idx;
	uint32_t count;
	uint32_t rec_bytes;
	uint32_t flags;
	const void *data; /* count entries of slot_bytes: an 8-byte header, then
			     the record */
};
/* Opens a stream of records of record_bytes (a multiple of 8): its area in
 * this process, its device block in the current context, the delivery
 * thread. min_entries and max_mb as bpftime's BPFTIME_GPU_REC_MIN_ENTRIES
 * and BPFTIME_GPU_REC_MAX_MB (0: the defaults). NULL on failure. */
struct gpu_maps_c_stream *gpu_maps_c_stream_open(uint64_t record_bytes,
						 uint64_t min_entries,
						 uint64_t max_mb,
						 uint64_t *base,
						 uint64_t *packed);
/* The same with the wait-when-full mode (gpu_recwait_layout.h): a writer
 * that finds the stream full writes into an overflow channel the host drains
 * instead of dropping (it waits while the consumer falls behind, at most
 * wait_ms without the consumer's progress: then every writer drops,
 * counted). round_bytes: the overflow round (0: 4 MB); wait_ms (0: 1000).
 * *ctl: the channel, the argument of gpu_maps_dev::record_output_wait.
 * Batches from the overflow carry flag 2. */
struct gpu_maps_c_stream *gpu_maps_c_stream_open_wait(
	uint64_t record_bytes, uint64_t min_entries, uint64_t max_mb,
	uint64_t round_bytes, uint64_t wait_ms, uint64_t *base,
	uint64_t *packed, uint64_t *ctl);
/* One walk of the queue by this process (the consumer claim is taken):
 * the records handed over, or -1. */
int64_t gpu_maps_c_stream_poll(struct gpu_maps_c_stream *s,
			       int (*fn)(void *ctx,
					 const struct gpu_maps_c_batch *b),
			       void *ctx, uint64_t max_records);
uint64_t gpu_maps_c_stream_slot_bytes(struct gpu_maps_c_stream *s);
uint64_t gpu_maps_c_stream_entries(struct gpu_maps_c_stream *s);
/* A sum array (per_thread 0) or per-thread array (1) in this
 * process: its host buffers, device copy (current context) and delivery.
 * *base: the device copy; *shards: the sum array's shards (1532: 1). NULL
 * on failure. Values: max_entries x threads x value_size bytes after the
 * latest delivery (1531: one value per key). */
struct gpu_maps_c_array;
struct gpu_maps_c_array *gpu_maps_c_array_open(uint64_t value_size,
					       uint64_t max_entries,
					       uint64_t threads, int per_thread,
					       uint64_t *base, uint64_t *shards);
const uint64_t *gpu_maps_c_array_values(struct gpu_maps_c_array *a);
uint64_t gpu_maps_c_array_status(struct gpu_maps_c_array *a, uint32_t w);

/* A device hash map in this process (one owner, an empty start):
 * its mirror, device block (current context) and delivery. NULL on failure.
 * entries: up to max live (key, value) pairs of the latest delivery. */
struct gpu_maps_c_hash;
struct gpu_maps_c_hash *gpu_maps_c_hash_open(uint64_t max_entries,
					     uint64_t *base, uint64_t *shards);
uint64_t gpu_maps_c_hash_entries(struct gpu_maps_c_hash *h, uint32_t *keys,
				 uint64_t *values, uint64_t max);
uint64_t gpu_maps_c_hash_status(struct gpu_maps_c_hash *h, uint32_t w);

/* Status word w (gpu_recstream_layout.h, SW_*: DELIVERIES 0, ATTEMPTS 4,
 * ENQUEUED 6, CONSUMED 7, EXIT_DELIVERY 24, ...), or GPU_MAPS_C_DROPS: every
 * drop and loss word summed. */
#define GPU_MAPS_C_DROPS 0xffffffffu
/* GPU_MAPS_C_WAIT_STATUS + w: the overflow's status word w
 * (gpu_recwait_layout.h, OS_*: FROM_HINT 0, FROM_EMIT 1, WRITTEN 2,
 * DROP_GONE 3, WAITS 4, ROUNDS 8, ENQUEUED 9, CONSUMED 10, HOST_DROP_GONE
 * 11, GONE 12, EXIT_DONE 15) */
#define GPU_MAPS_C_WAIT_STATUS 0x100u
uint64_t gpu_maps_c_stream_status(struct gpu_maps_c_stream *s, uint32_t w);

#if defined(__GNUC__)
#pragma GCC visibility pop
#endif
#ifdef __cplusplus
}
#endif
#endif
