#ifndef BPFTIME_GPU_MAPS_MODEL_STORE_HPP
#define BPFTIME_GPU_MAPS_MODEL_STORE_HPP
// The sum array (1531) and the per-thread array (1532): their status words
// and a view over the host's buffers (plan gpu/extract-plan-20261214, step
// X4), and the device hash map's (1533) status words, which the delivery
// writes. bpftime keeps the buffers in its shared segment; the view holds
// this process's addresses and is made per map in the process that uses it.
#include <cstdint>

namespace bpftime_gpu_maps::model
{
// Status words of 1531/1532 (bpftime: a lookup of key max_entries + i
// returns word i, then zeros up to a value):
//   DELIVERIES     deliveries made
//   EXIT_DELIVERY  1 when the exit delivery (atexit) ran; best effort: CUDA
//                  calls after main are undefined by the programming guide
//   OWNER_PID      the process whose delivery owns the device copy
//   SYNCS_COVERED  application synchronizations the latest in-process
//                  delivery covered: the values contain every add of the
//                  kernels those synchronizations waited for
//   SYNCS_AT_EXIT  application synchronizations counted when the exit
//                  handler started; SYNCS_COVERED == SYNCS_AT_EXIT means a
//                  delivery covered the last one
//   LAUNCHES_AFTER_LAST_SYNC  probed launches the host noted after the
//                  application's last synchronization (at exit; graph
//                  launches are not noted): with 0 and the two above equal,
//                  the values hold every add of the noted launches
enum model_status_word : uint64_t {
	GPU_MODEL_STATUS_DELIVERIES = 0,
	GPU_MODEL_STATUS_EXIT_DELIVERY = 1,
	GPU_MODEL_STATUS_OWNER_PID = 2,
	GPU_MODEL_STATUS_SYNCS_COVERED = 3,
	GPU_MODEL_STATUS_SYNCS_AT_EXIT = 4,
	GPU_MODEL_STATUS_LAUNCHES_AFTER_LAST_SYNC = 5,
	GPU_MODEL_STATUS_WORDS = 8,
};

// Status words of 1533 (plan D12): 0-5 as 1531's, then the device's loss
// counts, the reservation count, live and refused slots.
enum devhash_status_word : uint64_t {
	DEVHASH_STATUS_DELIVERIES = 0,
	DEVHASH_STATUS_EXIT_DELIVERY = 1,
	DEVHASH_STATUS_OWNER_PID = 2,
	DEVHASH_STATUS_SYNCS_COVERED = 3,
	DEVHASH_STATUS_SYNCS_AT_EXIT = 4,
	DEVHASH_STATUS_LAUNCHES_AFTER_LAST_SYNC = 5,
	DEVHASH_STATUS_COUNTERS = 6, // NUM_COUNTERS words
	DEVHASH_STATUS_COUNT = 13,
	DEVHASH_STATUS_LIVE = 14,
	DEVHASH_STATUS_REFUSED = 15,
	DEVHASH_STATUS_WORDS = 16,
};

// A 1531/1532 map in this process: its delivered values (1531 [key][value],
// 1532 [key][tid][value]), its status words (one slot of thread_count x
// value_size bytes each), its shards word (1531: set by the process that
// makes the device copy; 1532: unused).
class array_view {
	uint64_t *data_;
	uint8_t *status_;
	uint64_t *shards_;
	uint64_t value_size_, max_entries_, thread_count_;
	bool per_thread_;

    public:
	array_view(uint64_t *data, uint8_t *status, uint64_t *shards,
		   uint64_t value_size, uint64_t max_entries,
		   uint64_t thread_count, bool per_thread)
		: data_(data), status_(status), shards_(shards),
		  value_size_(value_size), max_entries_(max_entries),
		  thread_count_(thread_count), per_thread_(per_thread)
	{
	}
	// the map's identity in this process (the device-copy cache's key)
	const void *key() const
	{
		return data_;
	}
	uint64_t *host_words()
	{
		return data_;
	}
	uint64_t host_bytes() const
	{
		return max_entries_ * thread_count_ * value_size_;
	}
	uint64_t status_slot_bytes() const
	{
		return thread_count_ * value_size_;
	}
	uint64_t *status_word(uint64_t i)
	{
		return (uint64_t *)(status_ + i * status_slot_bytes());
	}
	bool is_per_thread() const
	{
		return per_thread_;
	}
	uint64_t get_value_size() const
	{
		return value_size_;
	}
	uint64_t get_max_entries() const
	{
		return max_entries_;
	}
	uint64_t get_thread_count() const
	{
		return thread_count_;
	}
	void set_shards(uint64_t s)
	{
		*shards_ = s;
	}
};
} // namespace bpftime_gpu_maps::model
#endif
