#ifndef BPFTIME_GPU_MAPS_HASH_STORE_HPP
#define BPFTIME_GPU_MAPS_HASH_STORE_HPP
// The device hash map's (1533) mirror: the CPU's copy of the device
// directory that the delivery keeps (plan gpu/extract-plan-20261214, step
// X5, narrow cut: the claim, the seal, the writer slots and phase 0 stay
// with the host; bpftime: nv_gpu_device_hash_map_impl). A view over the
// host's buffers: mhdr[slots] and mval[slots], indexed by slot as the device
// directory, and the status words (model_store.hpp, DEVHASH_STATUS_*).
//
// Every non-empty slot's probe path from its home is non-empty: a delivery
// takes the mirror's own header where the snapshot read a non-empty slot as
// empty, keeps a live header unless the same key comes live there (guard),
// marks the empty slots between a newly seen key's home and its slot opaque
// (repair), and stores values, then the occupancy of new slots, a release
// fence, then the changed headers in ascending slot order. A reader that
// acquires a header sees its value and every slot the same delivery filled.
// One writer at a time: the seeding thread before the map is registered for
// delivery, then deliveries under the delivery's run mutex.
#include "gpu_devhash_layout.h"
#include "model_store.hpp"
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace bpftime_gpu_maps::hash
{
using namespace bpftime_gpu_maps::model;

// What a device copy starts from: a header and a value per slot (the value
// of a live slot goes into shard 0 of its row), the reservation count and
// the loss counters.
struct devhash_image {
	std::vector<uint64_t> headers;
	std::vector<uint64_t> values;
	uint64_t count = 0;
	std::array<uint64_t, bpftime_devhash::NUM_COUNTERS> counters{};
};

// Test hook points inside a delivery (bpftime forwards them to its own).
enum class mirror_hook {
	delivery_before_pass_a,
	delivery_after_pass_c_slot,
	delivery_between_b_c,
	delivery_count_read,
};
using mirror_hook_fn = void (*)(mirror_hook, uint64_t);
void set_mirror_hook_for_test(mirror_hook_fn fn);

class mirror_view {
	uint64_t *mhdr_, *mval_, *status_;
	uint64_t max_entries, slots;
	uint32_t log_slots;

	uint64_t *mhdr()
	{
		return mhdr_;
	}
	uint64_t *mval()
	{
		return mval_;
	}

    public:
	mirror_view(uint64_t *mhdr, uint64_t *mval, uint64_t *status,
		    uint64_t max_entries, uint64_t slots, uint32_t log_slots)
		: mhdr_(mhdr), mval_(mval), status_(status),
		  max_entries(max_entries), slots(slots), log_slots(log_slots)
	{
	}
	uint64_t *status_word(uint64_t i)
	{
		return status_ + i;
	}
	uint64_t get_max_entries() const
	{
		return max_entries;
	}
	uint64_t get_slots() const
	{
		return slots;
	}
	uint64_t mirror_header(uint64_t slot)
	{
		return __atomic_load_n(mhdr() + slot, __ATOMIC_ACQUIRE);
	}
	uint64_t mirror_value(uint64_t slot)
	{
		return __atomic_load_n(mval() + slot, __ATOMIC_RELAXED);
	}
	// the slot holding live key, or -1
	int64_t mirror_find(uint32_t key);
	// key's live header, 0 when it is not live (the host checks that the
	// map is on the device first)
	uint64_t mirror_live_header(uint32_t key);
	// a takeover's image from the mirror (plan D11e)
	devhash_image takeover_image();
	// a first copy's image into the empty mirror (before registration)
	void seed_mirror(const devhash_image &image);
	void reset_mirror();
	// one delivery: staging as gpu_devhash_layout.h's staging_for; then
	// the caller stores its sync words and calls finish_delivery
	void apply_delivery(const uint8_t *staging);
	void finish_delivery();
	// the live (slot, row) pairs; false when a slot is claiming
	bool mirror_live_rows(std::vector<std::pair<uint64_t, uint64_t>> &out);
	// a delivery that skipped the directory
	void apply_rows(const std::vector<std::pair<uint64_t, uint64_t>> &live,
			const uint64_t *rows, uint64_t n, const uint64_t *tail);
	void delivery_count_read_hook(uint64_t count);
};
} // namespace bpftime_gpu_maps::hash
#endif
