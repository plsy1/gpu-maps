#ifndef BPFTIME_GPU_MAPS_MODEL_DELIVER_HPP
#define BPFTIME_GPU_MAPS_MODEL_DELIVER_HPP
// The delivery of the sum array (1531), the per-thread array (1532) and
// the device hash map (1533): one thread, one stream, one schedule (plan
// gpu/extract-plan-20261214, step X4; moved from
// runtime/src/bpf_map/gpu/nv_gpu_model_maps.cpp, whose comments describe
// it). A snapshot kernel reads each word with ld.relaxed.gpu (morally
// strong with the programs' gpu-scope atomic adds) and sums the shards into
// pinned staging that only it writes; after a successful query of its
// stream the thread copies staging into the host's values. Deliveries
// follow the application's synchronizations (the host's listener) and an
// exit delivery (at exit) is best effort.
#include "model_store.hpp"
#include "hash_store.hpp"
#include "cuda.h"
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace bpftime_gpu_maps::model
{
// The device hash map as the delivery sees it (step X4; the map itself
// stays with its host until step X5): the calls the delivery loop makes on
// it. bpftime: an adapter over nv_gpu_device_hash_map_impl.
class hash_target {
    public:
	virtual ~hash_target() = default;
	// false when this process lost the map's claim (no more deliveries)
	virtual bool still_holds_claim() = 0;
	// the test hook between the count read and the directory read
	virtual void delivery_count_read_hook(uint64_t count) = 0;
	virtual void
	apply_rows(const std::vector<std::pair<uint64_t, uint64_t>> &live,
		   const uint64_t *rows, uint64_t n, const uint64_t *tail) = 0;
	virtual void apply_delivery(const uint8_t *staging) = 0;
	virtual bool
	mirror_live_rows(std::vector<std::pair<uint64_t, uint64_t>> &out) = 0;
	virtual uint64_t *status_word(uint64_t i) = 0;
	virtual void finish_delivery() = 0;
};

// This process's device copy of a 1531/1532 map (made, zeroed and
// registered for delivery at the first call; 0 when it cannot be made or
// another live process owns the map). The map's buffers must stay at
// these addresses while the process uses the copy (bpftime: the handler's
// reference).
CUdeviceptr device_array_copy(const array_view &map);
// Registers a device hash map's block for delivery (the target must live
// as long as the process). False when it cannot be registered.
bool register_device_hash(hash_target *map, CUdeviceptr block,
			  uint64_t max_entries, uint64_t shards,
			  uint64_t *companion);
// The device part of a 1533 copy (step X5): the device's shards, the block
// built from img and uploaded, the mirror seeded for a first copy, the map
// registered for delivery through target. 0 on a failure (*why set; the
// block freed, a mirror it seeded emptied); an exception after cleaning up is
// rethrown. *shards: the block's shards.
CUdeviceptr make_hash_block(bpftime_gpu_maps::hash::mirror_view &map,
			    const bpftime_gpu_maps::hash::devhash_image &img,
			    bool first, hash_target *target, uint64_t *companion,
			    uint64_t *shards, const char **why);
// Tests: fail the block's allocation.
void set_hash_copy_failure_for_test(bool fail);
// A hash target for a host with one process (step X5): the claim is always
// held, the mirror operations are the layer's.
class mirror_hash_target final : public hash_target {
	bpftime_gpu_maps::hash::mirror_view m;

    public:
	explicit mirror_hash_target(const bpftime_gpu_maps::hash::mirror_view &m)
		: m(m)
	{
	}
	bool still_holds_claim() override
	{
		return true;
	}
	void delivery_count_read_hook(uint64_t count) override
	{
		m.delivery_count_read_hook(count);
	}
	void apply_rows(const std::vector<std::pair<uint64_t, uint64_t>> &live,
			const uint64_t *rows, uint64_t n,
			const uint64_t *tail) override
	{
		m.apply_rows(live, rows, n, tail);
	}
	void apply_delivery(const uint8_t *staging) override
	{
		m.apply_delivery(staging);
	}
	bool mirror_live_rows(
		std::vector<std::pair<uint64_t, uint64_t>> &out) override
	{
		return m.mirror_live_rows(out);
	}
	uint64_t *status_word(uint64_t i) override
	{
		return m.status_word(i);
	}
	void finish_delivery() override
	{
		m.finish_delivery();
	}
};

// One delivery of every registered map now, on the calling thread; final
// marks the maps' status. Returns the number of maps delivered.
int deliver_now(bool final);
// Tests (as before the move).
size_t registered_hash_count_for_test();
void set_devhash_count_after_snapshot_for_test(bool on);
uint64_t devhash_skipped_deliveries_for_test();
void set_devhash_delivery_failures_for_test(bool module, bool registration);
const char *hash_snapshot_ptx_for_test();
bool hash_snapshot_for_test(uint64_t block, uint64_t max_entries,
			    uint64_t shards, uint64_t staging);
} // namespace bpftime_gpu_maps::model
#endif
