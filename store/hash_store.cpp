// The device hash map's mirror (hash_store.hpp). Moved from
// runtime/src/bpf_map/gpu/nv_gpu_device_hash_map.cpp in step X5 of plan
// gpu/extract-plan-20261214; the bodies are unchanged but for the class name,
// the test hook and the log macro (mirror_live_header's PHASE check stays
// with the host).
#include "hash_store.hpp"
#include "gpu_maps_log.hpp"
#include <atomic>
#include <cstring>

using namespace bpftime_devhash;

namespace bpftime_gpu_maps::hash
{
namespace
{
std::atomic<mirror_hook_fn> hook{ nullptr };
inline void call_mirror_hook(mirror_hook point, uint64_t arg)
{
	if (auto fn = hook.load(std::memory_order_acquire); fn)
		fn(point, arg);
}
} // namespace

void set_mirror_hook_for_test(mirror_hook_fn fn)
{
	hook.store(fn, std::memory_order_release);
}

int64_t mirror_view::mirror_find(uint32_t key)
{
	uint64_t i = home_slot(key, log_slots);
	for (uint64_t n = 0; n < slots; n++) {
		const uint64_t h = __atomic_load_n(mhdr() + i, __ATOMIC_ACQUIRE);
		if (state_of(h) == ST_EMPTY)
			return -1;
		// past everything but live K: claiming, refused and opaque
		// slots never end a walk
		if (state_of(h) == ST_LIVE && key_of(h) == key)
			return (int64_t)i;
		i = (i + 1) & (slots - 1);
	}
	return -1;
}

uint64_t mirror_view::mirror_live_header(uint32_t key)
{
	// (the host checks that the map is on the device first: bpftime, PHASE 2)
	const int64_t i = mirror_find(key);
	if (i < 0)
		return 0;
	const uint64_t h = __atomic_load_n(mhdr() + i, __ATOMIC_ACQUIRE);
	return state_of(h) == ST_LIVE && key_of(h) == key ? h : 0;
}

devhash_image mirror_view::takeover_image()
{
	devhash_image img;
	img.headers.assign(slots, 0);
	img.values.assign(slots, 0);
	uint64_t live = 0, empty = 0;
	for (uint64_t s = 0; s < slots; s++) {
		const uint64_t h = mirror_header(s);
		if (state_of(h) == ST_EMPTY) {
			empty++;
			continue;
		}
		if (state_of(h) == ST_LIVE) {
			// same slot, rows renumbered in slot order
			img.headers[s] = make_header(key_of(h), live, ST_LIVE);
			img.values[s] = mirror_value(s);
			live++;
		} else {
			// claiming, refused, opaque: occupied, no key
			img.headers[s] = OPAQUE_WORD;
		}
	}
	// Each new key takes one empty slot and adds 1 to the count: with
	// fewer than max_entries - L empty slots the directory would fill
	// below max_entries and every later insert of a new key would wait
	// out the full-directory bound.
	const uint64_t e = empty < max_entries ? empty : max_entries;
	img.count = live > max_entries - e ? live : max_entries - e;
	for (uint32_t c = 0; c < NUM_COUNTERS; c++)
		img.counters[c] = __atomic_load_n(
			status_word(DEVHASH_STATUS_COUNTERS + c),
			__ATOMIC_RELAXED);
	return img;
}

void mirror_view::seed_mirror(const devhash_image &image)
{
	for (uint64_t s = 0; s < slots; s++)
		__atomic_store_n(mval() + s, image.values[s], __ATOMIC_RELAXED);
	std::atomic_thread_fence(std::memory_order_release);
	for (uint64_t s = 0; s < slots; s++)
		__atomic_store_n(mhdr() + s, image.headers[s],
				 __ATOMIC_RELEASE);
	__atomic_store_n(status_word(DEVHASH_STATUS_COUNT), image.count,
			 __ATOMIC_RELAXED);
}

void mirror_view::reset_mirror()
{
	for (uint64_t s = 0; s < slots; s++) {
		__atomic_store_n(mhdr() + s, 0, __ATOMIC_RELAXED);
		__atomic_store_n(mval() + s, 0, __ATOMIC_RELAXED);
	}
}

void mirror_view::apply_delivery(const uint8_t *staging)
{
	const staging_layout st = staging_for(max_entries);
	// the delivery thread's scratch, kept between deliveries
	static thread_local std::vector<uint64_t> hdr, val;
	hdr.resize(slots);
	val.resize(slots);
	for (uint64_t s = 0; s < slots; s++) {
		std::memcpy(&hdr[s], staging + staging_header_offset(s), 8);
		std::memcpy(&val[s], staging + staging_value_offset(s), 8);
	}
	// Guard first: a slot the mirror has non-empty keeps its header
	// where the snapshot read it empty, and a live header is replaced
	// only by a live header of the same key (a takeover renumbers rows).
	// Device slots never lose their key and live stays live; repairing
	// first would write opaque over a live key whose slot was read empty.
	// This thread is the mirror's only writer: relaxed reads of its own
	// stores.
	for (uint64_t s = 0; s < slots; s++) {
		const uint64_t m = __atomic_load_n(mhdr() + s, __ATOMIC_RELAXED);
		if (state_of(m) == ST_EMPTY)
			continue;
		const bool keep =
			state_of(hdr[s]) == ST_EMPTY ||
			(state_of(m) == ST_LIVE &&
			 !(state_of(hdr[s]) == ST_LIVE &&
			   key_of(hdr[s]) == key_of(m)));
		if (keep) {
			hdr[s] = m;
			val[s] = __atomic_load_n(mval() + s, __ATOMIC_RELAXED);
		}
	}
	// Repair: every empty slot between a key's home and its slot is
	// occupied on the device; the snapshot read it before it was filled.
	// Only keys the mirror does not hold at that slot yet: the path of a
	// key already there was made non-empty when it first came, and mirror
	// slots never go back to empty.
	for (uint64_t s = 0; s < slots; s++) {
		if (!is_keyed(hdr[s]) ||
		    holds_key(__atomic_load_n(mhdr() + s, __ATOMIC_RELAXED),
			      key_of(hdr[s])))
			continue;
		uint64_t i = home_slot(key_of(hdr[s]), log_slots);
		for (uint64_t n = 0; n < slots && i != s; n++) {
			if (state_of(hdr[i]) == ST_EMPTY)
				hdr[i] = OPAQUE_WORD;
			i = (i + 1) & (slots - 1);
		}
	}
	call_mirror_hook(mirror_hook::delivery_before_pass_a, 0);
	// Pass A: values
	for (uint64_t s = 0; s < slots; s++)
		if (state_of(hdr[s]) == ST_LIVE &&
		    __atomic_load_n(mval() + s, __ATOMIC_RELAXED) != val[s])
			__atomic_store_n(mval() + s, val[s], __ATOMIC_RELAXED);
	// Pass B: the occupancy of every slot this delivery fills
	uint64_t filled = 0;
	for (uint64_t s = 0; s < slots; s++)
		if (__atomic_load_n(mhdr() + s, __ATOMIC_RELAXED) == 0 &&
		    state_of(hdr[s]) != ST_EMPTY) {
			__atomic_store_n(mhdr() + s, OPAQUE_WORD,
					 __ATOMIC_RELAXED);
			filled++;
		}
	std::atomic_thread_fence(std::memory_order_release);
	call_mirror_hook(mirror_hook::delivery_between_b_c, filled);
	// Pass C: the changed headers, in ascending slot order
	for (uint64_t s = 0; s < slots; s++) {
		if (__atomic_load_n(mhdr() + s, __ATOMIC_RELAXED) == hdr[s])
			continue;
		__atomic_store_n(mhdr() + s, hdr[s], __ATOMIC_RELEASE);
		call_mirror_hook(mirror_hook::delivery_after_pass_c_slot, s);
	}
	uint64_t live = 0, refused = 0;
	for (uint64_t s = 0; s < slots; s++) {
		live += state_of(hdr[s]) == ST_LIVE;
		refused += state_of(hdr[s]) == ST_REFUSED;
	}
	for (uint32_t c = 0; c < NUM_COUNTERS; c++) {
		uint64_t v;
		std::memcpy(&v, staging + st.counters + 8ull * c, 8);
		__atomic_store_n(status_word(DEVHASH_STATUS_COUNTERS + c), v,
				 __ATOMIC_RELAXED);
	}
	uint64_t count;
	std::memcpy(&count, staging + st.count, 8);
	__atomic_store_n(status_word(DEVHASH_STATUS_COUNT), count,
			 __ATOMIC_RELAXED);
	__atomic_store_n(status_word(DEVHASH_STATUS_LIVE), live,
			 __ATOMIC_RELAXED);
	__atomic_store_n(status_word(DEVHASH_STATUS_REFUSED), refused,
			 __ATOMIC_RELAXED);
}

bool mirror_view::mirror_live_rows(
	std::vector<std::pair<uint64_t, uint64_t>> &out)
{
	bool clean = true;
	out.clear();
	// the only writer: relaxed reads of its own stores
	for (uint64_t s = 0; s < slots; s++) {
		const uint64_t h = __atomic_load_n(mhdr() + s, __ATOMIC_RELAXED);
		if (state_of(h) == ST_CLAIMING)
			clean = false;
		else if (state_of(h) == ST_LIVE)
			out.emplace_back(s, row_of(h));
	}
	return clean;
}

void mirror_view::apply_rows(
	const std::vector<std::pair<uint64_t, uint64_t>> &live,
	const uint64_t *rows, uint64_t n, const uint64_t *tail)
{
	for (const auto &[s, row] : live) {
		if (row >= n || s >= slots)
			continue;
		if (__atomic_load_n(mval() + s, __ATOMIC_RELAXED) != rows[row])
			__atomic_store_n(mval() + s, rows[row], __ATOMIC_RELAXED);
	}
	for (uint32_t c = 0; c < NUM_COUNTERS; c++)
		__atomic_store_n(status_word(DEVHASH_STATUS_COUNTERS + c), tail[c],
				 __ATOMIC_RELAXED);
	__atomic_store_n(status_word(DEVHASH_STATUS_COUNT), tail[NUM_COUNTERS],
			 __ATOMIC_RELAXED);
}

void mirror_view::delivery_count_read_hook(uint64_t count)
{
	call_mirror_hook(mirror_hook::delivery_count_read, count);
}

void mirror_view::finish_delivery()
{
	__atomic_fetch_add(status_word(DEVHASH_STATUS_DELIVERIES), 1,
			   __ATOMIC_RELEASE);
}
} // namespace bpftime_gpu_maps::hash
