#ifndef BPFTIME_GPU_MAPS_EMIT_HPP
#define BPFTIME_GPU_MAPS_EMIT_HPP
// The map model's PTX emitters (plan gpu/extract-plan-20261214, step X1).
// Each function returns the PTX text of one map operation, from the map's
// descriptor (its device copy and geometry, which go into the text as
// immediates) and the names of the registers the host's probe code uses.
// Nothing here knows the host's probe language: the host finds the map
// operations in its probe code (bpftime: the llvmbpf recognizers in
// attach/nv_attach_impl/nv_thread_local_routing.cpp) and splices the text
// in. Labels and registers carry the host's sequence number n, which must
// be unique within a function.
//
// The key of a lookup or update is either a register (fwd, 32 or 64 bits
// wide: fwd_width) or, with fwd empty, the generic address of a u32
// (key_ptr).
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace bpftime_gpu_maps
{
// Sum arrays (1531).
struct sum_map_desc {
	int fd;
	uint64_t base; // device copy, 0 if none
	uint64_t value_size;
	uint64_t max_entries;
	uint64_t shards; // (SM slots, a power of two) x 32 lanes
};
// Device per-thread arrays (1532).
struct device_array_desc {
	int fd;
	uint64_t base; // device copy, 0 if none
	uint64_t value_size;
	uint64_t max_entries;
	uint64_t threads;
};
// Device hash maps (1533).
struct hash_map_desc {
	int fd;
	uint64_t base; // device block, 0 if none
	uint64_t max_entries;
	uint64_t shards; // as 1531's
	// K's live header at patch time, 0 when not live (or unknown); the
	// host supplies it (plan section 3, interface 4)
	std::function<uint64_t(uint32_t key)> live_header;
};
// Record streams (1534).
struct rec_stream_desc {
	int fd;
	uint64_t base; // this process's block (0: refused)
	// pack_map_info(E, S, has_buffers) of gpu_recstream_layout.h
	uint64_t packed;
	// wait-when-full mode (gpu_recwait_layout.h): the overflow channel's
	// control block; 0: the mode is off (the text as without the field)
	uint64_t wait_ctl = 0;
};

// A PTX immediate of a 64-bit pattern (signed decimal).
std::string imm64(uint64_t v);
// The key into a 32-bit register: forwarded, or loaded from key_ptr.
std::string key_into(const std::string &dst, const std::string &key_ptr,
		     const std::string &fwd, int width);
// A call of a device function with 64-bit arguments and result.
std::string devhash_call(const char *fn, const std::string &tag,
			 const std::vector<std::string> &args,
			 const std::string &ret);

bool sum_has_copy(const sum_map_desc &d);
// key_constant: the key is a patch-time constant; the shard is then the SM
// group's lane-0 slot, so a warp's adds share one address (one counter per
// key and SM group); otherwise (SM group x 32 + lane).
std::string sum_lookup(const sum_map_desc &d, long long fd, int n,
		       const std::string &key_ptr, const std::string &ret,
		       const std::string &fwd, int fwd_width,
		       bool key_constant = false);

bool device_array_has_copy(const device_array_desc &d);
std::string device_array_lookup(const device_array_desc &d, long long fd,
				int n, const std::string &key_ptr,
				const std::string &ret, const std::string &fwd,
				int fwd_width);

bool hash_has_copy(const hash_map_desc &d);
// word: the symbol of the key's .const word (plan S5), "" for none.
std::string hash_lookup(const hash_map_desc &d, long long fd, int n,
			const std::string &key_ptr, const std::string &ret,
			const std::string &fwd, int fwd_width,
			const std::string &word = "", uint32_t word_key = 0);
std::string hash_update(const hash_map_desc &d, long long fd, int n,
			const std::string &key_ptr, const std::string &value,
			const std::string &flags, const std::string &ret,
			const std::string &fwd, int fwd_width);

// A 64-bit add of value to a slot a sum-array or per-thread-array lookup
// returned (register addr, a global address from the layer's own copy):
// the block bpftime's routing writes for a program's atom.add on such an
// address (step X4), with an atom when dest names a register, else a red.
// id numbers the block's register (unique per function).
std::string slot_add_u64(const std::string &addr, const std::string &value,
			 const std::string &dest, int id);

// One record output on a record stream with a block (d.base != 0), in
// order: a size that is 0, above the stream's S or not a multiple of 8 is
// counted (SIZE, -E2BIG); a record the host could not place in an 8-aligned
// slot (ptr_ok false) is counted (ALIGN, -EFAULT); a block without buffers
// is counted (NORING, -ENOBUFS); otherwise the emit, its refusal inline.
// ptr: a register holding the record's generic address; ret: the result
// register.
enum class record_outcome { emitted, counted };
std::string record_output(const rec_stream_desc &d, long long fd, int n,
			  long long size, bool ptr_ok, const std::string &ptr,
			  const std::string &ret, record_outcome *how);
} // namespace bpftime_gpu_maps
#endif
