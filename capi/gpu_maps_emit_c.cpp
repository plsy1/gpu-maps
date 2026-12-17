// libgpu_maps_emit_c.so (gpu_maps_c.h): the record stream's emitter and
// device functions for hosts other than bpftime. No CUDA.
#include "gpu_maps_c.h"
#include "gpu_maps_emit.hpp"
#include "recstream_ptx.h"
#include "recwait_ptx.h"
#include "devhash_ptx.h"
#include "gpu_recstream_layout.h"
#include <cstdlib>
#include <cstring>

extern "C" uint64_t gpu_maps_c_record_geom(uint64_t packed,
					  uint64_t record_bytes)
{
	using namespace bpftime_recstream;
	const uint64_t e = info_entries(packed), s = info_value_size(packed);
	if (e == 0 || record_bytes == 0 || record_bytes > s ||
	    record_bytes % 8 != 0)
		return 0;
	return make_geom(e, s / 8, record_bytes / 8);
}

extern "C" char *gpu_maps_c_record_output(uint64_t base, uint64_t packed,
					  int fd, int n, int64_t size,
					  int ptr_ok, const char *ptr,
					  const char *ret, int *emitted)
{
	try {
		bpftime_gpu_maps::rec_stream_desc d{ fd, base, packed };
		bpftime_gpu_maps::record_outcome how;
		const std::string t = bpftime_gpu_maps::record_output(
			d, fd, n, (long long)size, ptr_ok != 0, ptr, ret, &how);
		if (emitted)
			*emitted = how == bpftime_gpu_maps::record_outcome::emitted;
		char *out = (char *)std::malloc(t.size() + 1);
		if (out)
			std::memcpy(out, t.c_str(), t.size() + 1);
		return out;
	} catch (...) {
		return nullptr;
	}
}

extern "C" void gpu_maps_c_free(char *text)
{
	std::free(text);
}

extern "C" char *gpu_maps_c_record_output_wait(uint64_t base, uint64_t packed,
					       uint64_t ctl, int fd, int n,
					       int64_t size, int ptr_ok,
					       const char *ptr, const char *ret,
					       int *emitted)
{
	try {
		bpftime_gpu_maps::rec_stream_desc d{ fd, base, packed, ctl };
		bpftime_gpu_maps::record_outcome how;
		const std::string t = bpftime_gpu_maps::record_output(
			d, fd, n, (long long)size, ptr_ok != 0, ptr, ret, &how);
		if (emitted)
			*emitted = how == bpftime_gpu_maps::record_outcome::emitted;
		char *out = (char *)std::malloc(t.size() + 1);
		if (out)
			std::memcpy(out, t.c_str(), t.size() + 1);
		return out;
	} catch (...) {
		return nullptr;
	}
}

extern "C" const char *gpu_maps_c_recwait_ptx(void)
{
	return RECWAIT_PTX;
}

extern "C" const char *gpu_maps_c_recstream_ptx(void)
{
	return RECSTREAM_PTX;
}

namespace
{
char *dup_text(const std::string &t)
{
	char *out = (char *)std::malloc(t.size() + 1);
	if (out)
		std::memcpy(out, t.c_str(), t.size() + 1);
	return out;
}
} // namespace

extern "C" char *gpu_maps_c_sum_lookup(uint64_t base, uint64_t value_size,
				       uint64_t max_entries, uint64_t shards,
				       int n, const char *key, const char *ret)
{
	try {
		bpftime_gpu_maps::sum_map_desc d{ 0, base, value_size,
						  max_entries, shards };
		return dup_text(bpftime_gpu_maps::sum_lookup(d, 0, n, "", ret,
							     key, 32));
	} catch (...) {
		return nullptr;
	}
}

extern "C" char *gpu_maps_c_array_lookup(uint64_t base, uint64_t value_size,
					 uint64_t max_entries, uint64_t threads,
					 int n, const char *key, const char *ret)
{
	try {
		bpftime_gpu_maps::device_array_desc d{ 0, base, value_size,
						       max_entries, threads };
		return dup_text(bpftime_gpu_maps::device_array_lookup(
			d, 0, n, "", ret, key, 32));
	} catch (...) {
		return nullptr;
	}
}

extern "C" char *gpu_maps_c_slot_add(const char *addr, const char *value,
				     const char *dest, int n)
{
	try {
		return dup_text(bpftime_gpu_maps::slot_add_u64(
			addr, value, dest ? dest : "", n));
	} catch (...) {
		return nullptr;
	}
}

extern "C" char *gpu_maps_c_hash_lookup(uint64_t base, uint64_t max_entries,
					uint64_t shards, int n, const char *key,
					const char *ret)
{
	try {
		bpftime_gpu_maps::hash_map_desc d{ 0, base, max_entries, shards,
						   {} };
		return dup_text(bpftime_gpu_maps::hash_lookup(d, 0, n, "", ret,
							      key, 32));
	} catch (...) {
		return nullptr;
	}
}

extern "C" char *gpu_maps_c_hash_update(uint64_t base, uint64_t max_entries,
					uint64_t shards, int n, const char *key,
					const char *value, const char *flags,
					const char *ret)
{
	try {
		bpftime_gpu_maps::hash_map_desc d{ 0, base, max_entries, shards,
						   {} };
		return dup_text(bpftime_gpu_maps::hash_update(
			d, 0, n, "", value, flags, ret, key, 32));
	} catch (...) {
		return nullptr;
	}
}

extern "C" const char *gpu_maps_c_devhash_ptx(void)
{
	return DEVHASH_PTX;
}
