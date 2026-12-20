// The pre-waits (recstream_deliver.hpp): a wait with a call that does not
// hold other threads' launches, before an application call that does.
#include "recstream_internal.hpp"

namespace bpftime_gpu_maps::recstream
{
namespace
{
// blocks made in this process (never unmade): the pre-waits do nothing at 0
std::atomic<uint64_t> blocks_made{ 0 };
std::atomic<uint64_t> prewaits[3];
} // namespace

namespace internal
{
void note_block_made()
{
	blocks_made.fetch_add(1, std::memory_order_release);
}
} // namespace internal

void prewait_stream(CUstream stream)
{
	if (blocks_made.load(std::memory_order_acquire) == 0)
		return;
	prewaits[0].fetch_add(1, std::memory_order_relaxed);
	(void)cuStreamSynchronize(stream);
}

void prewait_context()
{
	if (blocks_made.load(std::memory_order_acquire) == 0)
		return;
	prewaits[1].fetch_add(1, std::memory_order_relaxed);
	(void)cuCtxSynchronize();
}

void prewait_async_copy(const void *host_dst, CUstream stream)
{
	if (blocks_made.load(std::memory_order_acquire) == 0)
		return;
	// pinned or managed memory is known to the driver; only an asynchronous
	// copy into pageable memory blocks the host (and holds launches)
	unsigned int type = 0;
	if (cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
				  (CUdeviceptr)host_dst) == CUDA_SUCCESS)
		return;
	prewaits[2].fetch_add(1, std::memory_order_relaxed);
	(void)cuStreamSynchronize(stream);
}

void prewait_counts(uint64_t out[3])
{
	for (int i = 0; i < 3; i++)
		out[i] = prewaits[i].load(std::memory_order_relaxed);
}
} // namespace bpftime_gpu_maps::recstream
