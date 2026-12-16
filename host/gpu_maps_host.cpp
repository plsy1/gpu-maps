// The host interface's storage (gpu_maps_host.h).
#include "gpu_maps_host.h"
#include <atomic>
#include <mutex>

namespace
{
gpu_maps_host current{};
// the deliveries' sync listeners (at most a few: one per delivery kind)
constexpr int MAX_LISTENERS = 8;
std::atomic<void (*)(void)> listeners[MAX_LISTENERS];
std::mutex listeners_mutex;
bool dispatcher_set = false;
void dispatch_sync()
{
	for (int i = 0; i < MAX_LISTENERS; i++)
		if (auto fn = listeners[i].load(std::memory_order_acquire))
			fn();
}
}



extern "C" const struct gpu_maps_host *gpu_maps_get_host(void)
{
	return &current;
}

extern "C" void gpu_maps_add_sync_listener(void (*fn)(void))
{
	std::lock_guard<std::mutex> g(listeners_mutex);
	for (int i = 0; i < MAX_LISTENERS; i++) {
		if (listeners[i].load(std::memory_order_relaxed) == fn)
			break;
		if (listeners[i].load(std::memory_order_relaxed) == nullptr) {
			listeners[i].store(fn, std::memory_order_release);
			break;
		}
	}
	if (!dispatcher_set && current.set_app_sync_listener) {
		current.set_app_sync_listener(current.ctx, dispatch_sync);
		dispatcher_set = true;
	}
}

extern "C" void gpu_maps_set_host(const struct gpu_maps_host *host)
{
	std::lock_guard<std::mutex> g(listeners_mutex);
	current = host ? *host : gpu_maps_host{};
	dispatcher_set = false;
	// listeners added before the host was set
	for (int i = 0; i < MAX_LISTENERS; i++)
		if (listeners[i].load(std::memory_order_relaxed) &&
		    current.set_app_sync_listener) {
			current.set_app_sync_listener(current.ctx, dispatch_sync);
			dispatcher_set = true;
			break;
		}
}
