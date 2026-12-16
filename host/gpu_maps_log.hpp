#ifndef BPFTIME_GPU_MAPS_LOG_HPP
#define BPFTIME_GPU_MAPS_LOG_HPP
// The layer's diagnostics: the format strings of the code they came from
// (spdlog's {} syntax, std::format), sent to the host's sink as one line.
#include "gpu_maps_host.h"
#include <format>
#include <string>

namespace bpftime_gpu_maps
{
inline void log_line(int level, const char *file, int line,
		     const std::string &text)
{
	const gpu_maps_host *h = gpu_maps_get_host();
	if (h->log)
		h->log(h->ctx, level, file, line, text.c_str());
}
} // namespace bpftime_gpu_maps

// Never throws (callers include catch handlers and functions that must not
// throw): a line that cannot be formatted or allocated is dropped.
#define GPU_MAPS_LOG(level, ...)                                               \
	do {                                                                   \
		try {                                                          \
			::bpftime_gpu_maps::log_line(level, __FILE__, __LINE__, \
						     std::format(__VA_ARGS__)); \
		} catch (...) {                                                \
		}                                                              \
	} while (0)
#define GPU_MAPS_INFO(...) GPU_MAPS_LOG(GPU_MAPS_LOG_INFO, __VA_ARGS__)
#define GPU_MAPS_WARN(...) GPU_MAPS_LOG(GPU_MAPS_LOG_WARN, __VA_ARGS__)
#define GPU_MAPS_ERROR(...) GPU_MAPS_LOG(GPU_MAPS_LOG_ERROR, __VA_ARGS__)
#endif
