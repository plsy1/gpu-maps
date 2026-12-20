# Changelog

## 0.1.0 (2026-12-21)

The first versioned release.

- Four maps: the sum array, the per-thread array, the device hash map, and the record stream
  (with an optional wait-when-full mode).
- Two probe routes: PTX emitters (`libgpu_maps_emit_c.so`) for hosts that splice PTX (bpftime,
  Neutrino), and CUDA C forms (`device/gpu_maps.cuh`) for probes compiled by nvcc (NVBit),
  including the device hash map (`hash_slot`, `hash_insert`, `hash_add`).
- The maps in a host's process (`libgpu_maps_stream_c.so`): device memory, the delivery threads,
  batch polls, snapshots and status words; the pre-waits for application calls that hold kernel
  launches.
- Packaging: `install()`, a CMake package (`find_package(gpu_maps)`, `gpu_maps::` targets), a
  pkg-config file (`gpu-maps`), versioned shared libraries (SONAME `.so.0`).
- Tests: the wait mode, the nvcc forms against the emitters (sum and per-thread arrays, the hash
  map on a real map), the emitters' text against a golden copy, and the device header's names
  (none in a host's global namespace); `ctest`, and a GitHub workflow for what needs no GPU.

Known limits: measured on one integrated GPU (Jetson Orin, sm_87); the per-thread array's thread
count is fixed at open; the device hash map has no GPU-side deletes and is single-process in the
C interface.
