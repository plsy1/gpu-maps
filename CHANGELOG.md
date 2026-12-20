# Changelog

## 0.1.1 (2026-12-21)

Packaging only; the libraries' code and interfaces are those of 0.1.0.

- The install can be moved: `gpu-maps.pc` finds the prefix relative to itself (the CMake
  package already did).
- The install carries LICENSE, README.md and CHANGELOG.md (`share/doc/gpu_maps`).
- The two C libraries export only the C interface (hidden visibility and a linker version
  script): no C++ standard library symbol of theirs can meet a host's.
- Each release has a prebuilt package for x86_64 Linux
  (`gpu-maps-<version>-linux-x86_64.tar.gz`: all five libraries, the headers, the CMake package
  and the pkg-config file), built by the CI in NVIDIA's CUDA 12.4 container on Ubuntu 22.04 with
  GCC 13. The C libraries carry the C++ runtime, so they need glibc 2.35 and an NVIDIA driver
  for CUDA 12 or newer; the static C++ libraries need GCC 13's libstdc++ or newer. Built and
  linked in the CI, not run on an x86_64 GPU.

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
