# A project outside gpu-maps that finds an installed gpu-maps with
# find_package: consumer.c calls the C emitter (no CUDA, no GPU); with
# CONSUMER_CUDA=ON it also builds test/device_hash's program (nvcc, the C
# libraries, gpu_maps.cuh) against the install. The CI's check of an install.
cmake_minimum_required(VERSION 3.18)
project(gpu_maps_consumer LANGUAGES C)
option(CONSUMER_CUDA "Also build test/device_hash's program against the install" OFF)
find_package(gpu_maps 0.1 REQUIRED)
add_executable(consumer consumer.c)
target_link_libraries(consumer PRIVATE gpu_maps::emit_c)
if(CONSUMER_CUDA)
  # sm_70 unless the caller says otherwise (CUDA 13 dropped it)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70)
  endif()
  enable_language(CXX)
  enable_language(CUDA)
  add_executable(device_hash_test ../device_hash/device_hash_test.cu)
  set_target_properties(device_hash_test PROPERTIES CUDA_STANDARD 17)
  target_link_libraries(device_hash_test PRIVATE gpu_maps::stream_c gpu_maps::emit_c
    gpu_maps::device gpu_maps::store CUDA::cuda_driver)
endif()
