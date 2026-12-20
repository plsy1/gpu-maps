# A project outside gpu-maps that finds an installed gpu-maps with
# find_package and calls the C emitter (no CUDA, no GPU): the CI's check of
# the install.
cmake_minimum_required(VERSION 3.18)
project(gpu_maps_consumer LANGUAGES C)
find_package(gpu_maps 0.1 REQUIRED)
add_executable(consumer consumer.c)
target_link_libraries(consumer PRIVATE gpu_maps::emit_c)
