cmake_minimum_required(VERSION 3.18)
project(gpu_maps LANGUAGES CXX)

# GPU_MAPS_WITH_CUDA: the store, the delivery and the C stream library need
# the CUDA driver API; the layouts and the PTX emitters do not.
option(GPU_MAPS_WITH_CUDA "Build the parts that use the CUDA driver API" ON)
if(GPU_MAPS_WITH_CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# gpu-maps: GPU-side map storage for GPU instrumentation.
# layout: the device layouts and the device functions' PTX (std only).
# emit: the PTX emitters; it sees only the layer's own directories, never a
# host one, so any host can build and call it.
add_library(gpu_maps_layout INTERFACE)
target_include_directories(gpu_maps_layout INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/layout)

add_library(gpu_maps_emit STATIC emit/gpu_maps_emit.cpp)
set_target_properties(gpu_maps_emit PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
target_include_directories(gpu_maps_emit PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/emit)
target_link_libraries(gpu_maps_emit PUBLIC gpu_maps_layout)

# store: the record stream's area and its operations, and the host interface
# (no CUDA). deliver: the deliveries (CUDA driver API). Both see only this
# repository and CUDA's headers.
if(GPU_MAPS_WITH_CUDA)
  add_library(gpu_maps_store STATIC host/gpu_maps_host.cpp store/recstream_store.cpp store/hash_store.cpp)
  set_target_properties(gpu_maps_store PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
  target_include_directories(gpu_maps_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/host ${CMAKE_CURRENT_SOURCE_DIR}/store)
  target_link_libraries(gpu_maps_store PUBLIC gpu_maps_layout)

  add_library(gpu_maps_deliver STATIC deliver/recstream_deliver.cpp
    deliver/recstream_wait.cpp deliver/recstream_trace.cpp deliver/prewait.cpp
    deliver/model_deliver.cpp)
  set_target_properties(gpu_maps_deliver PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
  target_include_directories(gpu_maps_deliver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/deliver ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(gpu_maps_deliver PUBLIC gpu_maps_store)
endif()

# The C interface: the emitter alone (no CUDA) and the maps in a host's
# process (CUDA driver API).
add_library(gpu_maps_emit_c SHARED capi/gpu_maps_emit_c.cpp)
set_target_properties(gpu_maps_emit_c PROPERTIES CXX_STANDARD 20)
target_include_directories(gpu_maps_emit_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/capi)
target_link_libraries(gpu_maps_emit_c PRIVATE gpu_maps_emit)

if(GPU_MAPS_WITH_CUDA)
  add_library(gpu_maps_stream_c SHARED capi/gpu_maps_stream_c.cpp)
  set_target_properties(gpu_maps_stream_c PROPERTIES CXX_STANDARD 20)
  target_include_directories(gpu_maps_stream_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/capi)
  target_link_libraries(gpu_maps_stream_c PRIVATE gpu_maps_deliver CUDA::cuda_driver)
endif()
