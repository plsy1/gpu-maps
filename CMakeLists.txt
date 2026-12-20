cmake_minimum_required(VERSION 3.18)

# The version: capi/gpu_maps_version.h
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/capi/gpu_maps_version.h _gm_version_lines
     REGEX "^#define GPU_MAPS_VERSION_(MAJOR|MINOR|PATCH) ")
foreach(_l ${_gm_version_lines})
  string(REGEX MATCH "(MAJOR|MINOR|PATCH) ([0-9]+)" _m "${_l}")
  set(_gm_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
endforeach()
project(gpu_maps VERSION ${_gm_MAJOR}.${_gm_MINOR}.${_gm_PATCH} LANGUAGES CXX)

set(_gm_top OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_gm_top ON)
endif()
# GPU_MAPS_WITH_CUDA: the store, the delivery and the C stream library need
# the CUDA driver API; the layouts and the PTX emitters do not.
option(GPU_MAPS_WITH_CUDA "Build the parts that use the CUDA driver API" ON)
# Installing and testing are on when gpu-maps is the top-level project (a host
# that adds it with add_subdirectory gets neither unless it asks).
option(GPU_MAPS_INSTALL "Install the libraries, headers and package files" ${_gm_top})
option(GPU_MAPS_BUILD_TESTS "Add the tests to ctest" ${_gm_top})
if(GPU_MAPS_WITH_CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()
include(GNUInstallDirs)
# Headers are installed in the source tree's layout under include/gpu_maps
# (the device sources include each other by relative paths).
set(GPU_MAPS_INCLUDE_DIR ${CMAKE_INSTALL_INCLUDEDIR}/gpu_maps)
set(_src ${CMAKE_CURRENT_SOURCE_DIR})

# gpu-maps: GPU-side map storage for GPU instrumentation.
# layout: the device layouts and the device functions' PTX (std only).
# emit: the PTX emitters; it sees only the layer's own directories, never a
# host one, so any host can build and call it.
add_library(gpu_maps_layout INTERFACE)
target_include_directories(gpu_maps_layout INTERFACE
  $<BUILD_INTERFACE:${_src}/layout> $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/layout>)

add_library(gpu_maps_emit STATIC emit/gpu_maps_emit.cpp)
set_target_properties(gpu_maps_emit PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
target_include_directories(gpu_maps_emit PUBLIC
  $<BUILD_INTERFACE:${_src}/emit> $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/emit>)
target_link_libraries(gpu_maps_emit PUBLIC gpu_maps_layout)

# store: the record stream's area and its operations, and the host interface
# (no CUDA). deliver: the deliveries (CUDA driver API). Both see only this
# repository and CUDA's headers.
if(GPU_MAPS_WITH_CUDA)
  add_library(gpu_maps_store STATIC host/gpu_maps_host.cpp store/recstream_store.cpp store/hash_store.cpp)
  set_target_properties(gpu_maps_store PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
  target_include_directories(gpu_maps_store PUBLIC
    $<BUILD_INTERFACE:${_src}/host> $<BUILD_INTERFACE:${_src}/store>
    $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/host> $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/store>)
  target_link_libraries(gpu_maps_store PUBLIC gpu_maps_layout)

  add_library(gpu_maps_deliver STATIC deliver/recstream_deliver.cpp
    deliver/recstream_wait.cpp deliver/recstream_trace.cpp deliver/prewait.cpp
    deliver/model_deliver.cpp)
  set_target_properties(gpu_maps_deliver PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
  target_include_directories(gpu_maps_deliver PUBLIC
    $<BUILD_INTERFACE:${_src}/deliver> $<BUILD_INTERFACE:${CUDAToolkit_INCLUDE_DIRS}>
    $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/deliver>)
  target_link_libraries(gpu_maps_deliver PUBLIC gpu_maps_store $<INSTALL_INTERFACE:CUDA::toolkit>)
endif()

# The C interface: the emitter alone (no CUDA) and the maps in a host's
# process (CUDA driver API).
add_library(gpu_maps_emit_c SHARED capi/gpu_maps_emit_c.cpp)
# The C libraries export only the functions of gpu_maps_c.h: compiled with
# hidden visibility (the header's declarations are default) and linked with
# capi/gpu_maps_c.map, which keeps every other symbol local (the C++ standard
# library's instantiations among them, also from the static libraries).
set_target_properties(gpu_maps_emit_c PROPERTIES CXX_STANDARD 20
  VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(gpu_maps_emit_c PUBLIC
  $<BUILD_INTERFACE:${_src}/capi> $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/capi>)
target_link_libraries(gpu_maps_emit_c PRIVATE gpu_maps_emit)
if(NOT APPLE)
  target_link_options(gpu_maps_emit_c PRIVATE "LINKER:--version-script=${_src}/capi/gpu_maps_c.map")
  set_property(TARGET gpu_maps_emit_c APPEND PROPERTY LINK_DEPENDS ${_src}/capi/gpu_maps_c.map)
endif()

if(GPU_MAPS_WITH_CUDA)
  add_library(gpu_maps_stream_c SHARED capi/gpu_maps_stream_c.cpp)
  set_target_properties(gpu_maps_stream_c PROPERTIES CXX_STANDARD 20
    VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_include_directories(gpu_maps_stream_c PUBLIC
    $<BUILD_INTERFACE:${_src}/capi> $<BUILD_INTERFACE:${_src}/host>
    $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/capi> $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/host>)
  target_link_libraries(gpu_maps_stream_c PRIVATE gpu_maps_deliver CUDA::cuda_driver)
  if(NOT APPLE)
    target_link_options(gpu_maps_stream_c PRIVATE "LINKER:--version-script=${_src}/capi/gpu_maps_c.map")
    set_property(TARGET gpu_maps_stream_c APPEND PROPERTY LINK_DEPENDS ${_src}/capi/gpu_maps_c.map)
  endif()
endif()

# Probes compiled by nvcc: device/gpu_maps.cuh and the layout it includes.
add_library(gpu_maps_device INTERFACE)
target_include_directories(gpu_maps_device INTERFACE
  $<BUILD_INTERFACE:${_src}/device> $<INSTALL_INTERFACE:${GPU_MAPS_INCLUDE_DIR}/device>)
target_link_libraries(gpu_maps_device INTERFACE gpu_maps_layout)
target_compile_options(gpu_maps_device INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

# gpu_maps:: names, the same in a build tree (add_subdirectory) and an install
set(_gm_targets layout emit emit_c device)
if(GPU_MAPS_WITH_CUDA)
  list(APPEND _gm_targets store deliver stream_c)
endif()
foreach(_t ${_gm_targets})
  add_library(gpu_maps::${_t} ALIAS gpu_maps_${_t})
  set_target_properties(gpu_maps_${_t} PROPERTIES EXPORT_NAME ${_t})
endforeach()

if(GPU_MAPS_INSTALL)
  list(TRANSFORM _gm_targets PREPEND gpu_maps_ OUTPUT_VARIABLE _gm_install_targets)
  install(TARGETS ${_gm_install_targets} EXPORT gpu_maps_targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  # the headers a host uses (the device sources included by gpu_maps.cuh among
  # them), in the tree's layout
  install(FILES capi/gpu_maps_c.h capi/gpu_maps_version.h DESTINATION ${GPU_MAPS_INCLUDE_DIR}/capi)
  install(FILES host/gpu_maps_host.h DESTINATION ${GPU_MAPS_INCLUDE_DIR}/host)
  install(FILES device/gpu_maps.cuh DESTINATION ${GPU_MAPS_INCLUDE_DIR}/device)
  install(FILES layout/gpu_devhash_layout.h layout/gpu_recstream_layout.h
    layout/gpu_recwait_layout.h layout/ptx_forms.cuh layout/devhash_ptx.h
    layout/recstream_ptx.h layout/recwait_ptx.h DESTINATION ${GPU_MAPS_INCLUDE_DIR}/layout)
  install(FILES layout/devhash/devhash.cu DESTINATION ${GPU_MAPS_INCLUDE_DIR}/layout/devhash)
  install(FILES layout/recstream/recstream.cu DESTINATION ${GPU_MAPS_INCLUDE_DIR}/layout/recstream)
  install(FILES layout/recwait/recwait.cu DESTINATION ${GPU_MAPS_INCLUDE_DIR}/layout/recwait)
  install(FILES emit/gpu_maps_emit.hpp DESTINATION ${GPU_MAPS_INCLUDE_DIR}/emit)
  if(GPU_MAPS_WITH_CUDA)
    install(FILES store/hash_store.hpp store/model_store.hpp store/recstream_store.hpp
      DESTINATION ${GPU_MAPS_INCLUDE_DIR}/store)
    install(FILES deliver/model_deliver.hpp deliver/recstream_deliver.hpp
      DESTINATION ${GPU_MAPS_INCLUDE_DIR}/deliver)
  endif()

  set(_gm_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/gpu_maps)
  install(EXPORT gpu_maps_targets NAMESPACE gpu_maps:: FILE gpu_mapsTargets.cmake
    DESTINATION ${_gm_cmake_dir})
  include(CMakePackageConfigHelpers)
  configure_package_config_file(cmake/gpu_mapsConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/gpu_mapsConfig.cmake INSTALL_DESTINATION ${_gm_cmake_dir})
  # before 1.0 a new minor version may break the interface
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/gpu_mapsConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/gpu_mapsConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/gpu_mapsConfigVersion.cmake DESTINATION ${_gm_cmake_dir})

  set(GPU_MAPS_PC_LIBS "-lgpu_maps_emit_c")
  if(GPU_MAPS_WITH_CUDA)
    set(GPU_MAPS_PC_LIBS "-lgpu_maps_stream_c -lgpu_maps_emit_c")
  endif()
  # the prefix relative to the .pc file, so an install can be moved
  file(RELATIVE_PATH GPU_MAPS_PC_PREFIX_REL ${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig
       ${CMAKE_INSTALL_PREFIX})
  configure_file(cmake/gpu-maps.pc.in ${CMAKE_CURRENT_BINARY_DIR}/gpu-maps.pc @ONLY)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/gpu-maps.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
  install(FILES LICENSE README.md README.zh-CN.md CHANGELOG.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
endif()

# ctest: the emitter's text (no GPU); with CUDA, the leak check (nvcc) and the
# tests that need a GPU (label gpu).
if(GPU_MAPS_BUILD_TESTS)
  enable_testing()
  set(_t ${CMAKE_CURRENT_BINARY_DIR}/test)
  add_test(NAME emit_golden COMMAND bash ${_src}/test/emit_golden/run.sh)
  set_tests_properties(emit_golden PROPERTIES ENVIRONMENT "WORK=${_t}/emit_golden"
    FIXTURES_REQUIRED gm_test_dirs)
  add_test(NAME gm_test_dirs COMMAND ${CMAKE_COMMAND} -E make_directory
    ${_t}/emit_golden ${_t}/no_leak ${_t}/device_forms ${_t}/recwait ${_t}/device_hash)
  set_tests_properties(gm_test_dirs PROPERTIES FIXTURES_SETUP gm_test_dirs)
  if(GPU_MAPS_WITH_CUDA)
    set(_env "PATH=${CUDAToolkit_BIN_DIR}:$ENV{PATH}")
    add_test(NAME no_leak COMMAND bash ${_src}/test/no_leak/run.sh)
    set_tests_properties(no_leak PROPERTIES LABELS nvcc
      ENVIRONMENT "${_env};WORK=${_t}/no_leak" FIXTURES_REQUIRED gm_test_dirs)
    add_test(NAME device_forms COMMAND python3 -I ${_src}/test/device_forms/check.py
      $<TARGET_FILE:gpu_maps_emit_c> ${_t}/device_forms)
    add_test(NAME recwait COMMAND bash ${_src}/test/recwait/build_run.sh
      $<TARGET_FILE_DIR:gpu_maps_stream_c>)
    add_test(NAME device_hash COMMAND bash ${_src}/test/device_hash/run.sh
      $<TARGET_FILE_DIR:gpu_maps_stream_c>)
    set_tests_properties(device_forms PROPERTIES ENVIRONMENT "${_env}")
    set_tests_properties(recwait PROPERTIES ENVIRONMENT "${_env};OUT=${_t}/recwait")
    set_tests_properties(device_hash PROPERTIES ENVIRONMENT "${_env};OUT=${_t}/device_hash")
    set_tests_properties(device_forms recwait device_hash PROPERTIES LABELS gpu RUN_SERIAL ON
      FIXTURES_REQUIRED gm_test_dirs)
  endif()
endif()
