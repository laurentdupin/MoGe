cmake_minimum_required(VERSION 3.20)
project(moge2_native VERSION 0.1.1 LANGUAGES C CXX)
set(INFERBRIDGE_NATIVE_SUPPORT_DIR "" CACHE PATH
    "InferBridge native harness SDK directory")
if(NOT EXISTS "${INFERBRIDGE_NATIVE_SUPPORT_DIR}/InferBridgeNativeHarnessSupport.cmake")
    message(FATAL_ERROR
        "INFERBRIDGE_NATIVE_SUPPORT_DIR must identify the InferBridge native harness SDK")
endif()
include("${INFERBRIDGE_NATIVE_SUPPORT_DIR}/InferBridgeNativeHarnessSupport.cmake")
link_libraries(InferBridge::NativeHarnessSupport)
include("${INFERBRIDGE_FAMILIES_DIR}/moge2/moge2.cmake")

moge2_native_target(moge2_native "inferbridge.moge-2.native")

include(CTest)
moge2_native_tests(moge2 moge2_native)

if(MOGE2_WITH_VULKAN)
  foreach(PROBE encoder full_graph)
    set(PROBE_SOURCES encoder_gpu model_config gpu_model operators safetensors vulkan)
    if(PROBE STREQUAL "full_graph")
      list(APPEND PROBE_SOURCES graph_gpu moge_operators)
    endif()
    list(TRANSFORM PROBE_SOURCES REPLACE "(.+)" "${MOGE2_FAMILY_DIR}/src/\\1.cpp")
    add_executable(moge2_gpu_${PROBE}_probe
      tools/gpu_${PROBE}_probe.cpp ${PROBE_SOURCES} ${MOGE2_SHADER_HEADERS})
    target_include_directories(moge2_gpu_${PROBE}_probe PRIVATE
      "${MOGE2_FAMILY_DIR}/src" "${MOGE2_GENERATED_DIR}")
    target_link_libraries(moge2_gpu_${PROBE}_probe PRIVATE Vulkan::Vulkan)
    if(WIN32)
      target_link_libraries(moge2_gpu_${PROBE}_probe PRIVATE d3d12 dxgi)
    endif()
    if(MSVC)
      target_compile_options(moge2_gpu_${PROBE}_probe PRIVATE /W4 /permissive-)
    endif()
  endforeach()
endif()
