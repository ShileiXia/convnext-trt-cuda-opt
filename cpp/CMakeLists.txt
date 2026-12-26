cmake_minimum_required(VERSION 3.18)
project(convnext_trt_cuda_opt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_CUDA_TRT "Build CUDA kernels and TensorRT 10 C++17 benchmarks" OFF)

enable_testing()

if(MSVC)
    add_compile_options(/W4)
else()
    set(CONVNEXT_CXX_WARNINGS -Wall -Wextra -Wpedantic)
endif()

# Always build pure C++17 CPU reference tests (runs on GPU-less CI).
add_executable(test_preprocess_cpu tests/test_preprocess_cpu.cpp)
target_include_directories(test_preprocess_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(test_preprocess_cpu PRIVATE ${CONVNEXT_CXX_WARNINGS})
add_test(NAME test_preprocess_cpu COMMAND test_preprocess_cpu)

add_executable(test_layernorm_cpu tests/test_layernorm_cpu.cpp)
target_include_directories(test_layernorm_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(test_layernorm_cpu PRIVATE ${CONVNEXT_CXX_WARNINGS})
add_test(NAME test_layernorm_cpu COMMAND test_layernorm_cpu)

if(BUILD_CUDA_TRT)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 120)
    endif()

    find_package(CUDAToolkit REQUIRED)

    find_path(TRT_INCLUDE_DIR NvInfer.h
        HINTS
            ${TENSORRT_DIR}/include
            /usr/include/x86_64-linux-gnu
            /usr/local/include
    )
    find_library(TRT_NVINFER_LIB nvinfer
        HINTS
            ${TENSORRT_DIR}/lib
            /usr/lib/x86_64-linux-gnu
            /usr/local/lib
    )
    find_library(TRT_NVONNXPARSER_LIB nvonnxparser
        HINTS
            ${TENSORRT_DIR}/lib
            /usr/lib/x86_64-linux-gnu
            /usr/local/lib
    )
    if(NOT TRT_INCLUDE_DIR OR NOT TRT_NVINFER_LIB OR NOT TRT_NVONNXPARSER_LIB)
        message(FATAL_ERROR "TensorRT headers/libraries not found. Set -DTENSORRT_DIR=<path>.")
    endif()

    add_library(convnext_cuda_preprocess STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../cuda/src/fused_preprocess.cu
    )
    target_include_directories(convnext_cuda_preprocess PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../cuda/include
    )
    target_link_libraries(convnext_cuda_preprocess PUBLIC CUDA::cudart)
    target_compile_options(convnext_cuda_preprocess PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
    )

    add_library(convnext_cuda_layernorm STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../cuda/src/layernorm2d_kernels.cu
    )
    target_include_directories(convnext_cuda_layernorm PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../cuda/include
    )
    target_link_libraries(convnext_cuda_layernorm PUBLIC CUDA::cudart)
    target_compile_options(convnext_cuda_layernorm PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra -Xptxas=-v>
    )

    add_executable(test_cuda_preprocess tests/test_cuda_preprocess.cpp)
    target_include_directories(test_cuda_preprocess PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_cuda_preprocess PRIVATE convnext_cuda_preprocess)
    target_compile_options(test_cuda_preprocess PRIVATE ${CONVNEXT_CXX_WARNINGS})
    add_test(NAME test_cuda_preprocess COMMAND test_cuda_preprocess)

    add_executable(test_cuda_layernorm tests/test_cuda_layernorm.cpp)
    target_include_directories(test_cuda_layernorm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_cuda_layernorm PRIVATE convnext_cuda_layernorm)
    target_compile_options(test_cuda_layernorm PRIVATE ${CONVNEXT_CXX_WARNINGS})
    add_test(NAME test_cuda_layernorm COMMAND test_cuda_layernorm)

    add_executable(bench_preprocess src/bench_preprocess.cpp)
    target_include_directories(bench_preprocess PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bench_preprocess PRIVATE convnext_cuda_preprocess)
    target_compile_options(bench_preprocess PRIVATE ${CONVNEXT_CXX_WARNINGS})

    add_executable(bench_layernorm src/bench_layernorm.cpp)
    target_include_directories(bench_layernorm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bench_layernorm PRIVATE convnext_cuda_layernorm)
    target_compile_options(bench_layernorm PRIVATE ${CONVNEXT_CXX_WARNINGS})

    add_library(convnext_trt_engine STATIC src/trt_engine.cpp)
    target_include_directories(convnext_trt_engine PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${TRT_INCLUDE_DIR}
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(convnext_trt_engine PUBLIC
        ${TRT_NVINFER_LIB}
        ${TRT_NVONNXPARSER_LIB}
        CUDA::cudart
    )
    target_compile_options(convnext_trt_engine PRIVATE ${CONVNEXT_CXX_WARNINGS})

    add_executable(bench_trt_e2e src/bench_trt_e2e.cpp)
    target_include_directories(bench_trt_e2e PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bench_trt_e2e PRIVATE convnext_trt_engine)
    target_compile_options(bench_trt_e2e PRIVATE ${CONVNEXT_CXX_WARNINGS})

    add_executable(bench_batch_scaling src/bench_batch_scaling.cpp)
    target_include_directories(bench_batch_scaling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bench_batch_scaling PRIVATE convnext_trt_engine)
    target_compile_options(bench_batch_scaling PRIVATE ${CONVNEXT_CXX_WARNINGS})

    add_executable(bench_e2e_pipeline src/bench_e2e_pipeline.cpp)
    target_include_directories(bench_e2e_pipeline PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bench_e2e_pipeline PRIVATE convnext_trt_engine convnext_cuda_preprocess)
    target_compile_options(bench_e2e_pipeline PRIVATE ${CONVNEXT_CXX_WARNINGS})
endif()
