cmake_minimum_required(VERSION 3.24)
project(warpforge VERSION 0.1.0 LANGUAGES CXX)

option(WARPFORGE_ENABLE_CUDA "Build CUDA kernels and GPU benchmarks when a CUDA compiler is available" ON)
option(WARPFORGE_BUILD_TESTS "Build the test suite" ON)

add_library(warpforge_options INTERFACE)
target_compile_features(warpforge_options INTERFACE cxx_std_20)
if(MSVC)
    target_compile_options(warpforge_options INTERFACE /W4 /permissive-)
else()
    target_compile_options(warpforge_options INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

add_library(warpforge_core INTERFACE)
target_include_directories(warpforge_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(warpforge_core INTERFACE warpforge_options)

add_executable(warpforge src/main.cpp)
target_link_libraries(warpforge PRIVATE warpforge_core)

if(WARPFORGE_BUILD_TESTS)
    enable_testing()
    add_executable(memory_model_test tests/memory_model_test.cpp)
    target_link_libraries(memory_model_test PRIVATE warpforge_core)
    add_test(NAME memory_model COMMAND memory_model_test)

    add_executable(shared_memory_test tests/shared_memory_test.cpp)
    target_link_libraries(shared_memory_test PRIVATE warpforge_core)
    add_test(NAME shared_memory COMMAND shared_memory_test)

    add_executable(divergence_test tests/divergence_test.cpp)
    target_link_libraries(divergence_test PRIVATE warpforge_core)
    add_test(NAME divergence COMMAND divergence_test)
endif()

if(WARPFORGE_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        add_executable(warpforge_cuda_bench cuda/benchmark.cu)
        target_compile_features(warpforge_cuda_bench PRIVATE cxx_std_17)
        set_target_properties(warpforge_cuda_bench PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED YES
        )
        target_link_libraries(warpforge_cuda_bench PRIVATE CUDA::cudart)
    else()
        message(STATUS "CUDA compiler not found; building the portable analysis core only")
    endif()
endif()
