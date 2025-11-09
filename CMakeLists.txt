cmake_minimum_required(VERSION 3.25)
project(kimi-cpu-infer VERSION 0.1.0 LANGUAGES CXX)

# Require C++23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Check C++23 support
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-std=c++23" CXX23_SUPPORTED)
if(NOT CXX23_SUPPORTED)
    check_cxx_compiler_flag("-std=c++2b" CXX2B_SUPPORTED)
    if(CXX2B_SUPPORTED)
        set(CMAKE_CXX_STANDARD 2b)
    else()
        message(WARNING "C++23 not fully supported, trying C++20")
        set(CMAKE_CXX_STANDARD 20)
    endif()
endif()

# Platform detection
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(PLATFORM_LINUX ON)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(PLATFORM_WINDOWS ON)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(PLATFORM_MACOS ON)
endif()

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler-specific flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
    add_compile_options(-march=native)  # AVX2 optimizations
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O3 -DNDEBUG)
    endif()
endif()

# Find packages (via Conan)
# Note: Conan packages might have different names, try both
find_package(Eigen3 QUIET)
if(NOT Eigen3_FOUND)
    find_package(eigen3 QUIET)
    if(eigen3_FOUND)
        set(Eigen3_FOUND TRUE)
        set(Eigen3_INCLUDE_DIRS ${eigen3_INCLUDE_DIRS})
    endif()
endif()

find_package(CLI11 REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(TBB REQUIRED)

# Check if packages were found
if(NOT Eigen3_FOUND)
    message(FATAL_ERROR "Eigen3 not found. Run: conan install .. --build=missing")
endif()
if(NOT CLI11_FOUND)
    message(FATAL_ERROR "CLI11 not found. Run: conan install .. --build=missing")
endif()
if(NOT nlohmann_json_FOUND)
    message(FATAL_ERROR "nlohmann_json not found. Run: conan install .. --build=missing")
endif()
if(NOT TBB_FOUND)
    message(FATAL_ERROR "TBB not found. Run: conan install .. --build=missing")
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Source files
set(SOURCES
    src/main.cpp
    src/model.cpp
    src/memory.cpp
    src/attention.cpp
    src/moe.cpp
    src/safetensors.cpp
    src/rope.cpp
    src/tokenizer.cpp
    src/gpu_memory.cpp
    src/gpu_compute.cpp
    src/gpu_shard_manager.cpp
)

# Headers
set(HEADERS
    include/kimi/config.hpp
    include/kimi/model.hpp
    include/kimi/memory.hpp
    include/kimi/attention.hpp
    include/kimi/moe.hpp
    include/kimi/tensor.hpp
    include/kimi/norm.hpp
    include/kimi/kv_cache.hpp
    include/kimi/quantization.hpp
    include/kimi/safetensors.hpp
    include/kimi/tokenizer.hpp
    include/kimi/gpu_memory.hpp
    include/kimi/gpu_compute.hpp
)

# Executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

# Link libraries
if(TARGET Eigen3::Eigen)
    target_link_libraries(${PROJECT_NAME} PRIVATE Eigen3::Eigen)
elseif(Eigen3_FOUND)
    target_include_directories(${PROJECT_NAME} PRIVATE ${Eigen3_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "Eigen3 not found")
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE
    CLI11::CLI11
    nlohmann_json::nlohmann_json
    TBB::tbb
)

# ROCm/HIP detection and linking
find_path(ROCM_INCLUDE_DIR hip/hip_runtime.h
    PATHS
    /opt/rocm/include
    /usr/include
    ENV ROCM_PATH
    PATH_SUFFIXES include
)

if(ROCM_INCLUDE_DIR)
    message(STATUS "Found ROCm: ${ROCM_INCLUDE_DIR}")
    target_include_directories(${PROJECT_NAME} PRIVATE ${ROCM_INCLUDE_DIR})
    
    # Find ROCm libraries
    find_library(AMD_HIP_LIB amdhip64
        PATHS
        /opt/rocm/lib
        /usr/lib
        ENV ROCM_PATH
        PATH_SUFFIXES lib lib64
    )
    
    if(AMD_HIP_LIB)
        target_link_libraries(${PROJECT_NAME} PRIVATE ${AMD_HIP_LIB})
        target_compile_definitions(${PROJECT_NAME} PRIVATE __HIP_PLATFORM_AMD__)
        message(STATUS "Found AMD HIP library: ${AMD_HIP_LIB}")
        
        # Compile HIP kernels
        find_program(HIPCC_EXECUTABLE hipcc
            PATHS
            /opt/rocm/bin
            /usr/bin
            ENV ROCM_PATH
            PATH_SUFFIXES bin
        )
        
        if(HIPCC_EXECUTABLE)
            message(STATUS "Found HIP compiler: ${HIPCC_EXECUTABLE}")
            
            # Compile GPU kernels
            set(GPU_KERNEL_SRC src/gpu_kernels.hip)
            set(GPU_KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/gpu_kernels.o)
            
            add_custom_command(
                OUTPUT ${GPU_KERNEL_OBJ}
                COMMAND ${HIPCC_EXECUTABLE} -c ${CMAKE_CURRENT_SOURCE_DIR}/${GPU_KERNEL_SRC}
                    -o ${GPU_KERNEL_OBJ}
                    -I${CMAKE_CURRENT_SOURCE_DIR}/include
                    -I${ROCM_INCLUDE_DIR}
                    --offload-arch=gfx1100  # RDNA3 (7900XTX)
                    -O3
                DEPENDS ${GPU_KERNEL_SRC}
                COMMENT "Compiling HIP kernels"
            )
            
            add_custom_target(gpu_kernels_target DEPENDS ${GPU_KERNEL_OBJ})
            add_dependencies(${PROJECT_NAME} gpu_kernels_target)
            target_sources(${PROJECT_NAME} PRIVATE ${GPU_KERNEL_OBJ})
        else()
            message(WARNING "HIP compiler (hipcc) not found. GPU kernels will not be compiled.")
        endif()
        
        # Also link to test target
        if(TARGET ${PROJECT_NAME}-test)
            target_link_libraries(${PROJECT_NAME}-test PRIVATE ${AMD_HIP_LIB})
            target_compile_definitions(${PROJECT_NAME}-test PRIVATE __HIP_PLATFORM_AMD__)
            if(HIPCC_EXECUTABLE AND TARGET gpu_kernels_target)
                add_dependencies(${PROJECT_NAME}-test gpu_kernels_target)
                target_sources(${PROJECT_NAME}-test PRIVATE ${GPU_KERNEL_OBJ})
            endif()
        endif()
    else()
        message(WARNING "ROCm headers found but HIP library not found. GPU support will be disabled.")
    endif()
else()
    message(STATUS "ROCm not found. Building CPU-only version.")
endif()

# Platform-specific linking
if(PLATFORM_LINUX)
    target_link_libraries(${PROJECT_NAME} PRIVATE pthread)
    # Link filesystem library (needed on some systems for std::filesystem)
    target_link_libraries(${PROJECT_NAME} PRIVATE stdc++fs)
endif()

if(PLATFORM_MACOS)
    # macOS might need different linking
    target_link_libraries(${PROJECT_NAME} PRIVATE c++abi)
endif()

# Install
install(TARGETS ${PROJECT_NAME} DESTINATION bin)

# Testing
option(BUILD_TESTS "Build test suite" ON)
if(BUILD_TESTS)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        enable_testing()
        
        # Test sources (exclude main.cpp from test build)
               set(TEST_SOURCES
                   tests/test_main.cpp
                   tests/test_quantization.cpp
                   tests/test_norm.cpp
                   tests/test_kv_cache.cpp
                   tests/test_attention.cpp
                   tests/test_moe.cpp
                   tests/test_safetensors.cpp
                   tests/test_tokenizer.cpp
                   tests/test_memory.cpp
                   tests/test_model.cpp
                   tests/test_expert_weights.cpp
                   tests/test_shard_prefetching.cpp
                   tests/test_gpu_memory.cpp
                   tests/test_gpu_compute.cpp
                   tests/test_gpu_shard_manager.cpp
               )
        
        # Source files without main.cpp
        set(TEST_LIB_SOURCES
            src/model.cpp
            src/memory.cpp
            src/attention.cpp
            src/moe.cpp
            src/safetensors.cpp
            src/rope.cpp
            src/tokenizer.cpp
            src/gpu_memory.cpp
            src/gpu_compute.cpp
            src/gpu_shard_manager.cpp
        )
        
        add_executable(${PROJECT_NAME}-test ${TEST_SOURCES} ${TEST_LIB_SOURCES} ${HEADERS})
        
        target_link_libraries(${PROJECT_NAME}-test PRIVATE
            GTest::gtest
            GTest::gtest_main
            GTest::gmock
            Eigen3::Eigen
            CLI11::CLI11
            nlohmann_json::nlohmann_json
            TBB::tbb
        )
        
        if(PLATFORM_LINUX)
            target_link_libraries(${PROJECT_NAME}-test PRIVATE pthread stdc++fs)
        endif()
        
        if(PLATFORM_MACOS)
            target_link_libraries(${PROJECT_NAME}-test PRIVATE c++abi)
        endif()
        
        # Link ROCm for tests if available
        if(ROCM_INCLUDE_DIR AND AMD_HIP_LIB)
            target_include_directories(${PROJECT_NAME}-test PRIVATE ${ROCM_INCLUDE_DIR})
            target_link_libraries(${PROJECT_NAME}-test PRIVATE ${AMD_HIP_LIB})
            target_compile_definitions(${PROJECT_NAME}-test PRIVATE __HIP_PLATFORM_AMD__)
        endif()
        
        add_test(NAME ${PROJECT_NAME}-test COMMAND ${PROJECT_NAME}-test)
        
        message(STATUS "Tests enabled: ${PROJECT_NAME}-test")
    else()
        message(WARNING "GTest not found. Install with: conan install gtest/1.14.0@ --build=missing")
    endif()
endif()

# Benchmark executable (optional)
option(BUILD_BENCHMARKS "Build benchmark suite" OFF)
if(BUILD_BENCHMARKS)
    find_package(benchmark QUIET)
    if(benchmark_FOUND)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/benches/inference.cpp)
            add_executable(${PROJECT_NAME}-bench
                benches/inference.cpp
            )
            target_link_libraries(${PROJECT_NAME}-bench PRIVATE
                ${PROJECT_NAME}
                benchmark::benchmark
                benchmark::benchmark_main
            )
        else()
            message(WARNING "Benchmark source file not found, skipping benchmark build")
        endif()
    else()
        message(WARNING "Google Benchmark not found, skipping benchmark build")
    endif()
endif()

