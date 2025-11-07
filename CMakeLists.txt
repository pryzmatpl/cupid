cmake_minimum_required(VERSION 3.25)
project(kimi-cpu-infer VERSION 0.1.0 LANGUAGES CXX)

# Require C++23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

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
find_package(Eigen3 REQUIRED)
find_package(CLI11 REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(TBB REQUIRED)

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
)

# Headers
set(HEADERS
    include/kimi/config.hpp
    include/kimi/model.hpp
    include/kimi/memory.hpp
    include/kimi/attention.hpp
    include/kimi/moe.hpp
    include/kimi/tensor.hpp
)

# Executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

# Link libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    Eigen3::Eigen
    CLI11::CLI11
    nlohmann_json::nlohmann_json
    TBB::tbb
)

# Platform-specific linking
if(PLATFORM_LINUX)
    target_link_libraries(${PROJECT_NAME} PRIVATE pthread)
endif()

# Install
install(TARGETS ${PROJECT_NAME} DESTINATION bin)

# Benchmark executable (optional)
option(BUILD_BENCHMARKS "Build benchmark suite" ON)
if(BUILD_BENCHMARKS)
    find_package(benchmark QUIET)
    if(benchmark_FOUND)
        add_executable(${PROJECT_NAME}-bench
            benches/inference.cpp
        )
        target_link_libraries(${PROJECT_NAME}-bench PRIVATE
            ${PROJECT_NAME}
            benchmark::benchmark
            benchmark::benchmark_main
        )
    endif()
endif()

