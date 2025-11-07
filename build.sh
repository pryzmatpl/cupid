#!/bin/bash
set -e

echo "Building Kimi-CPU-Infer (C++23)..."

# Check for Conan
if ! command -v conan &> /dev/null; then
    echo "Error: Conan not found. Install with: pip install conan"
    exit 1
fi

# Check for CMake
if ! command -v cmake &> /dev/null; then
    echo "Error: CMake not found. Install with your package manager."
    exit 1
fi

# Create build directory
mkdir -p build
cd build

# Install dependencies with Conan
echo "Installing dependencies with Conan..."
conan install .. --output-folder=. --build=missing -s build_type=Release

# Configure with CMake
echo "Configuring with CMake..."
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake \
         -DCMAKE_BUILD_TYPE=Release \
         -G Ninja

# Build
echo "Building..."
cmake --build . --config Release

echo "Build complete! Binary: build/bin/kimi-cpu-infer"

