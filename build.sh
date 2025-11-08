#!/bin/bash
set -e

# Handle clean option
if [ "$1" == "clean" ]; then
    echo "Cleaning build directory..."
    rm -rf build
    rm -f CMakeUserPresets.json
    echo "Clean complete!"
    exit 0
fi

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

# Clean old CMake cache if path changed
if [ -f build/CMakeCache.txt ]; then
    CACHED_SOURCE=$(grep "^CMAKE_HOME_DIRECTORY:" build/CMakeCache.txt | cut -d= -f2 2>/dev/null || echo "")
    CURRENT_SOURCE=$(pwd)
    if [ -n "$CACHED_SOURCE" ] && [ "$CACHED_SOURCE" != "$CURRENT_SOURCE" ]; then
        echo "Detected path change, cleaning CMake cache..."
        rm -rf build/CMakeCache.txt build/CMakeFiles
    fi
fi

# Create build directory
mkdir -p build
cd build

# Install dependencies with Conan
echo "Installing dependencies with Conan..."

# Create/update Conan profile
echo "Setting up Conan profile..."
if [ ! -f ~/.conan2/profiles/default ]; then
    conan profile detect --force
fi

# Fix GCC version if it's too new (Conan might not support latest versions)
GCC_VERSION=$(gcc -dumpversion | cut -d. -f1)
if [ "$GCC_VERSION" -gt 14 ]; then
    echo "GCC version $GCC_VERSION detected, fixing profile to use 14..."
    # Backup and fix the profile
    if [ -f ~/.conan2/profiles/default ]; then
        cp ~/.conan2/profiles/default ~/.conan2/profiles/default.backup
        # Replace compiler.version=15 with 14 using sed
        sed -i 's/compiler\.version=15/compiler.version=14/g' ~/.conan2/profiles/default
        sed -i 's/compiler\.version="15"/compiler.version=14/g' ~/.conan2/profiles/default
    fi
fi

# Install dependencies
echo "Installing dependencies..."
if ! conan install .. --output-folder=. --build=missing \
    -s build_type=Release \
    -s compiler.version=14 \
    -s compiler.cppstd=23; then
    echo "Retrying without explicit C++23 setting (CMake will handle it)..."
    conan install .. --output-folder=. --build=missing \
        -s build_type=Release \
        -s compiler.version=14
fi

# Configure with CMake
echo "Configuring with CMake..."

# Find the conan toolchain file (it might be in different locations)
TOOLCHAIN_FILE=""
if [ -f "conan_toolchain.cmake" ]; then
    TOOLCHAIN_FILE="conan_toolchain.cmake"
elif [ -f "build/Release/generators/conan_toolchain.cmake" ]; then
    TOOLCHAIN_FILE="build/Release/generators/conan_toolchain.cmake"
elif [ -f "generators/conan_toolchain.cmake" ]; then
    TOOLCHAIN_FILE="generators/conan_toolchain.cmake"
else
    # Search for it
    TOOLCHAIN_FILE=$(find . -name "conan_toolchain.cmake" -type f | head -1)
    if [ -z "$TOOLCHAIN_FILE" ]; then
        echo "ERROR: Could not find conan_toolchain.cmake"
        echo "Searching for toolchain files..."
        find . -name "*toolchain*.cmake" -type f
        exit 1
    fi
fi

echo "Using toolchain file: $TOOLCHAIN_FILE"

# Check if Ninja is available
if command -v ninja &> /dev/null; then
    GENERATOR="-G Ninja"
    echo "Using Ninja generator"
else
    GENERATOR=""
    echo "Using default generator (Ninja not found)"
fi

cmake .. -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN_FILE}" \
         -DCMAKE_BUILD_TYPE=Release \
         ${GENERATOR}

# Build
echo "Building..."
if ! cmake --build . --config Release; then
    echo ""
    echo "=========================================="
    echo "Build failed!"
    echo "=========================================="
    echo "Common issues:"
    echo "  1. Missing dependencies - run: conan install .. --build=missing"
    echo "  2. C++23 not supported - upgrade compiler (GCC 13+, Clang 17+)"
    echo "  3. Check CMake output above for specific errors"
    exit 1
fi

# Verify binary was created
if [ -f "bin/kimi-cpu-infer" ] || [ -f "kimi-cpu-infer" ]; then
    echo ""
    echo "=========================================="
    echo "Build complete!"
    echo "=========================================="
    BINARY_PATH=$(find . -name "kimi-cpu-infer" -type f | head -1)
    echo "Binary location: $BINARY_PATH"
    echo ""
    echo "To run:"
    echo "  $BINARY_PATH --help"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "Build completed but binary not found!"
    echo "=========================================="
    echo "Searching for binary..."
    find . -name "*kimi*" -type f
    exit 1
fi

