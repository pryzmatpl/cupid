# Build Instructions

## Quick Build

```bash
./build.sh
```

## Manual Build

### Prerequisites

1. **C++23 Compiler**:
   - GCC 13+ (`g++-13` or later)
   - Clang 17+ (`clang++-17` or later)
   - MSVC 19.30+ (Windows)

2. **Build Tools**:
   ```bash
   # Install Conan
   pip install conan
   
   # Install CMake and Ninja (optional but recommended)
   sudo apt install cmake ninja-build  # Linux
   brew install cmake ninja            # macOS
   ```

### Step-by-Step

```bash
# 1. Create build directory
mkdir build && cd build

# 2. Install dependencies with Conan
conan install .. --output-folder=. --build=missing -s build_type=Release

# 3. Configure with CMake
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake \
         -DCMAKE_BUILD_TYPE=Release \
         -G Ninja

# 4. Build
cmake --build . --config Release
```

## Troubleshooting

### "Conan not found"
```bash
pip install conan
```

### "C++23 not supported"
- Upgrade compiler: GCC 13+ or Clang 17+
- Or modify `CMakeLists.txt` to use C++20 (some features may not work)

### "Eigen3 not found"
```bash
# Reinstall dependencies
conan install .. --build=missing
```

### "Package not found in Conan Center"
Some packages might need to be built from source:
```bash
conan install .. --build=missing
```

### Build errors
```bash
# Clean and rebuild
rm -rf build
./build.sh
```

## Verification

After building, verify the binary:
```bash
./build/bin/kimi-cpu-infer --help
```

Expected output:
```
Kimi-K2-Thinking CPU inference engine
Usage: kimi-cpu-infer [OPTIONS]

Options:
  -h,--help                   Print this help message and exit
  --model-dir TEXT           Model directory (contains safetensors shards)
  --prompt TEXT              Input prompt
  --max-tokens UINT          Maximum tokens to generate
  --num-threads UINT         Number of threads
```


