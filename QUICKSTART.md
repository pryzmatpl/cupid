# Quick Start - C++23 Implementation

## Prerequisites

1. **C++23 Compiler**:
   - GCC 13+ (`g++-13` or later)
   - Clang 17+ (`clang++-17` or later)
   - MSVC 19.30+ (Windows)

2. **Build Tools**:
   ```bash
   # Install Conan
   pip install conan
   
   # Install CMake and Ninja
   sudo apt install cmake ninja-build  # Linux
   brew install cmake ninja            # macOS
   ```

## Build

```bash
# Quick build (uses build.sh script)
./build.sh

# Or manually:
mkdir build && cd build
conan install .. --output-folder=. --build=missing
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build . --config Release
```

## Run

```bash
./build/bin/kimi-cpu-infer \
    --model-dir models/Kimi-K2-Thinking \
    --prompt "You are Kimi, an AI assistant." \
    --max-tokens 512 \
    --num-threads 24

# Or use default path
./build/bin/kimi-cpu-infer \
    --prompt "You are Kimi, an AI assistant." \
    --max-tokens 512
```

## What's Different from Rust?

### Safety Features

✅ **Smart Pointers**: All memory managed via `std::shared_ptr` and `std::unique_ptr`
✅ **RAII**: Automatic resource cleanup
✅ **Const Correctness**: Immutable operations are `const`
✅ **Thread Safety**: `std::shared_mutex` for concurrent reads

### Multiplatform

✅ **Linux**: Native `mmap()` support
✅ **Windows**: `CreateFileMapping` / `MapViewOfFile`
✅ **macOS**: Unix-like `mmap()`

### Performance

- Same targets as Rust: 5-10 tokens/sec
- AVX2 optimizations via `-march=native`
- TBB parallel algorithms for expert prefetching
- Memory tracking: 70% RAM hard limit enforced
- Zero-copy KV cache views (no untracked allocations)

## Troubleshooting

### "Conan not found"
```bash
pip install conan
```

### "C++23 not supported"
- Upgrade compiler: GCC 13+ or Clang 17+
- Or modify `CMakeLists.txt` to use C++20 (some features may not work)

### "mmap not found" (Windows)
- Windows uses `CreateFileMapping` - already handled in code

### Build errors
```bash
# Clean and rebuild
rm -rf build
./build.sh
```

### Memory issues
- The system enforces a 70% RAM hard limit to prevent system stalls
- All major allocations are tracked (embeddings, KV cache, layer weights, experts)
- Runtime memory monitoring detects leaks (warns if actual RSS > tracked by 30%)
- KV cache uses zero-copy views to avoid untracked allocations


