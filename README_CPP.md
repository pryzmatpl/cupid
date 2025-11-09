# Kimi-CPU-Infer (C++23)

Production-grade C++23 implementation of the Kimi-K2-Thinking CPU inference engine with AMD GPU acceleration infrastructure. Multiplatform, memory-safe, and inspired by the Rust implementation.

## Features

- ✅ **C++23** with modern safety features (RAII, smart pointers, const correctness)
- ✅ **Multiplatform**: Linux, Windows, macOS
- ✅ **Conan** for dependency management
- ✅ **CMake** build system
- ✅ **Memory Safety**: Smart pointers, RAII, no raw pointers in public API
- ✅ **Memory Tracking**: Comprehensive allocation tracking with 70% RAM hard limit
- ✅ **Memory Monitoring**: Runtime RSS monitoring to detect leaks
- ✅ **Thread Safety**: Shared mutexes, TBB parallel algorithms
- ✅ **Tiered Memory**: L1 (RAM) + L2 (NVMe mmap) with zero-copy
- ✅ **Expert LRU Cache**: Automatic eviction, thread-safe
- ✅ **Sequential Prefetching**: Memory-pressure aware prefetching
- ✅ **Zero-Copy KV Cache**: Uses Eigen::Map views (no untracked allocations)
- ✅ **GPU Infrastructure**: ROCm/HIP support (CPU fallback active)

## Build Requirements

- **C++23 compiler**: GCC 13+, Clang 17+, or MSVC 19.30+
- **CMake** 3.25+
- **Conan** 2.0+
- **Ninja** (recommended) or Make
- **ROCm** 5.7+ (optional, for GPU support)

### Install Conan

```bash
pip install conan
```

### Install Dependencies

```bash
# Create Conan profile (if not exists)
conan profile detect --force

# Install dependencies
conan install . --output-folder=build --build=missing
```

### Build

```bash
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release

# Or with Ninja (faster)
cmake .. -G Ninja -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release
ninja
```

### Run

```bash
./build/kimi-cpu-infer --model-dir /mnt/nvme/kimi --prompt "You are Kimi..." --max-tokens 512
```

## Architecture

### Memory Safety

- **Smart Pointers**: `std::shared_ptr`, `std::unique_ptr` for automatic memory management
- **RAII**: All resources managed through constructors/destructors
- **Const Correctness**: Immutable operations marked `const`
- **No Raw Pointers**: Public API uses only smart pointers
- **Memory Tracking**: All major allocations tracked with pre-allocation checks
- **Hard Limits**: 70% RAM limit enforced to prevent system stalls

### Memory Management

The system implements comprehensive memory tracking:

1. **Tracked Allocations**:
   - Embedding matrices (~4.5GB)
   - KV cache (32K tokens, ~1.8GB) - uses zero-copy views
   - Layer weights (attention + router, ~13.2GB for 61 layers)
   - Expert cache (L1 RAM copies)
   - MMAP shards (L2 NVMe memory-mapped files)

2. **Pre-allocation Checks**: All large allocations check memory limits before allocating

3. **Zero-Copy Views**: KV cache uses `Eigen::Map` views instead of copies to avoid untracked allocations

4. **Runtime Monitoring**: `MemoryMonitor` reads actual RSS from `/proc/self/status` to detect leaks

5. **Hard Limit**: 70% of total system RAM (prevents system stalls)

### Thread Safety

- **Shared Mutexes**: `std::shared_mutex` for concurrent reads
- **TBB Parallel Algorithms**: Lock-free parallel operations
- **Atomic Operations**: Memory usage tracking uses `std::atomic`

### Multiplatform Support

- **Linux**: `mmap()` for memory mapping
- **Windows**: `CreateFileMapping` / `MapViewOfFile`
- **macOS**: `mmap()` (Unix-like)

### GPU Support

- **Infrastructure**: ROCm/HIP integration complete
- **Memory Management**: GPU unified memory allocation working
- **Compute**: CPU fallback active (GPU kernels in development)
- **Detection**: Automatic GPU detection and initialization

## Project Structure

```
.
├── include/kimi/          # Headers
│   ├── config.hpp         # KimiConfig
│   ├── model.hpp          # KimiModel, DecoderLayer
│   ├── attention.hpp      # MlaAttention
│   ├── moe.hpp            # MoERouter, ExpertFfn
│   ├── memory.hpp         # TieredMemory, ExpertCache
│   ├── memory_monitor.hpp # Runtime memory monitoring
│   ├── kv_cache.hpp       # Zero-copy KV cache
│   ├── gpu_memory.hpp     # GPU memory management
│   ├── gpu_compute.hpp    # GPU compute abstraction
│   └── tensor.hpp         # Tensor utilities
├── src/                   # Implementation
│   ├── main.cpp           # CLI entry point
│   ├── model.cpp          # Model implementation
│   ├── attention.cpp      # Attention implementation
│   ├── moe.cpp            # MoE implementation
│   ├── memory.cpp         # Memory management & tracking
│   ├── gpu_memory.cpp     # ROCm memory operations
│   ├── gpu_compute.cpp    # GPU kernels (CPU fallback)
│   └── ...
├── tools/                 # Diagnostic tools
│   ├── memory_diagnostic.cpp
│   └── strace_memory.sh
├── benches/               # Benchmarks
│   └── inference.cpp      # Criterion benchmarks
├── CMakeLists.txt         # CMake build
├── conanfile.py          # Conan dependencies
└── README_CPP.md         # This file
```

## Dependencies

Managed via Conan:

- **Eigen 3.4.0**: Tensor computation
- **TBB 2021.10.0**: Parallel algorithms
- **CLI11 2.4.2**: Command-line parsing
- **nlohmann_json 3.11.3**: JSON parsing
- **ROCm/HIP**: AMD GPU support (optional)

## Performance

Current targets:

- **Cold Start**: <300ms to first token
- **Throughput**: 5-10 tokens/sec (CPU)
- **RAM Usage**: ~20GB tracked (70% limit enforced)
- **NVMe Page-in**: <50ms per expert
- **Memory Safety**: No untracked allocations in critical paths

## Safety Guarantees

1. **No Memory Leaks**: All resources managed via RAII
2. **No Dangling Pointers**: Smart pointers prevent use-after-free
3. **Thread Safety**: Shared mutexes for concurrent access
4. **Exception Safety**: RAII ensures cleanup on exceptions
5. **Const Correctness**: Immutable operations are `const`
6. **Memory Limits**: Hard 70% RAM limit prevents system stalls
7. **Leak Detection**: Runtime monitoring detects memory leaks

## Comparison with Rust

| Feature | Rust | C++23 |
|---------|------|-------|
| Memory Safety | Borrow checker | Smart pointers + RAII |
| Thread Safety | `Arc`, `Mutex` | `shared_ptr`, `shared_mutex` |
| Zero-copy | `Mmap` | `mmap()` / `MapViewOfFile` |
| Parallel | `rayon` | TBB |
| CLI | `clap` | CLI11 |
| Memory Tracking | Manual | Comprehensive tracking + monitoring |

## Quick Start

See [QUICKSTART.md](QUICKSTART.md) for immediate build instructions.

## Known Limitations

1. **GPU Compute**: Infrastructure ready, but uses CPU fallback
   - GPU kernels for INT4 matmul, attention, expert FFN are placeholders
   - ROCm unified memory allocation works correctly

2. **Memory Tracking**: Comprehensive but may miss some Eigen temporary allocations
   - All major allocations tracked
   - Small temporary Eigen vectors in forward pass not tracked (short-lived)
   - Runtime monitoring detects leaks if actual RSS > tracked by 30%

3. **Performance**: CPU-only performance, GPU acceleration pending
   - Current: 5-10 tokens/sec on CPU
   - Target: 100x improvement with GPU kernels (roadmap)

## License

MIT
