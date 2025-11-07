# Kimi-CPU-Infer (C++23)

Production-grade C++23 implementation of the Kimi-K2-Thinking CPU inference engine. Multiplatform, memory-safe, and inspired by the Rust implementation.

## Features

- ✅ **C++23** with modern safety features (RAII, smart pointers, const correctness)
- ✅ **Multiplatform**: Linux, Windows, macOS
- ✅ **Conan** for dependency management
- ✅ **CMake** build system
- ✅ **Memory Safety**: Smart pointers, RAII, no raw pointers in public API
- ✅ **Thread Safety**: Shared mutexes, TBB parallel algorithms
- ✅ **Tiered Memory**: L1 (RAM) + L2 (NVMe mmap) with zero-copy
- ✅ **Expert LRU Cache**: Automatic eviction, thread-safe
- ✅ **Parallel Prefetching**: TBB-based parallel expert loading

## Build Requirements

- **C++23 compiler**: GCC 13+, Clang 17+, or MSVC 19.30+
- **CMake** 3.25+
- **Conan** 2.0+
- **Ninja** (recommended) or Make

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
./bin/kimi-cpu-infer --model-dir /mnt/nvme/kimi --prompt "You are Kimi..." --max-tokens 512
```

## Architecture

### Memory Safety

- **Smart Pointers**: `std::shared_ptr`, `std::unique_ptr` for automatic memory management
- **RAII**: All resources managed through constructors/destructors
- **Const Correctness**: Immutable operations marked `const`
- **No Raw Pointers**: Public API uses only smart pointers

### Thread Safety

- **Shared Mutexes**: `std::shared_mutex` for concurrent reads
- **TBB Parallel Algorithms**: Lock-free parallel operations
- **Atomic Operations**: Where appropriate

### Multiplatform Support

- **Linux**: `mmap()` for memory mapping
- **Windows**: `CreateFileMapping` / `MapViewOfFile`
- **macOS**: `mmap()` (Unix-like)

## Project Structure

```
.
├── include/kimi/          # Headers
│   ├── config.hpp         # KimiConfig
│   ├── model.hpp          # KimiModel, KimiDecoderLayer
│   ├── attention.hpp      # MlaAttention
│   ├── moe.hpp            # MoERouter, ExpertFfn
│   ├── memory.hpp         # TieredMemory, ExpertCache
│   └── tensor.hpp         # Tensor utilities
├── src/                   # Implementation
│   ├── main.cpp           # CLI entry point
│   ├── model.cpp          # Model implementation
│   ├── attention.cpp      # Attention implementation
│   ├── moe.cpp            # MoE implementation
│   └── memory.cpp         # Memory management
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
- **mmap**: Memory mapping utilities

## Performance

Same targets as Rust implementation:

- **Cold Start**: <300ms to first token
- **Throughput**: 5-10 tokens/sec
- **RAM Usage**: <80 GB peak
- **NVMe Page-in**: <50ms per expert

## Safety Guarantees

1. **No Memory Leaks**: All resources managed via RAII
2. **No Dangling Pointers**: Smart pointers prevent use-after-free
3. **Thread Safety**: Shared mutexes for concurrent access
4. **Exception Safety**: RAII ensures cleanup on exceptions
5. **Const Correctness**: Immutable operations are `const`

## Comparison with Rust

| Feature | Rust | C++23 |
|---------|------|-------|
| Memory Safety | Borrow checker | Smart pointers + RAII |
| Thread Safety | `Arc`, `Mutex` | `shared_ptr`, `shared_mutex` |
| Zero-copy | `Mmap` | `mmap()` / `MapViewOfFile` |
| Parallel | `rayon` | TBB |
| CLI | `clap` | CLI11 |

## Quick Start

See [QUICKSTART.md](QUICKSTART.md) for immediate build instructions.

## Safety Comparison with Rust

| Feature | Rust | C++23 |
|---------|------|-------|
| **Memory Safety** | Borrow checker | Smart pointers + RAII |
| **Thread Safety** | `Arc`, `Mutex` | `shared_ptr`, `shared_mutex` |
| **Zero-copy** | `Mmap` | `mmap()` / `MapViewOfFile` |
| **Parallel** | `rayon` | TBB |
| **CLI** | `clap` | CLI11 |
| **Type Safety** | Strong types | Strong types + const correctness |
| **Exception Safety** | Result types | RAII + exceptions |

### Memory Safety Guarantees

1. **No Raw Pointers in Public API**: All public interfaces use smart pointers
2. **RAII Everywhere**: Resources automatically cleaned up
3. **Const Correctness**: Immutable operations cannot modify state
4. **Exception Safety**: RAII ensures cleanup even on exceptions
5. **Thread-Safe Collections**: Shared mutexes for concurrent access

## License

MIT

