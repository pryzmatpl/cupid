# Kimi-CPU-Infer

Production-grade C++23 CPU inference engine for the 1T-parameter Kimi-K2-Thinking model on AMD Threadripper hardware.

## Architecture

- **Model**: MoonshotAI/Kimi-K2-Thinking (1T params, MoE, INT4 QAT)
- **Hardware Target**: AMD Threadripper 2920X (12c/24t), 96GB RAM, NVMe SSD
- **Memory Strategy**: Tiered memory with L1 (RAM) cache and L2 (NVMe mmap)
- **Performance**: 5-10 tokens/sec target (32B equiv. active params)
- **Language**: C++23 with modern safety features

## Features

- ✅ **KimiConfig & KimiModel**: Full model structure with 61 layers, 7168 hidden dim, 384 experts
- ✅ **MLA Attention**: Multi-linear attention (not standard multi-head)
- ✅ **MoE Routing**: Top-8 expert selection with temperature=1.0
- ✅ **Tiered Memory**: L1 (RAM) for active experts, L2 (NVMe) for mmap weights
- ✅ **Expert LRU Cache**: Keeps top 32 most-used experts in RAM
- ✅ **Parallel Prefetching**: TBB-based parallel expert loading
- ✅ **CLI Interface**: Full CLI11-based command-line interface
- ✅ **Multiplatform**: Linux, Windows, macOS support
- ✅ **Memory Safe**: Smart pointers, RAII, const correctness

## Quick Start

See [QUICKSTART.md](QUICKSTART.md) for immediate build instructions.

```bash
# Build
./build.sh

# Run
./build/bin/kimi-cpu-infer \
    --model-dir models/Kimi-K2-Thinking \
    --prompt "You are Kimi, an AI assistant." \
    --max-tokens 512 \
    --num-threads 24

# Or use default path (models/Kimi-K2-Thinking)
./build/bin/kimi-cpu-infer \
    --prompt "You are Kimi, an AI assistant." \
    --max-tokens 512
```

## Build Requirements

- **C++23 Compiler**: GCC 13+, Clang 17+, or MSVC 19.30+
- **CMake** 3.25+
- **Conan** 2.0+
- **Ninja** (recommended) or Make

### Install Dependencies

```bash
# Install Conan
pip install conan

# Install dependencies
conan install . --output-folder=build --build=missing
```

### Build

```bash
# Quick build
./build.sh

# Or manually
mkdir build && cd build
conan install .. --output-folder=. --build=missing
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build . --config Release
```

## Model Structure

- **Layers**: 61 transformer layers
- **Hidden Size**: 7168
- **Attention Heads**: 64 (MLA - multi-linear attention)
- **Experts**: 384 total, 8 active per token
- **Context**: 256K tokens
- **Vocab**: 160K tokens
- **Activation**: SwiGLU
- **Normalization**: RMSNorm (ε=1e-6)

## Memory Architecture

### L1 (RAM) - 96GB
- Active expert cache (top 32 experts, LRU eviction)
- Recent KV cache (32K tokens)
- Current activations

### L2 (NVMe) - Multi-TB
- All 32 safetensors shards (memory-mapped)
- Older KV cache blocks (paged out on pressure)
- Expert weights (lazy-loaded via OS paging)

### Expert Sharding
- 32 shards total
- 12 experts per shard (384 / 32)
- ~18.5 GB per shard

## Performance Targets

- **Cold Start**: <300ms to first token
- **Throughput**: 5-10 tokens/sec
- **RAM Usage**: <80 GB peak
- **NVMe Page-in**: <50ms per expert

## Safety Features

### Memory Safety
- **Smart Pointers**: All memory managed via `std::shared_ptr` and `std::unique_ptr`
- **RAII**: Automatic resource cleanup
- **No Raw Pointers**: Public API uses only smart pointers

### Thread Safety
- **Shared Mutexes**: `std::shared_mutex` for concurrent reads
- **TBB Parallel**: Lock-free parallel operations

### Type Safety
- **Const Correctness**: Immutable operations are `const`
- **Strong Types**: Type-safe interfaces throughout

## Multiplatform Support

- **Linux**: Native `mmap()` support
- **Windows**: `CreateFileMapping` / `MapViewOfFile`
- **macOS**: Unix-like `mmap()`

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
│   └── inference.cpp      # Benchmark suite
├── CMakeLists.txt         # CMake build
├── conanfile.py          # Conan dependencies
└── build.sh              # Quick build script
```

## Dependencies

Managed via Conan:

- **Eigen 3.4.0**: Tensor computation
- **TBB 2021.10.0**: Parallel algorithms
- **CLI11 2.4.2**: Command-line parsing
- **nlohmann_json 3.11.3**: JSON parsing
- **mmap**: Memory mapping utilities

## Development

```bash
# Configure
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake

# Build
cmake --build . --config Release

# Run
./bin/kimi-cpu-infer --help
```

## License

This project is licensed under the MIT License. See [LICENSE.txt](LICENSE.txt) or [LICENSE.md](LICENSE.md) for details.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.
