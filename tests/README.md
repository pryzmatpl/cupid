# Unit Tests

Comprehensive unit test suite for Kimi-CPU-Infer covering all code paths.

## Running Tests

```bash
# Build with tests enabled (default)
./build.sh

# Run tests
cd build
ctest --output-on-failure

# Or run directly
./kimi-cpu-infer-test
```

## Test Coverage

### Core Components

- **Int4Weight** (`test_quantization.cpp`)
  - Construction and initialization
  - Unpacking (4-bit to float conversion)
  - Matrix multiplication with dequantization
  - Null pointer handling
  - Dimension mismatch errors

- **RMSNorm** (`test_norm.cpp`)
  - Construction with different parameters
  - Forward pass with various inputs
  - Zero input handling
  - Non-uniform input normalization
  - Size mismatch errors
  - Weight setting

- **KVCache** (`test_kv_cache.cpp`)
  - Construction and initialization
  - Appending K/V vectors
  - Multiple token caching
  - Range retrieval (zero-copy views)
  - Out-of-bounds handling
  - Cache clearing
  - Capacity limits

- **MlaAttention** (`test_attention.cpp`)
  - Construction
  - RoPE application
  - Position-dependent rotations
  - Forward pass (first token)
  - Multiple token processing
  - Attention computation with empty cache
  - Attention computation with cached values

- **MoERouter** (`test_moe.cpp`)
  - Construction
  - Routing to top-8 experts
  - Softmax weight normalization
  - Deterministic routing

- **ExpertFFN** (`test_moe.cpp`)
  - Construction with Int4Weight
  - Forward pass
  - Null weight handling
  - SiLU activation

- **Safetensors** (`test_safetensors.cpp`)
  - Header parsing (empty, single, multiple tensors)
  - Metadata filtering
  - Tensor data extraction
  - Out-of-bounds detection
  - Invalid file handling

- **Tokenizer** (`test_tokenizer.cpp`)
  - Encoding text to tokens
  - Decoding tokens to text
  - Empty input handling
  - Round-trip encoding/decoding
  - EOS token ID
  - Invalid token handling

- **TieredMemory** (`test_memory.cpp`)
  - Construction
  - Expert loading and caching
  - LRU eviction
  - Cache hit/miss
  - Sequential prefetching (memory-pressure aware)
  - Memory tracking and limits
  - Shard not found errors

- **ExpertCache** (`test_memory.cpp`)
  - Get/insert operations
  - LRU eviction
  - Access order tracking

- **KimiModel** (`test_model.cpp`)
  - Construction
  - Config file loading
  - Default config handling
  - Top-p sampling
  - Generation with various prompts
  - Max tokens limiting

- **DecoderLayer** (`test_model.cpp`)
  - Construction
  - Forward pass

## Test Statistics

- **Total Tests**: 60+
- **Components Covered**: 12 (including GPU infrastructure)
- **Code Paths**: All public APIs and error paths
- **Edge Cases**: Empty inputs, null pointers, dimension mismatches, capacity limits, memory limits

## GPU Tests

- **GpuMemoryManager** (`test_gpu_memory.cpp`)
  - GPU detection
  - Unified memory allocation
  - Device memory allocation
  - Memory pressure reporting
  - Graceful fallback when GPU unavailable

- **GpuCompute** (`test_gpu_compute.cpp`)
  - GPU compute initialization
  - INT4 matmul (CPU fallback)
  - Matrix multiplication (CPU fallback)
  - Attention computation (CPU fallback)
  - Expert FFN (CPU fallback)

## Adding New Tests

1. Create test file: `tests/test_<component>.cpp`
2. Include Google Test: `#include <gtest/gtest.h>`
3. Add to `CMakeLists.txt` TEST_SOURCES
4. Follow naming: `TEST(ComponentTest, TestCase)`

## Continuous Integration

Tests run automatically in CI/CD pipelines. All tests must pass before merging.


