# AMD GPU Integration Prompt for AI Coding Agent

## Objective
Integrate AMD GPU acceleration (via ROCm or Vulkan) into the existing Kimi-K2-Thinking CPU inference engine to create a unified CPU-GPU-NVMe memory flow that enables smooth execution on AMD Threadripper + Radeon GPU systems.

## Current Architecture

### Existing System
- **Language**: C++23 with modern safety features (RAII, smart pointers)
- **Hardware Target**: AMD Threadripper 2920X (12c/24t), 96GB RAM, NVMe SSD
- **Model**: Kimi-K2-Thinking (1T params, MoE, INT4 QAT)
  - 61 transformer layers
  - 384 experts total, 8 active per token
  - Hidden size: 7168, Intermediate: 2048
  - 62 safetensors shards (~18.5 GB each)

### Current Memory Architecture
1. **L1 (RAM) - 96GB**:
   - Expert LRU cache (top 32 experts)
   - Shard circular buffer (dynamic sizing: 73% RAM, leaves 20%+ for OS)
   - Recent KV cache (32K tokens)
   - Current activations

2. **L2 (NVMe) - Multi-TB**:
   - All 62 safetensors shards (memory-mapped)
   - Zero-copy via OS paging
   - Lazy-loaded expert weights

### Current Features
- ✅ Predictive shard prefetching with circular buffer (FIFO eviction)
- ✅ Router-based prefetching (top-8 experts → prefetch top-16 shards)
- ✅ Dynamic buffer sizing based on available RAM
- ✅ Shard structure analysis from safetensors files
- ✅ Metrics tracking (shard hit rate, prefetch accuracy, NVMe I/O reduction)
- ✅ TBB-based parallel operations
- ✅ Thread-safe with shared_mutex for concurrent reads

### Key Components
- `TieredMemory`: Manages L1 (RAM) + L2 (NVMe) with shard prefetching
- `ShardBuffer`: Circular buffer for shard-level prefetching (FIFO)
- `ExpertWeights`: INT4 quantized weights (gate, up, down projections)
- `MoERouter`: Top-8 expert selection
- `ExpertFFN`: Expert forward pass with INT4 dequantization

## Requirements

### 1. Unified Memory Flow: CPU-GPU-NVMe
Create a three-tier memory hierarchy:
- **L1 (GPU VRAM)**: Hot expert weights, active KV cache, current activations
- **L2 (CPU RAM)**: Warm expert cache, shard buffer, prefetched data
- **L3 (NVMe)**: All model shards (memory-mapped, zero-copy)

### 2. AMD GPU Backend Selection
- **Primary**: ROCm (HIP) for compute shaders and memory management
- **Fallback**: Vulkan compute shaders (via Vulkan-Hpp or vkFFT)
- **Detection**: Auto-detect available backend at runtime
- **Platform**: Arch Linux with `rocm` or `vulkan-radeon` packages

### 3. Memory Management
- **Unified Buffer**: Single memory pool accessible by CPU and GPU
- **Zero-Copy Transfers**: Use ROCm's unified memory or Vulkan's buffer sharing
- **Prefetching**: GPU-aware shard prefetching (prefetch to GPU VRAM when available)
- **Eviction Policy**: LRU for experts, FIFO for shards, with GPU memory pressure awareness

### 4. Compute Offloading Strategy
Offload to GPU:
- **Matrix Multiplications**: Expert FFN (gate, up, down projections)
- **Attention Computation**: MLA attention (Q@K^T, softmax, weighted sum)
- **INT4 Dequantization**: On-the-fly dequantization during matmul
- **MoE Routing**: Keep on CPU (lightweight, sequential)

Keep on CPU:
- **Routing Logic**: Expert selection (top-8)
- **Control Flow**: Layer orchestration, token generation
- **I/O Operations**: File I/O, tokenization

### 5. Integration Points

#### A. Memory Layer (`include/kimi/memory.hpp`, `src/memory.cpp`)
- Extend `TieredMemory` to support GPU memory tier
- Add `GpuMemoryManager` class for GPU buffer management
- Implement GPU-aware prefetching (prefetch to GPU when VRAM available)
- Add GPU memory pressure monitoring and eviction

#### B. Compute Layer
- Create `GpuCompute` abstraction (ROCm/Vulkan backend)
- Implement GPU kernels for:
  - INT4 matrix multiplication (dequant + matmul fused)
  - Attention computation (Q@K^T, softmax, V@attn)
  - Expert FFN forward pass
- Add async compute queues for pipeline parallelism

#### C. Model Layer (`include/kimi/model.hpp`, `src/model.cpp`)
- Modify `DecoderLayer::forward()` to offload compute to GPU
- Implement hybrid CPU-GPU execution:
  - CPU: Routing, control flow
  - GPU: Heavy compute (matmul, attention)
- Add GPU-CPU synchronization points

#### D. Quantization Layer (`include/kimi/quantization.hpp`)
- Add GPU kernels for INT4 dequantization
- Implement fused dequant+matmul kernel for efficiency
- Support both CPU and GPU paths

### 6. Technical Constraints

#### Performance Targets
- **Throughput**: 10-20 tokens/sec (2x improvement with GPU)
- **Latency**: <200ms first token (GPU prefetching)
- **Memory Efficiency**: 
  - GPU VRAM: Use 80% for hot data, leave 20% headroom
  - CPU RAM: Maintain 73% usage (existing policy)
  - NVMe: Zero-copy mmap (existing)

#### Compatibility
- **Backward Compatible**: CPU-only mode must still work
- **Graceful Degradation**: Fallback to CPU if GPU unavailable
- **Thread Safety**: Maintain existing thread-safe guarantees
- **Memory Safety**: No raw pointers, use smart pointers for GPU resources

#### AMD-Specific
- **ROCm Version**: Support ROCm 5.7+ (Arch Linux default)
- **GPU Detection**: Use `rocm-smi` or `hipGetDeviceCount()`
- **Memory Types**: 
  - Fine-grained unified memory (ROCm)
  - Or explicit host/device transfers (Vulkan)
- **Compute Units**: Optimize for RDNA2/RDNA3 architectures

### 7. Implementation Details

#### GPU Memory Manager
```cpp
class GpuMemoryManager {
    // Unified memory pool (CPU-GPU accessible)
    // Buffer allocation/deallocation
    // Memory pressure monitoring
    // Async transfer queue
};
```

#### GPU Compute Backend
```cpp
class GpuCompute {
    // ROCm or Vulkan backend
    // Kernel compilation and execution
    // Command queue management
    // Synchronization primitives
};
```

#### Extended TieredMemory
- Add L0 (GPU VRAM) tier above L1 (RAM)
- GPU-aware prefetching: prefetch to GPU when VRAM available
- Unified memory pointers for zero-copy access
- GPU memory eviction when VRAM pressure

#### Metrics Extension
- GPU compute time
- GPU memory usage
- CPU-GPU transfer bandwidth
- GPU kernel launch overhead

### 8. Build System Integration
- Add ROCm/Vulkan detection in CMake
- Optional GPU backend (builds CPU-only if GPU libs unavailable)
- Conan packages for ROCm or Vulkan SDK
- Platform-specific linking (Arch Linux: `rocm-dev` or `vulkan-devel`)

### 9. Testing Requirements
- Unit tests for GPU memory management
- Integration tests for CPU-GPU hybrid execution
- Performance benchmarks (CPU vs GPU vs Hybrid)
- Memory leak detection (GPU resources)
- Fallback testing (GPU unavailable scenario)

### 10. Code Style & Safety
- Maintain existing C++23 style
- Use RAII for GPU resources (custom deleters)
- Smart pointers for GPU buffers
- Const correctness throughout
- Thread-safe GPU operations

## Expected Outcome

A unified memory system where:
1. **Hot data** (active experts, current KV cache) lives in GPU VRAM
2. **Warm data** (recent experts, prefetched shards) lives in CPU RAM
3. **Cold data** (all shards) lives in NVMe (mmap)
4. **Smooth transfers** between tiers with zero-copy when possible
5. **Intelligent prefetching** that considers GPU memory availability
6. **Hybrid execution** with CPU handling control flow and GPU handling heavy compute

## Success Criteria
- ✅ GPU acceleration provides 2x+ throughput improvement
- ✅ Unified memory flow with zero-copy transfers
- ✅ Backward compatible (CPU-only mode works)
- ✅ Graceful degradation (fallback to CPU if GPU fails)
- ✅ Memory efficient (respects VRAM/RAM limits)
- ✅ Thread-safe and memory-safe
- ✅ Works on Arch Linux with ROCm or Vulkan

## Files to Modify/Create

### Modify
- `include/kimi/memory.hpp` - Add GPU memory tier
- `src/memory.cpp` - GPU memory management
- `include/kimi/model.hpp` - GPU compute offloading
- `src/model.cpp` - Hybrid CPU-GPU execution
- `include/kimi/quantization.hpp` - GPU dequant kernels
- `CMakeLists.txt` - GPU backend detection
- `conanfile.py` - GPU dependencies

### Create
- `include/kimi/gpu_memory.hpp` - GPU memory manager
- `src/gpu_memory.cpp` - GPU memory implementation
- `include/kimi/gpu_compute.hpp` - GPU compute abstraction
- `src/gpu_compute_rocm.cpp` - ROCm backend
- `src/gpu_compute_vulkan.cpp` - Vulkan backend (optional)
- `include/kimi/gpu_kernels.hpp` - GPU kernel definitions
- `tests/test_gpu_memory.cpp` - GPU memory tests
- `tests/test_gpu_compute.cpp` - GPU compute tests

## Notes
- Prefer ROCm (HIP) as primary backend for better AMD support
- Use unified memory when available to minimize transfers
- Implement async compute to overlap CPU-GPU work
- Profile and optimize GPU kernel launches
- Consider using existing libraries (rocBLAS, rocFFT) for optimized operations





