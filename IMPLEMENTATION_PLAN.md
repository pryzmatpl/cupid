# GPU Acceleration Implementation Plan

## Hardware Configuration
- **GPU**: AMD Radeon RX 7900 XTX (24GB VRAM)
- **CPU**: AMD Threadripper 2920WX (12c/24t)
- **RAM**: 110GB
- **Storage**: NVMe SSD (large capacity)

## Constraints
- **GPU VRAM**: 24GB - can fit max 2 shards (~18.5GB each)
- **Goal**: Run Kimi 1T model, speed acceptable if it works

## Implementation Strategy

### 1. GPU Shard Management (✅ Implemented)
- `GpuShardManager`: Manages max 2 shards in GPU unified memory
- LRU eviction when at capacity
- Memory-maps safetensors directly to GPU unified memory
- Uses `hipMemPrefetchAsync` to hint data movement to GPU

### 2. GPU Kernels (🔄 In Progress)
- **INT4 MatMul**: Custom HIP kernel for dequant + matmul
- **Attention**: Custom kernel for Q@K^T, softmax, V@attn
- **Expert FFN**: Fused SiLU + matmul kernels
- **Location**: `src/gpu_kernels.hip`

### 3. Attention-Based Prefetching (✅ Implemented)
- `prefetch_by_attention()`: Uses attention weights to predict shard needs
- Prefetches top-2 shards by attention weight
- Integrated into `GpuShardManager`

### 4. Integration Points
- Update `TieredMemory` to use `GpuShardManager`
- Update `GpuCompute` to call actual GPU kernels
- Update `DecoderLayer` to use GPU shards for expert loading

### 5. Unit Tests
- `test_gpu_shard_manager.cpp`: Test shard loading, eviction, prefetching
- `test_gpu_kernels.cpp`: Test INT4 matmul, attention, expert FFN kernels
- Update existing GPU tests

## Next Steps
1. ✅ Create `GpuShardManager` (done)
2. 🔄 Update `gpu_compute.cpp` to use kernels (in progress)
3. ⏳ Add HIP kernel compilation to CMakeLists.txt
4. ⏳ Integrate `GpuShardManager` into `TieredMemory`
5. ⏳ Add attention-based prefetching to forward pass
6. ⏳ Create unit tests

