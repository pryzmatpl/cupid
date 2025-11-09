#pragma once

#include "gpu_memory.hpp"
#include "safetensors.hpp"
#include <memory>
#include <unordered_map>
#include <list>
#include <mutex>
#include <cstdint>
#include <filesystem>

namespace kimi {

/// GPU Shard Manager: Manages safetensors shards in GPU unified memory
/// Constraints: Max 2 shards (24GB VRAM / ~18.5GB per shard)
/// Uses LRU eviction and attention-based prefetching
class GpuShardManager {
public:
    GpuShardManager(std::shared_ptr<GpuMemoryManager> gpu_memory,
                    const std::filesystem::path& shard_dir,
                    std::size_t num_shards = 62);
    
    /// Load shard to GPU unified memory (mmap to GPU)
    /// Returns true if loaded, false if GPU memory full
    bool load_shard_to_gpu(std::size_t shard_id);
    
    /// Get shard data pointer (if loaded on GPU)
    /// Returns nullptr if not loaded
    void* get_shard_data(std::size_t shard_id) const;
    
    /// Get shard size
    std::size_t get_shard_size(std::size_t shard_id) const;
    
    /// Evict least recently used shard
    void evict_lru_shard();
    
    /// Check if shard is loaded
    bool is_shard_loaded(std::size_t shard_id) const;
    
    /// Get loaded shard count
    std::size_t get_loaded_count() const { return shard_cache_.size(); }
    
    /// Get max shards (2 for 24GB VRAM)
    std::size_t get_max_shards() const { return max_shards_; }
    
    /// Attention-based prefetch: prefetch shards based on attention weights
    /// attention_weights: [num_shards] - attention distribution over shards
    void prefetch_by_attention(const std::vector<float>& attention_weights);

private:
    std::shared_ptr<GpuMemoryManager> gpu_memory_;
    std::filesystem::path shard_dir_;
    std::size_t num_shards_;
    std::size_t max_shards_;  // 2 for 24GB VRAM
    
    // Shard cache: shard_id -> (unified_memory_ptr, file_size)
    std::unordered_map<std::size_t, std::pair<void*, std::size_t>> shard_cache_;
    std::list<std::size_t> lru_order_;  // LRU order for eviction
    mutable std::mutex mutex_;
    
    /// Memory-map shard file to GPU unified memory
    void* mmap_shard_to_gpu(const std::filesystem::path& shard_path, std::size_t& file_size);
    
    /// Unmap shard from GPU
    void unmap_shard(std::size_t shard_id);
};

}  // namespace kimi

