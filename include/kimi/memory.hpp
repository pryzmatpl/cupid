#pragma once

#include <memory>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <filesystem>
#include <cstdint>
#include <list>
#include "tensor.hpp"
#include "quantization.hpp"
#include "safetensors.hpp"

namespace kimi {

/// Expert weights structure (gate, up, down projections)
struct ExpertWeights {
    std::unique_ptr<Int4Weight> gate;  // [hidden, intermediate] = [7168, 2048]
    std::unique_ptr<Int4Weight> up;     // [hidden, intermediate] = [7168, 2048]
    std::unique_ptr<Int4Weight> down;  // [intermediate, hidden] = [2048, 7168]
    
    ExpertWeights() = default;
    ExpertWeights(std::unique_ptr<Int4Weight> g, std::unique_ptr<Int4Weight> u, std::unique_ptr<Int4Weight> d)
        : gate(std::move(g)), up(std::move(u)), down(std::move(d)) {}
};

/// Expert LRU cache for tiered memory management
/// Thread-safe with shared_mutex for concurrent reads
class ExpertCache {
public:
    explicit ExpertCache(std::size_t max_size);
    
    // Non-copyable, movable
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ExpertCache(ExpertCache&&) = default;
    ExpertCache& operator=(ExpertCache&&) = default;
    
    /// Get expert weights from cache (thread-safe)
    TensorPtr<float> get(std::size_t expert_id);
    
    /// Insert expert weights into cache (thread-safe)
    void insert(std::size_t expert_id, TensorPtr<float> weights);
    
    std::size_t size() const { return cache_.size(); }
    std::size_t max_size() const { return max_size_; }

private:
    mutable std::shared_mutex mutex_;  // For read-write lock
    std::unordered_map<std::size_t, TensorPtr<float>> cache_;
    std::vector<std::size_t> access_order_;  // LRU order
    std::size_t max_size_;
    
    void evict_lru();
};

/// Tiered memory manager: L1 (RAM) + L2 (NVMe mmap)
/// Zero-copy memory mapping with OS paging
class TieredMemory {
public:
    TieredMemory(const std::filesystem::path& shard_dir,
                 std::size_t experts_per_shard,
                 std::size_t cache_size,
                 std::size_t hidden_size = 7168,
                 std::size_t intermediate_size = 2048);
    
    // Non-copyable, movable
    TieredMemory(const TieredMemory&) = delete;
    TieredMemory& operator=(const TieredMemory&) = delete;
    TieredMemory(TieredMemory&&) = default;
    TieredMemory& operator=(TieredMemory&&) = default;
    
    /// Load expert from L2 (NVMe) into L1 (RAM) cache
    /// Returns ExpertWeights pointer (cached)
    const ExpertWeights* load_expert(std::size_t expert_id);
    
    /// Prefetch next N experts in parallel using TBB
    void prefetch_experts(const std::vector<std::size_t>& expert_ids);

private:
    std::unordered_map<std::size_t, std::unique_ptr<ExpertWeights>> l1_cache_;
    mutable std::shared_mutex cache_mutex_;
    std::list<std::size_t> lru_order_;
    mutable std::shared_mutex mmap_mutex_;
    std::size_t max_cache_size_;
    std::size_t num_shards_;
    std::filesystem::path shard_dir_;
    std::size_t experts_per_shard_;
    std::size_t hidden_size_;
    std::size_t intermediate_size_;
    // Use a type-erased deleter for platform-specific cleanup
    struct MmapDeleter {
        void operator()(void* ptr) const;
    };
    std::unordered_map<std::size_t, std::pair<std::unique_ptr<void, MmapDeleter>, std::size_t>> l2_mmaps_;  // mmap_ptr, file_size
    
    /// Load shard mmap (lazy, thread-safe), returns (ptr, file_size)
    std::pair<void*, std::size_t> get_shard_mmap(std::size_t shard_id);
    
    /// Parse safetensors and extract expert weights (gate, up, down)
    ExpertWeights parse_expert_from_mmap(void* mmap_ptr, std::size_t file_size, std::size_t expert_in_shard,
                                         std::size_t hidden_size, std::size_t intermediate_size);
};

}  // namespace kimi

