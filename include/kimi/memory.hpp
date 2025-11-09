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
#include <deque>
#include <unordered_set>
#include <atomic>
#include "tensor.hpp"
#include "quantization.hpp"
#include "safetensors.hpp"
#include "gpu_memory.hpp"
#include "gpu_shard_manager.hpp"

namespace kimi {

/// Get system total RAM in bytes (cross-platform)
/// Returns 0 if detection fails
std::uint64_t get_system_ram_bytes();

/// Expert weights structure (gate, up, down projections)
struct ExpertWeights {
    std::unique_ptr<Int4Weight> gate;  // [hidden, intermediate] = [7168, 2048]
    std::unique_ptr<Int4Weight> up;     // [hidden, intermediate] = [7168, 2048]
    std::unique_ptr<Int4Weight> down;  // [intermediate, hidden] = [2048, 7168]
    
    ExpertWeights() = default;
    ExpertWeights(std::unique_ptr<Int4Weight> g, std::unique_ptr<Int4Weight> u, std::unique_ptr<Int4Weight> d)
        : gate(std::move(g)), up(std::move(u)), down(std::move(d)) {}
};

/// Circular buffer for shard-level prefetching (FIFO eviction)
/// Thread-safe with shared_mutex for concurrent reads
class ShardBuffer {
public:
    explicit ShardBuffer(std::size_t max_size);
    
    // Non-copyable, movable
    ShardBuffer(const ShardBuffer&) = delete;
    ShardBuffer& operator=(const ShardBuffer&) = delete;
    ShardBuffer(ShardBuffer&&) = default;
    ShardBuffer& operator=(ShardBuffer&&) = default;
    
    /// Check if shard is in buffer (thread-safe read)
    bool contains(std::size_t shard_id) const;
    
    /// Add shard to buffer (evicts oldest if full, FIFO)
    void add(std::size_t shard_id);
    
    /// Get current buffer size
    std::size_t size() const { return buffer_.size(); }
    
    /// Get max buffer size
    std::size_t max_size() const { return max_size_; }

private:
    mutable std::shared_mutex mutex_;
    std::deque<std::size_t> buffer_;  // FIFO queue
    std::unordered_set<std::size_t> shard_set_;  // Fast lookup
    std::size_t max_size_;
    
    void evict_oldest();
};

/// Metrics for shard prefetching performance
struct ShardPrefetchMetrics {
    std::atomic<std::size_t> shard_hits{0};           // Shard found in buffer
    std::atomic<std::size_t> shard_misses{0};         // Shard not in buffer
    std::atomic<std::size_t> prefetch_requests{0};     // Total prefetch requests
    std::atomic<std::size_t> prefetch_hits{0};        // Prefetched shard used
    std::atomic<std::size_t> nvme_reads{0};           // Actual NVMe I/O operations
    
    /// Get shard hit rate (0.0 to 1.0)
    double hit_rate() const {
        std::size_t total = shard_hits.load() + shard_misses.load();
        return total > 0 ? static_cast<double>(shard_hits.load()) / total : 0.0;
    }
    
    /// Get prefetch accuracy (0.0 to 1.0)
    double prefetch_accuracy() const {
        std::size_t requests = prefetch_requests.load();
        return requests > 0 ? static_cast<double>(prefetch_hits.load()) / requests : 0.0;
    }
    
    /// Get NVMe I/O reduction percentage
    double nvme_reduction() const {
        std::size_t total_accesses = shard_hits.load() + shard_misses.load();
        std::size_t reads = nvme_reads.load();
        return total_accesses > 0 ? (1.0 - static_cast<double>(reads) / total_accesses) * 100.0 : 0.0;
    }
    
    void reset() {
        shard_hits = 0;
        shard_misses = 0;
        prefetch_requests = 0;
        prefetch_hits = 0;
        nvme_reads = 0;
    }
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

/// Tiered memory manager: L0 (GPU VRAM) + L1 (RAM) + L2 (NVMe mmap)
/// Zero-copy memory mapping with OS paging and GPU unified memory
class TieredMemory {
public:
    TieredMemory(const std::filesystem::path& shard_dir,
                 std::size_t experts_per_shard,
                 std::size_t cache_size,
                 std::size_t hidden_size = 7168,
                 std::size_t intermediate_size = 2048,
                 std::shared_ptr<GpuMemoryManager> gpu_memory = nullptr);
    
    /// Calculate optimal shard buffer size based on available RAM
    /// Uses 73% of RAM for shards, leaving 20%+ for OS
    static std::size_t calculate_shard_buffer_size(std::size_t num_shards,
                                                   std::size_t experts_per_shard,
                                                   std::size_t hidden_size,
                                                   std::size_t intermediate_size);
    
    // Non-copyable, movable
    TieredMemory(const TieredMemory&) = delete;
    TieredMemory& operator=(const TieredMemory&) = delete;
    TieredMemory(TieredMemory&&) = default;
    TieredMemory& operator=(TieredMemory&&) = default;
    
    /// Load expert from L2 (NVMe) into L1 (RAM) cache
    /// Returns ExpertWeights pointer (cached)
    const ExpertWeights* load_expert(std::size_t expert_id);
    
    /// Load expert to GPU VRAM (L0) if available
    /// Returns true if loaded to GPU, false otherwise
    bool load_expert_to_gpu(std::size_t expert_id);
    
    /// Get GPU memory manager (if available)
    std::shared_ptr<GpuMemoryManager> get_gpu_memory() const { return gpu_memory_; }
    
    /// Get GPU shard manager (if available)
    GpuShardManager* get_gpu_shard_manager() { return gpu_shard_manager_.get(); }
    
    /// Get current memory usage in bytes
    std::uint64_t get_current_memory_usage() const { return current_memory_usage_.load(); }
    
    /// Get maximum allowed memory in bytes
    std::uint64_t get_max_memory() const { return max_memory_bytes_; }
    
    /// Track external allocation (e.g., embeddings, KV cache)
    void track_external_allocation(std::uint64_t bytes);
    
    /// Untrack external allocation
    void untrack_external_allocation(std::uint64_t bytes);
    
    /// Evict old mmaps if over limit
    void evict_old_mmaps();
    
    /// Prefetch next N experts in parallel using TBB
    void prefetch_experts(const std::vector<std::size_t>& expert_ids);
    
    /// Prefetch shards for given expert IDs (router-based prefetching)
    /// Computes shard IDs from expert IDs and loads top-N shards into circular buffer
    void prefetch_shards(const std::vector<std::size_t>& expert_ids);
    
    /// Attention-informed prefetching: use attention weights to predict shard needs
    /// Optional feature: tracks attention distributions to identify token positions
    /// likely to need specific shards, prefetches 1-2 steps ahead
    void prefetch_shards_attention_informed(const std::vector<std::size_t>& expert_ids,
                                            const Eigen::VectorXf& attention_weights);
    
    /// Get prefetch metrics
    const ShardPrefetchMetrics& get_metrics() const { return metrics_; }
    
    /// Reset metrics
    void reset_metrics() { metrics_.reset(); }
    
    /// Expert key mapping structure
    struct ExpertKeyMapping {
        std::string gate_key;
        std::string up_key;
        std::string down_key;
        std::size_t gate_rows = 0;
        std::size_t gate_cols = 0;
        std::size_t up_rows = 0;
        std::size_t up_cols = 0;
        std::size_t down_rows = 0;
        std::size_t down_cols = 0;
    };
    
    /// Analyze safetensors file structure and build expert key mapping (public for testing)
    /// Returns map: expert_index -> {gate_key, up_key, down_key}
    std::unordered_map<std::size_t, ExpertKeyMapping> analyze_shard_structure(std::size_t shard_id);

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
    
    // GPU memory manager (optional)
    std::shared_ptr<GpuMemoryManager> gpu_memory_;
    
    // GPU shard manager (manages max 2 shards in GPU VRAM)
    std::unique_ptr<GpuShardManager> gpu_shard_manager_;
    
    // GPU cache for expert weights (L0 tier)
    std::unordered_map<std::size_t, std::unique_ptr<ExpertWeights>> gpu_cache_;
    mutable std::shared_mutex gpu_cache_mutex_;
    
    // Shard-level circular buffer for prefetching
    ShardBuffer shard_buffer_;
    ShardPrefetchMetrics metrics_;
    
    // Memory usage tracking
    std::atomic<std::uint64_t> current_memory_usage_{0};
    std::uint64_t max_memory_bytes_;
    std::size_t max_mmap_shards_;
    
    // Use a type-erased deleter for platform-specific cleanup
    // Stores size for proper unmapping
    struct MmapDeleter {
        std::size_t size_;
        explicit MmapDeleter(std::size_t size = 0) : size_(size) {}
        void operator()(void* ptr) const;
    };
    std::unordered_map<std::size_t, std::pair<std::unique_ptr<void, MmapDeleter>, std::size_t>> l2_mmaps_;  // mmap_ptr, file_size
    std::list<std::size_t> mmap_lru_order_;  // LRU order for mmap eviction
    
    /// Load shard mmap (lazy, thread-safe), returns (ptr, file_size)
    std::pair<void*, std::size_t> get_shard_mmap(std::size_t shard_id);
    
    /// Parse safetensors and extract expert weights (gate, up, down)
    ExpertWeights parse_expert_from_mmap(void* mmap_ptr, std::size_t file_size, std::size_t shard_id,
                                         std::size_t expert_in_shard, std::size_t hidden_size, std::size_t intermediate_size);
    
    /// Load shard into buffer (internal helper)
    void load_shard_into_buffer(std::size_t shard_id);
    
    /// Cache for expert key mappings per shard
    mutable std::unordered_map<std::size_t, std::unordered_map<std::size_t, ExpertKeyMapping>> shard_key_cache_;
    mutable std::shared_mutex key_cache_mutex_;
};

}  // namespace kimi

