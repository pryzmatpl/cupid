#include "kimi/gpu_shard_manager.hpp"
#include "kimi/gpu_memory.hpp"
#include <fstream>
#include <stdexcept>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#endif

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace kimi {

GpuShardManager::GpuShardManager(std::shared_ptr<GpuMemoryManager> gpu_memory,
                                 const std::filesystem::path& shard_dir,
                                 std::size_t num_shards)
    : gpu_memory_(std::move(gpu_memory))
    , shard_dir_(shard_dir)
    , num_shards_(num_shards)
    , max_shards_(2) {  // 24GB VRAM / ~18.5GB per shard = max 2 shards
}

bool GpuShardManager::load_shard_to_gpu(std::size_t shard_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    // Check if already loaded
    if (shard_cache_.find(shard_id) != shard_cache_.end()) {
        // Update LRU
        lru_order_.remove(shard_id);
        lru_order_.push_back(shard_id);
        return true;
    }
    
    // Evict if at capacity
    while (shard_cache_.size() >= max_shards_ && !lru_order_.empty()) {
        evict_lru_shard();
    }
    
    // Check GPU memory pressure
    if (gpu_memory_ && gpu_memory_->get_memory_pressure() > 0.85) {
        return false;  // GPU memory too full
    }
    
    // Load shard
    char shard_filename[256];
    std::snprintf(shard_filename, sizeof(shard_filename),
                 "model-%05zu-of-%06zu.safetensors", shard_id + 1, num_shards_);
    std::filesystem::path shard_path = shard_dir_ / std::string(shard_filename);
    
    if (!std::filesystem::exists(shard_path)) {
        throw std::runtime_error("Shard not found: " + shard_path.string());
    }
    
    std::size_t file_size = 0;
    void* gpu_ptr = mmap_shard_to_gpu(shard_path, file_size);
    
    if (!gpu_ptr) {
        return false;  // Failed to allocate
    }
    
    // Add to cache
    shard_cache_[shard_id] = {gpu_ptr, file_size};
    lru_order_.push_back(shard_id);
    
    return true;
}

void* GpuShardManager::get_shard_data(std::size_t shard_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shard_cache_.find(shard_id);
    if (it != shard_cache_.end()) {
        return it->second.first;
    }
    return nullptr;
}

std::size_t GpuShardManager::get_shard_size(std::size_t shard_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = shard_cache_.find(shard_id);
    if (it != shard_cache_.end()) {
        return it->second.second;
    }
    return 0;
}

bool GpuShardManager::is_shard_loaded(std::size_t shard_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return shard_cache_.find(shard_id) != shard_cache_.end();
}

void GpuShardManager::evict_lru_shard() {
    if (lru_order_.empty()) {
        return;
    }
    
    std::size_t lru_id = lru_order_.front();
    lru_order_.pop_front();
    unmap_shard(lru_id);
}

void GpuShardManager::unmap_shard(std::size_t shard_id) {
    auto it = shard_cache_.find(shard_id);
    if (it != shard_cache_.end()) {
        void* ptr = it->second.first;
        
        // Free unified memory
        if (gpu_memory_ && ptr) {
            gpu_memory_->free_unified(ptr);
        }
        
        shard_cache_.erase(it);
    }
}

void* GpuShardManager::mmap_shard_to_gpu(const std::filesystem::path& shard_path, std::size_t& file_size) {
    // Get file size
    file_size = std::filesystem::file_size(shard_path);
    
    // Allocate unified memory (accessible by both CPU and GPU)
    void* unified_ptr = gpu_memory_->allocate_unified(file_size);
    if (!unified_ptr) {
        return nullptr;
    }
    
    // Read file into unified memory
    std::ifstream file(shard_path, std::ios::binary);
    if (!file) {
        gpu_memory_->free_unified(unified_ptr);
        return nullptr;
    }
    
    file.read(static_cast<char*>(unified_ptr), file_size);
    if (!file) {
        gpu_memory_->free_unified(unified_ptr);
        return nullptr;
    }
    
    // Prefetch to GPU (hint to ROCm to move data to GPU)
#ifdef __HIP_PLATFORM_AMD__
    hipError_t err = hipMemPrefetchAsync(unified_ptr, file_size, 0, nullptr);
    (void)err;  // Best effort - continue even if prefetch fails
#else
    (void)unified_ptr;  // Suppress unused warning
    (void)file_size;
#endif
    
    return unified_ptr;
}

void GpuShardManager::prefetch_by_attention(const std::vector<float>& attention_weights) {
    if (attention_weights.size() != num_shards_) {
        return;  // Invalid attention weights
    }
    
    // Find top-2 shards by attention weight
    std::vector<std::pair<float, std::size_t>> shard_scores;
    for (std::size_t i = 0; i < num_shards_; ++i) {
        shard_scores.emplace_back(attention_weights[i], i);
    }
    
    // Sort by attention weight (descending)
    std::partial_sort(shard_scores.begin(), shard_scores.begin() + 2, shard_scores.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // Prefetch top-2 shards
    for (std::size_t i = 0; i < 2 && i < shard_scores.size(); ++i) {
        std::size_t shard_id = shard_scores[i].second;
        if (!is_shard_loaded(shard_id)) {
            load_shard_to_gpu(shard_id);
        }
    }
}

}  // namespace kimi

