#include "kimi/memory.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace kimi {

// MmapDeleter implementation
void TieredMemory::MmapDeleter::operator()(void* ptr) const {
    if (!ptr) return;
#ifdef _WIN32
    UnmapViewOfFile(ptr);
#else
    // Get size from somewhere - for now, just unmap
    // In production, would store size with the pointer
    // This is a simplified version
    munmap(ptr, 0);  // Size should be tracked separately
#endif
}

// ExpertCache implementation
ExpertCache::ExpertCache(std::size_t max_size)
    : max_size_(max_size) {
}

TensorPtr<float> ExpertCache::get(std::size_t expert_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    auto it = cache_.find(expert_id);
    if (it != cache_.end()) {
        // Update LRU order
        auto order_it = std::find(access_order_.begin(), access_order_.end(), expert_id);
        if (order_it != access_order_.end()) {
            access_order_.erase(order_it);
        }
        access_order_.push_back(expert_id);
        return it->second;
    }
    return nullptr;
}

void ExpertCache::insert(std::size_t expert_id, TensorPtr<float> weights) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    if (cache_.size() >= max_size_) {
        evict_lru();
    }
    
    // Update LRU order
    auto order_it = std::find(access_order_.begin(), access_order_.end(), expert_id);
    if (order_it != access_order_.end()) {
        access_order_.erase(order_it);
    }
    access_order_.push_back(expert_id);
    
    cache_[expert_id] = weights;
}

void ExpertCache::evict_lru() {
    if (access_order_.empty()) return;
    
    std::size_t lru_id = access_order_.front();
    cache_.erase(lru_id);
    access_order_.erase(access_order_.begin());
}

// TieredMemory implementation
TieredMemory::TieredMemory(const std::filesystem::path& shard_dir,
                         std::size_t experts_per_shard,
                         std::size_t cache_size)
    : l1_cache_(cache_size)
    , shard_dir_(shard_dir)
    , experts_per_shard_(experts_per_shard)
    , num_shards_(32) {  // 384 experts / 12 per shard = 32 shards
}

void* TieredMemory::get_shard_mmap(std::size_t shard_id) {
    std::unique_lock<std::shared_mutex> lock(mmap_mutex_);
    
    auto it = l2_mmaps_.find(shard_id);
    if (it != l2_mmaps_.end()) {
        return it->second.get();
    }
    
    // Lazy load shard
    char shard_filename[256];
    std::snprintf(shard_filename, sizeof(shard_filename),
                 "model-%05zu-of-%05zu.safetensors", shard_id + 1, num_shards_);
    std::filesystem::path shard_path = shard_dir_ / std::string(shard_filename);
    
    if (!std::filesystem::exists(shard_path)) {
        throw std::runtime_error("Shard not found: " + shard_path.string());
    }
    
#ifdef _WIN32
    HANDLE hFile = CreateFileA(shard_path.string().c_str(),
                               GENERIC_READ,
                               FILE_SHARE_READ,
                               nullptr,
                               OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL,
                               nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open shard file");
    }
    
    HANDLE hMapping = CreateFileMapping(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hMapping == nullptr) {
        CloseHandle(hFile);
        throw std::runtime_error("Failed to create file mapping");
    }
    
    void* mmap_ptr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMapping);
    CloseHandle(hFile);
    
    if (mmap_ptr == nullptr) {
        throw std::runtime_error("Failed to map view of file");
    }
    
    // Store with MmapDeleter
    l2_mmaps_[shard_id] = std::unique_ptr<void, MmapDeleter>(mmap_ptr, MmapDeleter{});
#else
    int fd = open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open shard file");
    }
    
    std::size_t file_size = std::filesystem::file_size(shard_path);
    void* mmap_ptr = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    
    if (mmap_ptr == MAP_FAILED) {
        throw std::runtime_error("Failed to mmap shard file");
    }
    
    // Store with MmapDeleter (simplified - in production would track size)
    l2_mmaps_[shard_id] = std::unique_ptr<void, MmapDeleter>(mmap_ptr, MmapDeleter{});
#endif
    
    return mmap_ptr;
}

TensorPtr<float> TieredMemory::parse_expert_from_mmap(void* mmap_ptr, std::size_t expert_in_shard) {
    // Simplified: In production, would parse safetensors format
    // For now, return placeholder
    // TODO: Implement safetensors parsing
    return zeros<float>(2048, 7168);  // Placeholder
}

TensorPtr<float> TieredMemory::load_expert(std::size_t expert_id) {
    // Check L1 cache first
    if (auto cached = l1_cache_.get(expert_id)) {
        return cached;
    }
    
    // Load from L2 (mmap)
    std::size_t shard_id = expert_id / experts_per_shard_;
    std::size_t expert_in_shard = expert_id % experts_per_shard_;
    
    void* mmap_ptr = get_shard_mmap(shard_id);
    auto weights = parse_expert_from_mmap(mmap_ptr, expert_in_shard);
    
    // Insert into L1 cache
    l1_cache_.insert(expert_id, weights);
    
    return weights;
}

void TieredMemory::prefetch_experts(const std::vector<std::size_t>& expert_ids) {
    // Parallel prefetch using TBB
    tbb::parallel_for(
        tbb::blocked_range<std::size_t>(0, expert_ids.size()),
        [this, &expert_ids](const tbb::blocked_range<std::size_t>& range) {
            for (std::size_t i = range.begin(); i < range.end(); ++i) {
                load_expert(expert_ids[i]);
            }
        }
    );
}

}  // namespace kimi

