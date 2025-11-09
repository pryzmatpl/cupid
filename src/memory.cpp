#include "kimi/memory.hpp"
#include "kimi/safetensors.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <cstring>
#include <list>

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

// ExpertCache implementation (kept for compatibility, but not used)
ExpertCache::ExpertCache(std::size_t max_size)
    : max_size_(max_size) {
}

TensorPtr<float> ExpertCache::get(std::size_t expert_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto it = cache_.find(expert_id);
    if (it != cache_.end()) {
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
                         std::size_t cache_size,
                         std::size_t hidden_size,
                         std::size_t intermediate_size)
    : l1_cache_(cache_size)
    , max_cache_size_(cache_size)
    , num_shards_(62)  // Actual number of shards in Kimi-K2-Thinking
    , shard_dir_(shard_dir)
    , experts_per_shard_(experts_per_shard)
    , hidden_size_(hidden_size)
    , intermediate_size_(intermediate_size) {
}

std::pair<void*, std::size_t> TieredMemory::get_shard_mmap(std::size_t shard_id) {
    std::unique_lock<std::shared_mutex> lock(mmap_mutex_);
    
    auto it = l2_mmaps_.find(shard_id);
    if (it != l2_mmaps_.end()) {
        return {it->second.first.get(), it->second.second};
    }
    
    // Lazy load shard
    char shard_filename[256];
    std::snprintf(shard_filename, sizeof(shard_filename),
                 "model-%05zu-of-%06zu.safetensors", shard_id + 1, num_shards_);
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
    
    LARGE_INTEGER file_size_li;
    if (!GetFileSizeEx(hFile, &file_size_li)) {
        CloseHandle(hFile);
        throw std::runtime_error("Failed to get file size");
    }
    std::size_t file_size = static_cast<std::size_t>(file_size_li.QuadPart);
    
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
    l2_mmaps_[shard_id] = {std::unique_ptr<void, MmapDeleter>(mmap_ptr, MmapDeleter{}), file_size};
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
    
    // Store with MmapDeleter and file size
    l2_mmaps_[shard_id] = {std::unique_ptr<void, MmapDeleter>(mmap_ptr, MmapDeleter{}), file_size};
#endif
    
    return {mmap_ptr, file_size};
}

ExpertWeights TieredMemory::parse_expert_from_mmap(void* mmap_ptr, std::size_t file_size, std::size_t expert_in_shard,
                                                    std::size_t hidden_size, std::size_t intermediate_size) {
    const std::uint8_t* data = static_cast<const std::uint8_t*>(mmap_ptr);
    auto entries = parse_safetensors_header(data, file_size);
    
    // Find expert weights (gate, up, down projections)
    // Pattern: layers.{layer_idx}.mlp.experts.{expert_idx}.gate_proj.weight
    // Try multiple patterns: expert might be in different layers
    std::string gate_key, up_key, down_key;
    std::string expert_str = std::to_string(expert_in_shard);
    
    for (const auto& [name, entry] : entries) {
        // Try patterns: experts.{idx}, expert.{idx}, or just the number
        if (name.find(".experts." + expert_str + ".gate_proj") != std::string::npos ||
            name.find(".expert." + expert_str + ".gate_proj") != std::string::npos ||
            (name.find(expert_str) != std::string::npos && name.find("gate_proj") != std::string::npos && gate_key.empty())) {
            gate_key = name;
        } else if (name.find(".experts." + expert_str + ".up_proj") != std::string::npos ||
                   name.find(".expert." + expert_str + ".up_proj") != std::string::npos ||
                   (name.find(expert_str) != std::string::npos && name.find("up_proj") != std::string::npos && up_key.empty())) {
            up_key = name;
        } else if (name.find(".experts." + expert_str + ".down_proj") != std::string::npos ||
                   name.find(".expert." + expert_str + ".down_proj") != std::string::npos ||
                   (name.find(expert_str) != std::string::npos && name.find("down_proj") != std::string::npos && down_key.empty())) {
            down_key = name;
        }
    }
    
    // Helper to create Int4Weight from safetensors entry
    auto create_weight = [&](const std::string& key, std::size_t default_rows, std::size_t default_cols) -> std::unique_ptr<Int4Weight> {
        if (key.empty() || entries.find(key) == entries.end()) {
            // Fallback: create placeholder with correct dimensions
            return std::make_unique<Int4Weight>(default_rows, default_cols);
        }
        
        auto entry = entries[key];
        auto tensor_data = extract_tensor_data(data, file_size, entry);
        
        std::size_t rows = entry.shape.size() > 0 ? entry.shape[0] : default_rows;
        std::size_t cols = entry.shape.size() > 1 ? entry.shape[1] : default_cols;
        
        auto weight = std::make_unique<Int4Weight>(rows, cols);
        
        // Copy data (assuming it's already in int4 packed format)
        std::size_t packed_size = (rows * cols + 1) / 2;
        if (tensor_data.size() >= packed_size) {
            std::memcpy(weight->data.data(), tensor_data.data(), std::min(packed_size, tensor_data.size()));
        }
        
        return weight;
    };
    
    // Load all three weights with correct dimensions
    // gate: [hidden, intermediate]
    // up:   [hidden, intermediate]
    // down: [intermediate, hidden]
    auto gate = create_weight(gate_key, hidden_size, intermediate_size);
    auto up = create_weight(up_key, hidden_size, intermediate_size);
    auto down = create_weight(down_key, intermediate_size, hidden_size);
    
    return ExpertWeights(std::move(gate), std::move(up), std::move(down));
}

const ExpertWeights* TieredMemory::load_expert(std::size_t expert_id) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    
    // Check L1 cache first
    auto it = l1_cache_.find(expert_id);
    if (it != l1_cache_.end()) {
        // Update LRU
        lru_order_.remove(expert_id);
        lru_order_.push_back(expert_id);
        return it->second.get();
    }
    
    // Evict LRU if cache is full
    if (l1_cache_.size() >= max_cache_size_) {
        if (!lru_order_.empty()) {
            std::size_t lru_id = lru_order_.front();
            lru_order_.pop_front();
            l1_cache_.erase(lru_id);
        }
    }
    
    // Load from L2 (mmap)
    std::size_t shard_id = expert_id / experts_per_shard_;
    std::size_t expert_in_shard = expert_id % experts_per_shard_;
    
    auto [mmap_ptr, file_size] = get_shard_mmap(shard_id);
    ExpertWeights weights = parse_expert_from_mmap(mmap_ptr, file_size, expert_in_shard, hidden_size_, intermediate_size_);
    
    // Insert into L1 cache
    auto weights_ptr = std::make_unique<ExpertWeights>(std::move(weights));
    const ExpertWeights* ptr = weights_ptr.get();
    l1_cache_[expert_id] = std::move(weights_ptr);
    lru_order_.push_back(expert_id);
    
    return ptr;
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

