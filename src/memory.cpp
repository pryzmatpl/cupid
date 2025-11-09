#include "kimi/memory.hpp"
#include "kimi/safetensors.hpp"
#include "kimi/memory_monitor.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <cstring>
#include <list>
#include <unordered_set>
#include <cmath>
#include <limits>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/sysinfo.h>
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace kimi {

// System RAM detection (cross-platform)
std::uint64_t get_system_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX memInfo;
    memInfo.dwLength = sizeof(MEMORYSTATUSEX);
    if (GlobalMemoryStatusEx(&memInfo)) {
        return static_cast<std::uint64_t>(memInfo.ullTotalPhys);
    }
    return 0;
#elif defined(__APPLE__)
    // macOS: use sysctl
    std::uint64_t mem_size = 0;
    std::size_t len = sizeof(mem_size);
    int mib[2] = {CTL_HW, HW_MEMSIZE};
    if (sysctl(mib, 2, &mem_size, &len, nullptr, 0) == 0) {
        return mem_size;
    }
    return 0;
#else
    // Linux: use sysinfo
    struct sysinfo info;
    if (sysinfo(&info) == 0) {
        return static_cast<std::uint64_t>(info.totalram) * static_cast<std::uint64_t>(info.mem_unit);
    }
    return 0;
#endif
}

// Calculate shard size in bytes
// Each shard contains experts_per_shard experts
// Each expert has: gate [hidden, intermediate], up [hidden, intermediate], down [intermediate, hidden]
// All weights are INT4 (4 bits per value, packed as 2 values per byte)
static std::uint64_t calculate_shard_size_bytes(std::size_t experts_per_shard,
                                                std::size_t hidden_size,
                                                std::size_t intermediate_size) {
    // Per expert: gate + up + down
    // gate: [hidden, intermediate] = hidden * intermediate / 2 bytes (INT4 packed)
    // up:   [hidden, intermediate] = hidden * intermediate / 2 bytes
    // down: [intermediate, hidden] = intermediate * hidden / 2 bytes
    std::uint64_t gate_size = (static_cast<std::uint64_t>(hidden_size) * intermediate_size + 1) / 2;
    std::uint64_t up_size = (static_cast<std::uint64_t>(hidden_size) * intermediate_size + 1) / 2;
    std::uint64_t down_size = (static_cast<std::uint64_t>(intermediate_size) * hidden_size + 1) / 2;
    std::uint64_t expert_size = gate_size + up_size + down_size;
    
    // Per shard: experts_per_shard experts
    std::uint64_t shard_size = expert_size * experts_per_shard;
    
    // Add overhead for safetensors metadata and structure (estimate 5% overhead)
    return shard_size + (shard_size / 20);
}

// ShardBuffer implementation
ShardBuffer::ShardBuffer(std::size_t max_size)
    : max_size_(max_size) {
}

bool ShardBuffer::contains(std::size_t shard_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return shard_set_.find(shard_id) != shard_set_.end();
}

void ShardBuffer::add(std::size_t shard_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    // If already in buffer, don't add again (no reordering)
    if (shard_set_.find(shard_id) != shard_set_.end()) {
        return;
    }
    
    // Evict oldest if full
    if (buffer_.size() >= max_size_) {
        evict_oldest();
    }
    
    // Add to buffer (FIFO)
    buffer_.push_back(shard_id);
    shard_set_.insert(shard_id);
}

void ShardBuffer::evict_oldest() {
    if (buffer_.empty()) return;
    
    std::size_t oldest = buffer_.front();
    buffer_.pop_front();
    shard_set_.erase(oldest);
}

// MmapDeleter implementation
void TieredMemory::MmapDeleter::operator()(void* ptr) const {
    if (!ptr) return;
#ifdef _WIN32
    UnmapViewOfFile(ptr);
#else
    // Properly unmap with the stored size
    munmap(ptr, size_);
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

// Calculate optimal shard buffer size
std::size_t TieredMemory::calculate_shard_buffer_size(std::size_t num_shards,
                                                       std::size_t experts_per_shard,
                                                       std::size_t hidden_size,
                                                       std::size_t intermediate_size) {
    // Get system RAM
    std::uint64_t total_ram = get_system_ram_bytes();
    if (total_ram == 0) {
        // Fallback to fixed size if RAM detection fails
        return 16;
    }
    
    // Calculate shard size
    std::uint64_t shard_size = calculate_shard_size_bytes(experts_per_shard, hidden_size, intermediate_size);
    if (shard_size == 0) {
        return 16;  // Fallback
    }
    
    // Use 73% of RAM for shards, leaving 27% for OS and other processes (more than 20% requirement)
    std::uint64_t available_ram = static_cast<std::uint64_t>(std::floor(total_ram * 0.73));
    
    // Calculate how many shards can fit
    std::size_t max_shards = static_cast<std::size_t>(available_ram / shard_size);
    
    // Don't exceed total number of shards
    max_shards = std::min(max_shards, num_shards);
    
    // Ensure at least 1 shard (minimum)
    if (max_shards == 0) {
        max_shards = 1;
    }
    
    return max_shards;
}

// TieredMemory implementation
TieredMemory::TieredMemory(const std::filesystem::path& shard_dir,
                         std::size_t experts_per_shard,
                         std::size_t cache_size,
                         std::size_t hidden_size,
                         std::size_t intermediate_size,
                         std::shared_ptr<GpuMemoryManager> gpu_memory)
    : l1_cache_(cache_size)
    , max_cache_size_(cache_size)
    , num_shards_(62)  // Actual number of shards in Kimi-K2-Thinking
    , shard_dir_(shard_dir)
    , experts_per_shard_(experts_per_shard)
    , hidden_size_(hidden_size)
    , intermediate_size_(intermediate_size)
    , gpu_memory_(std::move(gpu_memory))
    , shard_buffer_(calculate_shard_buffer_size(62, experts_per_shard, hidden_size, intermediate_size))
    , current_memory_usage_(0) {
    // Initialize GPU shard manager if GPU available
    if (gpu_memory_ && gpu_memory_->is_available()) {
        gpu_shard_manager_ = std::make_unique<GpuShardManager>(gpu_memory_, shard_dir, 62);
    }
    // Calculate memory limits
    std::uint64_t total_ram = get_system_ram_bytes();
    if (total_ram == 0) {
        // Fallback: assume 32GB if detection fails
        total_ram = 32ULL * 1024 * 1024 * 1024;
    }
    
    // Use 70% of RAM as hard limit
    // This accounts for: mmap overhead + expert weight copies + OS needs
    max_memory_bytes_ = static_cast<std::uint64_t>(total_ram * 0.70);
    
    // Calculate max mmap shards based on shard size
    std::uint64_t shard_size = calculate_shard_size_bytes(experts_per_shard, hidden_size, intermediate_size);
    if (shard_size > 0) {
        // Allow mmap for shard buffer size + 2 extra for safety
        max_mmap_shards_ = shard_buffer_.max_size() + 2;
    } else {
        max_mmap_shards_ = shard_buffer_.max_size() + 2;
    }
}

std::pair<void*, std::size_t> TieredMemory::get_shard_mmap(std::size_t shard_id) {
    std::unique_lock<std::shared_mutex> lock(mmap_mutex_);
    
    auto it = l2_mmaps_.find(shard_id);
    if (it != l2_mmaps_.end()) {
        // Update LRU
        mmap_lru_order_.remove(shard_id);
        mmap_lru_order_.push_back(shard_id);
        return {it->second.first.get(), it->second.second};
    }
    
    // Check if we're over mmap limit OR memory limit - evict old ones
    while ((l2_mmaps_.size() >= max_mmap_shards_ || current_memory_usage_.load() >= max_memory_bytes_) && !mmap_lru_order_.empty()) {
        std::size_t oldest_shard = mmap_lru_order_.front();
        mmap_lru_order_.pop_front();
        auto old_it = l2_mmaps_.find(oldest_shard);
        if (old_it != l2_mmaps_.end()) {
            // Unmap will happen automatically via unique_ptr deleter
            std::uint64_t freed_size = old_it->second.second;
            l2_mmaps_.erase(old_it);
            current_memory_usage_ -= freed_size;
        }
    }
    
    // HARD CHECK: Refuse to mmap if we're at or over limit
    if (current_memory_usage_.load() >= max_memory_bytes_) {
        throw std::runtime_error("Memory limit exceeded - cannot mmap shard " + std::to_string(shard_id));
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
    
    // Store with MmapDeleter (with size for proper cleanup)
    l2_mmaps_[shard_id] = {std::unique_ptr<void, MmapDeleter>(mmap_ptr, MmapDeleter(file_size)), file_size};
    mmap_lru_order_.push_back(shard_id);
    current_memory_usage_ += file_size;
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
    
    // Store with MmapDeleter (with size for proper cleanup) and file size
    l2_mmaps_[shard_id] = {std::unique_ptr<void, MmapDeleter>(mmap_ptr, MmapDeleter(file_size)), file_size};
    mmap_lru_order_.push_back(shard_id);
    current_memory_usage_ += file_size;
#endif
    
    return {mmap_ptr, file_size};
}

void TieredMemory::track_external_allocation(std::uint64_t bytes) {
    current_memory_usage_ += bytes;
}

void TieredMemory::untrack_external_allocation(std::uint64_t bytes) {
    current_memory_usage_ -= bytes;
}

void TieredMemory::evict_old_mmaps() {
    std::unique_lock<std::shared_mutex> lock(mmap_mutex_);
    
    // Evict until we're under limit
    while (l2_mmaps_.size() > max_mmap_shards_ && !mmap_lru_order_.empty()) {
        std::size_t oldest_shard = mmap_lru_order_.front();
        mmap_lru_order_.pop_front();
        auto it = l2_mmaps_.find(oldest_shard);
        if (it != l2_mmaps_.end()) {
            std::uint64_t freed_size = it->second.second;
            l2_mmaps_.erase(it);
            current_memory_usage_ -= freed_size;
        }
    }
}

std::unordered_map<std::size_t, TieredMemory::ExpertKeyMapping> 
TieredMemory::analyze_shard_structure(std::size_t shard_id) {
    std::unordered_map<std::size_t, ExpertKeyMapping> mapping;
    
    // Get shard mmap
    auto [mmap_ptr, file_size] = get_shard_mmap(shard_id);
    const std::uint8_t* data = static_cast<const std::uint8_t*>(mmap_ptr);
    auto entries = parse_safetensors_header(data, file_size);
    
    // Analyze all entries to find expert patterns
    // We'll look for patterns like:
    // - layers.{layer}.mlp.experts.{expert}.gate_proj.weight
    // - model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight
    // - etc.
    
    for (const auto& [name, entry] : entries) {
        // Look for gate_proj, up_proj, down_proj patterns
        std::size_t gate_pos = name.find("gate_proj");
        std::size_t up_pos = name.find("up_proj");
        std::size_t down_pos = name.find("down_proj");
        
        if (gate_pos == std::string::npos && up_pos == std::string::npos && down_pos == std::string::npos) {
            continue;  // Not an expert weight
        }
        
        // Skip biases (usually named .bias)
        if (name.find(".bias") != std::string::npos) {
            continue;
        }
        
        // Extract expert index from the name
        // Try to find patterns like: experts.{idx} or expert.{idx}
        std::size_t expert_idx = std::numeric_limits<std::size_t>::max();
        
        // Try ".experts.{idx}." pattern
        std::size_t experts_pos = name.find(".experts.");
        if (experts_pos != std::string::npos) {
            std::size_t start = experts_pos + 9;  // After ".experts."
            std::size_t end = name.find(".", start);
            if (end == std::string::npos) {
                end = name.find("_", start);
            }
            if (end != std::string::npos) {
                std::string idx_str = name.substr(start, end - start);
                try {
                    expert_idx = std::stoull(idx_str);
                } catch (...) {
                    // Not a number, skip
                }
            }
        }
        
        // Try ".expert.{idx}." pattern (singular)
        if (expert_idx == std::numeric_limits<std::size_t>::max()) {
            std::size_t expert_pos = name.find(".expert.");
            if (expert_pos != std::string::npos) {
                std::size_t start = expert_pos + 8;  // After ".expert."
                std::size_t end = name.find(".", start);
                if (end == std::string::npos) {
                    end = name.find("_", start);
                }
                if (end != std::string::npos) {
                    std::string idx_str = name.substr(start, end - start);
                    try {
                        expert_idx = std::stoull(idx_str);
                    } catch (...) {
                        // Not a number, skip
                    }
                }
            }
        }
        
        if (expert_idx == std::numeric_limits<std::size_t>::max()) {
            continue;  // Couldn't extract expert index
        }
        
        // Validate shape is 2D
        if (entry.shape.size() < 2) {
            continue;
        }
        
        // Store the mapping
        auto& expert_map = mapping[expert_idx];
        
        if (gate_pos != std::string::npos) {
            expert_map.gate_key = name;
            expert_map.gate_rows = entry.shape[0];
            expert_map.gate_cols = entry.shape[1];
        } else if (up_pos != std::string::npos) {
            expert_map.up_key = name;
            expert_map.up_rows = entry.shape[0];
            expert_map.up_cols = entry.shape[1];
        } else if (down_pos != std::string::npos) {
            expert_map.down_key = name;
            expert_map.down_rows = entry.shape[0];
            expert_map.down_cols = entry.shape[1];
        }
    }
    
    return mapping;
}

ExpertWeights TieredMemory::parse_expert_from_mmap(void* mmap_ptr, std::size_t file_size, std::size_t shard_id,
                                                    std::size_t expert_in_shard, std::size_t hidden_size, std::size_t intermediate_size) {
    const std::uint8_t* data = static_cast<const std::uint8_t*>(mmap_ptr);
    auto entries = parse_safetensors_header(data, file_size);
    
    // Get or build expert key mapping for this shard
    std::shared_lock<std::shared_mutex> key_lock(key_cache_mutex_);
    auto shard_it = shard_key_cache_.find(shard_id);
    std::unordered_map<std::size_t, ExpertKeyMapping> expert_mapping;
    
    if (shard_it == shard_key_cache_.end()) {
        key_lock.unlock();
        // Analyze structure and cache it
        expert_mapping = analyze_shard_structure(shard_id);
        std::unique_lock<std::shared_mutex> write_lock(key_cache_mutex_);
        shard_key_cache_[shard_id] = expert_mapping;
    } else {
        expert_mapping = shard_it->second;
        key_lock.unlock();
    }
    
    // Use cached mapping or fallback to pattern matching
    std::string gate_key, up_key, down_key;
    std::size_t gate_rows = hidden_size, gate_cols = intermediate_size;
    std::size_t up_rows = hidden_size, up_cols = intermediate_size;
    std::size_t down_rows = intermediate_size, down_cols = hidden_size;
    
    if (expert_mapping.find(expert_in_shard) != expert_mapping.end()) {
        // Use cached mapping
        const auto& mapping = expert_mapping[expert_in_shard];
        gate_key = mapping.gate_key;
        up_key = mapping.up_key;
        down_key = mapping.down_key;
        if (mapping.gate_rows > 0) {
            gate_rows = mapping.gate_rows;
            gate_cols = mapping.gate_cols;
        }
        if (mapping.up_rows > 0) {
            up_rows = mapping.up_rows;
            up_cols = mapping.up_cols;
        }
        if (mapping.down_rows > 0) {
            down_rows = mapping.down_rows;
            down_cols = mapping.down_cols;
        }
    } else {
        // Fallback: pattern matching (original logic)
        std::string expert_str = std::to_string(expert_in_shard);
        std::string experts_pattern = ".experts." + expert_str + ".";
        std::string expert_pattern = ".expert." + expert_str + ".";
        
        for (const auto& [name, entry] : entries) {
            // Stricter validation: dimensions must match expected values (possibly transposed)
            auto validate_dimensions = [](const SafeTensorEntry& e, std::size_t exp_rows, std::size_t exp_cols) -> bool {
                if (e.shape.size() < 2) return false;
                std::size_t r = e.shape[0];
                std::size_t c = e.shape[1];
                // Both dimensions must be in {exp_rows, exp_cols}
                return (r == exp_rows || r == exp_cols) && (c == exp_rows || c == exp_cols);
            };
            
            if (gate_key.empty() && 
                (name.find(experts_pattern + "gate_proj") != std::string::npos ||
                 name.find(expert_pattern + "gate_proj") != std::string::npos) &&
                validate_dimensions(entry, hidden_size, intermediate_size)) {
                gate_key = name;
                gate_rows = entry.shape[0];
                gate_cols = entry.shape[1];
            } else if (up_key.empty() &&
                       (name.find(experts_pattern + "up_proj") != std::string::npos ||
                        name.find(expert_pattern + "up_proj") != std::string::npos) &&
                       validate_dimensions(entry, hidden_size, intermediate_size)) {
                up_key = name;
                up_rows = entry.shape[0];
                up_cols = entry.shape[1];
            } else if (down_key.empty() &&
                       (name.find(experts_pattern + "down_proj") != std::string::npos ||
                        name.find(expert_pattern + "down_proj") != std::string::npos) &&
                       validate_dimensions(entry, intermediate_size, hidden_size)) {
                down_key = name;
                down_rows = entry.shape[0];
                down_cols = entry.shape[1];
            }
        }
    }
    
    // Helper to create Int4Weight from safetensors entry
    // Now uses actual dimensions from the file
    auto create_weight = [&](const std::string& key, std::size_t file_rows, std::size_t file_cols, 
                            std::size_t expected_rows, std::size_t expected_cols, const std::string& /*weight_name*/) -> std::unique_ptr<Int4Weight> {
        if (key.empty() || entries.find(key) == entries.end()) {
            // Key not found - use expected dimensions
            return std::make_unique<Int4Weight>(expected_rows, expected_cols);
        }
        
        auto entry = entries[key];
        
        // Validate shape - must be 2D
        if (entry.shape.size() < 2) {
            // Invalid shape, use defaults
            return std::make_unique<Int4Weight>(expected_rows, expected_cols);
        }
        
        // Validate dimensions from file before using them
        // Both dimensions must be in {expected_rows, expected_cols} to be valid
        bool file_dims_valid = (file_rows == expected_rows || file_rows == expected_cols) &&
                            (file_cols == expected_rows || file_cols == expected_cols);
        
        std::size_t rows, cols;
        if (!file_dims_valid) {
            // File dimensions are invalid (like [2048, 224]) - use expected dimensions
            rows = expected_rows;
            cols = expected_cols;
        } else {
            // File dimensions are valid - use them and handle transpose if needed
            rows = file_rows;
            cols = file_cols;
            
            // PyTorch typically stores weights as [out_features, in_features]
            // But we need [in_features, out_features] for our matrix multiplication
            // Check if we need to transpose based on which dimension matches the input size
            if (rows == expected_cols && cols == expected_rows) {
                // Already transposed - swap
                std::swap(rows, cols);
            } else if (rows != expected_rows && cols == expected_rows) {
                // Cols match input - might need transpose, but check if rows match output
                if (rows == expected_cols) {
                    // Perfect transpose case
                    std::swap(rows, cols);
                }
            }
        }
        
        auto weight = std::make_unique<Int4Weight>(rows, cols);
        
        // Extract and copy data
        auto tensor_data = extract_tensor_data(data, file_size, entry);
        std::size_t packed_size = (rows * cols + 1) / 2;
        
        if (tensor_data.size() >= packed_size) {
            std::memcpy(weight->data.data(), tensor_data.data(), packed_size);
        } else {
            // Data size mismatch - copy what we have (might be partial)
            std::size_t copy_size = std::min(packed_size, tensor_data.size());
            std::memcpy(weight->data.data(), tensor_data.data(), copy_size);
        }
        
        return weight;
    };
    
    // Load all three weights using actual dimensions from file
    // gate: [hidden, intermediate] - expects input [hidden], outputs [intermediate]
    // up:   [hidden, intermediate] - expects input [hidden], outputs [intermediate]
    // down: [intermediate, hidden] - expects input [intermediate], outputs [hidden]
    auto gate = create_weight(gate_key, gate_rows, gate_cols, hidden_size, intermediate_size, "gate");
    auto up = create_weight(up_key, up_rows, up_cols, hidden_size, intermediate_size, "up");
    auto down = create_weight(down_key, down_rows, down_cols, intermediate_size, hidden_size, "down");
    
    return ExpertWeights(std::move(gate), std::move(up), std::move(down));
}

const ExpertWeights* TieredMemory::load_expert(std::size_t expert_id) {
    // Compute shard ID (before acquiring locks)
    std::size_t shard_id = expert_id / experts_per_shard_;
    std::size_t expert_in_shard = expert_id % experts_per_shard_;
    
    // Check if shard is in buffer (shard-level prefetching) - do this before cache lock
    bool shard_in_buffer = shard_buffer_.contains(shard_id);
    
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    
    // Check L1 cache first
    auto it = l1_cache_.find(expert_id);
    if (it != l1_cache_.end()) {
        // Update LRU
        lru_order_.remove(expert_id);
        lru_order_.push_back(expert_id);
        
        // Update metrics (shard was in buffer if prefetched)
        if (shard_in_buffer) {
            metrics_.shard_hits++;
            metrics_.prefetch_hits++;
        }
        return it->second.get();
    }
    
    // Update metrics
    if (shard_in_buffer) {
        metrics_.shard_hits++;
        metrics_.prefetch_hits++;  // Prefetched shard was used
    } else {
        metrics_.shard_misses++;
        metrics_.nvme_reads++;  // Will need to read from NVMe
    }
    
    // Check memory pressure and evict early if needed (at 85% threshold)
    std::uint64_t current_usage = current_memory_usage_.load();
    if (current_usage > max_memory_bytes_ * 0.85) {
        // Aggressive eviction when over 85% of limit
        evict_old_mmaps();
        // Also evict from L1 cache more aggressively - track freed memory
        while (l1_cache_.size() > max_cache_size_ / 2 && !lru_order_.empty() && current_memory_usage_.load() > max_memory_bytes_ * 0.80) {
            std::size_t lru_id = lru_order_.front();
            lru_order_.pop_front();
            auto it = l1_cache_.find(lru_id);
            if (it != l1_cache_.end()) {
                const ExpertWeights* ew = it->second.get();
                if (ew) {
                    std::uint64_t freed = 0;
                    if (ew->gate) freed += ew->gate->data.size();
                    if (ew->up) freed += ew->up->data.size();
                    if (ew->down) freed += ew->down->data.size();
                    current_memory_usage_ -= freed;
                }
            }
            l1_cache_.erase(lru_id);
        }
        // Reload current usage after eviction
        current_usage = current_memory_usage_.load();
    }
    
    // Evict LRU if cache is full - and track memory freed
    if (l1_cache_.size() >= max_cache_size_) {
        if (!lru_order_.empty()) {
            std::size_t lru_id = lru_order_.front();
            lru_order_.pop_front();
            // Calculate freed memory
            auto it = l1_cache_.find(lru_id);
            if (it != l1_cache_.end()) {
                const ExpertWeights* ew = it->second.get();
                if (ew) {
                    std::uint64_t freed = 0;
                    if (ew->gate) freed += ew->gate->data.size();
                    if (ew->up) freed += ew->up->data.size();
                    if (ew->down) freed += ew->down->data.size();
                    current_memory_usage_ -= freed;
                }
            }
            l1_cache_.erase(lru_id);
            // Update current usage after eviction
            current_usage = current_memory_usage_.load();
        }
    }
    
    // Calculate expert weight size BEFORE loading to check memory limits
    // Each expert: gate + up + down = 3 * (hidden * intermediate / 2) bytes (INT4 packed)
    std::uint64_t gate_size = (static_cast<std::uint64_t>(hidden_size_) * intermediate_size_ + 1) / 2;
    std::uint64_t up_size = gate_size;
    std::uint64_t down_size = (static_cast<std::uint64_t>(intermediate_size_) * hidden_size_ + 1) / 2;
    std::uint64_t expert_size = gate_size + up_size + down_size;
    
    // HARD LIMIT: Never exceed max_memory_bytes_ (70% of RAM)
    // Check if loading this expert would exceed the hard limit
    
    // If already at or over limit, evict first
    if (current_usage >= max_memory_bytes_) {
        evict_old_mmaps();
        // Aggressively evict from L1 cache
        while (l1_cache_.size() > 1 && !lru_order_.empty() && current_memory_usage_.load() >= max_memory_bytes_) {
            std::size_t lru_id = lru_order_.front();
            lru_order_.pop_front();
            auto it = l1_cache_.find(lru_id);
            if (it != l1_cache_.end()) {
                const ExpertWeights* ew = it->second.get();
                if (ew) {
                    std::uint64_t freed = 0;
                    if (ew->gate) freed += ew->gate->data.size();
                    if (ew->up) freed += ew->up->data.size();
                    if (ew->down) freed += ew->down->data.size();
                    current_memory_usage_ -= freed;
                }
            }
            l1_cache_.erase(lru_id);
        }
        current_usage = current_memory_usage_.load();
    }
    
    // HARD CHECK: Refuse to load if it would exceed limit
    if (current_usage + expert_size > max_memory_bytes_) {
        // Check for memory leak (actual > tracked)
        auto& monitor = MemoryMonitor::instance();
        if (monitor.check_memory_leak(current_usage, 1.3)) {
            monitor.log_status(current_usage);
            throw std::runtime_error("Memory leak detected: actual RSS exceeds tracked memory by >30%");
        }
        // Cannot load - would exceed hard limit
        throw std::runtime_error("Memory limit exceeded - cannot load expert " + std::to_string(expert_id) + 
                                " (usage: " + std::to_string(current_usage) + " + " + std::to_string(expert_size) + 
                                " > limit: " + std::to_string(max_memory_bytes_) + ")");
    }
    
    // Try to load from GPU shard first if available
    void* gpu_shard_data = nullptr;
    std::size_t gpu_shard_size = 0;
    if (gpu_shard_manager_ && gpu_shard_manager_->is_shard_loaded(shard_id)) {
        gpu_shard_data = gpu_shard_manager_->get_shard_data(shard_id);
        gpu_shard_size = gpu_shard_manager_->get_shard_size(shard_id);
    }
    
    // Load from L2 (mmap) or GPU shard
    void* mmap_ptr = nullptr;
    std::size_t file_size = 0;
    if (gpu_shard_data) {
        // Use GPU shard data (unified memory, accessible from CPU)
        mmap_ptr = gpu_shard_data;
        file_size = gpu_shard_size;
    } else {
        // Fall back to CPU mmap
        auto [cpu_mmap_ptr, cpu_file_size] = get_shard_mmap(shard_id);
        mmap_ptr = cpu_mmap_ptr;
        file_size = cpu_file_size;
    }
    
    ExpertWeights weights = parse_expert_from_mmap(mmap_ptr, file_size, shard_id, expert_in_shard, hidden_size_, intermediate_size_);
    
    // Track memory usage for expert weights (actual data copies)
    current_memory_usage_ += expert_size;
    
    // Insert into L1 cache
    auto weights_ptr = std::make_unique<ExpertWeights>(std::move(weights));
    const ExpertWeights* ptr = weights_ptr.get();
    l1_cache_[expert_id] = std::move(weights_ptr);
    lru_order_.push_back(expert_id);
    
    return ptr;
}

bool TieredMemory::load_expert_to_gpu(std::size_t expert_id) {
    if (!gpu_memory_ || !gpu_memory_->is_available()) {
        return false;
    }
    
    // Check GPU cache first
    {
        std::shared_lock<std::shared_mutex> lock(gpu_cache_mutex_);
        if (gpu_cache_.find(expert_id) != gpu_cache_.end()) {
            return true;  // Already in GPU
        }
    }
    
    // Limit GPU cache size (similar to L1 cache)
    const std::size_t max_gpu_cache_size = max_cache_size_;  // Use same limit as L1
    {
        std::unique_lock<std::shared_mutex> lock(gpu_cache_mutex_);
        if (gpu_cache_.size() >= max_gpu_cache_size) {
            // Evict oldest GPU cache entry (simple FIFO for now)
            if (!gpu_cache_.empty()) {
                auto first = gpu_cache_.begin();
                gpu_cache_.erase(first);
            }
        }
    }
    
    // Load expert to L1 first (if not already there)
    const ExpertWeights* cpu_weights = load_expert(expert_id);
    if (!cpu_weights) {
        return false;
    }
    
    // Check memory pressure - only load if GPU has space
    if (gpu_memory_->get_memory_pressure() > 0.8) {
        return false;  // GPU memory pressure too high
    }
    
    // Check CPU memory pressure too
    if (current_memory_usage_.load() > max_memory_bytes_ * 0.85) {
        return false;  // CPU memory pressure too high
    }
    
    // Copy weights to GPU unified memory
    std::unique_ptr<ExpertWeights> gpu_weights = std::make_unique<ExpertWeights>();
    
    if (cpu_weights->gate) {
        std::size_t gate_size = cpu_weights->gate->data.size();
        void* gpu_gate = gpu_memory_->allocate_unified(gate_size);
        if (gpu_gate) {
            gpu_memory_->copy_host_to_device(gpu_gate, cpu_weights->gate->data.data(), gate_size);
            gpu_weights->gate = std::make_unique<Int4Weight>(cpu_weights->gate->rows, cpu_weights->gate->cols);
            // Note: In production, would need to track GPU pointers separately
            // This is a simplified implementation
        }
    }
    
    if (cpu_weights->up) {
        std::size_t up_size = cpu_weights->up->data.size();
        void* gpu_up = gpu_memory_->allocate_unified(up_size);
        if (gpu_up) {
            gpu_memory_->copy_host_to_device(gpu_up, cpu_weights->up->data.data(), up_size);
            gpu_weights->up = std::make_unique<Int4Weight>(cpu_weights->up->rows, cpu_weights->up->cols);
        }
    }
    
    if (cpu_weights->down) {
        std::size_t down_size = cpu_weights->down->data.size();
        void* gpu_down = gpu_memory_->allocate_unified(down_size);
        if (gpu_down) {
            gpu_memory_->copy_host_to_device(gpu_down, cpu_weights->down->data.data(), down_size);
            gpu_weights->down = std::make_unique<Int4Weight>(cpu_weights->down->rows, cpu_weights->down->cols);
        }
    }
    
    // Store in GPU cache
    {
        std::unique_lock<std::shared_mutex> lock(gpu_cache_mutex_);
        gpu_cache_[expert_id] = std::move(gpu_weights);
    }
    
    return true;
}

void TieredMemory::prefetch_experts(const std::vector<std::size_t>& expert_ids) {
    // Limit prefetching to respect memory constraints
    std::size_t max_prefetch = std::min(expert_ids.size(), max_cache_size_ / 4);  // Prefetch at most 1/4 of cache
    if (max_prefetch == 0) {
        max_prefetch = 1;  // At least 1
    }
    
    // Check memory pressure before prefetching - be very conservative
    std::uint64_t current_usage = current_memory_usage_.load();
    if (current_usage > max_memory_bytes_ * 0.65) {
        // Skip prefetching if memory pressure is high (65% threshold - leave room)
        return;
    }
    
    // Sequential prefetch to avoid memory spikes (parallel can cause OOM)
    std::vector<std::size_t> limited_ids(expert_ids.begin(), expert_ids.begin() + std::min(max_prefetch, expert_ids.size()));
    for (std::size_t expert_id : limited_ids) {
        // HARD CHECK: Never prefetch if we're at or over limit
        current_usage = current_memory_usage_.load();
        if (current_usage >= max_memory_bytes_) {
            break;  // Hard stop at limit
        }
        // Also stop if approaching limit (70% threshold)
        if (current_usage > max_memory_bytes_ * 0.70) {
            break;
        }
        try {
            load_expert(expert_id);
        } catch (const std::runtime_error&) {
            // Memory limit hit - stop prefetching
            break;
        }
    }
}

void TieredMemory::prefetch_shards(const std::vector<std::size_t>& expert_ids) {
    // Check memory pressure before prefetching - be conservative
    std::uint64_t current_usage = current_memory_usage_.load();
    if (current_usage > max_memory_bytes_ * 0.65) {
        // Skip prefetching if memory pressure is high (65% threshold)
        return;
    }
    
    // Compute shard IDs from expert IDs
    std::unordered_set<std::size_t> shard_set;
    for (std::size_t expert_id : expert_ids) {
        std::size_t shard_id = expert_id / experts_per_shard_;
        shard_set.insert(shard_id);
    }
    
    // Convert to vector and limit to shard buffer size
    std::vector<std::size_t> shard_ids(shard_set.begin(), shard_set.end());
    std::size_t max_shards = shard_buffer_.max_size();
    if (shard_ids.size() > max_shards) {
        shard_ids.resize(max_shards);
    }
    
    metrics_.prefetch_requests += shard_ids.size();
    
    // Load shards into buffer sequentially to avoid memory spikes
    // (parallel loading can cause too many mmaps at once)
    for (std::size_t shard_id : shard_ids) {
        // HARD CHECK: Never prefetch if at or over limit
        current_usage = current_memory_usage_.load();
        if (current_usage >= max_memory_bytes_) {
            break;  // Hard stop at limit
        }
        // Also stop if approaching limit (70% threshold)
        if (current_usage > max_memory_bytes_ * 0.70) {
            break;
        }
        load_shard_into_buffer(shard_id);
    }
}

void TieredMemory::load_shard_into_buffer(std::size_t shard_id) {
    // Check if already in buffer
    if (shard_buffer_.contains(shard_id)) {
        return;  // Already prefetched
    }
    
    // Load shard mmap (this ensures shard is in L2 memory)
    // The actual mmap is lazy, but we trigger it here to warm up the OS page cache
    {
        std::shared_lock<std::shared_mutex> lock(mmap_mutex_);
        if (l2_mmaps_.find(shard_id) != l2_mmaps_.end()) {
            // Already mmapped, just add to buffer
            shard_buffer_.add(shard_id);
            return;
        }
    }
    
    // Need to load shard - do it with exclusive lock
    get_shard_mmap(shard_id);
    
    // Add to circular buffer (FIFO eviction if full)
    shard_buffer_.add(shard_id);
}

void TieredMemory::prefetch_shards_attention_informed(const std::vector<std::size_t>& expert_ids,
                                                       const Eigen::VectorXf& attention_weights) {
    // Attention-informed prefetching heuristic:
    // 1. Identify token positions with high attention weights
    // 2. Prefetch shards that might be needed for those positions
    // 3. This is a simplified version - can be enhanced with historical tracking
    
    // For now, use router-based prefetching as base
    prefetch_shards(expert_ids);
    
    // If attention weights are available and non-empty, we could:
    // - Track which shards were used for high-attention positions
    // - Prefetch those shards 1-2 steps ahead
    // This requires maintaining a token_position -> shard_id mapping
    // which is left as future enhancement
    
    // Current implementation: router-based prefetching is the primary mechanism
    // Attention weights can be used to refine prefetching in future iterations
    (void)attention_weights;  // Suppress unused parameter warning
}

}  // namespace kimi

