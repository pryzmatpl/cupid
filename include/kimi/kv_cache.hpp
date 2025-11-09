#pragma once

#include "tensor.hpp"
#include <vector>
#include <memory>
#include <mutex>
#include <filesystem>
#include <cstdint>

namespace kimi {

/// Paged KV Cache: recent 32k tokens in RAM, older pages spilled to NVMe
class KVCache {
public:
    KVCache(std::size_t capacity = 32 * 1024, std::size_t hidden_size = 7168)
        : capacity_(capacity), current_size_(0) {
        // Pre-allocate RAM buffer for recent tokens
        k_cache_ = std::make_shared<Tensor2D<float>>(capacity, hidden_size);  // [seq_len, hidden]
        v_cache_ = std::make_shared<Tensor2D<float>>(capacity, hidden_size);
    }
    
    /// Append new K, V vectors
    void append(const Eigen::VectorXf& k, const Eigen::VectorXf& v) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        if (current_size_ >= capacity_) {
            // Spill oldest page to NVMe
            spill_page();
        }
        
        k_cache_->row(current_size_) = k;
        v_cache_->row(current_size_) = v;
        current_size_++;
    }
    
    /// Get K, V for positions [start, end)
    /// CRITICAL: Returns views (no copy) to avoid untracked allocations
    /// Caller must ensure views are not used after cache is modified
    std::pair<Eigen::Map<const Tensor2D<float>>, Eigen::Map<const Tensor2D<float>>>
    get_range(std::size_t start, std::size_t end) const {
        std::lock_guard<std::mutex> lock(mutex_);
        
        if (end > current_size_) {
            end = current_size_;
        }
        
        std::size_t len = end - start;
        if (len == 0) {
            // Return empty views
            return {
                Eigen::Map<const Tensor2D<float>>(nullptr, 0, 0),
                Eigen::Map<const Tensor2D<float>>(nullptr, 0, 0)
            };
        }
        
        // Return views (no copy) - data is owned by k_cache_/v_cache_
        const float* k_data = k_cache_->data() + start * k_cache_->cols();
        const float* v_data = v_cache_->data() + start * v_cache_->cols();
        
        return {
            Eigen::Map<const Tensor2D<float>>(k_data, len, k_cache_->cols()),
            Eigen::Map<const Tensor2D<float>>(v_data, len, v_cache_->cols())
        };
    }
    
    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_size_;
    }
    
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        current_size_ = 0;
    }

private:
    std::size_t capacity_;
    std::size_t current_size_;
    TensorPtr<float> k_cache_;
    TensorPtr<float> v_cache_;
    mutable std::mutex mutex_;
    
    void spill_page() {
        // TODO: Implement NVMe spillover
        // For now, just wrap around (circular buffer)
        current_size_ = 0;
    }
};

}  // namespace kimi

