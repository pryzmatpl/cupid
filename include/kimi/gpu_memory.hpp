#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <atomic>

namespace kimi {

/// GPU memory manager using ROCm HIP unified memory
/// Manages GPU VRAM allocation, unified memory, and memory pressure
class GpuMemoryManager {
public:
    GpuMemoryManager();
    ~GpuMemoryManager();
    
    // Non-copyable, movable
    GpuMemoryManager(const GpuMemoryManager&) = delete;
    GpuMemoryManager& operator=(const GpuMemoryManager&) = delete;
    GpuMemoryManager(GpuMemoryManager&&) noexcept;
    GpuMemoryManager& operator=(GpuMemoryManager&&) noexcept;
    
    /// Check if GPU is available
    bool is_available() const { return available_; }
    
    /// Allocate unified memory (accessible by CPU and GPU)
    /// Returns nullptr if allocation fails
    void* allocate_unified(std::size_t bytes);
    
    /// Free unified memory
    void free_unified(void* ptr);
    
    /// Allocate device memory (GPU-only)
    void* allocate_device(std::size_t bytes);
    
    /// Free device memory
    void free_device(void* ptr);
    
    /// Copy from host to device
    void copy_host_to_device(void* dst, const void* src, std::size_t bytes);
    
    /// Copy from device to host
    void copy_device_to_host(void* dst, const void* src, std::size_t bytes);
    
    /// Get current GPU memory usage in bytes
    std::uint64_t get_memory_usage() const { return memory_usage_.load(); }
    
    /// Get total GPU memory in bytes
    std::uint64_t get_total_memory() const { return total_memory_; }
    
    /// Get memory pressure (0.0 to 1.0)
    double get_memory_pressure() const;
    
    /// Synchronize all GPU operations
    void synchronize();

private:
    bool available_;
    void* device_handle_;  // HIP device context
    std::uint64_t total_memory_;
    std::atomic<std::uint64_t> memory_usage_;
    mutable std::mutex mutex_;
    
    void initialize();
    void cleanup();
};

/// RAII wrapper for GPU unified memory
template<typename T>
class GpuBuffer {
public:
    GpuBuffer(GpuMemoryManager* mgr, std::size_t count)
        : manager_(mgr), count_(count), ptr_(nullptr) {
        if (mgr && mgr->is_available()) {
            ptr_ = static_cast<T*>(mgr->allocate_unified(count * sizeof(T)));
        }
    }
    
    ~GpuBuffer() {
        if (ptr_ && manager_) {
            manager_->free_unified(ptr_);
        }
    }
    
    // Non-copyable, movable
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&& other) noexcept
        : manager_(other.manager_), count_(other.count_), ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }
    
    GpuBuffer& operator=(GpuBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_ && manager_) {
                manager_->free_unified(ptr_);
            }
            manager_ = other.manager_;
            count_ = other.count_;
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }
    
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    std::size_t size() const { return count_; }
    bool valid() const { return ptr_ != nullptr; }
    
    operator bool() const { return valid(); }

private:
    GpuMemoryManager* manager_;
    std::size_t count_;
    T* ptr_;
};

}  // namespace kimi




