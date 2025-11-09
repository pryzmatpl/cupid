#include "kimi/gpu_memory.hpp"
#include <stdexcept>
#include <cstring>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define GPU_AVAILABLE
#else
// Fallback: define minimal stubs for CPU-only builds
#define GPU_AVAILABLE
#endif

namespace kimi {

GpuMemoryManager::GpuMemoryManager()
    : available_(false), device_handle_(nullptr), total_memory_(0), memory_usage_(0) {
    initialize();
}

GpuMemoryManager::~GpuMemoryManager() {
    cleanup();
}

GpuMemoryManager::GpuMemoryManager(GpuMemoryManager&& other) noexcept
    : available_(other.available_),
      device_handle_(other.device_handle_),
      total_memory_(other.total_memory_),
      memory_usage_(other.memory_usage_.load()) {
    other.available_ = false;
    other.device_handle_ = nullptr;
    other.total_memory_ = 0;
    other.memory_usage_ = 0;
}

GpuMemoryManager& GpuMemoryManager::operator=(GpuMemoryManager&& other) noexcept {
    if (this != &other) {
        cleanup();
        available_ = other.available_;
        device_handle_ = other.device_handle_;
        total_memory_ = other.total_memory_;
        memory_usage_ = other.memory_usage_.load();
        other.available_ = false;
        other.device_handle_ = nullptr;
        other.total_memory_ = 0;
        other.memory_usage_ = 0;
    }
    return *this;
}

void GpuMemoryManager::initialize() {
#ifdef GPU_AVAILABLE
    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    if (err != hipSuccess || device_count == 0) {
        available_ = false;
        return;
    }
    
    err = hipSetDevice(0);
    if (err != hipSuccess) {
        available_ = false;
        return;
    }
    
    hipDeviceProp_t prop;
    err = hipGetDeviceProperties(&prop, 0);
    if (err != hipSuccess) {
        available_ = false;
        return;
    }
    
    total_memory_ = prop.totalGlobalMem;
    device_handle_ = reinterpret_cast<void*>(0);  // Device 0
    available_ = true;
#else
    available_ = false;
#endif
}

void GpuMemoryManager::cleanup() {
    if (available_) {
        // All allocations should be freed before cleanup
        // HIP doesn't require explicit cleanup
        available_ = false;
        device_handle_ = nullptr;
    }
}

void* GpuMemoryManager::allocate_unified(std::size_t bytes) {
    if (!available_ || bytes == 0) {
        return nullptr;
    }
    
#ifdef GPU_AVAILABLE
    void* ptr = nullptr;
    hipError_t err = hipMallocManaged(&ptr, bytes);
    if (err != hipSuccess || ptr == nullptr) {
        return nullptr;
    }
    
    memory_usage_ += bytes;
    return ptr;
#else
    return nullptr;
#endif
}

void GpuMemoryManager::free_unified(void* ptr) {
    if (!ptr || !available_) {
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipFree(ptr);
    if (err == hipSuccess) {
        // Note: Memory usage tracking is simplified
        // In production, would track allocation sizes
    }
#endif
}

void* GpuMemoryManager::allocate_device(std::size_t bytes) {
    if (!available_ || bytes == 0) {
        return nullptr;
    }
    
#ifdef GPU_AVAILABLE
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, bytes);
    if (err != hipSuccess || ptr == nullptr) {
        return nullptr;
    }
    
    memory_usage_ += bytes;
    return ptr;
#else
    return nullptr;
#endif
}

void GpuMemoryManager::free_device(void* ptr) {
    if (!ptr || !available_) {
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipFree(ptr);
    if (err == hipSuccess) {
        // Note: Memory usage tracking is simplified
        // In production, would track allocation sizes
    }
#endif
}

void GpuMemoryManager::copy_host_to_device(void* dst, const void* src, std::size_t bytes) {
    if (!available_ || !dst || !src || bytes == 0) {
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    (void)err;  // Suppress unused warning - error handling can be added later
#endif
}

void GpuMemoryManager::copy_device_to_host(void* dst, const void* src, std::size_t bytes) {
    if (!available_ || !dst || !src || bytes == 0) {
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
    (void)err;  // Suppress unused warning - error handling can be added later
#endif
}

double GpuMemoryManager::get_memory_pressure() const {
    if (!available_ || total_memory_ == 0) {
        return 0.0;
    }
    return static_cast<double>(memory_usage_.load()) / static_cast<double>(total_memory_);
}

void GpuMemoryManager::synchronize() {
    if (!available_) {
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipDeviceSynchronize();
    (void)err;  // Suppress unused warning - error handling can be added later
#endif
}

}  // namespace kimi

