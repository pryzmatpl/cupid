#pragma once

#include <cstdint>
#include <atomic>
#include <string>

namespace kimi {

/// Global memory monitor to track ALL allocations
/// This is a safety mechanism to prevent OOM
class MemoryMonitor {
public:
    static MemoryMonitor& instance() {
        static MemoryMonitor inst;
        return inst;
    }
    
    void add_allocation(std::uint64_t bytes, const std::string& tag = "") {
        total_allocated_.fetch_add(bytes);
        if (!tag.empty()) {
            // Could track by tag for debugging
        }
    }
    
    void remove_allocation(std::uint64_t bytes) {
        total_allocated_.fetch_sub(bytes);
    }
    
    std::uint64_t get_total_allocated() const {
        return total_allocated_.load();
    }
    
    void reset() {
        total_allocated_.store(0);
    }

private:
    std::atomic<std::uint64_t> total_allocated_{0};
    MemoryMonitor() = default;
};

}  // namespace kimi

