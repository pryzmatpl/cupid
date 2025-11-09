#pragma once

#include <cstdint>
#include <atomic>
#include <string>
#include <fstream>
#include <iostream>

namespace kimi {

/// Runtime memory monitor to detect actual vs tracked memory
/// Reads from /proc/self/status to get real RSS
class MemoryMonitor {
public:
    static MemoryMonitor& instance() {
        static MemoryMonitor inst;
        return inst;
    }
    
    /// Get actual RSS (Resident Set Size) from /proc/self/status
    std::uint64_t get_actual_rss_bytes() const {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.find("VmRSS:") == 0) {
                // Format: "VmRSS:    12345 kB"
                std::size_t pos = line.find_first_of("0123456789");
                if (pos != std::string::npos) {
                    std::uint64_t kb = std::stoull(line.substr(pos));
                    return kb * 1024;  // Convert KB to bytes
                }
            }
        }
        return 0;
    }
    
    /// Check if actual memory exceeds tracked memory significantly
    /// Returns true if actual > tracked * threshold (default 1.2 = 20% over)
    bool check_memory_leak(std::uint64_t tracked_bytes, double threshold = 1.2) const {
        std::uint64_t actual = get_actual_rss_bytes();
        if (actual == 0) {
            return false;  // Can't read, assume OK
        }
        return actual > static_cast<std::uint64_t>(tracked_bytes * threshold);
    }
    
    /// Log memory status
    void log_status(std::uint64_t tracked_bytes) const {
        std::uint64_t actual = get_actual_rss_bytes();
        if (actual > 0) {
            std::cerr << "[MemoryMonitor] Tracked: " << (tracked_bytes / (1024*1024)) << " MB, "
                      << "Actual RSS: " << (actual / (1024*1024)) << " MB, "
                      << "Diff: " << ((actual > tracked_bytes ? actual - tracked_bytes : 0) / (1024*1024)) << " MB"
                      << std::endl;
        }
    }

private:
    MemoryMonitor() = default;
};

}  // namespace kimi
