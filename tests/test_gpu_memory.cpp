#include <gtest/gtest.h>
#include "kimi/gpu_memory.hpp"
#include <cstring>

namespace kimi {

TEST(GpuMemoryManager, Initialization) {
    GpuMemoryManager mgr;
    
    // Should initialize (may or may not have GPU available)
    // Test that it doesn't crash
    bool available = mgr.is_available();
    
    if (available) {
        EXPECT_GT(mgr.get_total_memory(), 0);
    } else {
        // CPU-only mode is valid
        EXPECT_EQ(mgr.get_total_memory(), 0);
    }
}

TEST(GpuMemoryManager, UnifiedMemoryAllocation) {
    GpuMemoryManager mgr;
    
    if (!mgr.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU memory tests";
    }
    
    // Allocate unified memory
    const std::size_t size = 1024;
    void* ptr = mgr.allocate_unified(size);
    
    EXPECT_NE(ptr, nullptr);
    
    // Write to memory
    std::memset(ptr, 0x42, size);
    
    // Free memory
    mgr.free_unified(ptr);
}

TEST(GpuMemoryManager, MemoryPressure) {
    GpuMemoryManager mgr;
    
    if (!mgr.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU memory tests";
    }
    
    double pressure = mgr.get_memory_pressure();
    EXPECT_GE(pressure, 0.0);
    EXPECT_LE(pressure, 1.0);
}

TEST(GpuMemoryManager, Synchronize) {
    GpuMemoryManager mgr;
    
    if (!mgr.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU memory tests";
    }
    
    // Should not crash
    mgr.synchronize();
}

TEST(GpuBuffer, BasicAllocation) {
    GpuMemoryManager mgr;
    
    if (!mgr.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU buffer tests";
    }
    
    GpuBuffer<float> buffer(&mgr, 100);
    
    EXPECT_TRUE(buffer.valid());
    EXPECT_EQ(buffer.size(), 100);
    EXPECT_NE(buffer.get(), nullptr);
}

TEST(GpuBuffer, MoveSemantics) {
    GpuMemoryManager mgr;
    
    if (!mgr.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU buffer tests";
    }
    
    GpuBuffer<float> buffer1(&mgr, 100);
    void* ptr = buffer1.get();
    
    GpuBuffer<float> buffer2 = std::move(buffer1);
    
    EXPECT_FALSE(buffer1.valid());
    EXPECT_TRUE(buffer2.valid());
    EXPECT_EQ(buffer2.get(), ptr);
}

}  // namespace kimi




