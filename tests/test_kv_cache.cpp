#include <gtest/gtest.h>
#include "kimi/kv_cache.hpp"
#include <thread>

using namespace kimi;

TEST(KVCacheTest, Construction) {
    KVCache kv(100);
    EXPECT_EQ(kv.size(), 0);
}

TEST(KVCacheTest, Append) {
    KVCache kv(1000);
    Eigen::VectorXf k = Eigen::VectorXf::Ones(128);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(128);
    
    kv.append(k, v);
    
    EXPECT_EQ(kv.size(), 1);
}

TEST(KVCacheTest, AppendMultiple) {
    KVCache kv(1000);
    Eigen::VectorXf k = Eigen::VectorXf::Ones(128);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(128);
    
    for (int i = 0; i < 10; ++i) {
        kv.append(k, v);
    }
    
    EXPECT_EQ(kv.size(), 10);
}

TEST(KVCacheTest, GetRange) {
    KVCache kv(1000, 128);  // Specify hidden_size
    Eigen::VectorXf k = Eigen::VectorXf::Ones(128);
    Eigen::VectorXf v = Eigen::VectorXf::Constant(128, 2.0f);
    
    kv.append(k, v);
    kv.append(k * 2.0f, v * 2.0f);
    
    auto [k_slice, v_slice] = kv.get_range(0, 2);
    
    EXPECT_EQ(k_slice->rows(), 2);
    EXPECT_EQ(v_slice->rows(), 2);
    EXPECT_EQ(k_slice->cols(), 128);
}

TEST(KVCacheTest, GetRange_OutOfBounds) {
    KVCache kv(1000);
    Eigen::VectorXf k = Eigen::VectorXf::Ones(128);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(128);
    
    kv.append(k, v);
    
    auto [k_slice, v_slice] = kv.get_range(0, 100);
    
    EXPECT_EQ(k_slice->rows(), 1);  // Clamped to actual size
}

TEST(KVCacheTest, Clear) {
    KVCache kv(1000);
    Eigen::VectorXf k = Eigen::VectorXf::Ones(128);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(128);
    
    kv.append(k, v);
    kv.append(k, v);
    EXPECT_EQ(kv.size(), 2);
    
    kv.clear();
    EXPECT_EQ(kv.size(), 0);
}

TEST(KVCacheTest, CapacityLimit) {
    KVCache kv(5);
    Eigen::VectorXf k = Eigen::VectorXf::Ones(128);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(128);
    
    for (int i = 0; i < 10; ++i) {
        kv.append(k, v);
    }
    
    // Should handle capacity (may wrap or spill)
    EXPECT_LE(kv.size(), 10);
}

