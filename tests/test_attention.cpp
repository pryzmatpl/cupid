#include <gtest/gtest.h>
#include "kimi/attention.hpp"
#include "kimi/config.hpp"
#include "kimi/kv_cache.hpp"

using namespace kimi;

TEST(MlaAttentionTest, Construction) {
    KimiConfig config;
    MlaAttention attn(config);
    
    // Check that it constructs without error
    EXPECT_TRUE(true);
}

TEST(MlaAttentionTest, ApplyRoPE) {
    KimiConfig config;
    MlaAttention attn(config);
    
    Eigen::VectorXf x = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf result = attn.apply_rope(x, 0);
    
    EXPECT_EQ(result.size(), config.hidden_size);
}

TEST(MlaAttentionTest, ApplyRoPE_DifferentPositions) {
    KimiConfig config;
    MlaAttention attn(config);
    
    Eigen::VectorXf x = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf result0 = attn.apply_rope(x, 0);
    Eigen::VectorXf result1 = attn.apply_rope(x, 1);
    
    // Different positions should produce different results
    EXPECT_NE(result0, result1);
}

TEST(MlaAttentionTest, Forward_FirstToken) {
    KimiConfig config;
    MlaAttention attn(config);
    KVCache kv(1000);
    
    Eigen::VectorXf x = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf result = attn.forward(x, kv);
    
    EXPECT_EQ(result.size(), config.hidden_size);
    EXPECT_EQ(kv.size(), 1);  // K, V appended
}

TEST(MlaAttentionTest, Forward_MultipleTokens) {
    KimiConfig config;
    MlaAttention attn(config);
    KVCache kv(1000);
    
    Eigen::VectorXf x = Eigen::VectorXf::Ones(config.hidden_size);
    
    // First token
    attn.forward(x, kv);
    EXPECT_EQ(kv.size(), 1);
    
    // Second token
    attn.forward(x, kv);
    EXPECT_EQ(kv.size(), 2);
}

TEST(MlaAttentionTest, ComputeAttention_EmptyCache) {
    KimiConfig config;
    MlaAttention attn(config);
    KVCache kv(1000);
    
    Eigen::VectorXf q = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf k = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(config.hidden_size);
    
    Eigen::VectorXf result = attn.compute_attention(q, k, v, kv);
    
    EXPECT_EQ(result.size(), config.hidden_size);
    EXPECT_TRUE(result.isZero());  // Empty cache returns zero
}

TEST(MlaAttentionTest, ComputeAttention_WithCache) {
    KimiConfig config;
    MlaAttention attn(config);
    KVCache kv(1000);
    
    // Add to cache first
    Eigen::VectorXf k = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf v = Eigen::VectorXf::Ones(config.hidden_size);
    kv.append(k, v);
    
    Eigen::VectorXf q = Eigen::VectorXf::Ones(config.hidden_size);
    Eigen::VectorXf result = attn.compute_attention(q, k, v, kv);
    
    EXPECT_EQ(result.size(), config.hidden_size);
    EXPECT_FALSE(result.isZero());
}

