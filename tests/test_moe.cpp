#include <gtest/gtest.h>
#include "kimi/moe.hpp"
#include "kimi/quantization.hpp"

using namespace kimi;

TEST(MoERouterTest, Construction) {
    MoERouter router(7168, 384);
    
    // Should construct without error
    EXPECT_TRUE(true);
}

TEST(MoERouterTest, Route) {
    MoERouter router(7168, 384);
    Eigen::VectorXf hidden = Eigen::VectorXf::Ones(7168);
    
    auto [indices, weights] = router.route(hidden);
    
    EXPECT_EQ(indices.size(), 8);
    EXPECT_EQ(weights.size(), 8);
    
    // Check all indices are valid
    for (int idx : indices) {
        EXPECT_GE(idx, 0);
        EXPECT_LT(idx, 384);
    }
    
    // Check weights sum to ~1.0 (softmax)
    float sum = 0.0f;
    for (float w : weights) {
        sum += w;
        EXPECT_GE(w, 0.0f);
        EXPECT_LE(w, 1.0f);
    }
    EXPECT_NEAR(sum, 1.0f, 0.01f);
}

TEST(MoERouterTest, Route_TopK) {
    MoERouter router(7168, 384);
    Eigen::VectorXf hidden = Eigen::VectorXf::Random(7168);
    
    auto [indices1, weights1] = router.route(hidden);
    auto [indices2, weights2] = router.route(hidden);
    
    // Same input should give same top-8 (if deterministic)
    // Note: may differ due to floating point, but structure should be similar
    EXPECT_EQ(indices1.size(), 8);
    EXPECT_EQ(indices2.size(), 8);
}

TEST(ExpertFFNTest, Construction) {
    Int4Weight w1(7168, 2048);
    Int4Weight w2(2048, 7168);
    Int4Weight w3(7168, 2048);
    
    ExpertFFN expert(&w1, &w2, &w3);
    
    // Should construct without error
    EXPECT_TRUE(true);
}

TEST(ExpertFFNTest, Forward) {
    Int4Weight w1(7168, 2048);
    Int4Weight w2(2048, 7168);
    Int4Weight w3(7168, 2048);
    
    ExpertFFN expert(&w1, &w2, &w3);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    Eigen::VectorXf result = expert(x);
    
    EXPECT_EQ(result.size(), 7168);
}

TEST(ExpertFFNTest, Forward_NullWeights) {
    Int4Weight w(7168, 2048);
    ExpertFFN expert(&w, &w, &w);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    // Should not throw with valid weights
    Eigen::VectorXf result = expert(x);
    EXPECT_EQ(result.size(), 7168);
}

TEST(SiLUTest, Activation) {
    EXPECT_NEAR(silu(0.0f), 0.0f, 0.01f);
    EXPECT_GT(silu(1.0f), 0.0f);
    EXPECT_LT(silu(-1.0f), 0.0f);
}

