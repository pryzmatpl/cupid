#include <gtest/gtest.h>
#include "kimi/norm.hpp"
#include <cmath>

using namespace kimi;

TEST(RMSNormTest, Construction) {
    RMSNorm norm(100, 1e-6);
    EXPECT_NE(norm.weight(), nullptr);
    EXPECT_EQ(norm.weight()->size(), 100);
}

TEST(RMSNormTest, Forward_Simple) {
    RMSNorm norm(4, 1e-6);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(4);
    
    Eigen::VectorXf result = norm(x);
    
    EXPECT_EQ(result.size(), 4);
    // RMS of ones = 1.0, so normalized = 1.0 / 1.0 = 1.0
    EXPECT_NEAR(result(0), 1.0f, 0.01f);
}

TEST(RMSNormTest, Forward_ZeroInput) {
    RMSNorm norm(4, 1e-6);
    Eigen::VectorXf x = Eigen::VectorXf::Zero(4);
    
    Eigen::VectorXf result = norm(x);
    
    EXPECT_EQ(result.size(), 4);
    // Should handle zero gracefully
}

TEST(RMSNormTest, Forward_NonUniform) {
    RMSNorm norm(4, 1e-6);
    Eigen::VectorXf x(4);
    x << 1.0f, 2.0f, 3.0f, 4.0f;
    
    Eigen::VectorXf result = norm(x);
    
    EXPECT_EQ(result.size(), 4);
    // Check normalization occurred
    double rms = std::sqrt((1.0 + 4.0 + 9.0 + 16.0) / 4.0);
    EXPECT_GT(result.norm(), 0.0f);
}

TEST(RMSNormTest, SizeMismatch) {
    RMSNorm norm(4, 1e-6);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(5);
    
    EXPECT_THROW(norm(x), std::runtime_error);
}

TEST(RMSNormTest, SetWeight) {
    RMSNorm norm(4, 1e-6);
    auto new_weight = std::make_shared<Tensor2D<float>>(Eigen::VectorXf::Constant(4, 2.0f));
    norm.set_weight(new_weight);
    
    EXPECT_EQ(norm.weight(), new_weight);
}


