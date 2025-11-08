#include <gtest/gtest.h>
#include "kimi/quantization.hpp"
#include <cmath>
#include <algorithm>

using namespace kimi;

TEST(Int4WeightTest, Construction) {
    Int4Weight weight(100, 200);
    EXPECT_EQ(weight.rows, 100);
    EXPECT_EQ(weight.cols, 200);
    EXPECT_EQ(weight.data.size(), (100 * 200 + 1) / 2);
}

TEST(Int4WeightTest, Unpack) {
    Int4Weight weight(4, 4);
    // Set some test data: byte 0 = 0x12 (low=2, high=1), byte 1 = 0x34 (low=4, high=3)
    weight.data[0] = 0x12;
    weight.data[1] = 0x34;
    
    std::vector<float> unpacked(16);
    weight.unpack(unpacked);
    
    // Check first byte: 0x12 -> low=2, high=1
    EXPECT_NEAR(unpacked[0], 2.0f - 8.0f, 0.01f);
    EXPECT_NEAR(unpacked[1], 1.0f - 8.0f, 0.01f);
    
    // Check second byte: 0x34 -> low=4, high=3
    EXPECT_NEAR(unpacked[2], 4.0f - 8.0f, 0.01f);
    EXPECT_NEAR(unpacked[3], 3.0f - 8.0f, 0.01f);
}

TEST(Int4WeightTest, DequantMatmul_RowsMatch) {
    Int4Weight weight(10, 5);
    // Initialize with simple pattern
    for (std::size_t i = 0; i < weight.data.size(); ++i) {
        weight.data[i] = static_cast<std::uint8_t>(i % 256);
    }
    
    Eigen::VectorXf x = Eigen::VectorXf::Ones(10);
    Eigen::VectorXf result = Int4Weight::dequant_matmul(x, &weight);
    
    EXPECT_EQ(result.size(), 5);
}

TEST(Int4WeightTest, DequantMatmul_ColsMatch) {
    Int4Weight weight(5, 10);
    for (std::size_t i = 0; i < weight.data.size(); ++i) {
        weight.data[i] = static_cast<std::uint8_t>(i % 256);
    }
    
    Eigen::VectorXf x = Eigen::VectorXf::Ones(10);
    Eigen::VectorXf result = Int4Weight::dequant_matmul(x, &weight);
    
    EXPECT_EQ(result.size(), 5);
}

TEST(Int4WeightTest, DequantMatmul_NullPtr) {
    Eigen::VectorXf x = Eigen::VectorXf::Ones(10);
    Eigen::VectorXf result = Int4Weight::dequant_matmul(x, nullptr);
    
    EXPECT_EQ(result.size(), 10);
    EXPECT_TRUE(result.isZero());
}

TEST(Int4WeightTest, DequantMatmul_DimensionMismatch) {
    Int4Weight weight(5, 5);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(10);
    
    EXPECT_THROW(Int4Weight::dequant_matmul(x, &weight), std::runtime_error);
}


