#include <gtest/gtest.h>
#include "kimi/memory.hpp"
#include "kimi/quantization.hpp"
#include "kimi/moe.hpp"

using namespace kimi;

TEST(ExpertWeightsTest, Construction) {
    auto gate = std::make_unique<Int4Weight>(7168, 2048);
    auto up = std::make_unique<Int4Weight>(7168, 2048);
    auto down = std::make_unique<Int4Weight>(2048, 7168);
    
    ExpertWeights weights(std::move(gate), std::move(up), std::move(down));
    
    EXPECT_NE(weights.gate, nullptr);
    EXPECT_NE(weights.up, nullptr);
    EXPECT_NE(weights.down, nullptr);
    EXPECT_EQ(weights.gate->rows, 7168);
    EXPECT_EQ(weights.gate->cols, 2048);
    EXPECT_EQ(weights.up->rows, 7168);
    EXPECT_EQ(weights.up->cols, 2048);
    EXPECT_EQ(weights.down->rows, 2048);
    EXPECT_EQ(weights.down->cols, 7168);
}

TEST(ExpertWeightsTest, ExpertFFN_WithCorrectDimensions) {
    auto gate = std::make_unique<Int4Weight>(7168, 2048);
    auto up = std::make_unique<Int4Weight>(7168, 2048);
    auto down = std::make_unique<Int4Weight>(2048, 7168);
    
    ExpertWeights weights(std::move(gate), std::move(up), std::move(down));
    
    ExpertFFN expert(weights.gate.get(), weights.down.get(), weights.up.get());
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    Eigen::VectorXf result = expert(x);
    
    EXPECT_EQ(result.size(), 7168);
}

TEST(ExpertWeightsTest, DimensionMismatch_Throws) {
    // Wrong dimensions: gate should be [7168, 2048] but is [2048, 7168]
    // This will cause dequant_matmul to throw when called with x of size 7168
    auto gate = std::make_unique<Int4Weight>(2048, 7168);
    auto up = std::make_unique<Int4Weight>(7168, 2048);
    auto down = std::make_unique<Int4Weight>(2048, 7168);
    
    ExpertWeights weights(std::move(gate), std::move(up), std::move(down));
    
    ExpertFFN expert(weights.gate.get(), weights.down.get(), weights.up.get());
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    // Should throw dimension mismatch in dequant_matmul
    // Note: gate is [2048, 7168], x is [7168], so gate->rows (2048) != x.size() (7168)
    // and gate->cols (7168) == x.size() (7168), so it will try w_mat * x which is [2048, 7168] * [7168] = [2048]
    // Then up is [7168, 2048], x is [7168], so up->rows (7168) == x.size() (7168), so x^T @ up = [2048]
    // Then act is [2048], down is [2048, 7168], so down->rows (2048) == act.size() (2048), so act^T @ down = [7168]
    // Actually, this might work! Let's test with a truly mismatched dimension
    auto gate2 = std::make_unique<Int4Weight>(1000, 2000);  // Neither dimension matches 7168
    ExpertFFN expert2(gate2.get(), weights.down.get(), weights.up.get());
    
    EXPECT_THROW({
        expert2(x);
    }, std::runtime_error);
}

TEST(ExpertWeightsTest, DequantMatmul_LargeDimensions_RowsMatch) {
    Int4Weight w(7168, 2048);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    Eigen::VectorXf result = Int4Weight::dequant_matmul(x, &w);
    
    EXPECT_EQ(result.size(), 2048);
}

TEST(ExpertWeightsTest, DequantMatmul_LargeDimensions_ColsMatch) {
    Int4Weight w(2048, 7168);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    Eigen::VectorXf result = Int4Weight::dequant_matmul(x, &w);
    
    EXPECT_EQ(result.size(), 2048);
}

TEST(ExpertWeightsTest, DequantMatmul_LargeDimensions_Mismatch) {
    Int4Weight w(1000, 2000);
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    EXPECT_THROW({
        Int4Weight::dequant_matmul(x, &w);
    }, std::runtime_error);
}

TEST(ExpertWeightsTest, DequantMatmul_LargeDimensions_NullWeight) {
    Eigen::VectorXf x = Eigen::VectorXf::Ones(7168);
    
    Eigen::VectorXf result = Int4Weight::dequant_matmul(x, nullptr);
    
    EXPECT_EQ(result.size(), 7168);
    EXPECT_TRUE(result.isZero());
}

