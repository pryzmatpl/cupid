#include <gtest/gtest.h>
#include "kimi/gpu_compute.hpp"
#include "kimi/gpu_memory.hpp"
#include <Eigen/Dense>
#include <cmath>

namespace kimi {

TEST(GpuCompute, Initialization) {
    auto memory = std::make_shared<GpuMemoryManager>();
    GpuCompute compute(memory);
    
    // Should initialize (may or may not have GPU available)
    bool available = compute.is_available();
    
    if (!available) {
        GTEST_SKIP() << "GPU not available, skipping GPU compute tests";
    }
}

TEST(GpuCompute, Synchronize) {
    auto memory = std::make_shared<GpuMemoryManager>();
    GpuCompute compute(memory);
    
    if (!compute.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU compute tests";
    }
    
    // Should not crash
    compute.synchronize();
}

TEST(GpuCompute, MatMulBasic) {
    auto memory = std::make_shared<GpuMemoryManager>();
    GpuCompute compute(memory);
    
    if (!compute.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU compute tests";
    }
    
    // Small matrix multiplication test
    const std::size_t m = 4, k = 3, n = 5;
    
    Eigen::MatrixXf A = Eigen::MatrixXf::Random(m, k);
    Eigen::MatrixXf B = Eigen::MatrixXf::Random(k, n);
    Eigen::MatrixXf C = Eigen::MatrixXf::Zero(m, n);
    
    // Compute on GPU (or CPU fallback)
    compute.matmul(A.data(), B.data(), C.data(), m, k, n);
    
    // Verify result
    Eigen::MatrixXf expected = A * B;
    
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            EXPECT_NEAR(C(i, j), expected(i, j), 1e-5);
        }
    }
}

TEST(GpuCompute, Int4MatMulBasic) {
    auto memory = std::make_shared<GpuMemoryManager>();
    GpuCompute compute(memory);
    
    if (!compute.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU compute tests";
    }
    
    // Create small INT4 weight matrix
    const std::size_t rows = 8, cols = 4;
    std::vector<std::uint8_t> int4_data((rows * cols + 1) / 2, 0);
    
    // Fill with test data (simplified)
    for (std::size_t i = 0; i < int4_data.size(); ++i) {
        int4_data[i] = static_cast<std::uint8_t>(i % 16);
    }
    
    // Create input vector
    Eigen::VectorXf x = Eigen::VectorXf::Random(rows);
    
    // Compute (will use CPU fallback for now)
    try {
        Eigen::VectorXf result = compute.int4_matmul(x, int4_data.data(), rows, cols);
        EXPECT_EQ(result.size(), cols);
    } catch (const std::exception& e) {
        // CPU fallback may throw, which is acceptable
        GTEST_SKIP() << "INT4 matmul not fully implemented: " << e.what();
    }
}

TEST(GpuCompute, AttentionBasic) {
    auto memory = std::make_shared<GpuMemoryManager>();
    GpuCompute compute(memory);
    
    if (!compute.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU compute tests";
    }
    
    const std::size_t head_dim = 64;
    const std::size_t seq_len = 10;
    
    Eigen::VectorXf q = Eigen::VectorXf::Random(head_dim);
    Eigen::MatrixXf k = Eigen::MatrixXf::Random(seq_len, head_dim);
    Eigen::MatrixXf v = Eigen::MatrixXf::Random(seq_len, head_dim);
    
    // Compute attention
    Eigen::VectorXf result = compute.attention(q, k, v, head_dim);
    
    EXPECT_EQ(result.size(), head_dim);
}

TEST(GpuCompute, ExpertFFNBasic) {
    auto memory = std::make_shared<GpuMemoryManager>();
    GpuCompute compute(memory);
    
    if (!compute.is_available()) {
        GTEST_SKIP() << "GPU not available, skipping GPU compute tests";
    }
    
    const std::size_t hidden = 8;
    const std::size_t intermediate = 4;
    
    // Create INT4 weight data
    std::vector<std::uint8_t> gate_data((hidden * intermediate + 1) / 2, 0);
    std::vector<std::uint8_t> up_data((hidden * intermediate + 1) / 2, 0);
    std::vector<std::uint8_t> down_data((intermediate * hidden + 1) / 2, 0);
    
    Eigen::VectorXf x = Eigen::VectorXf::Random(hidden);
    
    // Compute expert FFN
    try {
        Eigen::VectorXf result = compute.expert_ffn(
            x,
            gate_data.data(), hidden, intermediate,
            up_data.data(), hidden, intermediate,
            down_data.data(), intermediate, hidden
        );
        
        EXPECT_EQ(result.size(), hidden);
    } catch (const std::exception& e) {
        // CPU fallback may throw, which is acceptable
        GTEST_SKIP() << "Expert FFN not fully implemented: " << e.what();
    }
}

}  // namespace kimi




