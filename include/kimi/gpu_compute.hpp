#pragma once

#include "gpu_memory.hpp"
#include <cstddef>
#include <memory>
#include <vector>
#include <Eigen/Dense>

namespace kimi {

/// GPU compute abstraction using ROCm HIP
/// Provides kernels for matrix multiplication, attention, and INT4 operations
class GpuCompute {
public:
    explicit GpuCompute(std::shared_ptr<GpuMemoryManager> memory);
    ~GpuCompute();
    
    // Non-copyable, movable
    GpuCompute(const GpuCompute&) = delete;
    GpuCompute& operator=(const GpuCompute&) = delete;
    GpuCompute(GpuCompute&&) noexcept;
    GpuCompute& operator=(GpuCompute&&) noexcept;
    
    /// Check if GPU compute is available
    bool is_available() const { return available_; }
    
    /// INT4 dequantization + matrix multiply: x @ w (fused kernel)
    /// x: [hidden] (host or device), w: [rows, cols] INT4 (device)
    /// result: [cols] if rows==hidden, or [rows] if cols==hidden
    Eigen::VectorXf int4_matmul(const Eigen::VectorXf& x,
                                const void* w_int4_data,
                                std::size_t w_rows,
                                std::size_t w_cols,
                                bool x_on_device = false);
    
    /// Matrix multiplication: C = A @ B
    /// A: [m, k], B: [k, n], C: [m, n]
    void matmul(const float* A, const float* B, float* C,
                std::size_t m, std::size_t k, std::size_t n,
                bool A_on_device = false, bool B_on_device = false, bool C_on_device = false);
    
    /// Attention computation: softmax(Q @ K^T / sqrt(d)) @ V
    /// Q: [head_dim], K: [seq_len, head_dim], V: [seq_len, head_dim]
    /// Returns: [head_dim]
    Eigen::VectorXf attention(const Eigen::VectorXf& q,
                             const Eigen::MatrixXf& k,
                             const Eigen::MatrixXf& v,
                             std::size_t head_dim);
    
    /// Expert FFN forward: SiLU(gate) * up, then down
    /// x: [hidden], gate/up/down: INT4 weights
    Eigen::VectorXf expert_ffn(const Eigen::VectorXf& x,
                               const void* gate_data, std::size_t gate_rows, std::size_t gate_cols,
                               const void* up_data, std::size_t up_rows, std::size_t up_cols,
                               const void* down_data, std::size_t down_rows, std::size_t down_cols);
    
    /// Synchronize all GPU operations
    void synchronize();

private:
    std::shared_ptr<GpuMemoryManager> memory_;
    bool available_;
    void* stream_;  // HIP stream for async operations
    
    void initialize();
    void cleanup();
};

}  // namespace kimi




