#pragma once

#include "tensor.hpp"
#include "config.hpp"
#include "kv_cache.hpp"
#include <memory>
#include <vector>
#include <Eigen/Dense>

namespace kimi {

/// MLA (Multi-Linear Attention) - 4 linear projections fused
class MlaAttention {
public:
    MlaAttention(const KimiConfig& config);
    
    // Non-copyable, movable
    MlaAttention(const MlaAttention&) = delete;
    MlaAttention& operator=(const MlaAttention&) = delete;
    MlaAttention(MlaAttention&&) = default;
    MlaAttention& operator=(MlaAttention&&) = default;
    
    /// Forward pass with KV cache
    Eigen::VectorXf forward(const Eigen::VectorXf& x, KVCache& kv) const;
    
    /// Apply RoPE (Rotary Position Embedding) - public for testing
    Eigen::VectorXf apply_rope(const Eigen::VectorXf& tensor, std::size_t pos) const;
    
    /// Compute causal attention: softmax(Q @ K^T / sqrt(d)) @ V - public for testing
    Eigen::VectorXf compute_attention(const Eigen::VectorXf& q,
                                     const Eigen::VectorXf& k,
                                     const Eigen::VectorXf& v,
                                     KVCache& kv) const;
    
    /// Get attention weights for current token (optional, for attention-informed prefetching)
    /// Returns attention distribution over previous tokens [seq_len]
    Eigen::VectorXf get_attention_weights(const Eigen::VectorXf& q, KVCache& kv) const;

private:
    Eigen::MatrixXf wq_, wk_, wv_, wo_;  // All [7168, 7168]
    std::size_t num_heads_;
    std::size_t head_dim_;
    double rope_theta_;
};

}  // namespace kimi


