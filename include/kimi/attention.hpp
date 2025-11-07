#pragma once

#include "tensor.hpp"
#include "config.hpp"
#include <memory>
#include <vector>

namespace kimi {

/// MLA (Multi-Linear Attention) - different from standard multi-head attention
/// Uses modern C++ safety: RAII, const correctness, smart pointers
class MlaAttention {
public:
    MlaAttention(const KimiConfig& config);
    
    // Non-copyable, movable
    MlaAttention(const MlaAttention&) = delete;
    MlaAttention& operator=(const MlaAttention&) = delete;
    MlaAttention(MlaAttention&&) = default;
    MlaAttention& operator=(MlaAttention&&) = default;
    
    /// Forward pass with position IDs
    /// Returns shared_ptr for automatic memory management
    TensorPtr<float> forward(const TensorPtr<float>& xs,
                            const std::vector<std::size_t>& position_ids) const;

private:
    // Projection layers (Q, K, V, O)
    std::unique_ptr<TensorPtr<float>> q_proj_weights_;
    std::unique_ptr<TensorPtr<float>> k_proj_weights_;
    std::unique_ptr<TensorPtr<float>> v_proj_weights_;
    std::unique_ptr<TensorPtr<float>> o_proj_weights_;
    
    std::size_t num_heads_;
    std::size_t head_dim_;
    double rope_theta_;
    std::size_t max_position_embeddings_;
    
    /// Apply RoPE (Rotary Position Embedding)
    TensorPtr<float> apply_rope(const TensorPtr<float>& tensor,
                               const std::vector<std::size_t>& position_ids) const;
    
    /// Compute attention scores: Q @ K^T / sqrt(head_dim)
    TensorPtr<float> compute_attention(const TensorPtr<float>& q,
                                     const TensorPtr<float>& k,
                                     const TensorPtr<float>& v) const;
};

}  // namespace kimi

