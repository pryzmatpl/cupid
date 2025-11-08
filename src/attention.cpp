#include "kimi/attention.hpp"
#include "kimi/config.hpp"
#include <cmath>
#include <algorithm>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>

namespace kimi {

MlaAttention::MlaAttention(const KimiConfig& config)
    : num_heads_(config.num_attention_heads)
    , head_dim_(config.hidden_size / config.num_attention_heads)
    , rope_theta_(config.rope_theta) {
    
    // Initialize projection weights [7168, 7168]
    wq_ = Eigen::MatrixXf::Zero(config.hidden_size, config.hidden_size);
    wk_ = Eigen::MatrixXf::Zero(config.hidden_size, config.hidden_size);
    wv_ = Eigen::MatrixXf::Zero(config.hidden_size, config.hidden_size);
    wo_ = Eigen::MatrixXf::Zero(config.hidden_size, config.hidden_size);
}

Eigen::VectorXf MlaAttention::apply_rope(const Eigen::VectorXf& tensor, std::size_t pos) const {
    // Simplified RoPE - in production would apply proper rotary embeddings
    // For now, return as-is (would need position-dependent rotation)
    return tensor;
}

Eigen::VectorXf MlaAttention::compute_attention(const Eigen::VectorXf& q,
                                                const Eigen::VectorXf& k,
                                                const Eigen::VectorXf& v,
                                                KVCache& kv) const {
    // Get cached K, V
    std::size_t cache_size = kv.size();
    if (cache_size == 0) {
        // First token - no cache yet, return zero
        return Eigen::VectorXf::Zero(q.size());
    }
    
    auto [k_cache, v_cache] = kv.get_range(0, cache_size);
    
    // Compute attention scores: q @ k_cache^T / sqrt(head_dim)
    double scale = 1.0 / std::sqrt(static_cast<double>(head_dim_));
    
    // q is [hidden], k_cache is [seq_len, hidden]
    // scores = q^T @ k_cache^T = [seq_len]
    Eigen::VectorXf scores = (*k_cache) * q;
    scores *= static_cast<float>(scale);
    
    // Causal mask: only attend to previous tokens (already in cache order)
    // Apply softmax
    float max_score = scores.maxCoeff();
    scores = (scores.array() - max_score).exp();
    float sum = scores.sum();
    if (sum > 0.0f) {
        scores /= sum;
    }
    
    // Weighted sum: scores^T @ v_cache = [hidden]
    Eigen::VectorXf out = scores.transpose() * (*v_cache);
    
    return out;
}

Eigen::VectorXf MlaAttention::forward(const Eigen::VectorXf& x, KVCache& kv) const {
    // 1. Project Q, K, V
    Eigen::VectorXf q = wq_ * x;
    Eigen::VectorXf k = wk_ * x;
    Eigen::VectorXf v = wv_ * x;
    
    // 2. Apply RoPE
    std::size_t pos = kv.size();
    q = apply_rope(q, pos);
    k = apply_rope(k, pos);
    
    // 3. Compute attention (causal)
    Eigen::VectorXf attn_out = compute_attention(q, k, v, kv);
    
    // 4. Append to KV cache
    kv.append(k, v);
    
    // 5. Output projection
    Eigen::VectorXf out = wo_ * attn_out;
    
    return out;
}

}  // namespace kimi
