#pragma once

#include <cstdint>
#include <cstddef>

namespace kimi {

/// Kimi-K2-Thinking model configuration
/// All values match the Rust implementation for consistency
struct KimiConfig {
    std::size_t vocab_size = 160'000;
    std::size_t hidden_size = 7168;
    std::size_t num_hidden_layers = 61;
    std::size_t num_attention_heads = 64;
    std::size_t num_key_value_heads = 64;  // For MLA
    std::size_t intermediate_size = 2048;    // Per-expert
    std::size_t num_experts = 384;
    std::size_t num_experts_per_tok = 8;
    std::size_t max_position_embeddings = 262'144;  // 256K context
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    bool use_mla = true;  // Use multi-linear attention
    
    // Default constructor provides all defaults
    KimiConfig() = default;
};

}  // namespace kimi


