#pragma once

#include "config.hpp"
#include "attention.hpp"
#include "moe.hpp"
#include "memory.hpp"
#include "tensor.hpp"
#include <memory>
#include <vector>

namespace kimi {

/// Kimi Decoder Layer
class KimiDecoderLayer {
public:
    KimiDecoderLayer(const KimiConfig& config,
                    std::shared_ptr<TieredMemory> memory);
    
    // Non-copyable, movable
    KimiDecoderLayer(const KimiDecoderLayer&) = delete;
    KimiDecoderLayer& operator=(const KimiDecoderLayer&) = delete;
    KimiDecoderLayer(KimiDecoderLayer&&) = default;
    KimiDecoderLayer& operator=(KimiDecoderLayer&&) = default;
    
    /// Forward pass
    TensorPtr<float> forward(const TensorPtr<float>& xs,
                            const std::vector<std::size_t>& position_ids) const;

private:
    std::unique_ptr<MlaAttention> self_attn_;
    std::unique_ptr<MoERouter> mlp_router_;
    std::shared_ptr<TieredMemory> memory_;
    
    // Layer norms (simplified - would use proper RMSNorm)
    std::unique_ptr<TensorPtr<float>> input_layernorm_weights_;
    std::unique_ptr<TensorPtr<float>> post_attention_layernorm_weights_;
};

/// Kimi-K2-Thinking Model
class KimiModel {
public:
    KimiModel(const KimiConfig& config,
             std::shared_ptr<TieredMemory> memory);
    
    // Non-copyable, movable
    KimiModel(const KimiModel&) = delete;
    KimiModel& operator=(const KimiModel&) = delete;
    KimiModel(KimiModel&&) = default;
    KimiModel& operator=(KimiModel&&) = default;
    
    /// Forward pass
    TensorPtr<float> forward(const TensorPtr<float>& input_ids,
                           const std::vector<std::size_t>& position_ids) const;

private:
    KimiConfig config_;
    std::shared_ptr<TieredMemory> memory_;
    
    // Embedding layer
    std::unique_ptr<TensorPtr<float>> embed_tokens_weights_;
    
    // Decoder layers
    std::vector<std::unique_ptr<KimiDecoderLayer>> layers_;
    
    // Final norm and LM head
    std::unique_ptr<TensorPtr<float>> norm_weights_;
    std::unique_ptr<TensorPtr<float>> lm_head_weights_;
};

}  // namespace kimi

