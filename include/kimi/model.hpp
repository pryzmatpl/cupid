#pragma once

#include "config.hpp"
#include "attention.hpp"
#include "moe.hpp"
#include "memory.hpp"
#include "tensor.hpp"
#include "norm.hpp"
#include "kv_cache.hpp"
#include "quantization.hpp"
#include "gpu_compute.hpp"
#include <memory>
#include <vector>
#include <string>
#include <filesystem>
#include <Eigen/Dense>

namespace kimi {

/// Generation output
struct GenerationOutput {
    std::string text;
    std::vector<int> token_ids;
};

/// Decoder Layer
struct DecoderLayer {
    RMSNorm attn_norm, ffn_norm;
    MlaAttention attn;
    MoERouter router;
    std::shared_ptr<TieredMemory> memory;
    std::shared_ptr<GpuCompute> gpu_compute;
    
    DecoderLayer(const KimiConfig& config, std::shared_ptr<TieredMemory> mem,
                 std::shared_ptr<GpuCompute> gpu = nullptr);
    
    /// Forward pass
    Eigen::VectorXf forward(Eigen::VectorXf h, KVCache& kv);
};

/// Kimi-K2-Thinking Model
class KimiModel {
public:
    KimiModel();
    
    // Non-copyable, movable
    KimiModel(const KimiModel&) = delete;
    KimiModel& operator=(const KimiModel&) = delete;
    KimiModel(KimiModel&&) = default;
    KimiModel& operator=(KimiModel&&) = default;
    
    /// Load model from directory (reads 32 safetensors)
    void load(const std::filesystem::path& dir);
    
    /// Generate tokens
    GenerationOutput generate(const std::string& prompt,
                             int max_tokens,
                             int threads);
    
    /// Chat mode: generate with persistent KV cache
    GenerationOutput chat(const std::string& user_input,
                         KVCache& kv_cache,
                         int max_tokens = 512);
    
    /// Sample next token (top-p sampling) - public for testing
    int sample_top_p(const Eigen::VectorXf& logits, float top_p = 0.9f) const;

private:
    KimiConfig config_;
    std::shared_ptr<TieredMemory> memory_;
    
    Eigen::MatrixXf embed_;              // [vocab, hidden]
    std::vector<DecoderLayer> layers_;   // 61 layers
    RMSNorm final_norm_;
    Eigen::MatrixXf lm_head_;            // tied with embed
};

}  // namespace kimi


