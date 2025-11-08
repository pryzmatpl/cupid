#include "kimi/model.hpp"
#include "kimi/tensor.hpp"
#include "kimi/quantization.hpp"
#include "kimi/moe.hpp"
#include <algorithm>
#include <stdexcept>
#include <random>
#include <unordered_map>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <mutex>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace kimi {

// DecoderLayer implementation
DecoderLayer::DecoderLayer(const KimiConfig& config, std::shared_ptr<TieredMemory> mem)
    : attn_norm(config.hidden_size, config.rms_norm_eps)
    , ffn_norm(config.hidden_size, config.rms_norm_eps)
    , attn(config)
    , router(config.hidden_size, config.num_experts)
    , memory(mem) {
}

Eigen::VectorXf DecoderLayer::forward(Eigen::VectorXf h, KVCache& kv) {
    // ---- Attention ----
    Eigen::VectorXf h_norm = attn_norm(h);
    Eigen::VectorXf attn_out = attn.forward(h_norm, kv);
    h = h + attn_out;
    
    // ---- MoE ----
    Eigen::VectorXf h_norm2 = ffn_norm(h);
    auto [indices, weights] = router.route(h_norm2);
    
    Eigen::VectorXf ffn_out = Eigen::VectorXf::Zero(h.size());
    
    // 1. Ensure experts are in L1 (may trigger page-in)
    // For now, create placeholder experts (would load from TieredMemory in production)
    static thread_local std::unordered_map<int, std::unique_ptr<Int4Weight>> expert_cache;
    std::array<const Int4Weight*, 8> expert_ptrs;
    for (int i = 0; i < 8; ++i) {
        int expert_id = indices[i];
        if (expert_cache.find(expert_id) == expert_cache.end()) {
            // Create placeholder (would load from memory_->load_expert() in production)
            // Each expert has 3 matrices: gate [hidden, intermediate], up [hidden, intermediate], down [intermediate, hidden]
            expert_cache[expert_id] = std::make_unique<Int4Weight>(7168, 2048);
        }
        expert_ptrs[i] = expert_cache[expert_id].get();
    }
    
    // 2. Parallel dispatch to 8 experts
    std::mutex ffn_mutex;
    tbb::parallel_for(0, 8, [&](int i) {
        // Each expert needs 3 weight matrices (gate, up, down)
        // For now, reuse same pointer (would have separate w1, w2, w3 in production)
        ExpertFFN expert(expert_ptrs[i], expert_ptrs[i], expert_ptrs[i]);
        Eigen::VectorXf local = expert(h_norm2);
        
        std::lock_guard<std::mutex> lk(ffn_mutex);
        ffn_out += weights[i] * local;
    });
    
    // 3. Add residual
    h = h + ffn_out;
    
    // Prefetch next possible experts (speculative top-16)
    std::vector<std::size_t> next_experts;
    next_experts.reserve(16);
    for (int i = 0; i < 8; ++i) {
        next_experts.push_back(indices[i]);
    }
    memory->prefetch_experts(next_experts);
    
    return h;
}

// KimiModel implementation
KimiModel::KimiModel() : config_() {
    // Initialize with defaults
    std::size_t experts_per_shard = 12;  // 384 experts / 32 shards
    memory_ = std::make_shared<TieredMemory>(
        std::filesystem::path("."),
        experts_per_shard,
        32  // Keep top 32 experts in RAM
    );
}

void KimiModel::load(const std::filesystem::path& dir) {
    // Load config.json
    std::filesystem::path config_path = dir / "config.json";
    if (std::filesystem::exists(config_path)) {
        std::ifstream ifs(config_path);
        nlohmann::json config_json;
        ifs >> config_json;
        
        // Parse config (simplified)
        if (config_json.contains("vocab_size")) {
            config_.vocab_size = config_json["vocab_size"];
        }
        if (config_json.contains("hidden_size")) {
            config_.hidden_size = config_json["hidden_size"];
        }
        if (config_json.contains("num_hidden_layers")) {
            config_.num_hidden_layers = config_json["num_hidden_layers"];
        }
        if (config_json.contains("num_attention_heads")) {
            config_.num_attention_heads = config_json["num_attention_heads"];
        }
        if (config_json.contains("num_experts")) {
            config_.num_experts = config_json["num_experts"];
        }
    }
    
    // Initialize embeddings [vocab, hidden]
    embed_ = Eigen::MatrixXf::Zero(config_.vocab_size, config_.hidden_size);
    lm_head_ = embed_;  // Tied weights
    
    // Initialize layers
    layers_.reserve(config_.num_hidden_layers);
    for (std::size_t i = 0; i < config_.num_hidden_layers; ++i) {
        layers_.emplace_back(config_, memory_);
    }
    
    // Final norm
    final_norm_ = RMSNorm(config_.hidden_size, config_.rms_norm_eps);
    
    // TODO: Load actual weights from safetensors files
    // For now, weights are zero-initialized
}

int KimiModel::sample_top_p(const Eigen::VectorXf& logits, float top_p) const {
    // Top-p (nucleus) sampling
    std::vector<std::pair<float, int>> candidates;
    candidates.reserve(logits.size());
    
    for (int i = 0; i < logits.size(); ++i) {
        candidates.emplace_back(logits(i), i);
    }
    
    // Sort by probability
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // Cumulative probability
    float cumsum = 0.0f;
    float threshold = std::exp(candidates[0].first);  // Softmax first value
    int cutoff = 0;
    
    for (int i = 0; i < candidates.size(); ++i) {
        cumsum += std::exp(candidates[i].first);
        if (cumsum >= top_p * threshold) {
            cutoff = i + 1;
            break;
        }
    }
    
    if (cutoff == 0) cutoff = 1;
    
    // Sample from top-p candidates
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, cumsum);
    
    float sample = dis(gen);
    float cum = 0.0f;
    for (int i = 0; i < cutoff; ++i) {
        cum += std::exp(candidates[i].first);
        if (sample <= cum) {
            return candidates[i].second;
        }
    }
    
    return candidates[0].second;
}

GenerationOutput KimiModel::generate(const std::string& prompt, int max_tokens, int /*threads*/) {
    // Tokenize (simplified - would use proper tokenizer)
    std::vector<int> input_ids;
    // TODO: Implement proper tokenization
    // For now, use simple character-based encoding
    for (char c : prompt) {
        input_ids.push_back(static_cast<int>(c) % static_cast<int>(config_.vocab_size));
    }
    
    if (input_ids.empty()) {
        input_ids.push_back(1);  // Default token
    }
    
    // Embed first token
    int first_token = input_ids[0];
    Eigen::VectorXf h = embed_.row(first_token).cast<float>();
    
    // Initialize KV cache
    KVCache kv(256 * 1024);  // 256K context
    
    std::vector<int> output_ids;
    output_ids.reserve(max_tokens);
    
    // Process input tokens (prefill)
    for (std::size_t i = 1; i < input_ids.size(); ++i) {
        // Forward through layers
        for (auto& layer : layers_) {
            h = layer.forward(h, kv);
        }
    }
    
    // Generation loop
    for (int step = 0; step < max_tokens; ++step) {
        // Forward through all layers
        for (auto& layer : layers_) {
            h = layer.forward(h, kv);
        }
        
        // Final RMSNorm
        Eigen::VectorXf logits = final_norm_(h);
        
        // LM head
        logits = lm_head_.transpose() * logits;
        
        // Sample next token
        int next_id = sample_top_p(logits, 0.9f);
        output_ids.push_back(next_id);
        
        // Stop on EOS (token 0 or special token)
        if (next_id == 0 || next_id >= static_cast<int>(config_.vocab_size)) {
            break;
        }
        
        // Feed back as next input
        h = embed_.row(next_id).cast<float>();
    }
    
    // Decode (simplified - would use proper tokenizer)
    std::string text;
    for (int id : output_ids) {
        if (id > 0 && id < 128) {
            text += static_cast<char>(id);
        }
    }
    
    return {text, output_ids};
}

}  // namespace kimi
