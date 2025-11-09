#include "kimi/model.hpp"
#include "kimi/tensor.hpp"
#include "kimi/quantization.hpp"
#include "kimi/moe.hpp"
#include "kimi/tokenizer.hpp"
#include "kimi/memory.hpp"
#include "kimi/gpu_memory.hpp"
#include "kimi/gpu_compute.hpp"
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
DecoderLayer::DecoderLayer(const KimiConfig& config, std::shared_ptr<TieredMemory> mem,
                           std::shared_ptr<GpuCompute> gpu)
    : attn_norm(config.hidden_size, config.rms_norm_eps)
    , ffn_norm(config.hidden_size, config.rms_norm_eps)
    , attn(config)
    , router(config.hidden_size, config.num_experts)
    , memory(mem)
    , gpu_compute(std::move(gpu)) {
}

Eigen::VectorXf DecoderLayer::forward(Eigen::VectorXf h, KVCache& kv) {
    // ---- Attention ----
    Eigen::VectorXf h_norm = attn_norm(h);
    Eigen::VectorXf attn_out = attn.forward(h_norm, kv);
    h = h + attn_out;
    
    // Attention-based prefetching: use attention weights to predict shard needs
    if (memory && gpu_compute && gpu_compute->is_available()) {
        Eigen::VectorXf attention_weights = attn.get_attention_weights(h_norm, kv);
        // Convert to shard attention weights (simplified: map to shard IDs)
        // In practice, would need to map token positions to shard IDs
        // For now, use router-based prefetching as fallback
    }
    
    // ---- MoE ----
    Eigen::VectorXf h_norm2 = ffn_norm(h);
    auto [indices, weights] = router.route(h_norm2);
    
    Eigen::VectorXf ffn_out = Eigen::VectorXf::Zero(h.size());
    
    // 1. Prefetch shards to GPU based on expert IDs (attention-informed)
    if (memory && gpu_compute && gpu_compute->is_available()) {
        auto* gpu_shard_mgr = memory->get_gpu_shard_manager();
        if (gpu_shard_mgr) {
            // Get attention weights for shard prediction
            Eigen::VectorXf attn_weights = attn.get_attention_weights(h_norm, kv);
            
            // Convert to shard attention weights (simplified: uniform for now)
            // In practice, would map token positions to shard IDs
            std::vector<float> shard_attention(62, 0.0f);
            std::unordered_set<std::size_t> shard_ids;
            for (int i = 0; i < 8; ++i) {
                std::size_t expert_id = static_cast<std::size_t>(indices[i]);
                std::size_t shard_id = expert_id / 6;  // experts_per_shard
                shard_ids.insert(shard_id);
                shard_attention[shard_id] += weights[i];  // Weight by expert weight
            }
            
            // Prefetch top shards to GPU
            gpu_shard_mgr->prefetch_by_attention(shard_attention);
        }
    }
    
    // 2. Load experts (will use GPU shard if available)
    std::array<const ExpertWeights*, 8> expert_ptrs;
    std::array<bool, 8> expert_on_gpu;
    for (int i = 0; i < 8; ++i) {
        expert_ptrs[i] = memory->load_expert(indices[i]);
        // Try to load to GPU cache if available
        if (gpu_compute && gpu_compute->is_available()) {
            expert_on_gpu[i] = memory->load_expert_to_gpu(indices[i]);
        } else {
            expert_on_gpu[i] = false;
        }
    }
    
    // 2. Parallel dispatch to 8 experts (CPU or GPU)
    std::mutex ffn_mutex;
    tbb::parallel_for(0, 8, [&](int i) {
        Eigen::VectorXf local;
        
        // Try GPU path if available and expert is on GPU
        if (gpu_compute && gpu_compute->is_available() && expert_on_gpu[i]) {
            const ExpertWeights* ew = expert_ptrs[i];
            if (ew && ew->gate && ew->up && ew->down) {
                // Use GPU compute for expert FFN
                local = gpu_compute->expert_ffn(
                    h_norm2,
                    ew->gate->data.data(), ew->gate->rows, ew->gate->cols,
                    ew->up->data.data(), ew->up->rows, ew->up->cols,
                    ew->down->data.data(), ew->down->rows, ew->down->cols
                );
            } else {
                local = Eigen::VectorXf::Zero(h_norm2.size());
            }
        } else {
            // CPU path (original)
            const ExpertWeights* ew = expert_ptrs[i];
            if (!ew || !ew->gate || !ew->up || !ew->down) {
                return;  // Skip if weights not loaded
            }
            ExpertFFN expert(ew->gate.get(), ew->down.get(), ew->up.get());
            local = expert(h_norm2);
        }
        
        std::lock_guard<std::mutex> lk(ffn_mutex);
        ffn_out += weights[i] * local;
    });
    
    // 3. Add residual
    h = h + ffn_out;
    
    // Router-based prefetching: get top-16 experts and prefetch their shards
    std::vector<int> top_experts = router.get_top_experts(h_norm2, 16);
    std::vector<std::size_t> expert_ids_for_prefetch;
    expert_ids_for_prefetch.reserve(16);
    for (int expert_id : top_experts) {
        expert_ids_for_prefetch.push_back(static_cast<std::size_t>(expert_id));
    }
    memory->prefetch_shards(expert_ids_for_prefetch);
    
    return h;
}

// KimiModel implementation
KimiModel::KimiModel() 
    : config_()
    , final_norm_(config_.hidden_size, config_.rms_norm_eps) {
    // Initialize with defaults
    // Calculate experts per shard: 384 experts / 62 shards ≈ 6.2, use 6-7 per shard
    std::size_t experts_per_shard = 6;  // Approximate distribution
    
    // Initialize GPU memory manager (if available)
    auto gpu_memory = std::make_shared<GpuMemoryManager>();
    std::shared_ptr<GpuCompute> gpu_compute = nullptr;
    if (gpu_memory->is_available()) {
        gpu_compute = std::make_shared<GpuCompute>(gpu_memory);
    }
    
    memory_ = std::make_shared<TieredMemory>(
        std::filesystem::path("models/Kimi-K2-Thinking"),
        experts_per_shard,
        32,  // Keep top 32 experts in RAM
        config_.hidden_size,
        config_.intermediate_size,
        gpu_memory
    );
    
    // Calculate attention + router weight sizes per layer
    // Attention: 4 * [7168, 7168] = ~820MB per layer
    // Router: [7168, 384] = ~11MB per layer
    std::uint64_t attn_size_per_layer = static_cast<std::uint64_t>(config_.hidden_size) * config_.hidden_size * sizeof(float) * 4;
    std::uint64_t router_size_per_layer = static_cast<std::uint64_t>(config_.hidden_size) * config_.num_experts * sizeof(float);
    std::uint64_t layer_weights_size = attn_size_per_layer + router_size_per_layer;
    std::uint64_t total_layer_weights = layer_weights_size * config_.num_hidden_layers;
    
    // Check memory limit BEFORE allocating layers
    if (memory_) {
        std::uint64_t current = memory_->get_current_memory_usage();
        std::uint64_t max_mem = memory_->get_max_memory();
        if (current + total_layer_weights > max_mem) {
            throw std::runtime_error("Cannot allocate layer weights: would exceed memory limit (" + 
                                    std::to_string(current) + " + " + std::to_string(total_layer_weights) + 
                                    " > " + std::to_string(max_mem) + ")");
        }
        memory_->track_external_allocation(total_layer_weights);
    }
    
    // Initialize layers with GPU compute
    layers_.reserve(config_.num_hidden_layers);
    for (std::size_t i = 0; i < config_.num_hidden_layers; ++i) {
        layers_.emplace_back(config_, memory_, gpu_compute);
    }
}

void KimiModel::load(const std::filesystem::path& dir) {
    // Update memory to use the provided directory
    std::size_t experts_per_shard = 6;
    
    // Initialize GPU memory manager (if available)
    auto gpu_memory = std::make_shared<GpuMemoryManager>();
    std::shared_ptr<GpuCompute> gpu_compute = nullptr;
    if (gpu_memory->is_available()) {
        gpu_compute = std::make_shared<GpuCompute>(gpu_memory);
    }
    
    memory_ = std::make_shared<TieredMemory>(dir, experts_per_shard, 32, config_.hidden_size, config_.intermediate_size, gpu_memory);
    
    // Calculate attention + router weight sizes per layer
    std::uint64_t attn_size_per_layer = static_cast<std::uint64_t>(config_.hidden_size) * config_.hidden_size * sizeof(float) * 4;
    std::uint64_t router_size_per_layer = static_cast<std::uint64_t>(config_.hidden_size) * config_.num_experts * sizeof(float);
    std::uint64_t layer_weights_size = attn_size_per_layer + router_size_per_layer;
    std::uint64_t total_layer_weights = layer_weights_size * config_.num_hidden_layers;
    
    // Check memory limit BEFORE allocating layers
    if (memory_) {
        std::uint64_t current = memory_->get_current_memory_usage();
        std::uint64_t max_mem = memory_->get_max_memory();
        if (current + total_layer_weights > max_mem) {
            throw std::runtime_error("Cannot allocate layer weights: would exceed memory limit");
        }
        memory_->track_external_allocation(total_layer_weights);
    }
    
    // Reinitialize layers with GPU compute
    layers_.clear();
    layers_.reserve(config_.num_hidden_layers);
    for (std::size_t i = 0; i < config_.num_hidden_layers; ++i) {
        layers_.emplace_back(config_, memory_, gpu_compute);
    }
    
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
        if (config_json.contains("n_routed_experts")) {
            config_.num_experts = config_json["n_routed_experts"];
        } else if (config_json.contains("num_experts")) {
            config_.num_experts = config_json["num_experts"];
        }
        if (config_json.contains("num_experts_per_tok")) {
            config_.num_experts_per_tok = config_json["num_experts_per_tok"];
        }
        if (config_json.contains("moe_intermediate_size")) {
            config_.intermediate_size = config_json["moe_intermediate_size"];
        }
        if (config_json.contains("rms_norm_eps")) {
            config_.rms_norm_eps = config_json["rms_norm_eps"];
        }
        if (config_json.contains("rope_theta")) {
            config_.rope_theta = config_json["rope_theta"];
        }
    }
    
    // Initialize embeddings [vocab, hidden]
    // CRITICAL: This is ~4.5GB (160K * 7168 * 4 bytes) - must be tracked!
    std::uint64_t embed_size = static_cast<std::uint64_t>(config_.vocab_size) * config_.hidden_size * sizeof(float);
    
    // Check memory limit BEFORE allocating
    if (memory_) {
        std::uint64_t current = memory_->get_current_memory_usage();
        std::uint64_t max_mem = memory_->get_max_memory();
        if (current + embed_size > max_mem) {
            throw std::runtime_error("Cannot allocate embeddings: would exceed memory limit (" + 
                                    std::to_string(current) + " + " + std::to_string(embed_size) + 
                                    " > " + std::to_string(max_mem) + ")");
        }
    }
    
    embed_ = Eigen::MatrixXf::Zero(config_.vocab_size, config_.hidden_size);
    lm_head_ = embed_;  // Tied weights (shared, not duplicated)
    
    // Track embedding memory
    if (memory_) {
        memory_->track_external_allocation(embed_size);
    }
    
    // Initialize layers
    layers_.reserve(config_.num_hidden_layers);
    for (std::size_t i = 0; i < config_.num_hidden_layers; ++i) {
        layers_.emplace_back(config_, memory_);
    }
    
    // Final norm (already initialized in constructor, just update if needed)
    final_norm_ = RMSNorm(config_.hidden_size, config_.rms_norm_eps);
    
    // TODO: Load actual weights from safetensors files
    // For now, weights are zero-initialized
}

int KimiModel::sample_top_p(const Eigen::VectorXf& logits, float top_p) const {
    // Top-p (nucleus) sampling
    std::vector<std::pair<float, int>> candidates;
    candidates.reserve(static_cast<std::size_t>(logits.size()));
    
    for (Eigen::Index i = 0; i < logits.size(); ++i) {
        candidates.emplace_back(logits(i), static_cast<int>(i));
    }
    
    // Sort by probability
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // Cumulative probability
    float cumsum = 0.0f;
    float threshold = std::exp(candidates[0].first);  // Softmax first value
    std::size_t cutoff = 0;
    
    for (std::size_t i = 0; i < candidates.size(); ++i) {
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
    for (std::size_t i = 0; i < cutoff; ++i) {
        cum += std::exp(candidates[i].first);
        if (sample <= cum) {
            return candidates[i].second;
        }
    }
    
    return candidates[0].second;
}

GenerationOutput KimiModel::generate(const std::string& prompt, int max_tokens, int /*threads*/) {
    // Tokenize
    kimi::Tokenizer tokenizer;
    std::vector<int> input_ids = tokenizer.encode(prompt);
    
    // Embed first token
    int first_token = input_ids[0];
    Eigen::VectorXf h = embed_.row(first_token).cast<float>();
    
    // Initialize KV cache
    // CRITICAL: Must be reasonable size and tracked!
    // 32K tokens = 32K * 7168 * 4 bytes * 2 (K+V) = ~1.8GB
    const std::size_t kv_capacity = 32 * 1024;  // 32K tokens (reasonable)
    std::uint64_t kv_size = static_cast<std::uint64_t>(kv_capacity) * config_.hidden_size * sizeof(float) * 2;  // K + V
    
    // Check memory limit BEFORE allocating KV cache
    if (memory_) {
        std::uint64_t current = memory_->get_current_memory_usage();
        std::uint64_t max_mem = memory_->get_max_memory();
        if (current + kv_size > max_mem) {
            throw std::runtime_error("Cannot allocate KV cache: would exceed memory limit");
        }
        memory_->track_external_allocation(kv_size);
    }
    
    KVCache kv(kv_capacity);
    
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
        
        // Stop on EOS
        if (next_id == tokenizer.eos_id() || next_id >= static_cast<int>(config_.vocab_size)) {
            break;
        }
        
        // Feed back as next input
        h = embed_.row(next_id).cast<float>();
    }
    
    // Decode
    std::string text = tokenizer.decode(output_ids);
    
    return {text, output_ids};
}

GenerationOutput KimiModel::chat(const std::string& user_input, KVCache& kv_cache, int max_tokens) {
    // Format as chat prompt (simple format: "User: {input}\nAssistant: ")
    std::string prompt = "User: " + user_input + "\nAssistant: ";
    
    // Tokenize
    kimi::Tokenizer tokenizer;
    std::vector<int> input_ids = tokenizer.encode(prompt);
    
    // Process input tokens (prefill) - continue from existing KV cache
    if (input_ids.empty()) {
        return {"", {}};
    }
    
    // Start with first token
    Eigen::VectorXf h = embed_.row(input_ids[0]).cast<float>();
    
    // Process remaining input tokens through layers
    for (std::size_t i = 1; i < input_ids.size(); ++i) {
        // Forward through layers
        for (auto& layer : layers_) {
            h = layer.forward(h, kv_cache);
        }
    }
    
    std::vector<int> output_ids;
    output_ids.reserve(max_tokens);
    
    // Generation loop
    for (int step = 0; step < max_tokens; ++step) {
        // Forward through all layers
        for (auto& layer : layers_) {
            h = layer.forward(h, kv_cache);
        }
        
        // Final RMSNorm
        Eigen::VectorXf logits = final_norm_(h);
        
        // LM head
        logits = lm_head_.transpose() * logits;
        
        // Sample next token
        int next_id = sample_top_p(logits, 0.9f);
        output_ids.push_back(next_id);
        
        // Stop on EOS or newline (simple stop condition)
        if (next_id == tokenizer.eos_id() || 
            next_id >= static_cast<int>(config_.vocab_size) ||
            (step > 0 && next_id == static_cast<int>('\n'))) {
            break;
        }
        
        // Feed back as next input
        h = embed_.row(next_id).cast<float>();
    }
    
    // Decode
    std::string text = tokenizer.decode(output_ids);
    
    return {text, output_ids};
}

}  // namespace kimi
