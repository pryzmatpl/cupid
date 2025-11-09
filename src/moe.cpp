#include "kimi/moe.hpp"
#include "kimi/config.hpp"
#include "kimi/memory.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <mutex>

namespace kimi {

MoERouter::MoERouter(std::size_t hidden_size, std::size_t num_experts)
    : gate_weight_(Eigen::MatrixXf::Zero(hidden_size, num_experts))
    , temperature_(1.0f) {
    // Router weight: [hidden, num_experts] = 7168 * 384 * 4 bytes = ~11MB per layer
    // 61 layers = ~671MB total
    // NOTE: Currently zero-initialized, should be loaded from shards
    // Not tracked in memory system (would require memory manager parameter)
}

std::pair<std::array<int, 8>, std::array<float, 8>>
MoERouter::route(const Eigen::VectorXf& hidden) const {
    // Gate projection: hidden @ gate_weight → [384] logits
    Eigen::VectorXf logits = gate_weight_.transpose() * hidden;
    
    // Apply temperature
    logits /= temperature_;
    
    // Top-8 selection
    std::vector<std::pair<float, int>> scores;
    scores.reserve(logits.size());
    for (int i = 0; i < logits.size(); ++i) {
        scores.emplace_back(logits(i), i);
    }
    
    // Partial sort for top-8
    std::partial_sort(
        scores.begin(),
        scores.begin() + 8,
        scores.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );
    
    // Extract top-8 and compute softmax
    std::array<int, 8> indices;
    std::array<float, 8> weights;
    
    float max_logit = scores[0].first;
    float sum_exp = 0.0f;
    for (int i = 0; i < 8; ++i) {
        indices[i] = scores[i].second;
        weights[i] = std::exp(scores[i].first - max_logit);
        sum_exp += weights[i];
    }
    
    // Normalize
    for (int i = 0; i < 8; ++i) {
        weights[i] /= sum_exp;
    }
    
    return {indices, weights};
}

std::vector<int> MoERouter::get_top_experts(const Eigen::VectorXf& hidden, std::size_t top_k) const {
    // Gate projection: hidden @ gate_weight → [384] logits
    Eigen::VectorXf logits = gate_weight_.transpose() * hidden;
    
    // Apply temperature
    logits /= temperature_;
    
    // Top-K selection
    std::vector<std::pair<float, int>> scores;
    scores.reserve(logits.size());
    for (int i = 0; i < logits.size(); ++i) {
        scores.emplace_back(logits(i), i);
    }
    
    // Partial sort for top-K
    std::size_t actual_k = std::min(top_k, static_cast<std::size_t>(logits.size()));
    std::partial_sort(
        scores.begin(),
        scores.begin() + actual_k,
        scores.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );
    
    // Extract top-K indices
    std::vector<int> indices;
    indices.reserve(actual_k);
    for (std::size_t i = 0; i < actual_k; ++i) {
        indices.push_back(scores[i].second);
    }
    
    return indices;
}

}  // namespace kimi
