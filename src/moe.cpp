#include "kimi/moe.hpp"
#include "kimi/config.hpp"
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

}  // namespace kimi
