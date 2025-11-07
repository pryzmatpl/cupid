#include "kimi/moe.hpp"
#include <algorithm>
#include <cmath>
#include <queue>

namespace kimi {

// ExpertFfn implementation
ExpertFfn::ExpertFfn(std::size_t hidden_size, std::size_t intermediate_size) {
    gate_proj_weights_ = std::make_unique<TensorPtr<float>>(zeros<float>(hidden_size, intermediate_size));
    up_proj_weights_ = std::make_unique<TensorPtr<float>>(zeros<float>(hidden_size, intermediate_size));
    down_proj_weights_ = std::make_unique<TensorPtr<float>>(zeros<float>(intermediate_size, hidden_size));
}

TensorPtr<float> ExpertFfn::forward(const TensorPtr<float>& xs) const {
    // Gate projection
    auto gate = std::make_shared<Tensor2D<float>>((*xs) * (**gate_proj_weights_));
    
    // Up projection
    auto up = std::make_shared<Tensor2D<float>>((*xs) * (**up_proj_weights_));
    
    // Concatenate for SwiGLU
    auto combined = std::make_shared<Tensor2D<float>>(gate->rows(), gate->cols() * 2);
    combined->block(0, 0, gate->rows(), gate->cols()) = *gate;
    combined->block(0, gate->cols(), up->rows(), up->cols()) = *up;
    
    // Apply SwiGLU
    auto activated = swiglu(combined);
    
    // Down projection
    auto output = std::make_shared<Tensor2D<float>>((*activated) * (**down_proj_weights_));
    
    return output;
}

// MoERouter implementation
MoERouter::MoERouter(std::size_t hidden_size,
                     std::size_t num_experts,
                     std::size_t num_experts_per_tok)
    : num_experts_(num_experts)
    , num_experts_per_tok_(num_experts_per_tok) {
    gate_weights_ = std::make_unique<TensorPtr<float>>(zeros<float>(hidden_size, num_experts));
}

std::pair<std::vector<std::size_t>, std::vector<float>>
MoERouter::route(const TensorPtr<float>& xs) const {
    // Compute router logits
    auto logits = std::make_shared<Tensor2D<float>>((*xs) * (**gate_weights_));
    
    // Apply temperature
    *logits /= static_cast<float>(temperature_);
    
    // Top-k selection per token
    std::vector<std::size_t> expert_ids;
    std::vector<float> expert_weights;
    
    // For each token in the sequence
    for (std::size_t i = 0; i < logits->rows(); ++i) {
        // Get logits for this token
        std::vector<std::pair<float, std::size_t>> scores;
        for (std::size_t j = 0; j < logits->cols(); ++j) {
            scores.emplace_back((*logits)(i, j), j);
        }
        
        // Sort by score (descending)
        std::partial_sort(
            scores.begin(),
            scores.begin() + num_experts_per_tok_,
            scores.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; }
        );
        
        // Extract top-k
        for (std::size_t k = 0; k < num_experts_per_tok_; ++k) {
            expert_ids.push_back(scores[k].second);
            expert_weights.push_back(scores[k].first);
        }
    }
    
    return {expert_ids, expert_weights};
}

}  // namespace kimi

