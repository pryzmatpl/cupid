#pragma once

#include "tensor.hpp"
#include "config.hpp"
#include "memory.hpp"
#include <memory>
#include <vector>
#include <cstdint>

namespace kimi {

/// SwiGLU activation (used in Kimi)
/// Const-correct, no side effects
inline TensorPtr<float> swiglu(const TensorPtr<float>& x) {
    // Split into gate and up
    std::size_t cols = x->cols();
    std::size_t rows = x->rows();
    
    auto gate = std::make_shared<Tensor2D<float>>(
        x->block(0, 0, rows, cols / 2)
    );
    auto up = std::make_shared<Tensor2D<float>>(
        x->block(0, cols / 2, rows, cols / 2)
    );
    
    // SiLU(gate) * up
    auto silu_gate = std::make_shared<Tensor2D<float>>(*gate);
    *silu_gate = gate->unaryExpr([](float x) {
        return x / (1.0f + std::exp(-x));  // SiLU
    });
    
    auto result = std::make_shared<Tensor2D<float>>(
        silu_gate->cwiseProduct(*up)
    );
    
    return result;
}

/// MoE Expert Feed-Forward
class ExpertFfn {
public:
    ExpertFfn(std::size_t hidden_size, std::size_t intermediate_size);
    
    // Non-copyable, movable
    ExpertFfn(const ExpertFfn&) = delete;
    ExpertFfn& operator=(const ExpertFfn&) = delete;
    ExpertFfn(ExpertFfn&&) = default;
    ExpertFfn& operator=(ExpertFfn&&) = default;
    
    /// Forward pass
    TensorPtr<float> forward(const TensorPtr<float>& xs) const;

private:
    std::unique_ptr<TensorPtr<float>> gate_proj_weights_;
    std::unique_ptr<TensorPtr<float>> up_proj_weights_;
    std::unique_ptr<TensorPtr<float>> down_proj_weights_;
};

/// MoE Router (top-k expert selection with temperature)
class MoERouter {
public:
    MoERouter(std::size_t hidden_size,
              std::size_t num_experts,
              std::size_t num_experts_per_tok);
    
    // Non-copyable, movable
    MoERouter(const MoERouter&) = delete;
    MoERouter& operator=(const MoERouter&) = delete;
    MoERouter(MoERouter&&) = default;
    MoERouter& operator=(MoERouter&&) = default;
    
    /// Route to experts, returns (expert_ids, expert_weights)
    std::pair<std::vector<std::size_t>, std::vector<float>>
    route(const TensorPtr<float>& xs) const;

private:
    std::unique_ptr<TensorPtr<float>> gate_weights_;
    std::size_t num_experts_;
    std::size_t num_experts_per_tok_;
    double temperature_ = 1.0;  // Per Moonshot spec
};

}  // namespace kimi

