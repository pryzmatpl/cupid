#pragma once

#include "tensor.hpp"
#include "config.hpp"
#include "memory.hpp"
#include "quantization.hpp"
#include <memory>
#include <vector>
#include <array>
#include <cstdint>
#include <Eigen/Dense>

namespace kimi {

/// SiLU activation
inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

/// Expert FFN with Int4Weight support
class ExpertFFN {
public:
    ExpertFFN(const Int4Weight* w1, const Int4Weight* w2, const Int4Weight* w3)
        : w1_(w1), w2_(w2), w3_(w3) {}
    
    /// Forward pass: SiLU(gate) * up, then down
    Eigen::VectorXf operator()(const Eigen::VectorXf& x) const {
        // Dequant on-the-fly
        Eigen::VectorXf gate = Int4Weight::dequant_matmul(x, w1_);
        Eigen::VectorXf up = Int4Weight::dequant_matmul(x, w3_);
        
        // SiLU(gate) * up
        gate = gate.unaryExpr([](float v) { return silu(v); });
        Eigen::VectorXf act = gate.cwiseProduct(up);
        
        // Down projection
        return Int4Weight::dequant_matmul(act, w2_);
    }

private:
    const Int4Weight* w1_;  // gate proj [hidden, intermediate]
    const Int4Weight* w2_;  // down proj [intermediate, hidden]
    const Int4Weight* w3_;  // up proj   [hidden, intermediate]
};

/// MoE Router (top-8 expert selection with temperature)
class MoERouter {
public:
    MoERouter(std::size_t hidden_size, std::size_t num_experts);
    
    // Non-copyable, movable
    MoERouter(const MoERouter&) = delete;
    MoERouter& operator=(const MoERouter&) = delete;
    MoERouter(MoERouter&&) = default;
    MoERouter& operator=(MoERouter&&) = default;
    
    /// Route to top-8 experts, returns (expert_indices, softmax_weights)
    std::pair<std::array<int, 8>, std::array<float, 8>>
    route(const Eigen::VectorXf& hidden) const;
    
    /// Get top-N experts for prefetching (returns expert indices only)
    std::vector<int> get_top_experts(const Eigen::VectorXf& hidden, std::size_t top_k) const;

private:
    Eigen::MatrixXf gate_weight_;  // [hidden, 384]
    float temperature_ = 1.0f;
};

}  // namespace kimi


