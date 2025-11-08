#include "kimi/attention.hpp"
#include "kimi/config.hpp"
#include <cmath>
#include <algorithm>
#include <Eigen/Dense>

namespace kimi {

Eigen::VectorXf MlaAttention::apply_rope(const Eigen::VectorXf& tensor, std::size_t pos) const {
    // RoPE: apply rotary position embedding
    // Split tensor into pairs and rotate each pair
    std::size_t dim = tensor.size();
    std::size_t num_pairs = dim / 2;
    
    Eigen::VectorXf result = tensor;
    
    for (std::size_t i = 0; i < num_pairs; ++i) {
        double freq = 1.0 / std::pow(rope_theta_, static_cast<double>(2 * i) / static_cast<double>(dim));
        double angle = static_cast<double>(pos) * freq;
        
        double cos_val = std::cos(angle);
        double sin_val = std::sin(angle);
        
        float x0 = result(2 * i);
        float x1 = result(2 * i + 1);
        
        result(2 * i) = static_cast<float>(cos_val * x0 - sin_val * x1);
        result(2 * i + 1) = static_cast<float>(sin_val * x0 + cos_val * x1);
    }
    
    return result;
}

}  // namespace kimi

