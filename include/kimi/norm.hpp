#pragma once

#include "tensor.hpp"
#include "config.hpp"
#include <cmath>

namespace kimi {

/// RMSNorm (Root Mean Square Layer Normalization)
class RMSNorm {
public:
    RMSNorm(std::size_t hidden_size, double eps = 1e-6)
        : hidden_size_(hidden_size), eps_(eps) {
        weight_ = std::make_shared<Tensor2D<float>>(Eigen::VectorXf::Ones(hidden_size));
    }
    
    RMSNorm(const TensorPtr<float>& weight, double eps = 1e-6)
        : hidden_size_(weight ? static_cast<std::size_t>(weight->size()) : 0), eps_(eps), weight_(weight) {
    }
    
    /// Apply RMSNorm: x * weight / sqrt(mean(x^2) + eps)
    Eigen::VectorXf operator()(const Eigen::VectorXf& x) const {
        if (static_cast<std::size_t>(x.size()) != hidden_size_) {
            throw std::runtime_error("RMSNorm: size mismatch");
        }
        
        // Compute mean of squares
        double mean_sq = x.squaredNorm() / static_cast<double>(hidden_size_);
        double rms = std::sqrt(mean_sq + eps_);
        
        // Normalize and scale
        Eigen::VectorXf normalized = x / static_cast<float>(rms);
        
        if (weight_) {
            return normalized.cwiseProduct(weight_->col(0));
        }
        return normalized;
    }
    
    TensorPtr<float> weight() const { return weight_; }
    void set_weight(const TensorPtr<float>& w) { weight_ = w; }

private:
    std::size_t hidden_size_;
    double eps_;
    TensorPtr<float> weight_;
};

}  // namespace kimi


