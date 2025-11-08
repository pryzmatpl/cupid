#pragma once

#include <Eigen/Dense>
#include <Eigen/Core>
#include <memory>
#include <vector>
#include <cstdint>
#include <type_traits>

namespace kimi {

/// Tensor type alias using Eigen for efficient computation
/// Using Eigen::Matrix for 2D tensors, Eigen::Tensor for higher dimensions
template<typename T = float>
using Tensor2D = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Tensor3D removed - using 2D matrices for now
// Eigen::Tensor requires unsupported module, using Matrix instead
// template<typename T = float>
// using Tensor3D = Eigen::Tensor<T, 3, Eigen::RowMajor>;

/// Smart pointer wrapper for tensor safety (RAII)
template<typename T = float>
using TensorPtr = std::shared_ptr<Tensor2D<T>>;

/// Create a tensor with automatic memory management
template<typename T = float>
inline TensorPtr<T> make_tensor(std::size_t rows, std::size_t cols) {
    return std::make_shared<Tensor2D<T>>(rows, cols);
}

/// Zero-initialized tensor
template<typename T = float>
inline TensorPtr<T> zeros(std::size_t rows, std::size_t cols) {
    auto tensor = make_tensor<T>(rows, cols);
    tensor->setZero();
    return tensor;
}

/// Random initialization (for testing)
template<typename T = float>
inline TensorPtr<T> randn(std::size_t rows, std::size_t cols) {
    auto tensor = make_tensor<T>(rows, cols);
    tensor->setRandom();
    return tensor;
}

}  // namespace kimi

