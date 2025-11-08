#pragma once

#include <cstdint>
#include <cstddef>
#include <span>
#include <vector>
#include <Eigen/Dense>
#include "tensor.hpp"

namespace kimi {

/// 4-bit integer weight (packed 8 weights per uint8_t)
/// Aligned for SIMD operations
struct Int4Weight {
    std::vector<std::uint8_t> data;
    std::size_t rows;
    std::size_t cols;
    
    Int4Weight(std::size_t r, std::size_t c)
        : data((r * c + 1) / 2, 0), rows(r), cols(c) {}
    
    /// Unpack 8x int4 → 8x float in SIMD
    void unpack(std::span<float> out) const {
        const std::size_t packed_size = data.size();
        const std::size_t unpacked_size = rows * cols;
        
        // Scalar implementation (SIMD can be optimized later)
        for (std::size_t i = 0; i < packed_size && i * 2 < unpacked_size; ++i) {
            std::uint8_t byte = data[i];
            if (i * 2 < unpacked_size) {
                out[i * 2] = static_cast<float>(static_cast<std::int8_t>(byte & 0x0F) - 8);  // Center around 0
            }
            if (i * 2 + 1 < unpacked_size) {
                out[i * 2 + 1] = static_cast<float>(static_cast<std::int8_t>((byte >> 4) & 0x0F) - 8);
            }
        }
    }
    
    /// Dequantize matrix multiply: x @ w (where w is int4, stored as [rows, cols])
    /// x is [hidden], w is [rows, cols], result is [cols] if rows==hidden, or [rows] if cols==hidden
    static Eigen::VectorXf dequant_matmul(const Eigen::VectorXf& x, const Int4Weight* w) {
        if (!w) return Eigen::VectorXf::Zero(x.size());
        
        std::vector<float> unpacked(w->rows * w->cols);
        w->unpack(unpacked);
        
        Eigen::Map<const Eigen::MatrixXf> w_mat(unpacked.data(), w->rows, w->cols);
        
        // x is [hidden], w_mat is [rows, cols]
        // If rows == hidden: result = x^T @ w_mat = [cols]
        // If cols == hidden: result = w_mat @ x = [rows]
        if (w->rows == x.size()) {
            return x.transpose() * w_mat;
        } else if (w->cols == x.size()) {
            return w_mat * x;
        } else {
            throw std::runtime_error("Int4Weight::dequant_matmul: dimension mismatch");
        }
    }
};

}  // namespace kimi

