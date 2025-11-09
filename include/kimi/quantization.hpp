#pragma once

#include <cstdint>
#include <cstddef>
#include <span>
#include <vector>
#include <Eigen/Dense>
#include "tensor.hpp"
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace kimi {

/// 4-bit integer weight (packed 8 weights per uint8_t)
/// Aligned for SIMD operations
struct Int4Weight {
    std::vector<std::uint8_t> data;
    std::size_t rows;
    std::size_t cols;
    
    Int4Weight(std::size_t r, std::size_t c)
        : data((r * c + 1) / 2, 0), rows(r), cols(c) {}
    
    /// Unpack 8x int4 → 8x float (optimized with AVX2)
    void unpack(std::span<float> out) const {
        const std::size_t packed_size = data.size();
        const std::size_t unpacked_size = rows * cols;
        
        #ifdef __AVX2__
        // AVX2 optimized path: process 16 bytes (32 int4 values) at a time
        const std::size_t simd_chunks = packed_size / 16;
        for (std::size_t i = 0; i < simd_chunks; ++i) {
            const std::uint8_t* src = data.data() + i * 16;
            float* dst = out.data() + i * 32;
            
            // Load 16 bytes
            __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            
            // Extract low nibbles (mask with 0x0F)
            __m128i low = _mm_and_si128(bytes, _mm_set1_epi8(0x0F));
            // Extract high nibbles (shift right by 4)
            __m128i high = _mm_srli_epi16(_mm_and_si128(bytes, _mm_set1_epi8(static_cast<char>(0xF0))), 4);
            
            // Convert to int16, then to float
            __m256i low_i16 = _mm256_cvtepu8_epi16(low);
            __m256i high_i16 = _mm256_cvtepu8_epi16(high);
            
            __m256 low_f = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(low_i16, 0)));
            __m256 high_f = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(high_i16, 0)));
            
            // Center around 0 (subtract 8)
            __m256 offset = _mm256_set1_ps(8.0f);
            low_f = _mm256_sub_ps(low_f, offset);
            high_f = _mm256_sub_ps(high_f, offset);
            
            _mm256_storeu_ps(dst, low_f);
            _mm256_storeu_ps(dst + 8, high_f);
        }
        
        // Handle remainder
        for (std::size_t i = simd_chunks * 16; i < packed_size && i * 2 < unpacked_size; ++i) {
            std::uint8_t byte = data[i];
            if (i * 2 < unpacked_size) {
                out[i * 2] = static_cast<float>(static_cast<std::int8_t>(byte & 0x0F) - 8);
            }
            if (i * 2 + 1 < unpacked_size) {
                out[i * 2 + 1] = static_cast<float>(static_cast<std::int8_t>((byte >> 4) & 0x0F) - 8);
            }
        }
        #else
        // Scalar fallback
        for (std::size_t i = 0; i < packed_size && i * 2 < unpacked_size; ++i) {
            std::uint8_t byte = data[i];
            if (i * 2 < unpacked_size) {
                out[i * 2] = static_cast<float>(static_cast<std::int8_t>(byte & 0x0F) - 8);
            }
            if (i * 2 + 1 < unpacked_size) {
                out[i * 2 + 1] = static_cast<float>(static_cast<std::int8_t>((byte >> 4) & 0x0F) - 8);
            }
        }
        #endif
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
        if (w->rows == static_cast<std::size_t>(x.size())) {
            return x.transpose() * w_mat;
        } else if (w->cols == static_cast<std::size_t>(x.size())) {
            return w_mat * x;
        } else {
            std::string error_msg = "Int4Weight::dequant_matmul: dimension mismatch. "
                                  "Input size: " + std::to_string(x.size()) + 
                                  ", Weight shape: [" + std::to_string(w->rows) + ", " + std::to_string(w->cols) + "]";
            throw std::runtime_error(error_msg);
        }
    }
};

}  // namespace kimi

