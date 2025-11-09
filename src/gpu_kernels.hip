// GPU kernels for INT4 matmul, attention, and expert FFN
// Compiled with HIP compiler

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace kimi {
namespace gpu {

// INT4 dequantization + matrix multiply kernel
// x: [hidden_size], w_int4: [rows, cols] packed INT4, result: [cols]
__global__ void int4_matmul_kernel(
    const float* x,
    const uint8_t* w_int4,
    float* result,
    int rows,
    int cols,
    int hidden_size
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    
    float sum = 0.0f;
    int packed_size = (rows * cols + 1) / 2;
    
    // Compute dot product: x^T @ w[:, col]
    for (int i = 0; i < rows; ++i) {
        int packed_idx = (i * cols + col) / 2;
        int bit_offset = ((i * cols + col) % 2) * 4;
        
        if (packed_idx < packed_size) {
            uint8_t byte = w_int4[packed_idx];
            int8_t val = static_cast<int8_t>((byte >> bit_offset) & 0x0F) - 8;
            float dequant = static_cast<float>(val);
            
            if (i < hidden_size) {
                sum += x[i] * dequant;
            }
        }
    }
    
    result[col] = sum;
}

// SiLU activation kernel
__global__ void silu_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float x = data[idx];
    data[idx] = x / (1.0f + expf(-x));
}

// Element-wise multiply kernel
__global__ void elementwise_multiply_kernel(
    const float* a,
    const float* b,
    float* result,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    result[idx] = a[idx] * b[idx];
}

// Attention kernel: softmax(Q @ K^T / sqrt(d)) @ V
// q: [head_dim], k: [seq_len, head_dim], v: [seq_len, head_dim]
// result: [head_dim]
// Note: Simplified version - uses shared memory for scores
__global__ void attention_kernel(
    const float* q,
    const float* k,
    const float* v,
    float* result,
    int seq_len,
    int head_dim,
    float scale
) {
    int head_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (head_idx >= head_dim) return;
    
    // Use shared memory for scores (limited to 48KB shared mem)
    extern __shared__ float scores[];
    
    // Compute scores: q @ k^T
    float max_score = -1e9f;
    for (int i = 0; i < seq_len && i < 1024; ++i) {  // Limit to 1024 for shared mem
        float score = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            score += q[j] * k[i * head_dim + j];
        }
        scores[i] = score * scale;
        max_score = fmaxf(max_score, scores[i]);
    }
    
    __syncthreads();
    
    // Softmax
    float sum = 0.0f;
    for (int i = 0; i < seq_len && i < 1024; ++i) {
        scores[i] = expf(scores[i] - max_score);
        sum += scores[i];
    }
    
    // Weighted sum: scores^T @ v
    float sum_val = 0.0f;
    for (int i = 0; i < seq_len && i < 1024; ++i) {
        scores[i] /= sum;
        sum_val += scores[i] * v[i * head_dim + head_idx];
    }
    
    result[head_idx] = sum_val;
}

}  // namespace gpu
}  // namespace kimi

