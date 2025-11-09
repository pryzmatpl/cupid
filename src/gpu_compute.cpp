#include "kimi/gpu_compute.hpp"
#include "kimi/gpu_memory.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#define GPU_AVAILABLE

// Kernel declarations (defined in gpu_kernels.hip)
namespace kimi {
namespace gpu {
    void int4_matmul_kernel(const float* x, const uint8_t* w_int4, float* result,
                           int rows, int cols, int hidden_size);
    void silu_kernel(float* data, int size);
    void elementwise_multiply_kernel(const float* a, const float* b, float* result, int size);
    void attention_kernel(const float* q, const float* k, const float* v, float* result,
                         int seq_len, int head_dim, float scale);
}
}
#endif

namespace kimi {

GpuCompute::GpuCompute(std::shared_ptr<GpuMemoryManager> memory)
    : memory_(std::move(memory)), available_(false), stream_(nullptr) {
    initialize();
}

GpuCompute::~GpuCompute() {
    cleanup();
}

GpuCompute::GpuCompute(GpuCompute&& other) noexcept
    : memory_(std::move(other.memory_)),
      available_(other.available_),
      stream_(other.stream_) {
    other.available_ = false;
    other.stream_ = nullptr;
}

GpuCompute& GpuCompute::operator=(GpuCompute&& other) noexcept {
    if (this != &other) {
        cleanup();
        memory_ = std::move(other.memory_);
        available_ = other.available_;
        stream_ = other.stream_;
        other.available_ = false;
        other.stream_ = nullptr;
    }
    return *this;
}

void GpuCompute::initialize() {
    if (!memory_ || !memory_->is_available()) {
        available_ = false;
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipStreamCreate(reinterpret_cast<hipStream_t*>(&stream_));
    if (err != hipSuccess) {
        available_ = false;
        stream_ = nullptr;
        return;
    }
    available_ = true;
#else
    available_ = false;
#endif
}

void GpuCompute::cleanup() {
    if (stream_) {
#ifdef GPU_AVAILABLE
        hipError_t err = hipStreamDestroy(*reinterpret_cast<hipStream_t*>(&stream_));
        (void)err;  // Suppress unused warning - error handling can be added later
#endif
        stream_ = nullptr;
    }
    available_ = false;
}

Eigen::VectorXf GpuCompute::int4_matmul(const Eigen::VectorXf& x,
                                         const void* w_int4_data,
                                         std::size_t w_rows,
                                         std::size_t w_cols,
                                         bool x_on_device) {
    if (!available_ || !w_int4_data) {
        throw std::runtime_error("GPU compute not available or invalid input");
    }
    
    const auto* w_int4 = static_cast<const std::uint8_t*>(w_int4_data);
    std::size_t x_size = static_cast<std::size_t>(x.size());
    std::size_t output_size = (w_rows == x_size) ? w_cols : w_rows;
    
    if (w_rows != x_size && w_cols != x_size) {
        throw std::runtime_error("Dimension mismatch in int4_matmul");
    }
    
#ifdef GPU_AVAILABLE
    hipStream_t stream = *reinterpret_cast<hipStream_t*>(stream_);
    
    // Allocate GPU memory
    float* d_x = nullptr;
    float* d_result = nullptr;
    uint8_t* d_w_int4 = nullptr;
    
    hipError_t err;
    
    // Copy input to GPU if not already there
    if (!x_on_device) {
        err = hipMalloc(&d_x, x_size * sizeof(float));
        if (err != hipSuccess) goto cpu_fallback;
        err = hipMemcpy(d_x, x.data(), x_size * sizeof(float), hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            hipFree(d_x);
            goto cpu_fallback;
        }
    } else {
        d_x = const_cast<float*>(x.data());
    }
    
    // Allocate output
    err = hipMalloc(&d_result, output_size * sizeof(float));
    if (err != hipSuccess) {
        if (!x_on_device) hipFree(d_x);
        goto cpu_fallback;
    }
    
    // Copy weights to GPU
    std::size_t packed_size = (w_rows * w_cols + 1) / 2;
    err = hipMalloc(&d_w_int4, packed_size);
    if (err != hipSuccess) {
        hipFree(d_result);
        if (!x_on_device) hipFree(d_x);
        goto cpu_fallback;
    }
    err = hipMemcpy(d_w_int4, w_int4, packed_size, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        hipFree(d_w_int4);
        hipFree(d_result);
        if (!x_on_device) hipFree(d_x);
        goto cpu_fallback;
    }
    
    // Launch kernel
    int threads_per_block = 256;
    int blocks = (output_size + threads_per_block - 1) / threads_per_block;
    int hidden_size = static_cast<int>(x_size);
    
    hipLaunchKernelGGL(kimi::gpu::int4_matmul_kernel,
                       dim3(blocks), dim3(threads_per_block),
                       0, stream,
                       d_x, d_w_int4, d_result,
                       static_cast<int>(w_rows), static_cast<int>(w_cols), hidden_size);
    
    // Copy result back
    Eigen::VectorXf result(output_size);
    err = hipMemcpy(result.data(), d_result, output_size * sizeof(float), hipMemcpyDeviceToHost);
    
    // Cleanup
    hipFree(d_w_int4);
    hipFree(d_result);
    if (!x_on_device) hipFree(d_x);
    
    if (err == hipSuccess) {
        return result;
    }
    
cpu_fallback:
#endif
    // CPU fallback: Unpack INT4 weights
    std::vector<float> unpacked(w_rows * w_cols);
    const std::size_t packed_size = (w_rows * w_cols + 1) / 2;
    for (std::size_t i = 0; i < packed_size && i * 2 < unpacked.size(); ++i) {
        std::uint8_t byte = w_int4[i];
        if (i * 2 < unpacked.size()) {
            unpacked[i * 2] = static_cast<float>(static_cast<std::int8_t>(byte & 0x0F) - 8);
        }
        if (i * 2 + 1 < unpacked.size()) {
            unpacked[i * 2 + 1] = static_cast<float>(static_cast<std::int8_t>((byte >> 4) & 0x0F) - 8);
        }
    }
    
    Eigen::Map<const Eigen::MatrixXf> w_mat(unpacked.data(), w_rows, w_cols);
    
    if (w_rows == x_size) {
        return x.transpose() * w_mat;
    } else {
        return w_mat * x;
    }
}

void GpuCompute::matmul(const float* A, const float* B, float* C,
                        std::size_t m, std::size_t k, std::size_t n,
                        bool /* A_on_device */, bool /* B_on_device */, bool /* C_on_device */) {
    if (!available_) {
        // CPU fallback
        Eigen::Map<const Eigen::MatrixXf> A_mat(const_cast<float*>(A), m, k);
        Eigen::Map<const Eigen::MatrixXf> B_mat(const_cast<float*>(B), k, n);
        Eigen::Map<Eigen::MatrixXf> C_mat(C, m, n);
        C_mat = A_mat * B_mat;
        return;
    }
    
    // For now, use CPU fallback even with GPU available
    // Can be optimized with rocBLAS or custom kernels later
    Eigen::Map<const Eigen::MatrixXf> A_mat(const_cast<float*>(A), m, k);
    Eigen::Map<const Eigen::MatrixXf> B_mat(const_cast<float*>(B), k, n);
    Eigen::Map<Eigen::MatrixXf> C_mat(C, m, n);
    C_mat = A_mat * B_mat;
}

Eigen::VectorXf GpuCompute::attention(const Eigen::VectorXf& q,
                                      const Eigen::MatrixXf& k,
                                      const Eigen::MatrixXf& v,
                                      std::size_t head_dim) {
    // CPU fallback (GPU implementation can be added later)
    Eigen::VectorXf scores = q.transpose() * k.transpose();
    scores /= std::sqrt(static_cast<float>(head_dim));
    
    // Softmax
    float max_score = scores.maxCoeff();
    scores = (scores.array() - max_score).exp();
    float sum = scores.sum();
    scores /= sum;
    
    return v.transpose() * scores;
}

Eigen::VectorXf GpuCompute::expert_ffn(const Eigen::VectorXf& x,
                                       const void* gate_data, std::size_t gate_rows, std::size_t gate_cols,
                                       const void* up_data, std::size_t up_rows, std::size_t up_cols,
                                       const void* down_data, std::size_t down_rows, std::size_t down_cols) {
    if (!available_) {
        throw std::runtime_error("GPU compute not available");
    }
    
    // Gate projection
    Eigen::VectorXf gate = int4_matmul(x, gate_data, gate_rows, gate_cols);
    
    // Up projection
    Eigen::VectorXf up = int4_matmul(x, up_data, up_rows, up_cols);
    
    // SiLU activation
    gate = gate.unaryExpr([](float v) { return v / (1.0f + std::exp(-v)); });
    
    // Element-wise multiply
    Eigen::VectorXf act = gate.cwiseProduct(up);
    
    // Down projection
    return int4_matmul(act, down_data, down_rows, down_cols);
}

void GpuCompute::synchronize() {
    if (!available_ || !stream_) {
        return;
    }
    
#ifdef GPU_AVAILABLE
    hipError_t err = hipStreamSynchronize(*reinterpret_cast<hipStream_t*>(&stream_));
    (void)err;  // Suppress unused warning - error handling can be added later
#endif
}

}  // namespace kimi

