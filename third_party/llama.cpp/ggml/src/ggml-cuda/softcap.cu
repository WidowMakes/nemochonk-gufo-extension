#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

template <bool vec4>
static __global__ void softcap_relu_sqr_f32(
        const float * __restrict__ x,
        float * __restrict__ dst,
        const float scale1,
        const float scale2,
        const int64_t k) {
    auto eval = [&](const float val) -> float {
        if (scale1 > 0.0f && scale2 > 0.0f && val <= 0.0f) {
            return 0.0f;
        }
        const float r = fmaxf(tanhf(scale1 * val) * scale2, 0.0f);
        return r * r;
    };

    if constexpr (vec4) {
        const int64_t idx = (int64_t(blockDim.x) * blockIdx.x + threadIdx.x) * 4;
        if (idx + 3 < k) {
            const float4 v = *reinterpret_cast<const float4 *>(x + idx);
            *reinterpret_cast<float4 *>(dst + idx) = make_float4(eval(v.x), eval(v.y), eval(v.z), eval(v.w));
            return;
        }
        for (int64_t i = idx; i < k; ++i) {
            dst[i] = eval(x[i]);
        }
    } else {
        const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
        if (i < k) {
            dst[i] = eval(x[i]);
        }
    }
}

void ggml_cuda_op_softcap_relu_sqr(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale1_node, ggml_tensor * scale2_node) {
    const ggml_tensor * src0 = scale1_node->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    float scale1;
    float scale2;
    memcpy(&scale1, (float *) scale1_node->op_params + 0, sizeof(float));
    memcpy(&scale2, (float *) scale2_node->op_params + 0, sizeof(float));

    const int64_t k = ggml_nelements(src0);
    const bool use_vec4 = (reinterpret_cast<uintptr_t>(src0_d) % 16 == 0) &&
                          (reinterpret_cast<uintptr_t>(dst_d)  % 16 == 0) &&
                          k >= 4;
    if (use_vec4) {
        const int64_t k4 = (k + 3) / 4;
        const int64_t num_blocks = (k4 + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        softcap_relu_sqr_f32<true><<<dim3(num_blocks), CUDA_SOFTCAP_BLOCK_SIZE, 0, stream>>>(
            src0_d, dst_d, scale1, scale2, k);
    } else {
        const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        softcap_relu_sqr_f32<false><<<dim3(num_blocks), CUDA_SOFTCAP_BLOCK_SIZE, 0, stream>>>(
            src0_d, dst_d, scale1, scale2, k);
    }
}
