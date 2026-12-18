#pragma once

#include "common.cuh"

#include <cstdint>

namespace {

template <int K, int M>
__launch_bounds__(256, 4)
static __global__ void mul_mat_tiny_f32_kernel(
        const float * __restrict__ src0,
        const float * __restrict__ src1,
        float       * __restrict__ dst,
        const int64_t N) {
    float w[M * K];
#pragma unroll
    for (int i = 0; i < M * K; ++i) {
        w[i] = src0[i];
    }

    const int64_t tid    = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;

    for (int64_t col = tid; col < N; col += stride) {
        float x[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            x[k] = src1[col * K + k];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                acc = fmaf(w[m * K + k], x[k], acc);
            }
            dst[col * M + m] = acc;
        }
    }
}

template <int K, int M>
static void launch_mul_mat_tiny_f32_km(
        const float * src0, const float * src1, float * dst, int64_t N, cudaStream_t stream) {
    const int block = N <= 8192 ? 64 : 256;
    const int64_t raw_grid = (N + block - 1) / block;
    const int grid = (int) (raw_grid > 4096 ? 4096 : raw_grid);
    mul_mat_tiny_f32_kernel<K, M><<<grid, block, 0, stream>>>(src0, src1, dst, N);
}

template <int K>
static void launch_mul_mat_tiny_f32_k(
        const float * src0, const float * src1, float * dst, int M, int64_t N, cudaStream_t stream) {
    switch (M) {
        case 1: launch_mul_mat_tiny_f32_km<K, 1>(src0, src1, dst, N, stream); break;
        case 2: launch_mul_mat_tiny_f32_km<K, 2>(src0, src1, dst, N, stream); break;
        case 3: launch_mul_mat_tiny_f32_km<K, 3>(src0, src1, dst, N, stream); break;
        case 4: launch_mul_mat_tiny_f32_km<K, 4>(src0, src1, dst, N, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

} // namespace

static bool ggml_cuda_mul_mat_tiny_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > 4 || src0->ne[1] < 1 || src0->ne[1] > 4 || src1->ne[1] < 64) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const float * s0 = (const float *) src0->data;
    const float * s1 = (const float *) src1->data;
    float       * d  = (float *) dst->data;
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];
    cudaStream_t stream = ctx.stream();

    switch (K) {
        case 1: launch_mul_mat_tiny_f32_k<1>(s0, s1, d, M, N, stream); break;
        case 2: launch_mul_mat_tiny_f32_k<2>(s0, s1, d, M, N, stream); break;
        case 3: launch_mul_mat_tiny_f32_k<3>(s0, s1, d, M, N, stream); break;
        case 4: launch_mul_mat_tiny_f32_k<4>(s0, s1, d, M, N, stream); break;
        default: return false;
    }
    return true;
}

namespace {

template <int K, int M>
__launch_bounds__(256, 4)
static __global__ void mul_mat_tiny_f32_fused_add_kernel(
        const float * __restrict__ mix_ptr,
        const float * __restrict__ streams_ptr,
        const float * __restrict__ w_ptr,
        const float * __restrict__ u_ptr,
        float       * __restrict__ dst,
        const int64_t N) {
    float mix[M * K];
    float w[M];
#pragma unroll
    for (int i = 0; i < M * K; ++i) {
        mix[i] = mix_ptr[i];
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = w_ptr[m];
    }

    const int64_t tid    = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;

    for (int64_t col = tid; col < N; col += stride) {
        float x[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            x[k] = streams_ptr[col * K + k];
        }
        const float u = u_ptr[col];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float acc = w[m] * u;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                acc = fmaf(mix[m * K + k], x[k], acc);
            }
            dst[col * M + m] = acc;
        }
    }
}

template <int K, int M>
static void launch_mul_mat_tiny_f32_fused_add_km(
        const float * mix, const float * streams, const float * w, const float * u,
        float * dst, int64_t N, cudaStream_t stream) {
    const int block = N <= 8192 ? 64 : 256;
    const int64_t raw_grid = (N + block - 1) / block;
    const int grid = (int) (raw_grid > 4096 ? 4096 : raw_grid);
    mul_mat_tiny_f32_fused_add_kernel<K, M><<<grid, block, 0, stream>>>(mix, streams, w, u, dst, N);
}

template <int K>
static void launch_mul_mat_tiny_f32_fused_add_k(
        const float * mix, const float * streams, const float * w, const float * u,
        float * dst, int M, int64_t N, cudaStream_t stream) {
    switch (M) {
        case 1: launch_mul_mat_tiny_f32_fused_add_km<K, 1>(mix, streams, w, u, dst, N, stream); break;
        case 2: launch_mul_mat_tiny_f32_fused_add_km<K, 2>(mix, streams, w, u, dst, N, stream); break;
        case 3: launch_mul_mat_tiny_f32_fused_add_km<K, 3>(mix, streams, w, u, dst, N, stream); break;
        case 4: launch_mul_mat_tiny_f32_fused_add_km<K, 4>(mix, streams, w, u, dst, N, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

} // namespace

static bool ggml_cuda_mul_mat_tiny_f32_fused_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * streams,
        const ggml_tensor * w,
        const ggml_tensor * u,
        ggml_tensor * dst) {
    for (const ggml_tensor * t : { mix, streams, w, u, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    const int64_t K = mix->ne[0];
    const int64_t M = mix->ne[1];
    const int64_t N = streams->ne[1];
    if (K < 1 || K > 4 || M < 1 || M > 4 || N < 64 || w->ne[0] != 1 || w->ne[1] != M ||
        u->ne[0] != 1 || u->ne[1] != N || streams->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }

    const float * p_mix = (const float *) mix->data;
    const float * p_str = (const float *) streams->data;
    const float * p_w   = (const float *) w->data;
    const float * p_u   = (const float *) u->data;
    float       * p_dst = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    switch (int(K)) {
        case 1: launch_mul_mat_tiny_f32_fused_add_k<1>(p_mix, p_str, p_w, p_u, p_dst, int(M), N, stream); break;
        case 2: launch_mul_mat_tiny_f32_fused_add_k<2>(p_mix, p_str, p_w, p_u, p_dst, int(M), N, stream); break;
        case 3: launch_mul_mat_tiny_f32_fused_add_k<3>(p_mix, p_str, p_w, p_u, p_dst, int(M), N, stream); break;
        case 4: launch_mul_mat_tiny_f32_fused_add_k<4>(p_mix, p_str, p_w, p_u, p_dst, int(M), N, stream); break;
        default: return false;
    }
    return true;
}
