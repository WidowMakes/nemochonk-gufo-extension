#pragma once

#include "common.cuh"
#include "convert.cuh"

#include <cstdint>

namespace {

template <int NTHREADS, int ROWS, int BK, int LDS_STRIDE, int LOADS, typename src_t>
static __device__ __forceinline__ void bf16_wmma_load_tile(
        const src_t * __restrict__ gptr, const int row0, const int max_rows, const int k0, const int K,
        uint4 (&reg)[LOADS], int tid) {
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        const int chunk = tid + i * NTHREADS;
        const int r = chunk / (BK / 8);
        const int c = (chunk % (BK / 8)) * 8;
        const int rg = row0 + r;
        const int kg = k0 + c;

        if (rg < max_rows && kg < K) {
            if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
                reg[i] = *reinterpret_cast<const uint4 *>(gptr + int64_t(rg) * K + kg);
            } else {
                const float4 * fptr = reinterpret_cast<const float4 *>(gptr + int64_t(rg) * K + kg);
                const float4 f0 = fptr[0];
                const float4 f1 = fptr[1];
                const nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(f0.x, f0.y));
                const nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(f0.z, f0.w));
                const nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(f1.x, f1.y));
                const nv_bfloat162 h3 = __float22bfloat162_rn(make_float2(f1.z, f1.w));
                __builtin_memcpy(&reg[i].x, &h0, 4);
                __builtin_memcpy(&reg[i].y, &h1, 4);
                __builtin_memcpy(&reg[i].z, &h2, 4);
                __builtin_memcpy(&reg[i].w, &h3, 4);
            }
        } else {
            reg[i] = make_uint4(0, 0, 0, 0);
        }
    }
}

template <int NTHREADS, int BK, int LDS_STRIDE, int LOADS>
static __device__ __forceinline__ void bf16_wmma_store_lds(
        uint16_t * __restrict__ lds, const uint4 (&reg)[LOADS], int tid) {
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        const int chunk = tid + i * NTHREADS;
        const int r = chunk / (BK / 8);
        const int c = (chunk % (BK / 8)) * 8;
        *reinterpret_cast<uint4 *>(lds + r * LDS_STRIDE + c) = reg[i];
    }
}

} // namespace

template <int BM, int BN, int BK, int NWARPS, int WM_WARPS, int WN_WARPS, typename src1_t, typename dst_t>
__launch_bounds__(NWARPS * 32, 2)
static __global__ void ggml_cuda_mul_mat_bf16_wmma_kernel(
        const nv_bfloat16 * __restrict__ src0,
        const src1_t      * __restrict__ src1,
        dst_t             * __restrict__ dst,
        const int M,
        const int N,
        const int K,
        const bool vec_dst_ok) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int NTHREADS   = NWARPS * 32;
    constexpr int TM         = (BM / 16) / WM_WARPS;
    constexpr int TN         = (BN / 16) / WN_WARPS;
    constexpr int LDS_STRIDE = BK + 8;
    constexpr int A_LOADS    = (BM * BK) / (8 * NTHREADS);
    constexpr int B_LOADS    = (BN * BK) / (8 * NTHREADS);

    static_assert(BK == 32, "BK must be 32");
    static_assert(BM % (16 * WM_WARPS) == 0 && BN % (16 * WN_WARPS) == 0);
    static_assert(NWARPS == WM_WARPS * WN_WARPS);
    static_assert((BM * BK) % (8 * NTHREADS) == 0 && (BN * BK) % (8 * NTHREADS) == 0);

    using bf16x16_t = __attribute__((ext_vector_type(16))) short;
    using floatx8_t = __attribute__((ext_vector_type(8))) float;

    __shared__ union {
        struct {
            uint16_t sA[BM * LDS_STRIDE];
            uint16_t sB[BN * LDS_STRIDE];
        } ab;
        float sOut[NWARPS][16][20];
    } smem;

    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm_id   = warp_id / WN_WARPS;
    const int wn_id   = warp_id % WN_WARPS;

    floatx8_t acc[TM][TN];
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            acc[tm][tn] = floatx8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    uint4 regA[A_LOADS];
    uint4 regB[B_LOADS];

    bf16_wmma_load_tile<NTHREADS, BM, BK, LDS_STRIDE, A_LOADS>(src0, m0, M, 0, K, regA, tid);
    bf16_wmma_load_tile<NTHREADS, BN, BK, LDS_STRIDE, B_LOADS>(src1, n0, N, 0, K, regB, tid);
    bf16_wmma_store_lds<NTHREADS, BK, LDS_STRIDE, A_LOADS>(smem.ab.sA, regA, tid);
    bf16_wmma_store_lds<NTHREADS, BK, LDS_STRIDE, B_LOADS>(smem.ab.sB, regB, tid);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K) {
            bf16_wmma_load_tile<NTHREADS, BM, BK, LDS_STRIDE, A_LOADS>(src0, m0, M, k0 + BK, K, regA, tid);
            bf16_wmma_load_tile<NTHREADS, BN, BK, LDS_STRIDE, B_LOADS>(src1, n0, N, k0 + BK, K, regB, tid);
        }

#pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_off = k_sub * 16;
            bf16x16_t a_frag[TM];
            bf16x16_t b_frag[TN];

#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int r = (wm_id * TM + tm) * 16 + (lane & 15);
                const uint4 v0 = *reinterpret_cast<const uint4 *>(smem.ab.sA + r * LDS_STRIDE + k_off);
                const uint4 v1 = *reinterpret_cast<const uint4 *>(smem.ab.sA + r * LDS_STRIDE + k_off + 8);
                uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                __builtin_memcpy(&a_frag[tm], words, sizeof(words));
            }
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int r = (wn_id * TN + tn) * 16 + (lane & 15);
                const uint4 v0 = *reinterpret_cast<const uint4 *>(smem.ab.sB + r * LDS_STRIDE + k_off);
                const uint4 v1 = *reinterpret_cast<const uint4 *>(smem.ab.sB + r * LDS_STRIDE + k_off + 8);
                uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                __builtin_memcpy(&b_frag[tn], words, sizeof(words));
            }

#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    acc[tm][tn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[tm], b_frag[tn], acc[tm][tn]);
                }
            }
        }

        if (k0 + BK < K) {
            __syncthreads();
            bf16_wmma_store_lds<NTHREADS, BK, LDS_STRIDE, A_LOADS>(smem.ab.sA, regA, tid);
            bf16_wmma_store_lds<NTHREADS, BK, LDS_STRIDE, B_LOADS>(smem.ab.sB, regB, tid);
            __syncthreads();
        }
    }

    __syncthreads();

    const int acc_n = lane & 15;
    const int acc_m_half = lane >> 4;
    const int out_n_loc = lane >> 1;
    const int out_m_loc = (lane & 1) * 8;

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const int tile_m0 = m0 + (wm_id * TM + tm) * 16;
#pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int tile_n0 = n0 + (wn_id * TN + tn) * 16;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                smem.sOut[warp_id][acc_n][2 * l + acc_m_half] = acc[tm][tn][l];
            }
            __syncthreads();

            const int out_n = tile_n0 + out_n_loc;
            const int out_m = tile_m0 + out_m_loc;
            if (out_n < N) {
                const float4 f0 = *reinterpret_cast<const float4 *>(&smem.sOut[warp_id][out_n_loc][out_m_loc + 0]);
                const float4 f1 = *reinterpret_cast<const float4 *>(&smem.sOut[warp_id][out_n_loc][out_m_loc + 4]);
                dst_t * drow = dst + int64_t(out_n) * M + out_m;
                if constexpr (std::is_same_v<dst_t, float>) {
                    if (vec_dst_ok && out_m + 8 <= M) {
                        float4 * d4 = reinterpret_cast<float4 *>(drow);
                        d4[0] = f0;
                        d4[1] = f1;
                    } else {
                        const float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (out_m + i < M) {
                                drow[i] = vals[i];
                            }
                        }
                    }
                } else {
                    const nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(f0.x, f0.y));
                    const nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(f0.z, f0.w));
                    const nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(f1.x, f1.y));
                    const nv_bfloat162 h3 = __float22bfloat162_rn(make_float2(f1.z, f1.w));
                    if (vec_dst_ok && out_m + 8 <= M) {
                        uint4 packed;
                        __builtin_memcpy(&packed.x, &h0, 4);
                        __builtin_memcpy(&packed.y, &h1, 4);
                        __builtin_memcpy(&packed.z, &h2, 4);
                        __builtin_memcpy(&packed.w, &h3, 4);
                        *reinterpret_cast<uint4 *>(drow) = packed;
                    } else {
                        const float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (out_m + i < M) {
                                drow[i] = __float2bfloat16(vals[i]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(src0, src1, dst, M, N, K, vec_dst_ok);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

template <typename src1_t, typename dst_t>
static void ggml_cuda_launch_bf16_wmma_typed(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        bool vec_dst_ok) {
    const int M = (int) src0->ne[1];
    const int N = (int) src1->ne[1];
    const int K = (int) src0->ne[0];

    const nv_bfloat16 * s0 = (const nv_bfloat16 *) src0->data;
    const src1_t      * s1 = (const src1_t *) src1->data;
    dst_t             * d  = (dst_t *) dst->data;
    cudaStream_t stream = ctx.stream();

    const int blocks_128x128 = ((M + 127) / 128) * ((N + 127) / 128);
    const int blocks_128x64  = ((M + 127) / 128) * ((N + 63) / 64);

    if (blocks_128x128 >= 80 && N >= 128) {
        dim3 grid((M + 127) / 128, (N + 127) / 128);
        ggml_cuda_mul_mat_bf16_wmma_kernel<128, 128, 32, 8, 4, 2, src1_t, dst_t><<<grid, 256, 0, stream>>>(
            s0, s1, d, M, N, K, vec_dst_ok);
    } else if (blocks_128x64 >= 40 && N >= 48) {
        dim3 grid((M + 127) / 128, (N + 63) / 64);
        ggml_cuda_mul_mat_bf16_wmma_kernel<128, 64, 32, 4, 2, 2, src1_t, dst_t><<<grid, 128, 0, stream>>>(
            s0, s1, d, M, N, K, vec_dst_ok);
    } else {
        dim3 grid((M + 63) / 64, (N + 31) / 32);
        ggml_cuda_mul_mat_bf16_wmma_kernel<64, 32, 32, 4, 2, 2, src1_t, dst_t><<<grid, 128, 0, stream>>>(
            s0, s1, d, M, N, K, vec_dst_ok);
    }
}

static bool ggml_cuda_mul_mat_bf16_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 || ggml_prec_get_acc(dst) == GGML_PREC_F32) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K <= 0 || K % 16 != 0 || M < 64 || N <= 16 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(src0->data) % 16 != 0) ||
        (reinterpret_cast<uintptr_t>(src1->data) % 16 != 0)) {
        return false;
    }
    const bool vec_dst_ok = (M % 8 == 0) && (reinterpret_cast<uintptr_t>(dst->data) % 16 == 0);

    if (src1->type == GGML_TYPE_F32) {
        if (dst->type == GGML_TYPE_F32) {
            ggml_cuda_launch_bf16_wmma_typed<float, float>(ctx, src0, src1, dst, vec_dst_ok);
        } else {
            ggml_cuda_launch_bf16_wmma_typed<float, nv_bfloat16>(ctx, src0, src1, dst, vec_dst_ok);
        }
    } else {
        if (dst->type == GGML_TYPE_F32) {
            ggml_cuda_launch_bf16_wmma_typed<nv_bfloat16, float>(ctx, src0, src1, dst, vec_dst_ok);
        } else {
            ggml_cuda_launch_bf16_wmma_typed<nv_bfloat16, nv_bfloat16>(ctx, src0, src1, dst, vec_dst_ok);
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif // defined(GGML_USE_HIP)
}
