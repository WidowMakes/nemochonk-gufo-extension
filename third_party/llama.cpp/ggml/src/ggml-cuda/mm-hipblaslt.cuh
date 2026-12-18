#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "fusion.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_HIP_USE_HIPBLASLT)

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

struct LtAlgoKey {
    int device;
    int dtype_a;
    int dtype_b;
    int dtype_c;
    int compute_type;
    int64_t m;
    int64_t n;
    int64_t k;

    bool operator==(const LtAlgoKey & o) const {
        return device == o.device && dtype_a == o.dtype_a && dtype_b == o.dtype_b &&
               dtype_c == o.dtype_c && compute_type == o.compute_type &&
               m == o.m && n == o.n && k == o.k;
    }
};

struct LtAlgoKeyHash {
    size_t operator()(const LtAlgoKey & key) const {
        uint64_t h = uint64_t(key.device) * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(uint64_t(key.dtype_a));
        mix(uint64_t(key.dtype_b));
        mix(uint64_t(key.dtype_c));
        mix(uint64_t(key.compute_type));
        mix(uint64_t(key.m));
        mix(uint64_t(key.n));
        mix(uint64_t(key.k));
        return size_t(h);
    }
};

struct LtCachedAlgo {
    hipblasLtMatmulAlgo_t algo;
    size_t ws_size = 0;
};

struct LtRuntimeState {
    std::mutex mu;
    hipblasLtHandle_t handles[GGML_CUDA_MAX_DEVICES]{};
    std::unordered_map<LtAlgoKey, LtCachedAlgo, LtAlgoKeyHash> cache;

    ~LtRuntimeState() {
        for (hipblasLtHandle_t h : handles) {
            if (h != nullptr) {
                hipblasLtDestroy(h);
            }
        }
    }
};

static inline LtRuntimeState & lt_state() {
    static LtRuntimeState state;
    return state;
}

static inline bool ggml_hipblaslt_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_NO_HIPBLASLT");
        return env == nullptr || env[0] == '\0' || env[0] == '0';
    }();
    return enabled;
}

} // namespace

static bool ggml_cuda_mul_mat_hipblaslt(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_hipblaslt_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) && !GGML_CUDA_CC_IS_RDNA4(cc)) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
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
    if (M <= 0 || N <= 0 || K <= 0 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) {
        return false;
    }

    bool use_bf16 = false;
    bool use_f32  = false;
    if (src0->type == GGML_TYPE_BF16 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
            (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) &&
            N > 16 && (K % 2 == 0)) {
            use_bf16 = true;
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        if (N >= 64 && M >= 64 && K >= 256) {
            use_f32 = true;
        }
    }
    if (!use_bf16 && !use_f32) {
        return false;
    }

    hipDataType dtype_ab = use_bf16 ? HIP_R_16BF : HIP_R_32F;
    hipDataType dtype_c  = (dst->type == GGML_TYPE_BF16) ? HIP_R_16BF : HIP_R_32F;
    hipblasComputeType_t ctype = HIPBLAS_COMPUTE_32F;

    // If src1 is F32 for a BF16 GEMM, convert it once up front so every M-block reads BF16.
    ggml_cuda_pool_alloc<nv_bfloat16> s1_bf16_alloc(ctx.pool());
    const void * s1_ptr = src1->data;
    if (use_bf16 && src1->type == GGML_TYPE_F32) {
        if (const void * cached = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_BF16)) {
            s1_ptr = cached;
        } else {
            const size_t n_s1 = size_t(K) * size_t(N);
            s1_bf16_alloc.alloc(n_s1);
            ggml_get_to_bf16_cuda(GGML_TYPE_F32)(src1->data, s1_bf16_alloc.get(), n_s1, ctx.stream());
            s1_ptr = s1_bf16_alloc.get();
        }
    }

    hipblasLtHandle_t handle = nullptr;
    {
        auto & st = lt_state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.handles[ctx.device] == nullptr) {
            if (hipblasLtCreate(&st.handles[ctx.device]) != HIPBLAS_STATUS_SUCCESS) {
                return false;
            }
        }
        handle = st.handles[ctx.device];
    }

    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t la = nullptr;
    hipblasLtMatrixLayout_t lb = nullptr;
    hipblasLtMatrixLayout_t lc = nullptr;

    auto cleanup_desc = [&]() {
        if (lc != nullptr) hipblasLtMatrixLayoutDestroy(lc);
        if (lb != nullptr) hipblasLtMatrixLayoutDestroy(lb);
        if (la != nullptr) hipblasLtMatrixLayoutDestroy(la);
        if (op != nullptr) hipblasLtMatmulDescDestroy(op);
    };

    if (hipblasLtMatmulDescCreate(&op, ctype, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
        cleanup_desc();
        return false;
    }
    hipblasOperation_t ta = HIPBLAS_OP_T;
    hipblasOperation_t tb = HIPBLAS_OP_N;
    if (hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&la, dtype_ab, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&lb, dtype_ab, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&lc, dtype_c,  M, N, M) != HIPBLAS_STATUS_SUCCESS) {
        cleanup_desc();
        return false;
    }

    const LtAlgoKey key{ctx.device, int(dtype_ab), int(dtype_ab), int(dtype_c), int(ctype), M, N, K};
    LtCachedAlgo chosen{};
    bool cache_hit = false;
    {
        auto & st = lt_state();
        std::lock_guard<std::mutex> lock(st.mu);
        auto it = st.cache.find(key);
        if (it != st.cache.end()) {
            chosen = it->second;
            cache_hit = true;
        }
    }

    constexpr size_t kMaxWorkspace = 4ULL * 1024 * 1024;
    cudaStream_t stream = ctx.stream();
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    if (!cache_hit) {
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
            cleanup_desc();
            return false;
        }
        size_t max_ws = kMaxWorkspace;
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        constexpr int kMaxHeur = 64;
        hipblasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
        int found = 0;
        const hipblasStatus_t hstat = hipblasLtMatmulAlgoGetHeuristic(
            handle, op, la, lb, lc, lc, pref, kMaxHeur, heur, &found);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (hstat != HIPBLAS_STATUS_SUCCESS || found <= 0) {
            cleanup_desc();
            return false;
        }

        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        (void) hipStreamIsCapturing(stream, &cap_status);

        if (cap_status == hipStreamCaptureStatusNone) {
            ggml_cuda_pool_alloc<char> tune_ws(ctx.pool(), kMaxWorkspace);
            hipEvent_t ev_a = nullptr;
            hipEvent_t ev_b = nullptr;
            bool events_ok = (hipEventCreate(&ev_a) == hipSuccess) && (hipEventCreate(&ev_b) == hipSuccess);

            float best_ms = 1e30f;
            int best_idx = -1;
            const int limit = std::min(found, 32);
            if (events_ok) {
                int order[32];
                int n_order = 0;
                if (use_bf16 && limit > 4) {
                    for (int i = 4; i < limit; ++i) order[n_order++] = i;
                    for (int i = 0; i < 4; ++i)     order[n_order++] = i;
                } else {
                    for (int i = 0; i < limit; ++i) order[n_order++] = i;
                }
                for (int oi = 0; oi < n_order; ++oi) {
                    const int i = order[oi];
                    if (heur[i].state != HIPBLAS_STATUS_SUCCESS || heur[i].workspaceSize > kMaxWorkspace) {
                        continue;
                    }
                    void * ws_ptr = heur[i].workspaceSize > 0 ? tune_ws.get() : nullptr;
                    if (hipEventRecord(ev_a, stream) != hipSuccess) continue;
                    if (hipblasLtMatmul(handle, op, &alpha, src0->data, la, s1_ptr, lb, &beta,
                                        dst->data, lc, dst->data, lc, &heur[i].algo,
                                        ws_ptr, heur[i].workspaceSize, stream) != HIPBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    if (hipEventRecord(ev_b, stream) != hipSuccess || hipEventSynchronize(ev_b) != hipSuccess) {
                        continue;
                    }
                    float ms_warm = 0.0f;
                    if (hipEventElapsedTime(&ms_warm, ev_a, ev_b) != hipSuccess) {
                        continue;
                    }
                    if (best_idx >= 0 && ms_warm > best_ms * 2.5f) {
                        if (use_bf16 && limit > 4 && i == 0) {
                            break; // Skip remaining slow fallback heuristics 1..3
                        }
                        continue;
                    }
                    if (hipEventRecord(ev_a, stream) != hipSuccess) continue;
                    if (hipblasLtMatmul(handle, op, &alpha, src0->data, la, s1_ptr, lb, &beta,
                                        dst->data, lc, dst->data, lc, &heur[i].algo,
                                        ws_ptr, heur[i].workspaceSize, stream) != HIPBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    if (hipEventRecord(ev_b, stream) != hipSuccess || hipEventSynchronize(ev_b) != hipSuccess) {
                        continue;
                    }
                    float ms = 0.0f;
                    if (hipEventElapsedTime(&ms, ev_a, ev_b) == hipSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
            }
            if (ev_a != nullptr) hipEventDestroy(ev_a);
            if (ev_b != nullptr) hipEventDestroy(ev_b);

            if (best_idx < 0) {
                for (int i = 0; i < found; ++i) {
                    if (heur[i].state == HIPBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= kMaxWorkspace) {
                        best_idx = i;
                        break;
                    }
                }
            }
            if (best_idx < 0) {
                cleanup_desc();
                return false;
            }
            chosen.algo    = heur[best_idx].algo;
            chosen.ws_size = heur[best_idx].workspaceSize;

            auto & st = lt_state();
            std::lock_guard<std::mutex> lock(st.mu);
            st.cache[key] = chosen;
        } else {
            int fallback_idx = -1;
            if (use_bf16 && N >= 256 && found > 4 &&
                heur[4].state == HIPBLAS_STATUS_SUCCESS && heur[4].workspaceSize <= kMaxWorkspace) {
                fallback_idx = 4;
            } else {
                for (int i = 0; i < found; ++i) {
                    if (heur[i].state == HIPBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= kMaxWorkspace) {
                        fallback_idx = i;
                        break;
                    }
                }
            }
            if (fallback_idx < 0) {
                cleanup_desc();
                return false;
            }
            chosen.algo    = heur[fallback_idx].algo;
            chosen.ws_size = heur[fallback_idx].workspaceSize;
        }
    }

    ggml_cuda_pool_alloc<char> ws_alloc(ctx.pool());
    void * ws_ptr = nullptr;
    if (chosen.ws_size > 0) {
        ws_alloc.alloc(chosen.ws_size);
        ws_ptr = ws_alloc.get();
    }

    const hipblasStatus_t run_stat = hipblasLtMatmul(
        handle, op, &alpha, src0->data, la, s1_ptr, lb, &beta,
        dst->data, lc, dst->data, lc, &chosen.algo, ws_ptr, chosen.ws_size, stream);

    cleanup_desc();
    return run_stat == HIPBLAS_STATUS_SUCCESS;
}

#else

static inline bool ggml_cuda_mul_mat_hipblaslt(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
}

#endif
