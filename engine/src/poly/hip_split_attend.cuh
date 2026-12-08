// HIP only: attend() for a few tokens over a long q8_0 cache, heads of 256 values in groups of 8 (Qwen3.5 / Tiel: 16 query heads over 2 KV heads),
// or of 128 in groups of 8 (Mellum) or 16 (MiniCPM5: 32 query heads over 2 KV heads).
//
// The score, softmax and value kernels of attend() launch 16 to 32 blocks for such a call, each walking the whole conversation, and every token
// of the call reads the whole cache again: 3.4 ms a layer at 110K keys, 4 tokens 8 ms, against 0.3 ms the cache's bytes take at the card's bandwidth.
// This is flash-decoding for those shapes: a launch block takes kKeys keys of one KV head and ALL the call's tokens (up to 4: 8 heads x tokens = up to
// 32 queries), so each key and value is read once for all of them; it walks its keys in tiles with an online softmax and writes (sums, max, sum of
// exponentials); join() adds the blocks up.  The addition order differs from the old kernels', so the results are not bitwise theirs.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace strata::poly::hip_split_attend {

constexpr int kDim = 256;       // the widest head dimension (Qwen3.5 / Tiel); 128 too (Mellum: 32 query heads over 4 KV heads)
constexpr int kQueries = 32;    // queries a launch block at most: tokens x the query heads of one KV head
constexpr int kKeys = 512;      // keys a launch block
constexpr int kThreads = 256;   // 8 waves of 32
constexpr int kMaxRows = 4;     // tokens a launch with 8 query heads a KV head: 8 x 4 = 32 queries
// G, the query heads a KV head, is 8 (Qwen3.5 / Tiel / Mellum) or 16 (MiniCPM5: 32 over 2).  A block's queries are a token's G heads after
// another's; with 16 a token fills two of the groups of 8 the value pass works in, and a launch takes half the tokens.
inline int group(int n_head, int kv_heads) { return kv_heads > 0 && n_head == kv_heads * 16 ? 16 : 8; }
inline int max_rows(int n_head, int kv_heads) { return kQueries / group(n_head, kv_heads); }

/// STRATA_HIP_SPLIT_ATTEND: 0 off, 1 the scores with fp32 queries (the old kernels' numbers to float rounding), 2 with the queries rounded to int8 in
/// blocks of 32 values (as llama.cpp does for q8 caches): the scores are integer dot products, about 1e-3 off the fp32 ones.
inline int mode(const char* v) { return v == nullptr ? 0 : std::atoi(v); }
inline bool requested(const char* v) { return mode(v) != 0; }

// CUDA's signed __dp4a.  Navi 10 (gfx1010: wave32, no dot instructions) selects and sign-extends the bytes with SDWA; elsewhere the
// shared one, which on gfx1012 is the native v_dot4_i32_i8 (or the same SDWA under -DSTRATA_GFX1012_SDWA_DOT).
__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
#if defined(__gfx1010__)
    int lo, hi;
    asm("v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        : "+&v"(c), "=&v"(lo), "=&v"(hi) : "v"(a), "v"(b));
    return c;
#else
    return strata::hip_compat::dp4a(a, b, c);
#endif
}

/// Whether the call's shapes fit: the partial sums (a token's, a head's, a block's: dim + 2 floats) must fit in `part_floats`.
inline bool fits(int dim, int n_head, int kv_heads, int keys, int rows, int window, int ring, bool whole, bool sinks, size_t part_floats) {
    if ((dim != 256 && dim != 128) || kv_heads <= 0 || (n_head != kv_heads * 8 && n_head != kv_heads * 16) || window != 0 || ring != 0 ||
        whole || sinks)
        return false;
    const int most = max_rows(n_head, kv_heads), c = rows < most ? rows : most;
    const size_t blocks = (size_t(keys) + kKeys - 1) / kKeys;
    return part_floats >= size_t(c) * n_head * blocks * (dim + 2);
}

// D values a head (128 or 256).  QG groups of 4 queries (8 x tokens padded up to 8, 16 or 32 queries): a tile of 32 * 8 / QG keys, a wave a
// (query group, 32 keys) in the scores.
template <int D, int QG, bool QI8, int G>
__global__ void __launch_bounds__(kThreads)
split_q8(const float* __restrict__ q, const int8_t* __restrict__ kc, const uint16_t* __restrict__ ks, const int8_t* __restrict__ vc,
         const uint16_t* __restrict__ vs, float* __restrict__ part, int n_head, int kv_heads, long long pos, int first, int tokens,
         float scale, int blocks, const long long* __restrict__ at) {
    constexpr int KB = D / 32, RU = D / 16, DG = D / 4, PAD = D + 4;   // 32-blocks, 16-byte parts and 4-value groups a row; a row in LDS
    constexpr int Q = 4 * QG, TILE = 32 * (8 / QG);
    constexpr int NU = (TILE * RU + kThreads - 1) / kThreads, NS = (TILE * KB + kThreads - 1) / kThreads;   // a thread's loads of a tile
    static_assert(D == 128 || D == 256, "head of 128 or 256 values");
    __shared__ __attribute__((aligned(16))) float Qs[QI8 ? 4 : D * Q];  // [dim][query]: scaled queries
    __shared__ __attribute__((aligned(16))) int Qi[QI8 ? (D / 4) * Q : 4];   // QI8: [dim quad][query]: 4 int8 codes of the query
    __shared__ __attribute__((aligned(16))) float Qsc[QI8 ? KB * Q : 4];    // QI8: [32-block][query]: the codes' scale x the attention scale
    __shared__ __attribute__((aligned(16))) int8_t Ks[TILE * PAD];         // the tile's key codes, then (after the scores) its value codes
    __shared__ float Kscale[TILE * KB], Vscale[TILE * KB];
    __shared__ float S[Q * (TILE + 1)];                                     // [query][key]
    __shared__ __attribute__((aligned(16))) float P[TILE * Q];             // [key][query]: weights
    __shared__ __attribute__((aligned(16))) float alpha[Q];
    const int g = blockIdx.y, b = blockIdx.x, tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    const long long p = (at ? *at : pos) + first;
    const int k0 = b * kKeys, span = int(p) + tokens;   // the call's tokens attend rows [0, span)
    if (k0 >= span) return;
    const int nk = min(kKeys, span - k0);

    if constexpr (QI8) {
        // a thread rounds one (32-value block, query) of the queries to int8: the block's largest value / 127 is the scale
        if (tid < KB * Q) {
            const int blk = tid / Q, qi = tid % Q, t = qi / G, h = qi % G;
            float x[32];
            float amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                x[k] = t < tokens ? q[((size_t(first) + t) * n_head + g * G + h) * D + blk * 32 + k] : 0.0f;
                amax = fmaxf(amax, fabsf(x[k]));
            }
            const float sc = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / sc;
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                int pk = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int v = max(-127, min(127, int(rintf(x[4 * k4 + e] * inv))));
                    pk |= (v & 0xff) << (8 * e);
                }
                Qi[(blk * 8 + k4) * Q + qi] = pk;
            }
            Qsc[blk * Q + qi] = sc * scale;
        }
    } else {
        for (int i = tid; i < Q * D; i += kThreads) {
            const int qi = i / D, d = i % D, t = qi / G, h = qi % G;
            Qs[d * Q + qi] = t < tokens ? q[((size_t(first) + t) * n_head + g * G + h) * D + d] * scale : 0.0f;
        }
    }
    // The values' tile of a thread: 8 queries (a token's 8 heads) x 4 dimensions.  DG dimension groups x NQG tokens x KS key subsets are 256
    // threads, so each LDS read of a weight or a value byte feeds 32 multiply-adds.
    constexpr int NQG = Q / 8, KS = (kThreads / DG) / NQG;
    const int dg = tid % DG, qgrp = (tid / DG) % NQG, ksub = (tid / DG) / NQG;
    float O[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { O[i][0] = 0.0f; O[i][1] = 0.0f; O[i][2] = 0.0f; O[i][3] = 0.0f; }
    float m_run[Q / 8], l_run[Q / 8];
#pragma unroll
    for (int u = 0; u < Q / 8; ++u) { m_run[u] = -INFINITY; l_run[u] = 0.0f; }

    // a tile's rows and scales go global -> registers (issued early, so their latency hides behind the arithmetic of the phase before) -> LDS
    uint4 kr[NU], vr[NU];
    unsigned short ksr[NS], vsr[NS];
    const auto load = [&](const int8_t* codes, const uint16_t* scales, uint4* r, unsigned short* sr, int t0) {
        const int ntile = min(TILE, nk - t0);
#pragma unroll
        for (int i = 0; i < NU; ++i) {
            const int e = tid + kThreads * i;
            r[i] = e < ntile * RU ? *reinterpret_cast<const uint4*>(codes + (size_t(k0 + t0 + e / RU) * kv_heads + g) * D + (e % RU) * 16)
                                  : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            const int e = tid + kThreads * i;
            sr[i] = e < ntile * KB ? scales[(size_t(k0 + t0 + e / KB) * kv_heads + g) * KB + e % KB] : (unsigned short) 0;
        }
    };
    const auto put = [&](const uint4* r, const unsigned short* sr, float* scale_lds, int t0) {
        const int ntile = min(TILE, nk - t0);
#pragma unroll
        for (int i = 0; i < NU; ++i) {
            const int e = tid + kThreads * i;
            if (e < ntile * RU) {
                int* dst = reinterpret_cast<int*>(Ks + (e / RU) * PAD + (e % RU) * 16);
                dst[0] = int(r[i].x); dst[1] = int(r[i].y); dst[2] = int(r[i].z); dst[3] = int(r[i].w);
            }
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            const int e = tid + kThreads * i;
            if (e < ntile * KB) scale_lds[e] = __half2float(__ushort_as_half(sr[i]));
        }
    };

    load(kc, ks, kr, ksr, 0);
    for (int t0 = 0; t0 < nk; t0 += TILE) {
        const int ntile = min(TILE, nk - t0);
        put(kr, ksr, Kscale, t0);
        __syncthreads();
        load(vc, vs, vr, vsr, t0);   // the values arrive while the scores and the softmax are computed
        // (B) scores: wave w takes query group w % QG and the keys 32 * (w / QG) of the tile, a lane a key
        {
            const int qg = w % QG, j = (w / QG) * 32 + lane;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
            if (j < ntile) {
                const int* krow = reinterpret_cast<const int*>(Ks + j * PAD);
#pragma unroll
                for (int blk = 0; blk < KB; ++blk) {
                    if constexpr (QI8) {
                        int ai[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int i4 = 0; i4 < 8; ++i4) {
                            const int pk = krow[blk * 8 + i4];
                            const int4 qv = *reinterpret_cast<const int4*>(&Qi[(blk * 8 + i4) * Q + qg * 4]);
                            ai[0] = dp4a_i8(pk, qv.x, ai[0]); ai[1] = dp4a_i8(pk, qv.y, ai[1]);
                            ai[2] = dp4a_i8(pk, qv.z, ai[2]); ai[3] = dp4a_i8(pk, qv.w, ai[3]);
                        }
                        const float sc = Kscale[j * KB + blk];
                        const float4 qs = *reinterpret_cast<const float4*>(&Qsc[blk * Q + qg * 4]);
                        s[0] += float(ai[0]) * (sc * qs.x); s[1] += float(ai[1]) * (sc * qs.y);
                        s[2] += float(ai[2]) * (sc * qs.z); s[3] += float(ai[3]) * (sc * qs.w);
                    } else {
                        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (int i4 = 0; i4 < 8; ++i4) {
                            const int pk = krow[blk * 8 + i4];
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const float kvv = float((pk << (24 - 8 * e)) >> 24);
                                const float4 qv = *reinterpret_cast<const float4*>(&Qs[(blk * 32 + i4 * 4 + e) * Q + qg * 4]);
                                a[0] += kvv * qv.x; a[1] += kvv * qv.y; a[2] += kvv * qv.z; a[3] += kvv * qv.w;
                            }
                        }
                        const float sc = Kscale[j * KB + blk];
#pragma unroll
                        for (int r = 0; r < 4; ++r) s[r] += a[r] * sc;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int qi = qg * 4 + r, t = qi / G;
                const long long own = t < tokens ? p + t + 1 : 0;   // the token attends rows [0, own)
                S[qi * (TILE + 1) + (w / QG) * 32 + lane] = (j < ntile && k0 + t0 + j < own) ? s[r] : -INFINITY;
            }
        }
        __syncthreads();
        // (C) the online softmax: wave w takes the queries w, w + 8, ...; every lane of it holds the query's running max and sum
#pragma unroll
        for (int u = 0; u < Q / 8; ++u) {
            const int qi = w + 8 * u;
            float sv[TILE / 32], tmax = -INFINITY;
#pragma unroll
            for (int i = 0; i < TILE / 32; ++i) { sv[i] = S[qi * (TILE + 1) + lane + 32 * i]; tmax = fmaxf(tmax, sv[i]); }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, o, 32));
            const float m_new = fmaxf(m_run[u], tmax);
            const float a = (m_new == -INFINITY) ? 1.0f : __expf(m_run[u] - m_new);   // m_run = -inf: 0
            float psum = 0.0f;
#pragma unroll
            for (int i = 0; i < TILE / 32; ++i) {
                const float e = (m_new == -INFINITY) ? 0.0f : __expf(sv[i] - m_new);
                P[(lane + 32 * i) * Q + qi] = e;
                psum += e;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor(psum, o, 32);
            l_run[u] = l_run[u] * a + psum;
            m_run[u] = m_new;
            if (lane == 0) alpha[qi] = a;
        }
        put(vr, vsr, Vscale, t0);   // the scores are done with Ks: the values take its place
        __syncthreads();
        if (t0 + TILE < nk) load(kc, ks, kr, ksr, t0 + TILE);   // the next tile's keys arrive during the values
        // (D) the values: thread (dimension group, token, key subset) takes dimensions 4 dg .. 4 dg + 3 of every KS-th row of the tile
        {
            const float4 a0 = *reinterpret_cast<const float4*>(&alpha[qgrp * 8]), a1 = *reinterpret_cast<const float4*>(&alpha[qgrp * 8 + 4]);
            const float al[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) { O[i][0] *= al[i]; O[i][1] *= al[i]; O[i][2] *= al[i]; O[i][3] *= al[i]; }
        }
        for (int j = ksub; j < ntile; j += KS) {
            const int vi = *reinterpret_cast<const int*>(Ks + j * PAD + 4 * dg);   // 4 value codes
            const float sc = Vscale[j * KB + (dg >> 3)];
            const float v0 = float((vi << 24) >> 24) * sc, v1 = float((vi << 16) >> 24) * sc, v2 = float((vi << 8) >> 24) * sc, v3 = float(vi >> 24) * sc;
            const float4 pa = *reinterpret_cast<const float4*>(&P[j * Q + qgrp * 8]), pb = *reinterpret_cast<const float4*>(&P[j * Q + qgrp * 8 + 4]);
            const float pw[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) { O[i][0] += pw[i] * v0; O[i][1] += pw[i] * v1; O[i][2] += pw[i] * v2; O[i][3] += pw[i] * v3; }
        }
        __syncthreads();
    }
    // the block's partial sums: (D sums, the max, the sum of exponentials) a (token, head).  With KS > 1 the key subsets' sums are added
    // first, one subset at a time through a buffer of Q x D floats (the queries' LDS when it is that large, else the tile's).
    if constexpr (KS > 1) {
        constexpr bool in_qs = !QI8 && sizeof(Qs) >= sizeof(float) * Q * D;
        static_assert(in_qs || sizeof(Ks) >= sizeof(float) * Q * D || QI8, "no room to add the key subsets up");
        __shared__ float red_own[(in_qs || sizeof(Ks) >= sizeof(float) * Q * D) ? 1 : Q * D];
        float* red = in_qs ? Qs : sizeof(Ks) >= sizeof(float) * Q * D ? reinterpret_cast<float*>(Ks) : red_own;
        for (int k = 1; k < KS; ++k) {
            if (ksub == k) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    *reinterpret_cast<float4*>(&red[(qgrp * 8 + i) * D + 4 * dg]) = make_float4(O[i][0], O[i][1], O[i][2], O[i][3]);
            }
            __syncthreads();
            if (ksub == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 r = *reinterpret_cast<const float4*>(&red[(qgrp * 8 + i) * D + 4 * dg]);
                    O[i][0] += r.x; O[i][1] += r.y; O[i][2] += r.z; O[i][3] += r.w;
                }
            }
            __syncthreads();
        }
    }
    // a group of 8 queries is one token's heads, or (G 16) half of them
    if (ksub == 0 && (qgrp * 8) / G < tokens) {
        const int t = (qgrp * 8) / G, h0 = (qgrp * 8) % G;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float* out = part + ((size_t(t) * n_head + g * G + h0 + i) * blocks + b) * (D + 2) + 4 * dg;
            *reinterpret_cast<float2*>(out) = make_float2(O[i][0], O[i][1]);
            *reinterpret_cast<float2*>(out + 2) = make_float2(O[i][2], O[i][3]);
        }
    }
#pragma unroll
    for (int u = 0; u < Q / 8; ++u) {
        const int qi = w + 8 * u, t = qi / G, h = qi % G;
        if (lane == 0 && t < tokens) {
            float* out = part + ((size_t(t) * n_head + g * G + h) * blocks + b) * (D + 2);
            out[D] = m_run[u];
            out[D + 1] = l_run[u];
        }
    }
}

// The blocks added up for a head of a token: each block's sums scaled to the largest max; a block the token sees nothing of has max -inf and weighs 0.
template <int D>
__global__ void __launch_bounds__(D)
join(const float* __restrict__ part, float* __restrict__ out, int n_head, long long pos, int first, int tokens, int blocks,
     const long long* __restrict__ at) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long p = (at ? *at : pos) + first;
    const int used = int((p + tokens + kKeys - 1) / kKeys);   // the blocks split_q8 wrote
    const float* base = part + (size_t(t) * n_head + h) * blocks * (D + 2);
    float mx = -INFINITY;
    for (int b = 0; b < used; ++b) mx = fmaxf(mx, base[size_t(b) * (D + 2) + D]);
    float num = 0.0f, den = 0.0f;
    for (int b = 0; b < used; ++b) {
        const float m = base[size_t(b) * (D + 2) + D];
        if (m == -INFINITY) continue;
        const float wt = __expf(m - mx);
        num += wt * base[size_t(b) * (D + 2) + d];
        den += wt * base[size_t(b) * (D + 2) + D + 1];
    }
    out[(size_t(first + t) * n_head + h) * D + d] = num / den;
}

template <int D, bool QI8>
inline void run_d(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs, float* part, float* out, int n_head,
                  int kv_heads, long long pos, int first, int tokens, float scale, int blocks, const long long* at, hipStream_t stream) {
    const dim3 grid(blocks, kv_heads);
    // QG groups of 4 queries: the call's tokens x G queries, padded up to 8, 16 or 32
    const int queries = tokens * group(n_head, kv_heads);
#define STRATA_SPLIT_LAUNCH(QG_, G_) \
    hipLaunchKernelGGL((split_q8<D, QG_, QI8, G_>), grid, dim3(kThreads), 0, stream, q, kc, ks, vc, vs, part, n_head, kv_heads, pos, first, tokens, scale, blocks, at)
    if (group(n_head, kv_heads) == 16) {
        if (queries <= 16) STRATA_SPLIT_LAUNCH(4, 16);
        else STRATA_SPLIT_LAUNCH(8, 16);
    } else {
        if (queries <= 8) STRATA_SPLIT_LAUNCH(2, 8);
        else if (queries <= 16) STRATA_SPLIT_LAUNCH(4, 8);
        else STRATA_SPLIT_LAUNCH(8, 8);
    }
#undef STRATA_SPLIT_LAUNCH
    hipLaunchKernelGGL((join<D>), dim3(n_head, tokens), dim3(D), 0, stream, part, out, n_head, pos, first, tokens, blocks, at);
}

/// One launch of up to kMaxRows tokens from row `first` of the call.  `blocks` covers the longest the call can attend (`room` with `at`).  mode 2: the
/// queries rounded to int8 (see mode()).  `dim`: 128 or 256 (fits()).
inline void run(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs, float* part, float* out, int n_head,
                int kv_heads, long long pos, int first, int tokens, float scale, int blocks, const long long* at, hipStream_t stream, int mode = 1,
                int dim = kDim) {
    if (dim == 128) {
        if (mode == 2) run_d<128, true>(q, kc, ks, vc, vs, part, out, n_head, kv_heads, pos, first, tokens, scale, blocks, at, stream);
        else run_d<128, false>(q, kc, ks, vc, vs, part, out, n_head, kv_heads, pos, first, tokens, scale, blocks, at, stream);
    } else {
        if (mode == 2) run_d<256, true>(q, kc, ks, vc, vs, part, out, n_head, kv_heads, pos, first, tokens, scale, blocks, at, stream);
        else run_d<256, false>(q, kc, ks, vc, vs, part, out, n_head, kv_heads, pos, first, tokens, scale, blocks, at, stream);
    }
}

}  // namespace strata::poly::hip_split_attend
