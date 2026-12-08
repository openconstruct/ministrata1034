// tune/qwen4_mmvq_bench.cpp - the dense decode projections of Qwen4-35B-A3B (GSQ-RCO IQ2_S file) on this card, per launch
// layout.  GPU time per call (hipEvents around `reps` back-to-back calls, after a warm-up), weights rotated over enough
// copies to exceed the 16 MB Infinity Cache, as decode reads each layer's weights cold.  Synthetic bytes, fp16 scales
// forced finite: the time does not depend on the values.  Each layout's output is checked bit for bit against the default.
//
//   build: see tune/build-mmvq-bench.sh        run: tune/qwen4_mmvq_bench [reps]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <string>
#include "strata/kernels/native_mmvq.hpp"

namespace K = strata::kernels;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

struct Shape { const char* what; int type; int n_in; int n_out; };

static int block_bytes(int t) { return t == 23 ? 136 : t == 13 ? 176 : t == 12 ? 144 : t == 8 ? 34 : 0; }
static int block_elems(int t) { return t == 8 ? 32 : 256; }

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const Shape shapes[] = {
        {"gdn qkv  IQ4_XS", 23, 2048, 8192}, {"gdn gate IQ4_XS", 23, 2048, 4096}, {"ssm_out  IQ4_XS", 23, 4096, 2048},
        {"attn q   IQ4_XS", 23, 2048, 8192}, {"gdn qkv  Q5_K  ", 13, 2048, 8192}, {"ssm_out  Q5_K  ", 13, 4096, 2048},
        {"gdn qkv  Q4_K  ", 12, 2048, 8192}, {"head     Q5_K  ", 13, 2048, 248320},
        {"shexp gu Q8_0  ", 8, 2048, 512},   {"shexp dn Q8_0  ", 8, 512, 2048},
    };
    std::mt19937 rng(1);
    hipStream_t s; CK(hipStreamCreate(&s));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    std::printf("%-16s %6s %7s %5s | %-22s %9s %7s %s\n", "matrix", "n_in", "n_out", "cols", "layout", "us/call", "GB/s", "bits");
    for (const Shape& sh : shapes) {
        const std::size_t wb = (std::size_t) sh.n_out * (sh.n_in / block_elems(sh.type)) * block_bytes(sh.type);
        const int copies = (int) std::max<std::size_t>(1, std::min<std::size_t>(16, (96u << 20) / wb + 1));
        std::vector<uint8_t> h(wb);
        for (auto& b : h) b = (uint8_t) rng();
        // fp16 scales finite and small: IQ4_XS d at byte 0, Q4_K/Q5_K d,dmin at 0..3, Q8_0 d at 0
        const int bb = block_bytes(sh.type), hb = sh.type == 23 || sh.type == 8 ? 2 : 4;
        for (std::size_t o = 0; o < wb; o += bb) for (int k = 0; k < hb; k += 2) { h[o + k] = 0x00; h[o + k + 1] = 0x14; }
        std::vector<void*> w(copies);
        for (auto& p : w) { CK(hipMalloc(&p, wb)); CK(hipMemcpy(p, h.data(), wb, hipMemcpyHostToDevice)); }
        const int maxc = 4;
        std::vector<float> xf((std::size_t) sh.n_in * maxc);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : xf) v = nd(rng);
        float* dx; void* dq; void* dil; float* dy; float* dy0;
        CK(hipMalloc(&dx, xf.size() * 4)); CK(hipMemcpy(dx, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&dq, K::native_q8_1_bytes(sh.n_in, maxc)));
        CK(hipMalloc(&dy, (std::size_t) sh.n_out * maxc * 4)); CK(hipMalloc(&dy0, (std::size_t) sh.n_out * maxc * 4));
        for (int nc : {1, 2, 4}) {
            K::native_quantize_q8_1(dx, dq, sh.n_in, nc, s);   // (the interleaved il path is CUDA only)
            const std::size_t yb = (std::size_t) sh.n_out * nc * 4;
            struct L { std::string name; int b6; int il; };
            std::vector<L> layouts = {{"default", 0, -1}, {"b6 rows2", 1, -1}, {"b6 rows4", 4, -1}, {"b6 rows8", 8, -1}};
            for (size_t li = 0; li < layouts.size(); ++li) {
                const L& l = layouts[li];
                K::native_mmvq_set_b6_rows(l.b6);
                if (l.il >= 0) K::native_mmvq_il_tune(l.il);
                auto call = [&](int i) {
                    if (l.il >= 0) K::native_mmvq_il(sh.type, w[i % copies], dq, dil, dy, sh.n_in, sh.n_out, nc, s);
                    else K::native_mmvq(sh.type, w[i % copies], dq, dy, sh.n_in, sh.n_out, nc, s);
                };
                for (int i = 0; i < 20; ++i) call(i);
                CK(hipEventRecord(e0, s));
                for (int i = 0; i < reps; ++i) call(i);
                CK(hipEventRecord(e1, s));
                CK(hipEventSynchronize(e1));
                float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
                // bits: the output of copy 0 against the default layout's
                call(0); CK(hipStreamSynchronize(s));
                const char* bits = "ref";
                if (li == 0) CK(hipMemcpy(dy0, dy, yb, hipMemcpyDeviceToDevice));
                else {
                    std::vector<float> a(yb / 4), b(yb / 4);
                    CK(hipMemcpy(a.data(), dy0, yb, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), dy, yb, hipMemcpyDeviceToHost));
                    bits = std::memcmp(a.data(), b.data(), yb) == 0 ? "same" : "DIFFER";
                }
                const double us = ms * 1000.0 / reps;
                std::printf("%-16s %6d %7d %5d | %-22s %9.1f %7.1f %s\n", sh.what, sh.n_in, sh.n_out, nc, l.name.c_str(), us,
                            wb / us / 1e3, bits);
                if (l.il >= 0) K::native_mmvq_il_tune(0);
            }
            K::native_mmvq_set_b6_rows(0);
        }
        for (auto p : w) CK(hipFree(p));
        CK(hipFree(dx)); CK(hipFree(dq)); CK(hipFree(dy)); CK(hipFree(dy0));
    }
    return 0;
}
