// hip_fa_prefill_test: the fused prompt attention (hip_fa_prefill.cuh, STRATA_HIP_FA_PREFILL) against an FP64 reference from the dequantized q8
// caches, full layers and window rings, ragged batches; then its speed on a 2,048-token batch at depth.  No model needed; exit 77 without a card.
#include "hip_fa_prefill.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata::poly;
#ifndef TEST_KH
#define TEST_KH 4   // Mellum: 32 over 4; -DTEST_KH=2 for MiniCPM5 (32 over 2)
#endif
constexpr int H = 32, KH = TEST_KH, D = 128, W = KH * D;
void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }

struct Case {
    int rows;
    long long pos;
    int window, ring;   // ring 0: a full layer, rows at their positions
};

int run_case(const Case& c, std::mt19937& rng, bool reference) {
    const int cache_rows = c.ring > 0 ? c.ring : int(c.pos + c.rows);
    std::vector<int8_t> kc((size_t) cache_rows * W), vc(kc.size());
    std::vector<uint16_t> ks(kc.size() / 32), vs(ks.size());
    std::vector<float> q((size_t) c.rows * H * D);
    std::uniform_int_distribution<int> code(-127, 127), sc(0, 7);
    std::normal_distribution<float> qv(0.f, 1.f);
    for (auto& x : kc) x = int8_t(code(rng));
    for (auto& x : vc) x = int8_t(code(rng));
    for (auto& x : ks) x = __half_as_ushort(__float2half(0.004f + 0.0015f * sc(rng)));
    for (auto& x : vs) x = __half_as_ushort(__float2half(0.004f + 0.0005f * sc(rng)));
    for (auto& x : q) x = qv(rng) * 3.f;
    int8_t *dkc, *dvc; uint16_t *dks, *dvs; float *dq, *dout;
    ck(hipMalloc(&dkc, kc.size())); ck(hipMalloc(&dvc, vc.size()));
    ck(hipMalloc(&dks, ks.size() * 2)); ck(hipMalloc(&dvs, vs.size() * 2));
    ck(hipMalloc(&dq, q.size() * 4)); ck(hipMalloc(&dout, q.size() * 4));
    ck(hipMemcpy(dkc, kc.data(), kc.size(), hipMemcpyHostToDevice)); ck(hipMemcpy(dvc, vc.data(), vc.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(dks, ks.data(), ks.size() * 2, hipMemcpyHostToDevice)); ck(hipMemcpy(dvs, vs.data(), vs.size() * 2, hipMemcpyHostToDevice));
    ck(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    const float scale = 1.f / std::sqrt(float(D));
    hip_fa_prefill::run(dq, dkc, dks, 0, dvc, dvs, 0, dout, c.rows, H, KH, c.pos, scale, c.window, c.ring, nullptr);
    ck(hipDeviceSynchronize()); ck(hipGetLastError());
    std::vector<float> out(q.size());
    ck(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    if (reference) {
        double worst = 0, largest = 0;
        std::vector<double> s;
        // a sample of tokens (every one for small cases)
        const int step = c.rows > 64 ? 37 : 1;
        for (int t = 0; t < c.rows; t += step)
            for (int h = 0; h < H; ++h) {
                const int g = h / (H / KH);
                const long long P = c.pos + t, lo = c.window > 0 ? std::max(0LL, P - c.window + 1) : 0;
                s.assign(size_t(P - lo + 1), 0.0);
                double top = -1e300;
                for (long long k = lo; k <= P; ++k) {
                    const size_t row = size_t(c.ring > 0 ? k % c.ring : k) * W + g * D;
                    double a = 0;
                    for (int d = 0; d < D; ++d) a += double(q[((size_t) t * H + h) * D + d]) * kc[row + d] * h2f(ks[(row + d) / 32]);
                    s[size_t(k - lo)] = a * scale;
                    top = std::max(top, s[size_t(k - lo)]);
                }
                double sum = 0;
                for (auto& x : s) { x = std::exp(x - top); sum += x; }
                for (int d = 0; d < D; ++d) {
                    double a = 0;
                    for (long long k = lo; k <= P; ++k) {
                        const size_t row = size_t(c.ring > 0 ? k % c.ring : k) * W + g * D;
                        a += s[size_t(k - lo)] * vc[row + d] * h2f(vs[(row + d) / 32]);
                    }
                    const double ref = a / sum, got = out[((size_t) t * H + h) * D + d];
                    worst = std::max(worst, std::fabs(ref - got));
                    largest = std::max(largest, std::fabs(ref));
                    if (!std::isfinite(got)) ++bad;
                }
            }
        const bool ok = bad == 0 && worst <= 1e-2 * largest;
        std::printf("rows %5d pos %6lld window %4d ring %4d: worst %.2e of largest %.3g  %s\n", c.rows, c.pos, c.window, c.ring, worst, largest,
                    ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    } else {
        // speed: the same launch again, timed
        for (int i = 0; i < 2; ++i) hip_fa_prefill::run(dq, dkc, dks, 0, dvc, dvs, 0, dout, c.rows, H, KH, c.pos, scale, c.window, c.ring, nullptr);
        ck(hipDeviceSynchronize());
        const int reps = 5;
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) hip_fa_prefill::run(dq, dkc, dks, 0, dvc, dvs, 0, dout, c.rows, H, KH, c.pos, scale, c.window, c.ring, nullptr);
        ck(hipDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / reps;
        double pairs = 0;   // (query, key) pairs attended
        for (int t = 0; t < c.rows; ++t) {
            const long long P = c.pos + t, lo = c.window > 0 ? std::max(0LL, P - c.window + 1) : 0;
            pairs += double(P - lo + 1);
        }
        const double flops = pairs * H * D * 4.0;
        std::printf("speed rows %d pos %lld window %d: %.2f ms, %.2f TFLOPS useful\n", c.rows, c.pos, c.window, ms, flops / ms / 1e9);
    }
    hipFree(dkc); hipFree(dvc); hipFree(dks); hipFree(dvs); hipFree(dq); hipFree(dout);
    return bad;
}
}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) return 77;
    std::mt19937 rng(20261126);
    int bad = 0;
    try {
        for (const Case& c : {Case{1, 0, 0, 0}, Case{7, 0, 0, 0}, Case{64, 0, 0, 0}, Case{100, 37, 0, 0}, Case{300, 0, 0, 0}, Case{513, 4000, 0, 0},
                              Case{2048, 0, 0, 0}, Case{2048, 20000, 0, 0}, Case{33, 1000, 1024, 3072}, Case{2048, 0, 1024, 3072},
                              Case{2048, 5000, 1024, 3072}, Case{1500, 7777, 1024, 3072}})
            bad += run_case(c, rng, true);
        bad += run_case(Case{2048, 30000, 0, 0}, rng, false);
        bad += run_case(Case{2048, 60000, 0, 0}, rng, false);
        bad += run_case(Case{2048, 30000, 1024, 3072}, rng, false);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
    std::printf("hip_fa_prefill_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
