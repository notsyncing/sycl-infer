// Model-free tests for the two new weight packs: exact Q2_0 (42) via w2t and
// exact-when-possible BF16 (30) via bf16t.  The Q2_0 reference is the library's
// own dequantize_row, compared bit-for-bit after the w2t plane reconstruction.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "quant.h"
#include "w4.h"

using namespace si;

static int g_fail = 0;
static void fail(const char * name, const char * what) {
    std::printf("%-28s FAIL (%s)\n", name, what);
    g_fail++;
}
static void ok(const char * name) {
    std::printf("%-28s OK\n", name);
}

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static void make_q20(std::vector<uint8_t> & h, int K, int N, int seed) {
    const int nb = K / QK2_0;
    h.assign((size_t)N * nb * sizeof(block_q2_0), 0);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            block_q2_0 blk;
            // Normal-range f16 scales: the store must keep them exactly.
            blk.d = (uint16_t)(0x3000 + ((seed + n * 5 + b * 3) & 0x3ff));
            for (int i = 0; i < QK2_0 / 4; i++) {
                blk.qs[i] = (uint8_t)(seed * 31 + n * 17 + b * 13 + i * 7);
            }
            std::memcpy(h.data() + ((size_t)n * nb + b) * sizeof(block_q2_0), &blk, sizeof(blk));
        }
    }
}

static void test_q20(int K, int N) {
    char name[64];
    std::snprintf(name, sizeof(name), "q20_pack K=%d N=%d", K, N);
    std::vector<uint8_t> h;
    make_q20(h, K, N, 7);
    w2t w;
    if (!q20_pack(h.data(), K, N, w)) {
        fail(name, "pack returned false");
        return;
    }
    const int ng = K / kW4Group;
    std::vector<float> ref((size_t)K);
    int bad = 0;
    for (int n = 0; n < N; n++) {
        dequantize_row(42, h.data() + (size_t)n * quant_row_bytes(42, K), ref.data(), K);
        for (int k = 0; k < K; k++) {
            const int g = k / kW4Group;
            const int code = (w.vals[(size_t)n * (K / 4) + (k >> 2)] >> (2 * (k & 3))) & 3;
            const float step = ggml_half_to_float(w.scale[(size_t)g * N + n]);
            const float off = ggml_half_to_float(w.off[(size_t)g * N + n]);
            const float got = step * (float)code + off;
            if (bits(got) != bits(ref[k])) {
                bad++;
            }
        }
    }
    if (bad || ng != K / 32) {
        std::printf("%-28s FAIL (%d/%d values differ)\n", name, bad, K * N);
        g_fail++;
    } else {
        ok(name);
    }
}

static void test_q20_reject() {
    std::vector<uint8_t> h(quant_row_bytes(42, 64));
    w2t w;
    if (q20_pack(h.data(), 32, 1, w)) {
        fail("q20_pack K%64", "accepted K=32");
    } else {
        ok("q20_pack K%64");
    }
}

static void test_bf16_accept() {
    // Values with exponents inside f16's normal range and fewer significant
    // bits than f16 has: bf16 -> f32 -> f16 must be bit-exact for all of them.
    const float vals[] = {1.0f, -2.0f, 0.5f, 3.0f, 0.125f, -7.0f, 1024.f, 0.00390625f};
    const int K = (int)(sizeof(vals) / sizeof(vals[0])), N = 3;
    std::vector<uint16_t> h((size_t)K * N);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            const float f = vals[(k + n) % (int)(sizeof(vals) / sizeof(vals[0]))];
            uint32_t fb;
            std::memcpy(&fb, &f, 4);
            h[(size_t)n * K + k] = (uint16_t)(fb >> 16);
        }
    }
    bf16t b;
    if (!bf16_pack(h.data(), K, N, b)) {
        fail("bf16_pack accept", "rejected exact values");
        return;
    }
    std::vector<float> ref((size_t)K);
    int bad = 0;
    for (int n = 0; n < N; n++) {
        dequantize_row(30, h.data() + (size_t)n * K, ref.data(), K);
        for (int k = 0; k < K; k++) {
            const float got = ggml_half_to_float(b.vals[(size_t)n * K + k]);
            if (bits(got) != bits(ref[k])) {
                bad++;
            }
        }
    }
    if (bad || b.K != K || b.N != N) {
        fail("bf16_pack accept", "round-trip mismatch");
    } else {
        ok("bf16_pack accept");
    }
}

static void test_bf16_reject() {
    const uint64_t before = bf16_reject_count();
    const float big = 1e30f; // bf16 exponent far outside f16's range
    uint32_t fb;
    std::memcpy(&fb, &big, 4);
    const uint16_t bv = (uint16_t)(fb >> 16);
    const std::vector<uint16_t> h(64, bv);
    bf16t b;
    if (bf16_pack(h.data(), 64, 1, b) || b.ok()) {
        fail("bf16_pack reject", "accepted an out-of-range value");
    } else if (bf16_reject_count() <= before) {
        fail("bf16_pack reject", "reject counter did not move");
    } else {
        ok("bf16_pack reject");
    }
    if (bf16_supported(30) && !bf16_supported(42)) {
        ok("bf16_supported");
    } else {
        fail("bf16_supported", "type gate wrong");
    }
}

int main() {
    test_q20(64, 1);
    test_q20(256, 7);
    test_q20(640, 3); // partial 256-superblock: 10 Q2_0 blocks
    test_q20(2560, 5);
    test_q20_reject();
    test_bf16_accept();
    test_bf16_reject();
    if (g_fail) {
        std::printf("q20/bf16 pack units FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("q20/bf16 pack units OK (bf16 rejects=%llu)\n", (unsigned long long)bf16_reject_count());
    return 0;
}
