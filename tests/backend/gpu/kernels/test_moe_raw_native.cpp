// Model-free correctness and isolated-shape benchmark for the native raw
// GGUF-layout routed-expert gate/up kernels (Qwen4-35B: K=2048, N=512, E=256,
// top-8):
//   - prefill: moe_dpas_ocl_gate_up_q4_layer_launch /
//     moe_dpas_ocl_gate_up_iq4xs_layer_launch (raw 144/136-byte superblocks,
//     fused gate/up+SiLU epilogue)
//   - decode: moe_raw_gateup_siluq_launch (raw GEMV + fused silu + per-32
//     activation quant)
// Fixed seeds, partial row tiles, permuted CSR pair maps, inactive slots, and
// tail columns; prints max|diff| / max|ref| and the A/B ms/layer + T-MAC/s.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "device/device_profile.h"
#include "kernels.h"

static const int kIq4Lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};

static uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp >= -14) {
        uint32_t h = sign | (uint32_t)((exp + 15) << 10) | (mant >> 13);
        uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        return (uint16_t)h;
    }
    if (exp < -24) return (uint16_t)sign;
    mant |= 0x800000u;
    int shift = -exp - 14;
    return (uint16_t)(sign | (mant >> (shift + 13)));
}
static float h2f(uint16_t hb) {
    uint32_t sign = (uint32_t)(hb & 0x8000u) << 16;
    int exp = (hb >> 10) & 0x1f;
    uint32_t mant = hb & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (!mant) bits = sign;
        else {
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            exp++;
            mant &= 0x3ffu;
            bits = sign | (uint32_t)((exp - 15 + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | (uint32_t)((exp - 15 + 127) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static float siluf(float x) { return x / (1.f + std::exp(-x)); }
static uint16_t rd16(const uint8_t * p) {
    uint16_t x;
    std::memcpy(&x, p, 2);
    return x;
}
static void wr16(uint8_t * p, uint16_t x) { std::memcpy(p, &x, 2); }
static float h2f_half_bits(uint16_t b) { return h2f(b); }

static int raw_row_bytes(int qtype, int K) { return (K / 256) * (qtype == 12 ? 144 : 136); }

// Random native bank: every header is overwritten with valid finite
// scale/dmin fields; the payload bytes stay pseudo-random (arbitrary nibble
// indices are valid for both Q4_K and IQ4_XS).
static std::vector<uint8_t> make_raw_plane(int qtype, int slots, int N, int K, uint32_t seed) {
    const int rb = raw_row_bytes(qtype, K);
    const size_t plane = (size_t)N * (size_t)rb;
    std::vector<uint8_t> bank((size_t)slots * plane);
    uint32_t x = seed ? seed : 0x9e3779b9u;
    for (size_t i = 0; i < bank.size(); i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        bank[i] = (uint8_t)(x >> 7);
    }
    for (int s = 0; s < slots; s++)
        for (int n = 0; n < N; n++)
            for (int b = 0; b < K / 256; b++) {
                uint8_t * blk = bank.data() + (size_t)s * plane + (size_t)n * (size_t)rb +
                                (size_t)b * (size_t)(qtype == 12 ? 144 : 136);
                if (qtype == 12) {
                    wr16(blk + 0, f2h(0.002f + 0.0005f * (float)((s * 7 + n * 3 + b) % 23)));
                    wr16(blk + 2, f2h(0.001f + 0.0003f * (float)((s * 5 + n * 7 + b) % 19)));
                    for (int i = 0; i < 12; i++) {
                        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                        blk[4 + i] = (uint8_t)(x >> 11);
                    }
                } else {
                    wr16(blk + 0, f2h(0.0015f + 0.0004f * (float)((s * 7 + n * 3 + b) % 23)));
                    const uint32_t xh = (x << 3) ^ 0x5a5au;
                    wr16(blk + 2, (uint16_t)xh);
                    for (int i = 0; i < 4; i++) {
                        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                        blk[4 + i] = (uint8_t)(x >> 9);
                    }
                }
            }
    return bank;
}

static double raw_dot_row(const uint8_t * row, int qtype, const int8_t * xqrow, const uint16_t * asa,
                          const float * xs, int K) {
    const int ng = K / 32;
    double acc = 0.0;
    for (int g = 0; g < ng; g++) {
        const int b = g >> 3, sb = g & 7;
        const int8_t * xg = xqrow + (size_t)g * 32;
        const double a = (double)h2f(asa[g]);
        if (qtype == 12) {
            const uint8_t * blk = row + (size_t)b * 144;
            const double d = (double)h2f(rd16(blk));
            const double dm = (double)h2f(rd16(blk + 2));
            const uint8_t * sc = blk + 4;
            int sc8 = 0, mi8 = 0;
            if (sb < 4) {
                sc8 = sc[sb] & 63;
                mi8 = sc[sb + 4] & 63;
            } else {
                const uint8_t qsb = sc[sb];
                const uint8_t qs4 = sc[sb + 4];
                const uint8_t qm4 = sc[sb - 4];
                sc8 = (int)((qs4 & 15u) | ((qm4 >> 6) << 4));
                mi8 = (int)((qs4 >> 4) | ((qsb >> 6) << 4));
            }
            const uint8_t * qs = blk + 16 + (sb >> 1) * 32;
            const int sh = (sb & 1) ? 4 : 0;
            long dot = 0;
            for (int k = 0; k < 32; k++) dot += (long)((qs[k] >> sh) & 15) * (long)xg[k];
            acc += a * (d * (double)sc8 * (double)dot - dm * (double)mi8 * (double)xs[g]);
        } else {
            const uint8_t * blk = row + (size_t)b * 136;
            const double d = (double)h2f(rd16(blk));
            const uint32_t scales_h = (uint32_t)rd16(blk + 2);
            const uint8_t * sl = blk + 4;
            const int ib = sb;
            const int ls = (int)(((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) |
                                 (((scales_h >> (2 * ib)) & 3u) << 4));
            const uint8_t * qs = blk + 8 + sb * 16;
            long dot = 0;
            for (int j = 0; j < 16; j++) {
                dot += (long)kIq4Lut[qs[j] & 15] * (long)xg[j];
                dot += (long)kIq4Lut[qs[j] >> 4] * (long)xg[16 + j];
            }
            acc += a * d * (double)(ls - 32) * (double)dot;
        }
    }
    return acc;
}

// Reference fused quantized epilogue for one pair row: returns the f32 value
// and writes the expected per-32-group q8/asa/xs.
static void quant_ref(const float * vrow, int n_ff, int8_t * qref, uint16_t * asaref, float * xsref) {
    const int ng = n_ff / 32;
    for (int cb = 0; cb < ng; cb++) {
        float mx = 0.f;
        for (int c = 0; c < 32; c++) mx = std::max(mx, std::fabs(vrow[cb * 32 + c]));
        const float sc = mx > 0.f ? mx / 127.f : 0.f;
        const float inv = sc > 0.f ? 127.f / mx : 0.f;
        int sum = 0;
        for (int c = 0; c < 32; c++) {
            int qi = (int)std::round(vrow[cb * 32 + c] * inv);
            qi = std::max(-127, std::min(127, qi));
            qref[cb * 32 + c] = (int8_t)qi;
            sum += qi;
        }
        asaref[cb] = sc > 0.f ? f2h(sc) : 0;
        xsref[cb] = (float)sum;
    }
}

static bool test_decode_case(sycl::queue & q, int qtype, bool ord) {
    const int K = 512, N = 96, E = 5, top_k = 2, np = 8, n_tok = 4;
    const int rb = raw_row_bytes(qtype, K);
    const size_t plane = (size_t)N * (size_t)rb;
    const int slots = 5;
    std::vector<uint8_t> bg_h = make_raw_plane(qtype, slots, N, K, 0x11112222u ^ (uint32_t)qtype);
    std::vector<uint8_t> bu_h = make_raw_plane(qtype, slots, N, K, 0x33334444u ^ (uint32_t)qtype);
    const int smap_h[E] = {2, 0, -1, 1, 4};
    const int ids_h[np] = {0, 1, 2, 3, 4, 0, 1, 3};
    int pair_h[np];
    for (int i = 0; i < np; i++) pair_h[i] = (i * 3 + 1) % np;
    std::vector<int8_t> xq((size_t)n_tok * K);
    std::vector<uint16_t> asa((size_t)n_tok * (K / 32));
    std::vector<float> xs((size_t)n_tok * (K / 32));
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (auto & v : xq) v = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < K / 32; g++) {
            asa[(size_t)r * (K / 32) + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + (size_t)g * 32 + k];
            xs[(size_t)r * (K / 32) + g] = (float)s;
        }
    uint8_t *dg = sycl::malloc_device<uint8_t>((size_t)slots * plane, q);
    uint8_t *du = sycl::malloc_device<uint8_t>((size_t)slots * plane, q);
    int32_t *dsm = sycl::malloc_device<int32_t>(E, q);
    int32_t *dids = sycl::malloc_device<int32_t>(np, q);
    int32_t *dpair = sycl::malloc_device<int32_t>(np, q);
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    int8_t *o_xq = sycl::malloc_device<int8_t>((size_t)np * N, q);
    uint16_t *o_asa = sycl::malloc_device<uint16_t>((size_t)np * (N / 32), q);
    float *o_xs = sycl::malloc_device<float>((size_t)np * (N / 32), q);
    float *o_h = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(dg, bg_h.data(), bg_h.size());
    q.memcpy(du, bu_h.data(), bu_h.size());
    q.memcpy(dsm, smap_h, sizeof(smap_h));
    q.memcpy(dids, ids_h, sizeof(ids_h));
    q.memcpy(dpair, pair_h, sizeof(pair_h));
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.wait();
    const bool ok = si::moe_raw_gateup_siluq_launch(
            q, dg, du, plane, plane, dsm, dids, ord ? dpair : nullptr, np, dxq, dasa, dxs, K, N, o_xq,
            o_asa, o_xs, o_h, N, top_k, (uint32_t)qtype);
    q.wait();
    if (!ok) {
        std::printf("test_moe_raw_native decode q%d ord=%d DECLINED\n", qtype, (int)ord);
        return false;
    }
    std::vector<float> hh((size_t)np * N);
    std::vector<int8_t> qh((size_t)np * N);
    std::vector<uint16_t> ash((size_t)np * (N / 32));
    std::vector<float> xsh((size_t)np * (N / 32));
    q.memcpy(hh.data(), o_h, hh.size() * 4);
    q.memcpy(qh.data(), o_xq, qh.size());
    q.memcpy(ash.data(), o_asa, ash.size() * 2);
    q.memcpy(xsh.data(), o_xs, xsh.size() * 4);
    q.wait();
    double max_abs = 0, max_ref = 0;
    int max_qdiff = 0, bad_asa = 0, bad_xs = 0;
    for (int p = 0; p < np; p++) {
        const int e = ids_h[p];
        const int slot = smap_h[e];
        const int arow = p / top_k;
        std::vector<float> vrow(N, 0.f);
        if (slot >= 0) {
            const uint8_t * gbase = bg_h.data() + (size_t)slot * plane;
            const uint8_t * ubase = bu_h.data() + (size_t)slot * plane;
            for (int c = 0; c < N; c++) {
                const double gv = raw_dot_row(gbase + (size_t)c * (size_t)rb, qtype,
                                              xq.data() + (size_t)arow * K,
                                              asa.data() + (size_t)arow * (K / 32),
                                              xs.data() + (size_t)arow * (K / 32), K);
                const double uv = raw_dot_row(ubase + (size_t)c * (size_t)rb, qtype,
                                              xq.data() + (size_t)arow * K,
                                              asa.data() + (size_t)arow * (K / 32),
                                              xs.data() + (size_t)arow * (K / 32), K);
                vrow[(size_t)c] = (float)(siluf((float)gv) * (float)uv);
            }
        }
        std::vector<int8_t> qref(N);
        std::vector<uint16_t> asaref(N / 32);
        std::vector<float> xsref(N / 32);
        quant_ref(vrow.data(), N, qref.data(), asaref.data(), xsref.data());
        for (int c = 0; c < N; c++) {
            const double got = (double)hh[(size_t)p * N + c];
            const double ref = (double)vrow[(size_t)c];
            max_abs = std::max(max_abs, std::fabs(got - ref));
            max_ref = std::max(max_ref, std::fabs(ref));
            max_qdiff = std::max(max_qdiff, std::abs((int)qh[(size_t)p * N + c] - (int)qref[(size_t)c]));
        }
        for (int cb = 0; cb < N / 32; cb++) {
            const float ga = h2f(ash[(size_t)p * (N / 32) + cb]);
            const float ra = h2f(asaref[(size_t)cb]);
            if (std::fabs(ga - ra) > 1e-3f + 2e-2f * std::fabs(ra)) bad_asa++;
            if (std::fabs(xsh[(size_t)p * (N / 32) + cb] - xsref[(size_t)cb]) > 2.0f) bad_xs++;
        }
    }
    std::printf("test_moe_raw_native decode q%d ord=%d max|d|=%.6g max|ref|=%.6g rel=%.3g max_qdiff=%d bad_asa=%d bad_xs=%d\n",
                qtype, (int)ord, max_abs, max_ref, max_ref > 0 ? max_abs / max_ref : 0.0, max_qdiff, bad_asa,
                bad_xs);
    bool pass = max_ref > 0 ? (max_abs / max_ref < 5e-3) : (max_abs < 1e-3);
    pass = pass && max_qdiff <= 1 && bad_asa == 0 && bad_xs == 0;
    if (ord && pass) {
        {
            std::vector<float> h0((size_t)np * N);
            std::vector<int8_t> q0((size_t)np * N);
            si::moe_raw_gateup_siluq_launch(q, dg, du, plane, plane, dsm, dids, nullptr, np, dxq, dasa, dxs,
                                            K, N, o_xq, o_asa, o_xs, o_h, N, top_k, (uint32_t)qtype);
            q.memcpy(h0.data(), o_h, h0.size() * 4);
            q.memcpy(q0.data(), o_xq, q0.size());
            q.wait();
            float md = 0.f;
            for (size_t i = 0; i < h0.size(); i++) md = std::max(md, std::fabs(h0[i] - hh[i]));
            int bq = 0;
            for (size_t i = 0; i < q0.size(); i++) bq += (q0[i] != qh[i]);
            if (md > 1e-5f || bq > 0) {
                std::printf("  ord mismatch vs non-ord: max|h|=%.3g qdiff=%d\n", md, bq);
                pass = false;
            }
        }
    }
    sycl::free(dg, q); sycl::free(du, q); sycl::free(dsm, q); sycl::free(dids, q); sycl::free(dpair, q);
    sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(o_xq, q); sycl::free(o_asa, q);
    sycl::free(o_xs, q); sycl::free(o_h, q);
    return pass;
}

static bool test_prefill_case(sycl::queue & q, int qtype, int variant) {
    const int K = 512, N = 64, E = 4, top_k = 2, counts[E] = {17, 5, 13, 7};
    int np = 0;
    for (int i = 0; i < E; i++) np += counts[i];
    const int n_tok = (np + top_k - 1) / top_k;
    const int rb = raw_row_bytes(qtype, K);
    const size_t plane = (size_t)N * (size_t)rb;
    const int slots = 4;
    std::vector<uint8_t> bg_h = make_raw_plane(qtype, slots, N, K, 0x55556666u ^ (uint32_t)qtype);
    std::vector<uint8_t> bu_h = make_raw_plane(qtype, slots, N, K, 0x77778888u ^ (uint32_t)qtype);
    const int smap_h[E] = {2, -1, 3, 1};
    int off_h[E + 1] = {0, 0, 0, 0, 0};
    for (int e = 0; e < E; e++) off_h[e + 1] = off_h[e] + counts[e];
    std::vector<int32_t> pair_h(np);
    for (int p = 0; p < np; p++) pair_h[(size_t)p] = (int32_t)(((long long)p * 19 + 3) % np);
    std::vector<int8_t> xq((size_t)n_tok * K);
    std::vector<uint16_t> asa((size_t)n_tok * (K / 32));
    std::vector<float> xs((size_t)n_tok * (K / 32));
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (auto & v : xq) v = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < n_tok; r++)
        for (int g = 0; g < K / 32; g++) {
            asa[(size_t)r * (K / 32) + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + (size_t)g * 32 + k];
            xs[(size_t)r * (K / 32) + g] = (float)s;
        }
    const float sentinel = 12345.f;
    std::vector<float> h_h((size_t)np * N, sentinel);
    uint8_t *dg = sycl::malloc_device<uint8_t>((size_t)slots * plane, q);
    uint8_t *du = sycl::malloc_device<uint8_t>((size_t)slots * plane, q);
    int32_t *doff = sycl::malloc_device<int32_t>(E + 1, q);
    int32_t *dsm = sycl::malloc_device<int32_t>(E, q);
    int32_t *dpair = sycl::malloc_device<int32_t>(np, q);
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    float *dgu = sycl::malloc_device<float>((size_t)np * 2 * N, q);
    float *dh = sycl::malloc_device<float>((size_t)np * N, q);
    q.memcpy(dg, bg_h.data(), bg_h.size());
    q.memcpy(du, bu_h.data(), bu_h.size());
    q.memcpy(doff, off_h, sizeof(off_h));
    q.memcpy(dsm, smap_h, sizeof(smap_h));
    q.memcpy(dpair, pair_h.data(), pair_h.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    q.memcpy(dh, h_h.data(), h_h.size() * 4);
    q.wait();
    std::string venv = qtype == 12 ? "PF_Q4_DPAS_OCL_Q4_V" : "PF_Q4_DPAS_OCL_IQ4_V";
    const char *old_v = std::getenv(venv.c_str());
    std::string saved = old_v ? old_v : "";
    setenv(venv.c_str(), std::to_string(variant).c_str(), 1);
    const bool ok = qtype == 12
                            ? si::moe_dpas_ocl_gate_up_q4_layer_launch(
                                      q, dg, plane, du, plane, dsm, doff, E, dpair, dxq, dasa, dxs, dgu, dh,
                                      N, np + 512, K, N, np, top_k)
                            : si::moe_dpas_ocl_gate_up_iq4xs_layer_launch(
                                      q, dg, plane, du, plane, dsm, doff, E, dpair, dxq, dasa, dxs, dgu, dh,
                                      N, np + 512, K, N, np, top_k);
    q.wait();
    if (old_v)
        setenv(venv.c_str(), saved.c_str(), 1);
    else
        unsetenv(venv.c_str());
    if (!ok) {
        std::printf("test_moe_raw_native prefill q%d v%d DECLINED\n", qtype, variant);
        sycl::free(dg, q); sycl::free(du, q); sycl::free(doff, q); sycl::free(dsm, q);
        sycl::free(dpair, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
        sycl::free(dgu, q); sycl::free(dh, q);
        return false;
    }
    q.memcpy(h_h.data(), dh, h_h.size() * 4);
    q.wait();
    double max_abs = 0, max_ref = 0;
    int bad_unwritten = 0;
    for (int e = 0; e < E; e++) {
        const int slot = smap_h[e];
        for (int p0 = off_h[e]; p0 < off_h[e + 1]; p0++) {
            const int pid = pair_h[(size_t)p0];
            const int arow = pid / top_k;
            if (slot < 0) {
                for (int c = 0; c < N; c++)
                    if (h_h[(size_t)pid * N + c] != sentinel) bad_unwritten++;
                continue;
            }
            const uint8_t * gbase = bg_h.data() + (size_t)slot * plane;
            const uint8_t * ubase = bu_h.data() + (size_t)slot * plane;
            for (int c = 0; c < N; c++) {
                const double gv = raw_dot_row(gbase + (size_t)c * (size_t)rb, qtype,
                                              xq.data() + (size_t)arow * K,
                                              asa.data() + (size_t)arow * (K / 32),
                                              xs.data() + (size_t)arow * (K / 32), K);
                const double uv = raw_dot_row(ubase + (size_t)c * (size_t)rb, qtype,
                                              xq.data() + (size_t)arow * K,
                                              asa.data() + (size_t)arow * (K / 32),
                                              xs.data() + (size_t)arow * (K / 32), K);
                const double ref = (double)siluf((float)gv) * uv;
                const double got = (double)h_h[(size_t)pid * N + c];
                max_abs = std::max(max_abs, std::fabs(got - ref));
                max_ref = std::max(max_ref, std::fabs(ref));
            }
        }
    }
    const double rel = max_ref > 0 ? max_abs / max_ref : 0.0;
    std::printf("test_moe_raw_native prefill q%d v%d max|d|=%.6g max|ref|=%.6g rel=%.3g bad_sentinel=%d\n",
                qtype, variant, max_abs, max_ref, rel, bad_unwritten);
    bool pass = rel < 3e-3 && bad_unwritten == 0;
    sycl::free(dg, q); sycl::free(du, q); sycl::free(doff, q); sycl::free(dsm, q);
    sycl::free(dpair, q); sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q);
    sycl::free(dgu, q); sycl::free(dh, q);
    return pass;
}

template <class F>
static double time_ms(sycl::queue & q, F fn, int reps) {
    fn();
    fn();
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) fn();
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

static void make_u4_bank(std::vector<uint8_t> & bank, int E, int N, int K, bool cb4) {
    const int N2 = 2 * N, ng = K / 32;
    const size_t vb = (size_t)N2 * (size_t)(K / 2);
    const size_t sb = (size_t)ng * (size_t)N2 * 2;
    const size_t gp = vb + 2 * sb;
    bank.resize((size_t)E * gp);
    for (size_t i = 0; i < bank.size(); i++) bank[i] = (uint8_t)((i * 37u + (i >> 8) * 11u + 7u) & 0xffu);
    for (int e = 0; e < E; e++) {
        uint16_t * scp = (uint16_t *)(bank.data() + (size_t)e * gp + vb);
        uint16_t * ofp = (uint16_t *)(bank.data() + (size_t)e * gp + vb + sb);
        for (int g = 0; g < ng; g++)
            for (int n = 0; n < N2; n++) {
                scp[(size_t)g * N2 + n] = f2h(0.01f + 0.002f * (float)((e * 3 + g * 5 + n * 7) % 23));
                ofp[(size_t)g * N2 + n] = cb4 ? 0 : f2h(-0.004f + 0.0004f * (float)((e + g * 2 + n * 13) % 21));
            }
    }
}

static void bench_decode(sycl::queue & q, const char * tag, int qtype) {
    const int E = 256, K = 2048, N = 512, N2 = 2 * N, top_k = 8;
    const int rb = raw_row_bytes(qtype, K);
    const size_t plane = (size_t)N * (size_t)rb;
    const int max_np = 64, max_tok = max_np / top_k;
    std::vector<uint8_t> bg_h = make_raw_plane(qtype, E, N, K, 0x1111a000u ^ (uint32_t)qtype);
    std::vector<uint8_t> bu_h = make_raw_plane(qtype, E, N, K, 0x2222b000u ^ (uint32_t)qtype);
    std::vector<uint8_t> u4_h;
    make_u4_bank(u4_h, E, N, K, qtype == 23);
    uint8_t *dg = sycl::malloc_device<uint8_t>(bg_h.size(), q);
    uint8_t *du = sycl::malloc_device<uint8_t>(bu_h.size(), q);
    uint8_t *d4 = sycl::malloc_device<uint8_t>(u4_h.size(), q);
    const size_t u4_gp = u4_h.size() / (size_t)E;
    q.memcpy(dg, bg_h.data(), bg_h.size());
    q.memcpy(du, bu_h.data(), bu_h.size());
    q.memcpy(d4, u4_h.data(), u4_h.size());
    std::vector<int32_t> ids_h(max_np);
    for (int p = 0; p < max_np; p++) ids_h[(size_t)p] = (p * 37 + (p / top_k) * 101) % E;
    std::vector<int32_t> smap_h(E);
    for (int e = 0; e < E; e++) smap_h[(size_t)e] = e;
    int32_t *dsm = sycl::malloc_device<int32_t>(E, q);
    int32_t *dids = sycl::malloc_device<int32_t>(max_np, q);
    std::vector<int32_t> off_h(E + 1, 0), pair_h(max_np), active_h(E), nact_h(1, 0);
    int32_t *doff = sycl::malloc_device<int32_t>(E + 1, q);
    int32_t *dpair = sycl::malloc_device<int32_t>(max_np, q);
    int32_t *dactive = sycl::malloc_device<int32_t>(E, q);
    int32_t *dnact = sycl::malloc_device<int32_t>(1, q);
    std::vector<int8_t> xq((size_t)max_tok * K);
    std::vector<uint16_t> asa((size_t)max_tok * (K / 32));
    std::vector<float> xs((size_t)max_tok * (K / 32));
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (auto & v : xq) v = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < max_tok; r++)
        for (int g = 0; g < K / 32; g++) {
            asa[(size_t)r * (K / 32) + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + (size_t)g * 32 + k];
            xs[(size_t)r * (K / 32) + g] = (float)s;
        }
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    q.memcpy(dsm, smap_h.data(), smap_h.size() * 4);
    q.memcpy(dids, ids_h.data(), ids_h.size() * 4);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    int8_t *o_xq = sycl::malloc_device<int8_t>((size_t)max_np * N, q);
    uint16_t *o_asa = sycl::malloc_device<uint16_t>((size_t)max_np * (N / 32), q);
    float *o_xs = sycl::malloc_device<float>((size_t)max_np * (N / 32), q);
    float *o_h = sycl::malloc_device<float>((size_t)max_np * N, q);
    q.wait();
    const int nps[5] = {8, 16, 24, 32, 64};
    std::printf("bench_decode %s q%d E=%d N=%d K=%d\n", tag, qtype, E, N, K);
    for (int mi = 0; mi < 5; mi++) {
        const int np = nps[mi];
        const int ntok = np / top_k;
        for (int e = 0; e < E; e++) off_h[(size_t)e + 1] = 0;
        for (int p = 0; p < np; p++) off_h[(size_t)ids_h[(size_t)p] + 1]++;
        for (int e = 0; e < E; e++) off_h[(size_t)e + 1] += off_h[(size_t)e];
        int nact = 0;
        for (int e = 0; e < E; e++) {
            if (off_h[(size_t)e + 1] > off_h[(size_t)e]) active_h[(size_t)nact++] = e;
        }
        nact_h[0] = nact;
        for (int p = 0; p < np; p++) pair_h[(size_t)p] = (p * 17 + 3) % np;
        q.memcpy(doff, off_h.data(), off_h.size() * 4);
        q.memcpy(dpair, pair_h.data(), pair_h.size() * 4);
        q.memcpy(dactive, active_h.data(), active_h.size() * 4);
        q.memcpy(dnact, nact_h.data(), 4);
        q.wait();
        const double macs = (double)np * (double)K * (double)N2;
        auto raw_fn = [&]() {
            si::moe_raw_gateup_siluq_launch(q, dg, du, plane, plane, dsm, dids, nullptr, np, dxq, dasa, dxs,
                                            K, N, o_xq, o_asa, o_xs, o_h, N, top_k, (uint32_t)qtype);
        };
        auto u4_fn = [&]() {
            if (qtype == 23)
                si::moe_cb4_gateup_siluq_launch(q, d4, u4_gp, dsm, dids, np, dxq, dasa, dxs, K, N, o_xq,
                                                o_asa, o_xs, o_h, N, top_k);
            else
                si::moe_u4_gateup_siluq_launch(q, d4, u4_gp, dsm, dids, np, dxq, dasa, dxs, K, N, o_xq,
                                               o_asa, o_xs, o_h, N, top_k);
        };
        auto old_fn = [&]() {
            si::moe_grp_gate_up_launch(q, dg, du, dsm, plane, plane, doff, dpair, dactive, dnact, nact, E, np,
                                       dxq, dasa, dxs, o_h, N, K, N, top_k, (uint32_t)qtype,
                                       (uint32_t)qtype, true);
            si::moe_actq_launch(q, o_h, N, np, N, o_xq, o_asa, o_xs);
        };
        const double t_raw = time_ms(q, raw_fn, 40);
        const double t_u4 = time_ms(q, u4_fn, 40);
        const double t_old = time_ms(q, old_fn, 15);
        std::printf("  np=%2d tokens=%d: old %.4f ms (%.2f T-MAC/s) u4 %.4f ms (%.2f) native %.4f ms (%.2f)\n",
                    np, ntok, t_old, macs / (t_old * 1e-3) / 1e12, t_u4, macs / (t_u4 * 1e-3) / 1e12, t_raw,
                    macs / (t_raw * 1e-3) / 1e12);
    }
    sycl::free(dg, q); sycl::free(du, q); sycl::free(d4, q); sycl::free(dsm, q); sycl::free(dids, q);
    sycl::free(doff, q); sycl::free(dpair, q); sycl::free(dactive, q); sycl::free(dnact, q);
    sycl::free(dxq, q); sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(o_xq, q); sycl::free(o_asa, q);
    sycl::free(o_xs, q); sycl::free(o_h, q);
}

static void bench_prefill(sycl::queue & q, const char * tag, int qtype) {
    const int E = 256, K = 2048, N = 512, N2 = 2 * N, top_k = 8;
    const int rb = raw_row_bytes(qtype, K);
    const size_t plane = (size_t)N * (size_t)rb;
    std::vector<uint8_t> bg_h = make_raw_plane(qtype, E, N, K, 0x4444c000u ^ (uint32_t)qtype);
    std::vector<uint8_t> bu_h = make_raw_plane(qtype, E, N, K, 0x5555d000u ^ (uint32_t)qtype);
    std::vector<uint8_t> u4_h;
    make_u4_bank(u4_h, E, N, K, qtype == 23);
    uint8_t *dg = sycl::malloc_device<uint8_t>(bg_h.size(), q);
    uint8_t *du = sycl::malloc_device<uint8_t>(bu_h.size(), q);
    uint8_t *d4 = sycl::malloc_device<uint8_t>(u4_h.size(), q);
    const size_t u4_gp = u4_h.size() / (size_t)E;
    q.memcpy(dg, bg_h.data(), bg_h.size());
    q.memcpy(du, bu_h.data(), bu_h.size());
    q.memcpy(d4, u4_h.data(), u4_h.size());
    const int max_np = 8192, max_tok = max_np / top_k;
    std::vector<int32_t> smap_h(E);
    for (int e = 0; e < E; e++) smap_h[(size_t)e] = e;
    int32_t *dsm = sycl::malloc_device<int32_t>(E, q);
    q.memcpy(dsm, smap_h.data(), smap_h.size() * 4);
    std::vector<int8_t> xq((size_t)max_tok * K);
    std::vector<uint16_t> asa((size_t)max_tok * (K / 32));
    std::vector<float> xs((size_t)max_tok * (K / 32));
    uint32_t seed = 0x12345678u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (auto & v : xq) v = (int8_t)((int)(rnd() % 201) - 100);
    for (int r = 0; r < max_tok; r++)
        for (int g = 0; g < K / 32; g++) {
            asa[(size_t)r * (K / 32) + g] = f2h(0.01f + 0.002f * (float)(rnd() % 20));
            int s = 0;
            for (int k = 0; k < 32; k++) s += xq[(size_t)r * K + (size_t)g * 32 + k];
            xs[(size_t)r * (K / 32) + g] = (float)s;
        }
    int8_t *dxq = sycl::malloc_device<int8_t>(xq.size(), q);
    uint16_t *dasa = sycl::malloc_device<uint16_t>(asa.size(), q);
    float *dxs = sycl::malloc_device<float>(xs.size(), q);
    q.memcpy(dxq, xq.data(), xq.size());
    q.memcpy(dasa, asa.data(), asa.size() * 2);
    q.memcpy(dxs, xs.data(), xs.size() * 4);
    int32_t *doff = sycl::malloc_device<int32_t>(E + 1, q);
    int32_t *dpair = sycl::malloc_device<int32_t>(max_np, q);
    int32_t *dactive = sycl::malloc_device<int32_t>(E, q);
    int32_t *dnact = sycl::malloc_device<int32_t>(1, q);
    float *dgu = sycl::malloc_device<float>((size_t)max_np * N2, q);
    float *dh = sycl::malloc_device<float>((size_t)max_np * N, q);
    std::vector<int32_t> pairs_h(max_np);
    for (int p = 0; p < max_np; p++) pairs_h[(size_t)p] = p;
    q.wait();
    const int ms[5] = {100, 200, 400, 800, 1024};
    std::printf("bench_prefill %s q%d E=%d N=%d K=%d\n", tag, qtype, E, N, K);
    for (int mi = 0; mi < 5; mi++) {
        const int ntok = ms[mi], np = ntok * top_k;
        // Deterministic skewed routing histogram: every expert active, hot
        // experts (e%37==0 -> 8x, e%7==0 -> 3x) like the 35B router.
        std::vector<double> w(E);
        double wsum = 0;
        for (int e = 0; e < E; e++) {
            w[(size_t)e] = (e % 37 == 0) ? 8.0 : ((e % 7 == 0) ? 3.0 : 1.0);
            wsum += w[(size_t)e];
        }
        std::vector<int32_t> off_h(E + 1, 0);
        int used = 0;
        for (int e = 0; e < E; e++) {
            int c = (int)std::floor((double)np * w[(size_t)e] / wsum);
            off_h[(size_t)e + 1] = off_h[(size_t)e] + c;
            used += c;
        }
        for (int e = 0; e < E && used < np; e++) {
            off_h[(size_t)e + 1]++;
            used++;
        }
        std::vector<int32_t> active_h(E), nact_h(1, 0);
        int nact = 0;
        for (int e = 0; e < E; e++)
            if (off_h[(size_t)e + 1] > off_h[(size_t)e]) active_h[(size_t)nact++] = e;
        nact_h[0] = nact;
        q.memcpy(doff, off_h.data(), off_h.size() * 4);
        q.memcpy(dpair, pairs_h.data(), (size_t)np * 4);
        q.memcpy(dactive, active_h.data(), active_h.size() * 4);
        q.memcpy(dnact, nact_h.data(), 4);
        q.wait();
        const double macs = (double)np * (double)K * (double)N2;
        auto native_fn = [&]() {
            if (qtype == 12)
                si::moe_dpas_ocl_gate_up_q4_layer_launch(q, dg, plane, du, plane, dsm, doff, E, dpair,
                                                         dxq, dasa, dxs, dgu, dh, N, np + 512, K, N, np,
                                                         top_k);
            else
                si::moe_dpas_ocl_gate_up_iq4xs_layer_launch(q, dg, plane, du, plane, dsm, doff, E, dpair,
                                                           dxq, dasa, dxs, dgu, dh, N, np + 512, K, N, np,
                                                           top_k);
        };
        auto u4_fn = [&]() {
            si::moe_dpas_ocl_gate_up_layer_launch(q, d4, u4_gp, doff, E, dpair, dxq, dasa, dxs, dgu, dh, N,
                                                  np + 512, K, N, np, top_k, qtype == 23);
        };
        auto old_fn = [&]() {
            si::moe_grp_gate_up_launch(q, dg, du, dsm, plane, plane, doff, dpair, dactive, dnact, nact, E, np,
                                       dxq, dasa, dxs, dh, N, K, N, top_k, (uint32_t)qtype,
                                       (uint32_t)qtype, false);
        };
        const double t_nat = time_ms(q, native_fn, 8);
        const double t_u4 = time_ms(q, u4_fn, 8);
        const double t_old = time_ms(q, old_fn, 5);
        std::printf("  tok=%4d np=%4d: old %7.3f ms (%.2f T-MAC/s) u4 %7.3f ms (%.2f) native %7.3f ms (%.2f)\n",
                    ntok, np, t_old, macs / (t_old * 1e-3) / 1e12, t_u4, macs / (t_u4 * 1e-3) / 1e12, t_nat,
                    macs / (t_nat * 1e-3) / 1e12);
    }
    sycl::free(dg, q); sycl::free(du, q); sycl::free(d4, q); sycl::free(dsm, q); sycl::free(dxq, q);
    sycl::free(dasa, q); sycl::free(dxs, q); sycl::free(doff, q); sycl::free(dpair, q);
    sycl::free(dactive, q); sycl::free(dnact, q); sycl::free(dgu, q); sycl::free(dh, q);
}

int main(int argc, char ** argv) {
    sycl::queue q{sycl::gpu_selector_v};
    const bool a770 = std::strcmp(si::dev::for_queue(q).key, "arc_a770") == 0;
    std::printf("test_moe_raw_native dev=%s key=%s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), si::dev::for_queue(q).key);
    bool ok = true;
    ok = ok && test_decode_case(q, 12, false);
    ok = ok && test_decode_case(q, 12, true);
    ok = ok && test_decode_case(q, 23, false);
    ok = ok && test_decode_case(q, 23, true);
    if (a770) {
        for (int v = 0; v < 6; v++) ok = ok && test_prefill_case(q, 12, v);
        for (int v = 0; v < 6; v++) ok = ok && test_prefill_case(q, 23, v);
        si::moe_dpas_ocl_release(q);
        q.wait();
    } else {
        std::printf("not an A770 - skipping OCL prefill kernel tests\n");
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const char * only = argc > 2 ? argv[2] : nullptr;
    if (bench) {
        if (!a770) {
            std::printf("bench skipped (not A770)\n");
        } else {
            const bool do_q4 = !only || std::strncmp(only, "q4", 2) == 0;
            const bool do_iq4 = !only || std::strncmp(only, "iq4", 3) == 0;
            const bool has_pd = only && (std::strchr(only, 'p') || std::strchr(only, 'd'));
            if (do_q4 && (!only || !has_pd || std::strchr(only, 'd')))
                bench_decode(q, "q4", 12);
            if (do_iq4 && (!only || !has_pd || std::strchr(only, 'd')))
                bench_decode(q, "iq4", 23);
            if (do_q4 && (!only || !has_pd || std::strchr(only, 'p')))
                bench_prefill(q, "q4", 12);
            if (do_iq4 && (!only || !has_pd || std::strchr(only, 'p')))
                bench_prefill(q, "iq4", 23);
            si::moe_dpas_ocl_release(q);
            q.wait();
        }
    }
    return ok ? 0 : 2;
}
