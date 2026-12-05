// Oracle for the SB128 grouped expert GEMM (`moe_grp_impl` with SB128=1),
// reached through `moe_grp_gate_up_launch` / `moe_grp_down_launch` on a decode.
//
// WHY THIS EXISTS.  SB128 changes how a lane reads a Q4_K superblock: instead
// of one 32-value group (4 bytes per lane, the same 32-byte block re-read for
// the even and the odd group) an 8-lane slice reads the whole 128-byte qs[]
// ONCE - lane l takes the uint4 at qs + 32*(l>>1) + 16*(l&1), whose 16 low
// nibbles are 16 values of group 2b and whose 16 high nibbles are 16 values of
// group 2b+1.  That is a pure accumulation-order change (the probe measured
// max|A-B| / max|A| = 5e-7 against the baseline), but a wrong nibble or block
// half is invisible to an argmax and only a dequantizer comparison catches it.
//
// This binary is SEPARATE from test_kernel_units_moe2 because `profile_flag`
// caches PF_MOE_SB128 on its first read, so the switch has to be set before any
// launch resolves it.  Setting it here also means a green run is proof the
// SB128 path (not the baseline) executed: `dec=true` and the auto decode tile
// (case 58 = one row per expert) select it.
//
// Oracle: every weight is dequantized by quant.h, multiplied by the int8
// activation times the f16 per-32-group scale that `moe_actq_launch` produced,
// and summed in double for the exact (pair, column) the kernel writes.
//
// Usage: test_moe_grp_sb128 [n_expert] [n_pairs] [n_embd] [n_ff_exp]
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels.h"
#include "quant.h"

using namespace si;
using namespace sycl;

namespace {

int g_fails = 0;

void fill_block_q4(block_q4_K & blk, std::mt19937 & rng) {
    // d/dmin powers of two and small integer scales keep every dequantized
    // weight exact in fp32, so the only error is the double-vs-fp32 order.
    const uint16_t d = ggml_float_to_half(ldexpf(1.f, -8));
    const uint16_t dm = ggml_float_to_half(ldexpf(1.f, -10));
    std::memcpy(&blk.d, &d, sizeof(d));
    std::memcpy(&blk.dmin, &dm, sizeof(dm));
    for (int i = 0; i < K_SCALE_SIZE; i++) {
        blk.scales[i] = (uint8_t)(rng() & 0xFF);
    }
    for (int i = 0; i < QK_K / 2; i++) {
        blk.qs[i] = (uint8_t)(rng() & 0xFF);
    }
}

} // namespace

int main(int argc, char ** argv) {
    setenv("PF_MOE_SB128", "1", 1); // before any launch reads profile_flag
    const int n_expert = argc > 1 ? atoi(argv[1]) : 2;
    const int n_pairs = argc > 2 ? atoi(argv[2]) : 2;
    const int n_embd = argc > 3 ? atoi(argv[3]) : 256; // K of gate/up, N of down
    const int n_ff = argc > 4 ? atoi(argv[4]) : 64;    // N of gate/up, K of down
    if ((n_embd % 256) != 0 || (n_ff % 32) != 0) {
        printf("test bug: gate/up K must be a multiple of 256 and N of 32\n");
        return 1;
    }
    if (n_pairs <= 0 || n_pairs > n_expert) {
        printf("test bug: n_pairs must be in 1..n_expert\n");
        return 1;
    }

    queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // ---- Q4_K bank: gate, up, down.  gate/up are [N=n_ff][K=n_embd], down is
    // [N=n_embd][K=n_ff], each expert slot padded (deliberately not tight).
    const int bs = (int)sizeof(block_q4_K);
    const int nsb_gu = n_embd / 256, nsb_dn = n_ff / 256;
    if ((n_ff % 256) != 0) {
        printf("test bug: down K (= n_ff) must be a multiple of 256\n");
        return 1;
    }
    const size_t row_gu = (size_t)nsb_gu * bs, row_dn = (size_t)nsb_dn * bs;
    const size_t slot_gu = (size_t)n_ff * row_gu + 64;
    const size_t slot_dn = (size_t)n_embd * row_dn + 64;
    std::vector<char> g((size_t)n_expert * slot_gu, 0), u((size_t)n_expert * slot_gu, 0),
        d((size_t)n_expert * slot_dn, 0);
    std::mt19937 rng(20261205);
    for (int e = 0; e < n_expert; e++) {
        for (int n = 0; n < n_ff; n++)
            for (int sb = 0; sb < nsb_gu; sb++) {
                fill_block_q4(*reinterpret_cast<block_q4_K *>(g.data() + (size_t)e * slot_gu + (size_t)n * row_gu +
                                                               (size_t)sb * bs),
                              rng);
                fill_block_q4(*reinterpret_cast<block_q4_K *>(u.data() + (size_t)e * slot_gu + (size_t)n * row_gu +
                                                               (size_t)sb * bs),
                              rng);
            }
        for (int n = 0; n < n_embd; n++)
            for (int sb = 0; sb < nsb_dn; sb++)
                fill_block_q4(*reinterpret_cast<block_q4_K *>(d.data() + (size_t)e * slot_dn + (size_t)n * row_dn +
                                                               (size_t)sb * bs),
                              rng);
    }
    // Reference weights, straight out of quant.h.
    auto deq = [&](const std::vector<char> & bank, size_t slot, size_t rowb, int nsb, int nRows, int K) {
        std::vector<float> out((size_t)n_expert * nRows * K, 0.f);
        std::vector<float> tmp(256);
        for (int e = 0; e < n_expert; e++)
            for (int n = 0; n < nRows; n++)
                for (int sb = 0; sb < nsb; sb++) {
                    const char * p = bank.data() + (size_t)e * slot + (size_t)n * rowb + (size_t)sb * bs;
                    dequantize_block_q4_K(reinterpret_cast<const block_q4_K *>(p), tmp.data());
                    std::memcpy(&out[((size_t)e * nRows + n) * K + sb * 256], tmp.data(), 256 * sizeof(float));
                }
        return out;
    };
    const std::vector<float> wg = deq(g, slot_gu, row_gu, nsb_gu, n_ff, n_embd);
    const std::vector<float> wu = deq(u, slot_gu, row_gu, nsb_gu, n_ff, n_embd);
    const std::vector<float> wd = deq(d, slot_dn, row_dn, nsb_dn, n_embd, n_ff);

    // ---- CSR: one pair per expert for the first n_pairs experts.
    std::vector<int32_t> off((size_t)n_expert + 1, 0), pair((size_t)n_pairs), active, nact(1), slot((size_t)n_expert);
    for (int e = 0; e < n_expert; e++) {
        slot[(size_t)e] = e;
        off[(size_t)e + 1] = off[(size_t)e] + (e < n_pairs ? 1 : 0);
        if (e < n_pairs) active.push_back(e);
    }
    for (int p = 0; p < n_pairs; p++) pair[(size_t)p] = p;
    nact[0] = n_pairs;

    // ---- activation rows (one per pair, top_k = 1 so a pair's token is itself).
    std::vector<float> x((size_t)n_pairs * n_embd);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    for (auto & v : x) v = uni(rng);

    void * d_g = malloc_device(g.size(), q);
    void * d_u = malloc_device(u.size(), q);
    void * d_d = malloc_device(d.size(), q);
    q.memcpy(d_g, g.data(), g.size()).wait();
    q.memcpy(d_u, u.data(), u.size()).wait();
    q.memcpy(d_d, d.data(), d.size()).wait();
    int8_t * d_xq = malloc_device<int8_t>((size_t)n_pairs * n_embd, q);
    uint16_t * d_asa = malloc_device<uint16_t>((size_t)n_pairs * (n_embd / 32), q);
    float * d_xs = malloc_device<float>((size_t)n_pairs * (n_embd / 32), q);
    float * d_x = malloc_device<float>(x.size(), q);
    int32_t * d_off = malloc_device<int32_t>(off.size(), q);
    int32_t * d_pair = malloc_device<int32_t>(pair.size(), q);
    int32_t * d_act = malloc_device<int32_t>(active.size(), q);
    int32_t * d_nact = malloc_device<int32_t>(nact.size(), q);
    int32_t * d_slot = malloc_device<int32_t>(slot.size(), q);
    float * d_h = malloc_device<float>((size_t)n_pairs * n_ff, q);
    float * d_acc = malloc_device<float>((size_t)n_pairs * n_embd, q);
    q.memcpy(d_x, x.data(), x.size() * sizeof(float)).wait();
    q.memcpy(d_off, off.data(), off.size() * 4).wait();
    q.memcpy(d_pair, pair.data(), pair.size() * 4).wait();
    q.memcpy(d_act, active.data(), active.size() * 4).wait();
    q.memcpy(d_nact, nact.data(), nact.size() * 4).wait();
    q.memcpy(d_slot, slot.data(), slot.size() * 4).wait();
    q.memset(d_h, 0, (size_t)n_pairs * n_ff * 4).wait();
    q.memset(d_acc, 0, (size_t)n_pairs * n_embd * 4).wait();

    moe_actq_launch(q, d_x, n_embd, n_pairs, n_embd, d_xq, d_asa, d_xs);
    q.wait();
    std::vector<int8_t> h_xq((size_t)n_pairs * n_embd);
    std::vector<uint16_t> h_asa((size_t)n_pairs * (n_embd / 32));
    q.memcpy(h_xq.data(), d_xq, h_xq.size()).wait();
    q.memcpy(h_asa.data(), d_asa, h_asa.size() * 2).wait();

    // ---- gate/up, decode shape (dec=true -> auto tile 58 -> SB128 path).
    const bool ok_gu = moe_grp_gate_up_launch(q, d_g, d_u, d_slot, slot_gu, slot_gu, d_off, d_pair, d_act, d_nact,
                                              n_pairs, n_expert, n_pairs, d_xq, d_asa, d_xs, d_h, n_ff, n_embd,
                                              n_ff, 1, 12, 12, true);
    q.wait();
    std::vector<float> h((size_t)n_pairs * n_ff);
    q.memcpy(h.data(), d_h, h.size() * 4).wait();

    // ---- down on the same activation (K = n_embd here, so requantize as down
    // would see it: the engine feeds the gate/up output, but for the oracle any
    // int8 activation row is valid - both sides use h_xq/h_asa).
    std::vector<float> xd((size_t)n_pairs * n_ff);
    for (auto & v : xd) v = uni(rng);
    int8_t * d_xq2 = malloc_device<int8_t>((size_t)n_pairs * n_ff, q);
    uint16_t * d_asa2 = malloc_device<uint16_t>((size_t)n_pairs * (n_ff / 32), q);
    float * d_xs2 = malloc_device<float>((size_t)n_pairs * (n_ff / 32), q);
    float * d_x2 = malloc_device<float>(xd.size(), q);
    q.memcpy(d_x2, xd.data(), xd.size() * 4).wait();
    moe_actq_launch(q, d_x2, n_ff, n_pairs, n_ff, d_xq2, d_asa2, d_xs2);
    q.wait();
    std::vector<int8_t> h_xq2((size_t)n_pairs * n_ff);
    std::vector<uint16_t> h_asa2((size_t)n_pairs * (n_ff / 32));
    q.memcpy(h_xq2.data(), d_xq2, h_xq2.size()).wait();
    q.memcpy(h_asa2.data(), d_asa2, h_asa2.size() * 2).wait();
    const bool ok_dn = moe_grp_down_launch(q, d_d, d_slot, slot_dn, d_off, d_pair, d_act, d_nact, n_pairs, n_expert,
                                           n_pairs, d_xq2, d_asa2, d_xs2, d_acc, n_embd, n_embd, n_ff, 12, true);
    q.wait();
    std::vector<float> acc((size_t)n_pairs * n_embd);
    q.memcpy(acc.data(), d_acc, acc.size() * 4).wait();

    if (!ok_gu || !ok_dn) {
        printf("SB128 grouped: FAIL  launcher declined (gu=%d dn=%d K_gate=%d N_gate=%d)\n", ok_gu, ok_dn, n_embd,
               n_ff);
        return 1;
    }

    // ---- oracle, judged by |diff| against sum|a*w| (cancellation is not error).
    auto expert_of = [&](int p) {
        for (int e = 0; e < n_expert; e++)
            if (p >= off[(size_t)e] && p < off[(size_t)e + 1]) return e;
        return -1;
    };
    double max_g = 0, q_g = 0;
    for (int p = 0; p < n_pairs; p++) {
        const int e = expert_of(p);
        for (int n = 0; n < n_ff; n++) {
            double rg = 0, ru = 0, sg = 0, su = 0;
            for (int k = 0; k < n_embd; k++) {
                const double a = (double)h_xq[(size_t)p * n_embd + k] *
                                 (double)ggml_half_to_float(h_asa[(size_t)p * (n_embd / 32) + k / 32]);
                const double wg_ = wg[((size_t)e * n_ff + n) * n_embd + k];
                const double wu_ = wu[((size_t)e * n_ff + n) * n_embd + k];
                rg += a * wg_;
                ru += a * wu_;
                sg += std::fabs(a * wg_);
                su += std::fabs(a * wu_);
            }
            const double got = h[(size_t)p * n_ff + n];
            const double ref = (1.0 / (1.0 + std::exp(-rg))) * rg * ru; // silu(g)*u
            max_g = std::max(max_g, std::fabs(got - ref));
            q_g = std::max(q_g, std::fabs(got - ref) / std::max(std::max(sg, su), 1e-12));
        }
    }
    double max_d = 0, q_d = 0;
    for (int p = 0; p < n_pairs; p++) {
        const int e = expert_of(p);
        for (int n = 0; n < n_embd; n++) {
            double ref = 0, sc = 0;
            for (int k = 0; k < n_ff; k++) {
                const double a = (double)h_xq2[(size_t)p * n_ff + k] *
                                 (double)ggml_half_to_float(h_asa2[(size_t)p * (n_ff / 32) + k / 32]);
                const double w = wd[((size_t)e * n_embd + n) * n_ff + k];
                ref += a * w;
                sc += std::fabs(a * w);
            }
            const double got = acc[(size_t)p * n_embd + n];
            max_d = std::max(max_d, std::fabs(got - ref));
            q_d = std::max(q_d, std::fabs(got - ref) / std::max(sc, 1e-12));
        }
    }
    const bool pass = q_g <= 1e-5 && q_d <= 1e-5;
    printf("SB128 grouped gate/up: %s  max|diff|=%.3e  max|d|/sum|a*w|=%.3e\n", q_g <= 1e-5 ? "OK" : "FAIL", max_g,
           q_g);
    printf("SB128 grouped down   : %s  max|diff|=%.3e  max|d|/sum|a*w|=%.3e\n", q_d <= 1e-5 ? "OK" : "FAIL", max_d,
           q_d);
    printf("  (%d experts, %d pairs, gate/up K=%d N=%d, down K=%d N=%d)\n", n_expert, n_pairs, n_embd, n_ff, n_ff,
           n_embd);
    if (!pass) {
        printf("  a lane's uint4 is qs+32*(lane>>1)+16*(lane&1): the low nibbles are\n"
               "  16 values of group 2b, the high nibbles 16 of group 2b+1.  Check the\n"
               "  block half (b = lane>>1) and the nibble select (h = lane&1).\n");
        g_fails++;
    }

    free(d_g, q); free(d_u, q); free(d_d, q); free(d_xq, q); free(d_asa, q); free(d_xs, q); free(d_x, q);
    free(d_xq2, q); free(d_asa2, q); free(d_xs2, q); free(d_x2, q);
    free(d_off, q); free(d_pair, q); free(d_act, q); free(d_nact, q); free(d_slot, q); free(d_h, q); free(d_acc, q);
    return g_fails == 0 ? 0 : 1;
}
