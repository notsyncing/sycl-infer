// Stage test for the new ds41 prefill/cache kernels: packed FP4 pack/gather
// against fp4_round, and the >16384-block candidate path.  All inputs are
// synthetic; the runner's model only supplies the device queue.
#include <cmath>
#include <random>
#include <vector>

#include "ds41_attn.h"
#include "ds41_ops.h"
#include "stage_tests.h"

using namespace si;

void stage_ds41_new_keys(stage_env & env) {
    sycl::queue & q = env.e.q;
    const int K = 64, block = 16, N = 3, E = 1;
    (void)E;
    const size_t rb = ds41_fp4_row_bytes(K, block);
    std::mt19937 rr(7733);
    std::normal_distribution<float> nd(0.f, 1.5f);
    std::vector<float> hv((size_t)N * K);
    for (float & v : hv) v = nd(rr);
    std::vector<uint8_t> packed((size_t)N * rb);
    for (int r = 0; r < N; r++) {
        std::vector<float> row(hv.begin() + (size_t)r * K, hv.begin() + (size_t)(r + 1) * K);
        float * dv = sycl::malloc_device<float>((size_t)K, q);
        uint8_t * dp = sycl::malloc_device<uint8_t>(rb, q);
        q.memcpy(dv, row.data(), (size_t)K * sizeof(float));
        ds41_fp4_pack_row_launch(q, dv, K, block, true, dp);
        q.memcpy(packed.data() + (size_t)r * rb, dp, rb).wait();
        sycl::free(dv, q);
        sycl::free(dp, q);
    }
    uint8_t * dpacked = sycl::malloc_device<uint8_t>(packed.size(), q);
    int32_t * dsel = sycl::malloc_device<int32_t>((size_t)N, q);
    float * dout = sycl::malloc_device<float>((size_t)N * K, q);
    std::vector<int32_t> sel = {2, 0, 1};
    q.memcpy(dpacked, packed.data(), packed.size());
    q.memcpy(dsel, sel.data(), (size_t)N * sizeof(int32_t));
    ds41_gather_fp4_launch(q, dpacked, rb, K, block, dsel, N, dout);
    std::vector<float> got((size_t)N * K);
    q.memcpy(got.data(), dout, got.size() * sizeof(float)).wait();
    // Reference: round each source row with the shared fp4_round kernel.
    std::vector<float> want((size_t)N * K);
    for (int r = 0; r < N; r++) {
        std::vector<float> row(hv.begin() + (size_t)r * K, hv.begin() + (size_t)(r + 1) * K);
        float * dr = sycl::malloc_device<float>((size_t)K, q);
        q.memcpy(dr, row.data(), (size_t)K * sizeof(float));
        ds41_fp4_round_launch(q, dr, K, block, true);
        q.memcpy(want.data() + (size_t)r * K, dr, (size_t)K * sizeof(float)).wait();
        sycl::free(dr, q);
    }
    std::vector<float> expect((size_t)N * K);
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < K; k++) {
            expect[(size_t)i * K + k] = want[(size_t)sel[i] * K + k];
        }
    }
    env.cmp("ds41_fp4_pack_gather", got, expect, 1e-5);

    const int cb = 8, nb = 17000, nvis = nb * cb, topk = 1024;
    std::vector<float> hs((size_t)nvis);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    for (float & v : hs) v = ud(rr);
    float * ds = sycl::malloc_device<float>((size_t)nvis, q);
    float * dbmax = sycl::malloc_device<float>((size_t)nb, q);
    int32_t * dids = sycl::malloc_device<int32_t>((size_t)nb, q);
    uint8_t * dkeep = sycl::malloc_device<uint8_t>((size_t)nb, q);
    int * dnb = sycl::malloc_device<int>((size_t)1, q);
    q.memcpy(ds, hs.data(), (size_t)nvis * sizeof(float));
    ds41_cand_blocks_big_launch(q, ds, nvis, cb, topk, dbmax, dids, dkeep, dnb);
    std::vector<uint8_t> keep((size_t)nb);
    q.memcpy(keep.data(), dkeep, (size_t)nb).wait();
    int cnt = 0;
    for (uint8_t v : keep) cnt += (v != 0);
    if (cnt != topk || !keep[(size_t)nb - 1]) {
        printf("ds41_cand_blocks_big: cnt=%d newest=%d FAIL\n", cnt, (int)keep[(size_t)nb - 1]);
        env.fails++;
    } else {
        printf("ds41_cand_blocks_big: n=%d topk=%d newest pinned OK\n", nb, topk);
    }
    sycl::free(dpacked, q);
    sycl::free(dsel, q);
    sycl::free(dout, q);
    sycl::free(ds, q);
    sycl::free(dbmax, q);
    sycl::free(dids, q);
    sycl::free(dkeep, q);
    sycl::free(dnb, q);
}
