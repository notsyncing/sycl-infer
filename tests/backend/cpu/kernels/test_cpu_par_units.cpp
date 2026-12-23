// Hermetic test for the host par() thread pool under concurrent and nested use.
//
// PF_Q4_PP runs two prefill stage threads and the qwen4exp host QSA selector
// calls par() from both; the pool used to share one job slot and clobber it.
// A nested par() from a pool task must also not deadlock or corrupt the outer
// job.  No model, no GPU.
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

#include "kernels/common.h"

using namespace si;

int main() {
    constexpr int kN = 1024;
    std::atomic<int> fails{0};
    auto worker = [&](int id) {
        for (int it = 0; it < 12; it++) {
            std::vector<int> a((size_t)kN, -1);
            par(kN, [&](int i) { a[(size_t)i] = i * 3 + id; });
            for (int i = 0; i < kN; i++) {
                if (a[(size_t)i] != i * 3 + id) {
                    fails.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
            // Nested par from inside a pool job: must run without touching the
            // parent job.
            par(16, [&](int j) {
                std::vector<int> b(8, -1);
                par(8, [&](int k) { b[(size_t)k] = j * 11 + k; });
                for (int k = 0; k < 8; k++) {
                    if (b[(size_t)k] != j * 11 + k) {
                        fails.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
    };
    std::thread t0(worker, 1), t1(worker, 2), t2(worker, 3);
    t0.join();
    t1.join();
    t2.join();
    const int nf = fails.load();
    std::printf("cpu_par concurrent+nested: threads=3 iters=12 n=%d fails=%d %s\n", kN, nf,
                nf == 0 ? "OK" : "FAIL");
    return nf == 0 ? 0 : 1;
}
