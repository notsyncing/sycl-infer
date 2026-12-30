// qwen4exp decode command graph vs the direct forward: the recorded replay
// must produce the same logits as the direct path.
//
// The graph is split into one command graph per contiguous device run of the
// layer loop (embedding+layers on dev0, layers on dev1, head on dev0) and
// replays them with a host-staged residual handoff between phases.  A phase
// that starts mid-stack must address its own KV slices and QSA cache entries:
// a phase-local attention index starting at 0 sent dev1's attention layers to
// dev0's KV pointers (wrong stream, slow cross-device reads).  This test feeds
// a fixed teacher-forced continuation after a prefill and compares the graph
// replay's logits bit-for-bit against the direct decode in the same engine.
//
// Requires a full-residency expert bank (the graph is only usable then) and a
// two-GPU layer split; it is registered as a ctest when SI_TEST_Q4_35B_MODEL is
// set.
//
// usage: test_q4_graph <model.gguf> [layer-map] [depth]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine.h"
#include "device/device_profile.h"

using namespace si;

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [layer-map] [depth]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * layer_map = argc > 2 ? argv[2] : "0-19:gpu.0,20-39:gpu.1";
    const int depth = argc > 3 ? atoi(argv[3]) : 128;
    if (depth < 8) {
        fprintf(stderr, "test_q4_graph: depth must be >= 8\n");
        return 2;
    }
    if (!si::env::str("PF_KV_TYPE")) {
        setenv("PF_KV_TYPE", "f16", 1);
    }
    // The two runs share a prompt; a prefix-cache hit could mask a graph bug.
    setenv("PF_PREFIX_CACHE", "0", 1);
    try {
        engine_config ec;
        ec.model_path = model_path;
        ec.max_seq = std::max(4096, depth + 4096);
        ec.n_blocks = (ec.max_seq + kBlockSize - 1) / kBlockSize + 8;
        ec.kv_cap_mb = -1;
        ec.max_slots = 1;
        ec.layer_map = layer_map;
        engine e(ec);

        const int nvoc = e.m.hp.n_vocab;
        {
            const char * dn_env = si::env::str("PF_DENSE_NATIVE");
            for (size_t d = 0; d < e.q4x_.q4_dense_native_.size(); d++) {
                const bool want =
                        dn_env ? std::atoi(dn_env) != 0 : si::dev::for_queue(e.dev_queue((int)d)).wt.dense_native != 0;
                if ((e.q4x_.q4_dense_native_[d] != 0) != want) {
                    fprintf(stderr, "test_q4_graph: dense-native flag mismatch on device %zu\n", d);
                    return 1;
                }
            }
            int ndn = 0;
            for (char v : e.q4x_.q4_dense_native_) {
                ndn += v ? 1 : 0;
            }
            fprintf(stderr, "[q4graph] dense stores: native devices=%d/%zu\n", ndn, e.q4x_.q4_dense_native_.size());
        }
        std::vector<int> base = e.tk.encode(
            "A graphics processing unit executes a matrix multiplication by tiling it into sub-blocks that fit "
            "in its on-chip memory. The arithmetic intensity of a quantized neural network is the ratio of "
            "multiply-accumulates to bytes moved, and on consumer hardware that ratio is usually below twenty.",
            /*parse_special=*/true);
        if (base.empty()) {
            fprintf(stderr, "test_q4_graph: empty prompt tokenisation\n");
            return 1;
        }
        std::vector<int> prompt;
        prompt.reserve((size_t)depth);
        while ((int)prompt.size() < depth) {
            for (int t : base) {
                if ((int)prompt.size() == depth) {
                    break;
                }
                prompt.push_back(t);
            }
        }
        const int NSTEPS = 8;
        std::vector<int> cont = e.tk.encode(" The capital of France is Paris, and the answer is", true);
        if (cont.size() < (size_t)NSTEPS) {
            fprintf(stderr, "test_q4_graph: continuation tokenised to %zu tokens (need %d)\n", cont.size(), NSTEPS);
            return 1;
        }
        cont.resize((size_t)NSTEPS);

        const int nblk = (depth + NSTEPS + kBlockSize - 1) / kBlockSize + 4;
        std::vector<int> blocks;
        for (int i = 0; i < nblk; i++) {
            const int b = e.alloc_block();
            if (b < 0) {
                fprintf(stderr, "test_q4_graph: KV pool exhausted\n");
                return 1;
            }
            blocks.push_back(b);
        }

        auto run = [&](bool graph, std::vector<float> & logits) {
            logits.assign((size_t)NSTEPS * (size_t)nvoc, 0.f);
            setenv("PF_Q4_DEC_GRAPH", graph ? "1" : "0", 1);
            e.reset_state();
            e.set_table(0, blocks);
            e.q.wait();
            e.prefill_text(prompt, 0, depth, 0);
            e.prefill_flush();
            e.sync_all();
            for (int s = 0; s < NSTEPS; s++) {
                int32_t tok = cont[(size_t)s];
                int32_t pos = depth + s;
                int32_t slot = 0;
                e.decode_batch(&tok, &pos, &slot, 1);
                e.sync_all();
                e.fetch_logits(0, logits.data() + (size_t)s * (size_t)nvoc);
            }
        };

        std::vector<float> gl, dl;
        run(true, gl);
        run(false, dl);

        double max_abs = 0.0;
        int mismatches = 0;
        int top1_match = 0;
        for (int s = 0; s < NSTEPS; s++) {
            const float * g = gl.data() + (size_t)s * (size_t)nvoc;
            const float * d = dl.data() + (size_t)s * (size_t)nvoc;
            int gi = 0, di = 0;
            for (int v = 0; v < nvoc; v++) {
                if (!std::isfinite(g[v]) || !std::isfinite(d[v])) {
                    mismatches++;
                }
                if (g[v] != d[v]) {
                    const double ad = std::fabs((double)g[v] - (double)d[v]);
                    if (ad > max_abs) {
                        max_abs = ad;
                    }
                    if (mismatches < 64) {
                        mismatches++;
                    }
                }
                if (g[v] > g[gi]) {
                    gi = v;
                }
                if (d[v] > d[di]) {
                    di = v;
                }
            }
            if (gi == di) {
                top1_match++;
            }
        }
        printf("[q4graph] map=%s depth=%d steps=%d max|diff|=%.9g mismatches=%d top1=%d/%d\n", layer_map, depth,
               NSTEPS, max_abs, mismatches, top1_match, NSTEPS);
        if (max_abs != 0.0 || mismatches != 0 || top1_match != NSTEPS) {
            fprintf(stderr, "FAIL: decode graph logits differ from the direct forward\n");
            return 1;
        }
        return 0;
    } catch (const std::exception & ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
