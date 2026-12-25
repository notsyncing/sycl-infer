// DeepSeek-V4.1-Flash DSpark sidecar loader + placement plan (hermetic).
//
// Writes a tiny synthetic DSV4.1 DSpark sidecar (three mHC/MLA/MoE stages with
// MXFP4 experts, fc/enc.norm, BF16 markov_w1/w2 and conf_proj), pins every
// metadata/tensor geometry check, and exercises the pure placement plan against
// the target facts (block size, noise token, target layers, markov/expert
// geometry) and the two-device balance.
#include "arch/deepseek41/draft_model.h"
#include "arch/deepseek41/draft_plan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char * what) {
    printf("  [%s] %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        g_fail++;
    }
}

namespace {

constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kBF16 = 30;
constexpr uint32_t kMXFP4 = 39;

struct geo {
    int n_layer = 3;
    int n_embd = 64;
    int n_ff = 32;
    int n_head = 2;
    int n_head_kv = 1;
    int head_dim = 32;
    int n_rot = 8;
    int q_lora = 32;
    int out_g = 2;
    int out_rank = 16;
    int n_expert = 4;
    int n_used = 2;
    int hc = 2;
    int block_size = 5;
    int markov_rank = 16;
    int n_vocab = 64;
    int noise = 63;
    bool sample_from_anchor = true;
    bool has_conf = true;
    bool single_pass = true;
    int compress_ratio = 0;
    std::vector<int> target_layers = {1, 2, 3};
};

void put_u32(std::vector<uint8_t> & v, uint32_t x) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&x);
    v.insert(v.end(), p, p + 4);
}
void put_u64(std::vector<uint8_t> & v, uint64_t x) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&x);
    v.insert(v.end(), p, p + 8);
}
void put_f32(std::vector<uint8_t> & v, float x) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&x);
    v.insert(v.end(), p, p + 4);
}
void put_str(std::vector<uint8_t> & v, const std::string & s) {
    put_u64(v, s.size());
    v.insert(v.end(), s.begin(), s.end());
}

struct tin {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    std::vector<uint8_t> data;
};

// ggml row bytes for the types used here: F32 4 B/elem, Q8_0 34 B / 32 elems,
// BF16 2 B/elem, MXFP4 17 B / 32 elems.
size_t row_bytes(uint32_t t, uint64_t n) {
    switch (t) {
    case kF32: return (size_t)n * 4;
    case kQ8_0: return (size_t)(n / 32) * 34;
    case kBF16: return (size_t)n * 2;
    case kMXFP4: return (size_t)(n / 32) * 17;
    default: return 0;
    }
}

void add(std::vector<tin> & ts, const std::string & name, std::vector<uint64_t> dims, uint32_t type) {
    uint64_t elems = 1;
    for (uint64_t d : dims) {
        elems *= d;
    }
    std::vector<uint8_t> data(row_bytes(type, elems), 0);
    if (type == kQ8_0) {
        for (size_t i = 0; i + 33 < data.size() + 1 && i < data.size(); i += 34) {
            data[i] = 0x00;
            data[i + 1] = 0x3c; // f16 1.0 scale; zero quants -> zeros
        }
    }
    ts.push_back({name, std::move(dims), type, std::move(data)});
}
void add_1d(std::vector<tin> & ts, const std::string & n, int len) {
    add(ts, n, {(uint64_t)len}, kF32);
}
void add_2d(std::vector<tin> & ts, const std::string & n, int k, int rows, uint32_t t = kQ8_0) {
    add(ts, n, {(uint64_t)k, (uint64_t)rows}, t);
}
void add_3d(std::vector<tin> & ts, const std::string & n, int k, int rows, int e, uint32_t t) {
    add(ts, n, {(uint64_t)k, (uint64_t)rows, (uint64_t)e}, t);
}

void kv_u32(std::vector<uint8_t> & h, const std::string & k, uint32_t v) {
    put_str(h, k);
    put_u32(h, 4);
    put_u32(h, v);
}
void kv_bool(std::vector<uint8_t> & h, const std::string & k, bool v) {
    put_str(h, k);
    put_u32(h, 7);
    const uint8_t b = v ? 1 : 0;
    h.push_back(b);
}
void kv_f32(std::vector<uint8_t> & h, const std::string & k, float v) {
    put_str(h, k);
    put_u32(h, 6);
    put_f32(h, v);
}
void kv_str(std::vector<uint8_t> & h, const std::string & k, const std::string & v) {
    put_str(h, k);
    put_u32(h, 8);
    put_str(h, v);
}
void kv_i32_arr(std::vector<uint8_t> & h, const std::string & k, const std::vector<int32_t> & vals) {
    put_str(h, k);
    put_u32(h, 9);
    put_u32(h, 5);
    put_u64(h, vals.size());
    for (int32_t v : vals) {
        put_u32(h, (uint32_t)v);
    }
}
void kv_f32_arr(std::vector<uint8_t> & h, const std::string & k, const std::vector<float> & vals) {
    put_str(h, k);
    put_u32(h, 9);
    put_u32(h, 6);
    put_u64(h, vals.size());
    for (float v : vals) {
        put_f32(h, v);
    }
}

std::string write_sidecar(const std::string & dir, const geo & g, const std::string & tag) {
    const std::string path = dir + "/" + tag + ".gguf";
    std::vector<tin> ts;
    add_2d(ts, "fc.weight", g.target_layers.size() * g.n_embd, g.n_embd);
    add_1d(ts, "enc.output_norm.weight", g.n_embd);
    add_1d(ts, "output_norm.weight", g.n_embd);
    add_2d(ts, "markov_w1.weight", g.markov_rank, g.n_vocab, kBF16);
    add_2d(ts, "markov_w2.weight", g.markov_rank, g.n_vocab, kBF16);
    if (g.has_conf) {
        add_2d(ts, "conf_proj.weight", g.n_embd + g.markov_rank, 1, kF32);
    }
    const int gdim = (g.n_head / g.out_g) * g.head_dim;
    const int o_dim = g.out_g * g.out_rank;
    for (int i = 0; i < g.n_layer; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add_1d(ts, p + "attn_norm.weight", g.n_embd);
        add_2d(ts, p + "attn_q_a.weight", g.n_embd, g.q_lora);
        add_1d(ts, p + "attn_q_a_norm.weight", g.q_lora);
        add_2d(ts, p + "attn_q_b.weight", g.q_lora, g.n_head * g.head_dim);
        add_2d(ts, p + "attn_kv.weight", g.n_embd, g.head_dim);
        add_1d(ts, p + "attn_kv_a_norm.weight", g.head_dim);
        add_1d(ts, p + "attn_sinks.weight", g.n_head);
        add_2d(ts, p + "attn_output_a.weight", gdim, o_dim);
        add_2d(ts, p + "attn_output_b.weight", o_dim, g.n_embd);
        add_1d(ts, p + "ffn_norm.weight", g.n_embd);
        add_2d(ts, p + "ffn_gate_shexp.weight", g.n_embd, g.n_ff);
        add_2d(ts, p + "ffn_up_shexp.weight", g.n_embd, g.n_ff);
        add_2d(ts, p + "ffn_down_shexp.weight", g.n_ff, g.n_embd);
        add_2d(ts, p + "ffn_gate_inp.weight", g.n_embd, g.n_expert, kF32);
        add_1d(ts, p + "exp_probs_b.bias", g.n_expert);
        add_3d(ts, p + "ffn_gate_exps.weight", g.n_embd, g.n_ff, g.n_expert, kMXFP4);
        add_3d(ts, p + "ffn_up_exps.weight", g.n_embd, g.n_ff, g.n_expert, kMXFP4);
        add_3d(ts, p + "ffn_down_exps.weight", g.n_ff, g.n_embd, g.n_expert, kMXFP4);
        add_2d(ts, p + "hc_attn_fn.weight", g.n_embd * g.hc, (2 + g.hc) * g.hc, kF32);
        add_1d(ts, p + "hc_attn_base.weight", (2 + g.hc) * g.hc);
        add_1d(ts, p + "hc_attn_scale.weight", 3);
        add_2d(ts, p + "hc_ffn_fn.weight", g.n_embd * g.hc, (2 + g.hc) * g.hc, kF32);
        add_1d(ts, p + "hc_ffn_base.weight", (2 + g.hc) * g.hc);
        add_1d(ts, p + "hc_ffn_scale.weight", 3);
    }

    std::vector<uint8_t> kvs;
    uint64_t nkv = 0;
    auto U = [&](const char * k, uint32_t v) {
        kv_u32(kvs, k, v);
        nkv++;
    };
    auto B = [&](const char * k, bool v) {
        kv_bool(kvs, k, v);
        nkv++;
    };
    auto F = [&](const char * k, float v) {
        kv_f32(kvs, k, v);
        nkv++;
    };
    auto S = [&](const char * k, const std::string & v) {
        kv_str(kvs, k, v);
        nkv++;
    };
    auto A = [&](const char * k, const std::vector<int32_t> & v) {
        kv_i32_arr(kvs, k, v);
        nkv++;
    };
    auto AF = [&](const char * k, const std::vector<float> & v) {
        kv_f32_arr(kvs, k, v);
        nkv++;
    };
    S("general.architecture", "dflash");
    U("dflash.block_count", (uint32_t)g.n_layer);
    U("dflash.context_length", 1048576);
    U("dflash.embedding_length", (uint32_t)g.n_embd);
    U("dflash.feed_forward_length", (uint32_t)g.n_ff);
    U("dflash.attention.head_count", (uint32_t)g.n_head);
    U("dflash.attention.head_count_kv", (uint32_t)g.n_head_kv);
    U("dflash.attention.key_length", (uint32_t)g.head_dim);
    U("dflash.attention.value_length", (uint32_t)g.head_dim);
    U("dflash.rope.dimension_count", (uint32_t)g.n_rot);
    F("dflash.rope.freq_base", 10000.f);
    F("dflash.attention.layer_norm_rms_epsilon", 1e-20f);
    U("dflash.attention.q_lora_rank", (uint32_t)g.q_lora);
    U("dflash.attention.sliding_window", 128);
    U("dflash.expert_count", (uint32_t)g.n_expert);
    U("dflash.expert_used_count", (uint32_t)g.n_used);
    U("dflash.expert_feed_forward_length", (uint32_t)g.n_ff);
    U("dflash.expert_shared_count", 1);
    F("dflash.expert_weights_scale", 1.5f);
    B("dflash.expert_weights_norm", true);
    U("dflash.expert_gating_func", 4);
    AF("dflash.swiglu_clamp_exp", std::vector<float>((size_t)g.n_layer, 10.f));
    AF("dflash.swiglu_clamp_shexp", std::vector<float>((size_t)g.n_layer, 10.f));
    U("dflash.attention.output_group_count", (uint32_t)g.out_g);
    U("dflash.attention.output_lora_rank", (uint32_t)g.out_rank);
    A("dflash.attention.compress_ratios", std::vector<int32_t>((size_t)g.n_layer, g.compress_ratio));
    U("dflash.hyper_connection.count", (uint32_t)g.hc);
    U("dflash.hyper_connection.sinkhorn_iterations", 20);
    F("dflash.hyper_connection.epsilon", 1e-6f);
    B("dflash.hyper_connection.single_pass", g.single_pass);
    U("dflash.block_size", (uint32_t)g.block_size);
    A("dflash.target_layers", g.target_layers);
    B("dflash.sample_from_anchor", g.sample_from_anchor);
    B("dflash.has_confidence_head", g.has_conf);
    U("tokenizer.ggml.mask_token_id", (uint32_t)g.noise);

    std::vector<uint8_t> h;
    put_u32(h, 0x46554747);
    put_u32(h, 3);
    put_u64(h, ts.size());
    put_u64(h, nkv);
    h.insert(h.end(), kvs.begin(), kvs.end());
    std::vector<uint8_t> tdata;
    for (const tin & t : ts) {
        put_str(h, t.name);
        put_u32(h, (uint32_t)t.dims.size());
        for (uint64_t d : t.dims) {
            put_u64(h, d);
        }
        put_u32(h, t.type);
        put_u64(h, tdata.size());
        tdata.insert(tdata.end(), t.data.begin(), t.data.end());
    }
    while (h.size() % 32 != 0) {
        h.push_back(0);
    }
    h.insert(h.end(), tdata.begin(), tdata.end());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(h.data()), (std::streamsize)h.size());
    return path;
}

std::string why_failed(const std::string & path, int tn_embd, int tn_vocab) {
    si::ds41_dspark_model m;
    try {
        m.load(path, tn_embd, tn_vocab);
    } catch (const std::exception & e) {
        return e.what();
    }
    return std::string();
}

} // namespace

int main() {
    char tmpl[] = "/tmp/ds41_dspark_XXXXXX";
    const char * tmp = mkdtemp(tmpl);
    if (!tmp) {
        printf("test_ds41_dspark_model: mkdtemp failed\n");
        return 1;
    }
    const std::string dir = tmp;
    geo g;
    const std::string path = write_sidecar(dir, g, "good");

    {
        si::ds41_dspark_model m;
        bool ok = true;
        std::string err;
        try {
            m.load(path, g.n_embd, g.n_vocab);
        } catch (const std::exception & e) {
            ok = false;
            err = e.what();
        }
        check(ok, "synthetic DSV4.1 DSpark sidecar loads");
        if (!ok) {
            printf("  load error: %s\n", err.c_str());
        } else {
            const si::ds41_dspark_hp & h = m.hp;
            check(h.n_layer == g.n_layer && h.n_embd == g.n_embd && h.n_head == g.n_head, "base geometry bound");
            check(h.n_head_kv == 1 && h.head_dim == g.head_dim && h.n_rot == g.n_rot, "MLA head geometry bound");
            check(h.rot_off == g.head_dim - g.n_rot, "RoPE rotates the trailing dims");
            check(h.single_pass && h.sample_from_anchor && h.has_conf, "DSV4.1 DSpark metadata flags");
            check(h.n_expert == g.n_expert && h.n_expert_used == g.n_used && h.hc_mult == g.hc, "MoE/HC counts");
            check(h.markov_rank == g.markov_rank && h.noise_token_id == g.noise, "markov rank and noise token");
            check(h.n_target == (int)g.target_layers.size() && h.target_layers[2] == 3, "target layer taps");
            check(m.fc.K == (int)g.target_layers.size() * g.n_embd && m.fc.N == g.n_embd, "fc geometry");
            check(m.markov_w1.K == g.markov_rank && m.markov_w1.N == g.n_vocab, "markov_w1 geometry");
            check(m.conf_proj != nullptr, "conf_proj bound");
            bool layers_ok = (int)m.layers.size() == g.n_layer;
            for (const auto & L : m.layers) {
                layers_ok = layers_ok && L.wq_a.K == g.n_embd && L.wq_b.N == g.n_head * g.head_dim &&
                            L.wkv.N == g.head_dim && L.wo_a.K == (g.n_head / g.out_g) * g.head_dim &&
                            L.wo_b.K == g.out_g * g.out_rank && L.gate_exps.type == kMXFP4 &&
                            L.gate_exps.E == g.n_expert && L.gate_inp_type == kF32;
            }
            check(layers_ok, "per-layer MLA/MoE/MXFP4 tensor geometries");
            check(m.layer_bytes[0] > 0 && m.global_bytes > 0, "plan byte accounting populated");
        }
    }

    // ---- validation rejections ---------------------------------------------
    {
        geo bad = g;
        bad.sample_from_anchor = false;
        check(why_failed(write_sidecar(dir, bad, "anchor"), g.n_embd, g.n_vocab).find("sample_from_anchor") !=
                  std::string::npos,
              "sample_from_anchor=false is rejected");
        geo bad2 = g;
        bad2.compress_ratio = 2;
        check(why_failed(write_sidecar(dir, bad2, "compress"), g.n_embd, g.n_vocab).find("compress ratio") !=
                  std::string::npos,
              "nonzero compress_ratio is rejected");
        geo bad3 = g;
        bad3.single_pass = false;
        check(why_failed(write_sidecar(dir, bad3, "single"), g.n_embd, g.n_vocab).find("single_pass") !=
                  std::string::npos,
              "single_pass=0 is rejected");
        check(why_failed(path, g.n_embd + 32, g.n_vocab).find("embedding_length") != std::string::npos,
              "target embedding mismatch is rejected");
        check(why_failed(path, g.n_embd, g.n_vocab + 1).find("vocabulary") != std::string::npos,
              "target vocab mismatch is rejected");
    }

    // ---- target facts + placement plan ------------------------------------
    {
        si::ds41_dspark_model m;
        m.load(path, g.n_embd, g.n_vocab);
        si::ds41_dspark_target_facts tf;
        tf.n_layer = 5;
        tf.n_embd = g.n_embd;
        tf.n_vocab = g.n_vocab;
        tf.has_dspark = true;
        tf.block_size = g.block_size;
        tf.noise_token_id = g.noise;
        tf.markov_rank = g.markov_rank;
        tf.expert_count = g.n_expert;
        tf.expert_used = g.n_used;
        tf.target_layers[0] = 1;
        tf.target_layers[1] = 2;
        tf.target_layers[2] = 3;
        tf.n_target = 3;

        size_t lb[16] = {1000, 1000, 1000};
        si::ds41_dspark_plan p;
        std::string why;
        check(si::ds41_dspark_make_plan(m.hp, tf, 2, -1, lb, 100, &p, &why), "two-device plan built");
        check(p.n_draft == g.block_size && p.ring == 128, "plan block/draft count and ring");
        check(p.target_layers[0] == 1 && p.target_layers[2] == 3, "plan carries target tap order");
        check(p.layer_dev[0] == 0 && p.layer_dev[1] == 1 && p.layer_dev[2] == 1,
              "three equal stages split 1/2 across the two cards");
        check(p.bytes_dev[0] == 1100 && p.bytes_dev[1] == 2000, "plan balances global+stage bytes");
        check(p.global_dev == 0, "global tensors stay on device 0");

        si::ds41_dspark_plan f;
        check(si::ds41_dspark_make_plan(m.hp, tf, 2, 1, lb, 100, &f, &why), "forced-device plan built");
        check(f.layer_dev[0] == 1 && f.layer_dev[1] == 1 && f.layer_dev[2] == 1 && f.bytes_dev[1] == 3000 &&
                  f.bytes_dev[0] == 100 && f.global_dev == 0,
              "forced device holds every stage; globals and head stay on device 0");

        si::ds41_dspark_target_facts t2 = tf;
        t2.target_layers[2] = 4;
        si::ds41_dspark_plan q;
        check(!si::ds41_dspark_make_plan(m.hp, t2, 2, -1, lb, 100, &q, &why) &&
                  why.find("target_layers") != std::string::npos,
              "mismatched target_layers is rejected");
        si::ds41_dspark_target_facts t3 = tf;
        t3.noise_token_id = 10;
        check(!si::ds41_dspark_make_plan(m.hp, t3, 2, -1, lb, 100, &q, &why) &&
                  why.find("noise token") != std::string::npos,
              "mismatched noise token is rejected");
        si::ds41_dspark_target_facts t4 = tf;
        t4.block_size = 4;
        check(!si::ds41_dspark_make_plan(m.hp, t4, 2, -1, lb, 100, &q, &why) &&
                  why.find("block_size") != std::string::npos,
              "mismatched block_size is rejected");
        si::ds41_dspark_target_facts t5 = tf;
        t5.has_dspark = false;
        check(!si::ds41_dspark_make_plan(m.hp, t5, 2, -1, lb, 100, &q, &why) &&
                  why.find("deepseek41.dspark") != std::string::npos,
              "target without DSpark metadata is rejected");
        si::ds41_dspark_target_facts t6 = tf;
        t6.target_layers[1] = 1;
        check(!si::ds41_dspark_make_plan(m.hp, t6, 2, -1, lb, 100, &q, &why),
              "duplicate target layer is rejected");
    }

    remove(path.c_str());
    rmdir(dir.c_str());
    if (g_fail) {
        printf("test_ds41_dspark_model: FAILURES: %d\n", g_fail);
        return 1;
    }
    printf("test_ds41_dspark_model: OK\n");
    return 0;
}
