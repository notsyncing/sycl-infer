// DSpark drafter GGUF loading.  Hermetic: writes its own synthetic GGUF, needs
// no GPU and no real model.
//
// The point of this test is that the DFlash loader used to *reject* a DSpark
// file outright (it required tokenizer.ggml.mask_token_id and an `fc` tensor).
// A DSpark GGUF (`dflash` architecture, `markov_w1` present) has neither: the
// block rows come from `mask_embd`, and per-layer `ctx_mix`/`ctx_norm` plus
// `attn_k_ctx`/`attn_v_ctx` replace the shared `fc`.  This pins the variant
// detection and every bound tensor's geometry so a future reshuffle of the
// mapping is caught here instead of at drafter bring-up on a 4 GiB GPU.
#include "dflash.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

static int g_fail = 0;

static void check(bool ok, const char * what) {
    if (ok) {
        printf("  [ok]   %s\n", what);
    } else {
        g_fail++;
        printf("  [FAIL] %s\n", what);
    }
}

namespace {

constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ8_0 = 8;

// Tiny geometry: block size 4 (mask rows = 3), rank 8, 2 draft layers,
// n_embd 32, 2 heads x head_dim 8, vocab 64 (unpadded), 2 target taps.
// Every dimension is a multiple of the Q8_0 block (32) for the quantized K.
struct geo {
    int n_embd = 32;
    int n_ff = 64;
    int n_head = 2;
    int n_head_kv = 2;
    int head_dim = 8;
    int n_layer = 2;
    int block_size = 4;
    int rank = 8;
    int n_vocab = 64;
    int n_target = 2;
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

// One tensor: name, dims (ggml order, dims[0] innermost), type, data bytes.
struct tin {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    std::vector<uint8_t> data;
};

// A tiny Q8_0 tensor: d=1.0 f16 (0x3c00) then zero int8 quants -> all zeros.
std::vector<uint8_t> zero_q8(int n_elems) {
    std::vector<uint8_t> b;
    const int nblocks = n_elems / 32;
    for (int i = 0; i < nblocks; i++) {
        const uint16_t d = 0x3c00; // f16 1.0
        b.push_back((uint8_t)(d & 0xff));
        b.push_back((uint8_t)(d >> 8));
        for (int j = 0; j < 32; j++) {
            b.push_back(0);
        }
    }
    return b;
}
std::vector<uint8_t> zero_f32(int n_elems) {
    return std::vector<uint8_t>((size_t)n_elems * 4, 0);
}

void add_f32(std::vector<tin> & ts, const std::string & name, int n) {
    ts.push_back({name, {(uint64_t)n}, kF32, zero_f32(n)});
}
void add_f32_2d(std::vector<tin> & ts, const std::string & name, int d0, int d1) {
    ts.push_back({name, {(uint64_t)d0, (uint64_t)d1}, kF32, zero_f32(d0 * d1)});
}
void add_q8(std::vector<tin> & ts, const std::string & name, int K, int N) {
    ts.push_back({name, {(uint64_t)K, (uint64_t)N}, kQ8_0, zero_q8(K * N)});
}

// Minimal kv writer: scalar u32/f32.
void kv_u32(std::vector<uint8_t> & h, const std::string & k, uint32_t val) {
    put_str(h, k);
    put_u32(h, 4); // type u32
    put_u32(h, val);
}
void kv_f32(std::vector<uint8_t> & h, const std::string & k, float val) {
    put_str(h, k);
    put_u32(h, 6); // type f32
    put_f32(h, val);
}
void kv_str(std::vector<uint8_t> & h, const std::string & k, const std::string & val) {
    put_str(h, k);
    put_u32(h, 8); // type string
    put_str(h, val);
}
void kv_i32_arr(std::vector<uint8_t> & h, const std::string & k, const std::vector<int32_t> & vals) {
    put_str(h, k);
    put_u32(h, 9); // array
    put_u32(h, 5); // element type i32
    put_u64(h, (uint64_t)vals.size());
    for (int32_t v : vals) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        h.insert(h.end(), p, p + 4);
    }
}

std::string write_dspark_gguf(const std::string & dir, const geo & g) {
    const std::string path = dir + "/dspark-synth.gguf";
    std::vector<tin> ts;
    // global tensors
    add_q8(ts, "joint_proj.weight", 2 * g.rank + 2 * g.n_embd, 3 * g.rank);
    add_f32(ts, "joint_proj.bias", 3 * g.rank);
    add_f32(ts, "markov_ctx_mix.weight", g.n_target);
    add_f32(ts, "markov_ctx_norm.weight", g.n_embd);
    add_q8(ts, "markov_w1.weight", g.rank, g.n_vocab);
    add_f32(ts, "markov_w2.bias", g.n_vocab);
    add_q8(ts, "markov_w2.weight", g.rank, g.n_vocab);
    add_f32_2d(ts, "mask_embd.weight", g.n_embd, g.block_size - 1);
    add_f32(ts, "output_norm.weight", g.n_embd);
    add_f32(ts, "token_embd_norm.weight", g.n_embd);
    const int kv_dim = g.n_head_kv * g.head_dim;
    for (int i = 0; i < g.n_layer; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add_q8(ts, p + "attn_k.weight", g.n_embd, kv_dim);
        add_q8(ts, p + "attn_k_ctx.weight", g.n_embd, kv_dim);
        add_f32(ts, p + "attn_k_ctx_norm.weight", g.head_dim);
        add_f32(ts, p + "attn_k_norm.weight", g.head_dim);
        add_f32(ts, p + "attn_norm.weight", g.n_embd);
        add_q8(ts, p + "attn_output.weight", g.n_head * g.head_dim, g.n_embd);
        add_q8(ts, p + "attn_q.weight", g.n_embd, g.n_head * g.head_dim);
        add_f32(ts, p + "attn_q_norm.weight", g.head_dim);
        add_q8(ts, p + "attn_v.weight", g.n_embd, kv_dim);
        add_q8(ts, p + "attn_v_ctx.weight", g.n_embd, kv_dim);
        add_f32(ts, p + "ctx_mix.weight", g.n_target);
        add_f32(ts, p + "ctx_norm.weight", g.n_embd);
        add_q8(ts, p + "ffn_down.weight", g.n_ff, g.n_embd);
        add_q8(ts, p + "ffn_gate.weight", g.n_embd, g.n_ff);
        add_f32(ts, p + "ffn_norm.weight", g.n_embd);
        add_q8(ts, p + "ffn_up.weight", g.n_embd, g.n_ff);
    }

    std::vector<uint8_t> h;
    put_u32(h, 0x46554747); // 'GGUF'
    put_u32(h, 3);
    put_u64(h, ts.size());

    // kv count: compute incrementally by writing into a scratch first is messy;
    // build the kv list, then splice its count in.
    std::vector<uint8_t> kvs;
    kv_str(kvs, "general.architecture", "dflash");
    kv_u32(kvs, "dflash.block_count", (uint32_t)g.n_layer);
    kv_u32(kvs, "dflash.embedding_length", (uint32_t)g.n_embd);
    kv_u32(kvs, "dflash.feed_forward_length", (uint32_t)g.n_ff);
    kv_u32(kvs, "dflash.attention.head_count", (uint32_t)g.n_head);
    kv_u32(kvs, "dflash.attention.head_count_kv", (uint32_t)g.n_head_kv);
    kv_u32(kvs, "dflash.attention.key_length", (uint32_t)g.head_dim);
    kv_u32(kvs, "dflash.attention.value_length", (uint32_t)g.head_dim);
    kv_u32(kvs, "dflash.context_length", 4096);
    kv_u32(kvs, "dflash.block_size", (uint32_t)g.block_size);
    kv_u32(kvs, "dflash.attention.sliding_window", 1025);
    kv_f32(kvs, "dflash.rope.freq_base", 1000000.f);
    kv_f32(kvs, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_f32(kvs, "dflash.final_logit_softcapping", 30.f);
    kv_u32(kvs, "dflash.has_markov_context", 1);
    kv_u32(kvs, "dflash.sample_from_anchor", 0);
    kv_u32(kvs, "dflash.has_confidence_head", 0);
    kv_i32_arr(kvs, "dflash.target_layers", {5, 23});
    kv_u32(kvs, "tokenizer.ggml.mask_token_id", 0); // deliberately 0: DSpark must not need it
    // count the kv entries: top-level keys all start after a u64 length prefix.
    // Simpler: recount by tracking number of kv_* calls above.
    const uint64_t n_kv = 19;
    put_u64(h, n_kv);
    h.insert(h.end(), kvs.begin(), kvs.end());

    // tensor infos, then align to 32, then data.
    std::vector<uint8_t> tdata;
    for (const tin & t : ts) {
        put_str(h, t.name);
        put_u32(h, (uint32_t)t.dims.size());
        for (uint64_t d : t.dims) {
            put_u64(h, d);
        }
        put_u32(h, t.type);
        put_u64(h, tdata.size()); // offset within the data section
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

} // namespace

int main() {
    char tmpl[] = "/tmp/dspark_loader_XXXXXX";
    const char * tmp = mkdtemp(tmpl);
    if (!tmp) {
        printf("test_dspark_loader: mkdtemp failed\n");
        return 1;
    }
    const std::string dir = tmp;
    geo g;
    const std::string path = write_dspark_gguf(dir, g);

    printf("test_dspark_loader: synthetic DSpark GGUF at %s\n", path.c_str());

    si::dflash_model m;
    bool loaded = true;
    std::string err;
    try {
        m.load(path, g.n_embd, g.n_vocab);
    } catch (const std::exception & e) {
        loaded = false;
        err = e.what();
    }
    check(loaded, "DSpark GGUF loads (no fc, mask_token_id 0)");
    if (!loaded) {
        printf("  load error: %s\n", err.c_str());
        remove(path.c_str());
        rmdir(dir.c_str());
        return 1;
    }

    const si::dflash_hp & hp = m.hp;
    check(hp.is_dspark, "variant is DSpark");
    check(!hp.is_dflash2, "not DFlash2 (no selector)");
    check(hp.dspark_f_rnn, "has_markov_context -> f_rnn");
    check(!hp.sample_from_anchor, "sample_from_anchor=false");
    check(!hp.has_conf, "no confidence head");
    check(hp.dspark_mask_embd, "mask_embd present");
    check(hp.markov_rank == g.rank, "markov rank from markov_w1 dims[0]");
    check(hp.n_target == g.n_target, "n_target = target_layers count");
    check(hp.n_feat == g.n_target * g.n_embd, "n_feat = n_target * n_embd");
    check(std::fabs(hp.final_softcap - 30.f) < 1e-6, "final_logit_softcapping read");

    check(m.markov_w1.K == g.rank && m.markov_w1.N == g.n_vocab, "markov_w1 is [R, n_vocab]");
    check(m.markov_w2.K == g.rank && m.markov_w2.N == g.n_vocab, "markov_w2 is [R, n_vocab]");
    check(m.markov_w2_bias != nullptr, "markov_w2.bias bound");
    check(m.joint_proj.K == 2 * g.rank + 2 * g.n_embd && m.joint_proj.N == 3 * g.rank,
          "joint_proj is [2R+2E, 3R]");
    check(m.joint_proj_bias != nullptr, "joint_proj.bias bound");
    check(m.markov_ctx_mix != nullptr, "markov_ctx_mix bound");
    check(m.markov_ctx_norm != nullptr, "markov_ctx_norm bound");
    check(m.mask_embd != nullptr, "mask_embd bound");
    check(m.tok_norm != nullptr, "token_embd_norm bound");
    check(m.fc.data == nullptr, "no fc tensor");
    check(m.enc_norm == nullptr, "no enc.output_norm");

    for (int i = 0; i < hp.n_layer; i++) {
        const si::dflash_layer_t & L = m.layers[(size_t)i];
        check(L.ctx_mix != nullptr && L.ctx_norm != nullptr, "layer ctx_mix/ctx_norm bound");
        check(L.k_ctx_norm != nullptr, "layer attn_k_ctx_norm bound");
        check(L.wk_ctx.K == g.n_embd && L.wk_ctx.N == g.n_head_kv * g.head_dim, "layer attn_k_ctx geometry");
        check(L.wv_ctx.K == g.n_embd && L.wv_ctx.N == g.n_head_kv * g.head_dim, "layer attn_v_ctx geometry");
        check(L.attn_conv_base == nullptr, "DSpark has no conv base");
    }

    remove(path.c_str());
    rmdir(dir.c_str());

    if (g_fail) {
        printf("test_dspark_loader: FAILURES: %d\n", g_fail);
        return 1;
    }
    printf("test_dspark_loader: OK\n");
    return 0;
}
