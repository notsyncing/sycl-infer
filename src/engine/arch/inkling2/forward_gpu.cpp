// Inkling-2-Mini GPU forward.
//
// The model owns its request path, so this file owns the KV rings and the
// short-convolution state.  It runs the same 48-visit walk as the host oracle in
// chunks of up to 32 tokens (the largest TB the segment GEMV kernels support),
// which is what makes prefill weight-stream once per chunk instead of once per
// token.  Dense projections use the generic segment GEMV, routed experts use
// the CSR-grouped NVFP4/Q5_K/Q8 kernels (one plane read per expert per chunk),
// and the architecture kernels cover relative bias/sink attention, depth mix,
// short convolution, controllers and SiTU.
//
// Activations that cross a --layer-map boundary live in host USM (the engine's
// multi-device queues share one SYCL context), so a visit on the other card
// reads the previous visit's output without a per-layer handoff copy.  Device
// scratch is per card and sized for a full 32-token chunk.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"
#include "dflash.h"
#include "arch/inkling2/accessors.h"
#include "arch/inkling2/forward.h"
#include "arch/inkling2/hparams.h"
#include "arch/inkling2/state.h"
#include "arch/inkling2/tensors.h"
#include "inkling2_moe.h"
#include "common/env.h"
#include "common/w4.h"
#include "quant.h"
#include "backend/dnnl_gemm.h"
#include "sampler.h"
#include "tokenizer.h"

namespace si {
namespace {

constexpr int kSegRing = 4096;
constexpr int kInkT = 1024; // prefill chunk; dense GEMVs are sub-chunked to TB=32

struct DevBufs {
    sycl::queue * q = nullptr;
    float *xn0 = nullptr, *xn1 = nullptr, *xn2 = nullptr;
    float *qq = nullptr, *kraw = nullptr, *vraw = nullptr, *kcur = nullptr, *vcur = nullptr;
    float *rel = nullptr, *sink = nullptr, *attn = nullptr, *wo = nullptr, *post = nullptr;
    float *qgate = nullptr, *dynk = nullptr, *dynv = nullptr;
    float *router = nullptr, *gu = nullptr, *hh = nullptr, *down = nullptr, *acc = nullptr;
    float *g = nullptr, *gain = nullptr, *forget = nullptr, *gate2 = nullptr;
    float *ffn_res = nullptr;
    int32_t *ids = nullptr;
    float *wts = nullptr;
    float *logits = nullptr;
    int32_t *csr_off = nullptr, *csr_cur = nullptr, *csr_active = nullptr, *csr_nact = nullptr;
    int32_t *csr_pair = nullptr, *csr_pos = nullptr, *csr_tok = nullptr, *csr_id = nullptr;
    float *csr_w = nullptr;
    float *gslot = nullptr, *dslot = nullptr, *gpair = nullptr, *dpair = nullptr;
    float *hup = nullptr;
    float *gate4 = nullptr, *g4 = nullptr, *ctrl = nullptr;
    int8_t *xq8 = nullptr, *xk8 = nullptr, *xv8 = nullptr;
    float *xqs = nullptr, *xks = nullptr, *xvs = nullptr;
    int32_t *xqk = nullptr, *xpv = nullptr;
    uint8_t *xp8 = nullptr;
    float *xps = nullptr, *xsc = nullptr;
    int8_t *xq = nullptr;
    uint16_t *asa = nullptr;
    float *xs = nullptr;
    gemv_seg *dsegs = nullptr;
    gemv_seg *hsegs = nullptr;      // host USM staging, kSegRing * 16 entries
    ink_nvfp4_seg *d_nvsegs = nullptr;
    ink_nvfp4_seg *h_nvsegs = nullptr;
    int seg_ring = 0;
    int nv_ring = 0;
};

// One visit's KV ring and short-conv history, laid out [slot][cap][kv_dim] and
// [slot][conv_hist][conv_ch].  A single sequence addresses slot 0 and the
// kernels themselves keep their single-ring addressing: the caller adds the
// slot base, so their signatures and their unit tests are unchanged.
struct VisitBuf {
    int dev = 0;
    int cap = 0;
    int slots = 0;
    sycl::half *k = nullptr;
    sycl::half *v = nullptr;
    float *conv = nullptr;
    // DSpark verify rollback: the conv state after each verify row, [kMaxB]
    // rows of conv_stride floats.  Captured inside the per-row conv loop (the
    // only place a row boundary is visible) and restored on a partial accept.
    float *conv_snap = nullptr;
    size_t kv_stride = 0;   // elements per slot: cap * kv_dim
    size_t conv_stride = 0; // elements per slot: conv_hist * conv_ch
    sycl::half *k_of(int slot) const { return k + (size_t)slot * kv_stride; }
    sycl::half *v_of(int slot) const { return v + (size_t)slot * kv_stride; }
    float *conv_of(int slot) const { return conv + (size_t)slot * conv_stride; }
};

} // namespace

struct inkling2_gpu_state;

struct inkling2_gpu_state {
    engine *e = nullptr;
    const hparams *hp = nullptr;
    const inkling2_hparams *d = nullptr;
    int n_dev = 0;
    int n_embd = 0, n_head = 0, n_kv = 0, hd = 0, kv_dim = 0, qdim = 0;
    int n_rel = 0, extent = 0, window = 0, conv_k = 0, conv_hist = 0, conv_ch = 0;
    int n_exp = 0, topk = 0, ff = 0, vocab = 0;
    int max_seq = 0;
    float eps = 0.f;
    DevBufs dv[8];
    VisitBuf vis[128];
    struct LayerBank {
        uint8_t * g = nullptr;
        uint8_t * d = nullptr;
        size_t gp = 0, dp = 0;
    };
    LayerBank layer_bank[128];
    int n_visit = 0;

    // Residual stream / depth blocks / controller messages, device-resident on
    // each card and aliased to the active one by bind_resid().  The engine runs
    // ~95% of layers on one card, but the original host-USM stream made every
    // elementwise/mix/norm pay a host read (measured ~19x a local device read;
    // skipping the depth mix alone was 19% of a prefill chunk).  A peer card's
    // device memory reads at ~0.2 GB/s, so the state is replicated per card and
    // moved through pinned host staging only when the layer map crosses a card
    // (~8 times per chunk).
    float *cur = nullptr;
    float *blocks = nullptr; // [kMaxDepth][kInkT][n_embd]
    float *bank = nullptr;   // [kMaxDepth][kInkT][n_embd]
    float *prelude = nullptr;
    float *bank_out = nullptr;
    float *mix = nullptr;    // [4][kInkT][n_embd]
    float *msg = nullptr;    // [4][kInkT][n_embd]
    float *tau = nullptr;    // [kInkT]
    step_info *info = nullptr;
    step_info *info_p[2] = {}; // per-parity step_info for the pipelined prefill
    float *h_logits = nullptr;
    float *batch_logits = nullptr; // [kMaxB][vocab] batch-decode output rows (engine d_logits)
    float *img = nullptr;
    size_t img_cap = 0;
    std::vector<std::pair<void *, int>> allocs; // ptr, dev (-1 host)

    // [parity][dev]: two chunks in flight (the pipelined prefill) need two
    // independent residual streams, one per stage on each card.
    float *cur_d[2][8] = {};
    float *blocks_d[2][8] = {};
    float *bank_d[2][8] = {};
    float *prelude_d[2][8] = {};
    float *bank_out_d[2][8] = {};
    float *mix_d[2][8] = {};
    float *msg_d[2][8] = {};
    int par = 0; // active chunk parity
    float *res_stage = nullptr; // pinned host staging for the cross-card move
    int cur_dev = 0;
    int n_blocks = 0;
    int n_bank = 0;
    // XMX attention scratch is allocated for this many keys (32-rounded).  The
    // launch must not exceed it: `xqk`/`xsc`/`xk8` are sized from it, so a
    // deeper key range would write past their end (silent, not a crash).
    int xmx_keys = 0;

    // ---- DSpark drafter --------------------------------------------------
    // A separate DFLASH GGUF (a markov-head DSpark variant) that reads four
    // target-hidden taps per token.  `dspark_on` is set only when the file
    // loaded AND the per-device oneDNN stores exist; the whole thing is
    // file-gated, never a flag.
    bool dspark_on = false;
    std::unique_ptr<dflash_model> dspark;
    int dsp_nmax = 0;      // draft tokens per cycle (<= block_size-1)
    int dsp_block = 0;     // dflash.block_size (block input rows = nmax+1)
    int dsp_n_target = 0;  // target tap count (4)
    float *dsp_h = nullptr, *dsp_b = nullptr, *dsp_c = nullptr; // [M][E]
    float *dsp_qkv = nullptr;       // [M][(n_head + 2*n_head_kv)*head_dim]
    float *dsp_gu = nullptr;        // [M][2*n_ff]
    float *dsp_partials = nullptr;  // [M][n_head*splits*(2+head_dim)]
    float *dsp_ctx = nullptr;       // [E] ctx mix scratch
    float *dsp_frnn = nullptr;      // [E] markov context of the last committed token
    float *dsp_anchor = nullptr;    // [E] anchor embedding
    float *dsp_joint = nullptr;     // [3R]
    float *dsp_state = nullptr;     // [R] rnn state (chained per block)
    float *dsp_markov = nullptr;    // [R]
    float *dsp_w1 = nullptr;        // [R] markov_w1[prev]
    float *dsp_bias = nullptr;      // [vocab] markov_w2 output
    float *dsp_logit = nullptr;     // [vocab] folded logits scratch
    float *dsp_head = nullptr;      // [M][padded vocab] block head output
    int dsp_vocab_pad = 0;          // the LM head's padded N
    float *dsp_tap = nullptr;       // HOST USM [n_target][tap_cap][E]
    int dsp_tap_cap = 0;
    int dsp_dev = 0;        // device the drafter runs on (1 if a second card exists)
    int32_t *dsp_tok = nullptr;     // [M] device: block tokens / gather id
    int32_t *dsp_pos = nullptr;     // [M] device: block positions
    int32_t *dsp_next = nullptr;    // [M] device: markov argmax per row
    void *dsp_kring = nullptr;      // per layer: [ring_l][n_head_kv][head_dim]
    void *dsp_vring = nullptr;
    int dsp_ring = 0;               // max per-layer ring (full-attention layers)
    int dsp_ring_l[16] = {};        // per-layer ring size
    size_t dsp_koff_l[16] = {};     // per-layer element offset into the ring
    int dsp_kv_bytes = 2;
    int dsp_splits = 8;
    const void *dsp_head_key = nullptr; // target LM head in the device-0 int8 table
    void *dsp_w1_table = nullptr;       // device copy of markov_w1 (BF16 rows)
    bool dsp_snap = false;              // conv snapshot active during a verify
};

namespace {

constexpr int kMaxBlocks = 16;
// The depth-block buffers hold one prelude block plus two per core pass.
constexpr int kMaxDepth = 5;

template <typename T> T * dev_alloc(inkling2_gpu_state & s, int dev, size_t n) {
    sycl::queue & q = *s.dv[dev].q;
    T * p = sycl::malloc_device<T>(n, q);
    if (!p) {
        throw std::runtime_error("inkling2: out of device memory");
    }
    s.allocs.push_back({p, dev});
    return p;
}

template <typename T> T * host_alloc(inkling2_gpu_state & s, size_t n) {
    T * p = sycl::malloc_host<T>(n, s.e->q);
    if (!p) {
        throw std::runtime_error("inkling2: out of host USM");
    }
    s.allocs.push_back({p, -1});
    return p;
}

void free_state(inkling2_gpu_state & s) {
    for (auto & a : s.allocs) {
        if (a.second < 0) {
            sycl::free(a.first, s.e->q);
        } else {
            sycl::free(a.first, *s.dv[a.second].q);
        }
    }
    s.allocs.clear();
}

const gemv_seg * stage_segs(inkling2_gpu_state & s, int dev, const std::vector<gemv_seg> & in) {
    DevBufs & d = s.dv[dev];
    const int slot = d.seg_ring;
    if (slot == 0) {
        d.q->wait();
    }
    d.seg_ring = (d.seg_ring + 1) % kSegRing;
    gemv_seg * h = d.hsegs + (size_t)slot * 16;
    std::memcpy(h, in.data(), in.size() * sizeof(gemv_seg));
    sycl::queue & q = *d.q;
    gemv_seg * dst = d.dsegs + (size_t)slot * 16;
    q.memcpy(dst, h, in.size() * sizeof(gemv_seg));
    return dst;
}

const ink_nvfp4_seg * stage_nv(inkling2_gpu_state & s, int dev, const std::vector<ink_nvfp4_seg> & in) {
    DevBufs & d = s.dv[dev];
    const int slot = d.nv_ring;
    if (slot == 0) {
        d.q->wait();
    }
    d.nv_ring = (d.nv_ring + 1) % kSegRing;
    ink_nvfp4_seg * h = d.h_nvsegs + (size_t)slot * 16;
    std::memcpy(h, in.data(), in.size() * sizeof(ink_nvfp4_seg));
    sycl::queue & q = *d.q;
    ink_nvfp4_seg * dst = d.d_nvsegs + (size_t)slot * 16;
    q.memcpy(dst, h, in.size() * sizeof(ink_nvfp4_seg));
    return dst;
}

inline float sigmoid_g(float x) {
    return 1.f / (1.f + std::exp(-x));
}

inline void bind_resid(inkling2_gpu_state & s, int dev) {
    const int p = s.par;
    if (s.info_p[p]) { s.info = s.info_p[p]; }
    s.cur = s.cur_d[p][dev];
    s.blocks = s.blocks_d[p][dev];
    s.bank = s.bank_d[p][dev];
    s.prelude = s.prelude_d[p][dev];
    s.bank_out = s.bank_out_d[p][dev];
    s.mix = s.mix_d[p][dev];
    s.msg = s.msg_d[p][dev];
}

void wait_switch(inkling2_gpu_state & s, int dev) {
    if (s.cur_dev == dev) {
        return;
    }
    // Move the live residual stream and depth blocks to the card that is about
    // to run.  Both ends are device allocations, so the copies go through the
    // queue normally; host staging keeps the cross-device leg off the 0.2 GB/s
    // peer path.  Blocks are rebuilt every pass and authored on both cards, so
    // the live range (not a prefix) moves each switch.
    const size_t TE = (size_t)kInkT * s.n_embd;
    const int nb = s.n_blocks > 0 ? s.n_blocks : 0;
    const int nk = s.n_bank > 0 && s.n_bank <= kMaxDepth ? s.n_bank : 0;
    sycl::queue & qf = *s.dv[s.cur_dev].q;
    sycl::queue & qt = *s.dv[dev].q;
    qf.wait();
    float * st = s.res_stage; // cur, prelude, bank_out, blocks[nb], bank[nk]
    size_t o = 0;
    const int p = s.par;
    qf.memcpy(st + o, s.cur_d[p][s.cur_dev], TE * sizeof(float)); o += TE;
    qf.memcpy(st + o, s.prelude_d[p][s.cur_dev], TE * sizeof(float)); o += TE;
    qf.memcpy(st + o, s.bank_out_d[p][s.cur_dev], TE * sizeof(float)); o += TE;
    if (nb > 0) {
        qf.memcpy(st + o, s.blocks_d[p][s.cur_dev], (size_t)nb * TE * sizeof(float)); o += (size_t)nb * TE;
    }
    if (nk > 0) {
        qf.memcpy(st + o, s.bank_d[p][s.cur_dev], (size_t)nk * TE * sizeof(float)); o += (size_t)nk * TE;
    }
    qf.wait();
    size_t i = 0;
    qt.memcpy(s.cur_d[p][dev], st + i, TE * sizeof(float)); i += TE;
    qt.memcpy(s.prelude_d[p][dev], st + i, TE * sizeof(float)); i += TE;
    qt.memcpy(s.bank_out_d[p][dev], st + i, TE * sizeof(float)); i += TE;
    if (nb > 0) {
        qt.memcpy(s.blocks_d[p][dev], st + i, (size_t)nb * TE * sizeof(float)); i += (size_t)nb * TE;
    }
    if (nk > 0) {
        qt.memcpy(s.bank_d[p][dev], st + i, (size_t)nk * TE * sizeof(float)); i += (size_t)nk * TE;
    }
    s.cur_dev = dev;
    bind_resid(s, dev);
}

void alloc_dev_bufs(inkling2_gpu_state & s, int dev) {
    DevBufs & b = s.dv[dev];
    const int E = s.n_embd;
    const int T = kInkT;
    b.xn0 = dev_alloc<float>(s, dev, (size_t)T * E);
    b.xn1 = dev_alloc<float>(s, dev, (size_t)T * E);
    b.xn2 = dev_alloc<float>(s, dev, (size_t)T * E);
    b.qq = dev_alloc<float>(s, dev, (size_t)T * s.qdim);
    b.kraw = dev_alloc<float>(s, dev, (size_t)T * s.kv_dim);
    b.vraw = dev_alloc<float>(s, dev, (size_t)T * s.kv_dim);
    b.kcur = dev_alloc<float>(s, dev, (size_t)T * s.kv_dim);
    b.vcur = dev_alloc<float>(s, dev, (size_t)T * s.kv_dim);
    b.rel = dev_alloc<float>(s, dev, (size_t)T * s.n_rel * s.n_head);
    b.sink = dev_alloc<float>(s, dev, (size_t)T * s.n_head);
    b.attn = dev_alloc<float>(s, dev, (size_t)T * s.qdim);
    b.wo = dev_alloc<float>(s, dev, (size_t)T * E);
    b.post = dev_alloc<float>(s, dev, (size_t)T * E);
    b.qgate = dev_alloc<float>(s, dev, (size_t)T * s.qdim);
    b.dynk = dev_alloc<float>(s, dev, (size_t)T * s.conv_k * s.n_kv);
    b.dynv = dev_alloc<float>(s, dev, (size_t)T * s.conv_k * s.n_kv);
    b.router = dev_alloc<float>(s, dev, (size_t)T * s.n_exp);
    b.gu = dev_alloc<float>(s, dev, (size_t)T * s.topk * 2 * s.ff);
    b.hh = dev_alloc<float>(s, dev, (size_t)T * s.topk * s.ff);
    b.down = dev_alloc<float>(s, dev, (size_t)T * s.topk * E);
    b.acc = dev_alloc<float>(s, dev, (size_t)T * E);
    b.g = dev_alloc<float>(s, dev, (size_t)T * s.d->loop_gate_rank);
    b.gain = dev_alloc<float>(s, dev, (size_t)T * E);
    b.forget = dev_alloc<float>(s, dev, (size_t)T * E);
    b.gate2 = dev_alloc<float>(s, dev, (size_t)T * 2 * E);
    b.ffn_res = dev_alloc<float>(s, dev, (size_t)T * E);
    b.ids = dev_alloc<int32_t>(s, dev, (size_t)T * s.topk);
    b.wts = dev_alloc<float>(s, dev, (size_t)T * s.topk);
    b.csr_off = dev_alloc<int32_t>(s, dev, (size_t)s.n_exp + 1);
    b.csr_cur = dev_alloc<int32_t>(s, dev, (size_t)s.n_exp);
    b.csr_active = dev_alloc<int32_t>(s, dev, (size_t)s.n_exp);
    b.csr_nact = dev_alloc<int32_t>(s, dev, 1);
    b.csr_pair = dev_alloc<int32_t>(s, dev, (size_t)T * s.topk);
    b.csr_pos = dev_alloc<int32_t>(s, dev, (size_t)T * s.topk);
    b.csr_tok = dev_alloc<int32_t>(s, dev, (size_t)T * s.topk);
    b.csr_id = dev_alloc<int32_t>(s, dev, (size_t)T * s.topk);
    b.csr_w = dev_alloc<float>(s, dev, (size_t)T * s.topk);
    b.gslot = dev_alloc<float>(s, dev, (size_t)T * s.topk);
    b.dslot = dev_alloc<float>(s, dev, (size_t)T * s.topk);
    b.gpair = dev_alloc<float>(s, dev, (size_t)T * s.topk);
    b.dpair = dev_alloc<float>(s, dev, (size_t)T * s.topk);
    b.hup = dev_alloc<float>(s, dev, (size_t)T * s.topk * s.ff);
    b.gate4 = dev_alloc<float>(s, dev, 4 * (size_t)T * 2 * E);
    b.g4 = dev_alloc<float>(s, dev, 4 * (size_t)T * s.d->loop_gate_rank);
    b.ctrl = dev_alloc<float>(s, dev, 4 * (size_t)T * E);
    {
        // XMX scratch covers a key range; xqk/xsc are M x MK and cost 780 bytes
        // per key per card (M = 3*T*n_kv), so this is the only real VRAM cost
        // of the attention path.  Covering `max_seq` costs ~630 MB at 8192 keys
        // but the deep full-attention visits are worth ~11% of a 4.8k prefill
        // (16.15 s against 18.13 s when only the sliding window is covered), so
        // the default covers `max_seq` and PF_INK_XMX_KEYS is a memory cap for
        // a host that cannot afford it.  The launch is hard-capped at this bound
        // so a deeper visit can never write past the buffer.
        const int cap = si::env::i32("PF_INK_XMX_KEYS", 0);
        int want = std::max(s.max_seq, s.window + T - 1);
        if (cap > 0) {
            want = std::min(want, cap);
        }
        const int MK = std::min(8192, ((want + 31) / 32) * 32);
        s.xmx_keys = MK;
        const int M = 3 * T * s.n_kv;
        b.xq8 = dev_alloc<int8_t>(s, dev, (size_t)M * s.hd);
        b.xqs = dev_alloc<float>(s, dev, (size_t)M);
        b.xk8 = dev_alloc<int8_t>(s, dev, (size_t)s.n_kv * MK * s.hd);
        b.xv8 = dev_alloc<int8_t>(s, dev, (size_t)s.n_kv * MK * s.hd);
        b.xks = dev_alloc<float>(s, dev, (size_t)s.n_kv);
        b.xvs = dev_alloc<float>(s, dev, (size_t)s.n_kv);
        b.xqk = dev_alloc<int32_t>(s, dev, (size_t)M * MK);
        b.xp8 = dev_alloc<uint8_t>(s, dev, (size_t)M * MK);
        b.xps = dev_alloc<float>(s, dev, (size_t)M);
        b.xsc = dev_alloc<float>(s, dev, (size_t)M * MK);
        b.xpv = dev_alloc<int32_t>(s, dev, (size_t)M * s.hd);
    }
    // activation quant scratch is sized for the larger of the token rows (E)
    // and the pair rows (topk*ff) the down pass quantizes.
    b.xq = dev_alloc<int8_t>(s, dev, (size_t)T * s.topk * s.ff);
    b.asa = dev_alloc<uint16_t>(s, dev, (size_t)T * s.topk * s.ff / 32);
    b.xs = dev_alloc<float>(s, dev, (size_t)T * s.topk * s.ff / 32);
    b.dsegs = dev_alloc<gemv_seg>(s, dev, (size_t)kSegRing * 16);
    b.hsegs = host_alloc<gemv_seg>(s, (size_t)kSegRing * 16);
    b.d_nvsegs = dev_alloc<ink_nvfp4_seg>(s, dev, (size_t)kSegRing * 16);
    b.h_nvsegs = host_alloc<ink_nvfp4_seg>(s, (size_t)kSegRing * 16);
    if (dev == 0) {
        b.logits = dev_alloc<float>(s, dev, (size_t)s.vocab);
    }
}

void alloc_visits(inkling2_gpu_state & s) {
    for (int v = 0; v < s.n_visit; v++) {
        const int phys = s.d->visit_phys[v];
        const int dev = s.e->layer_dev_[(size_t)phys];
        VisitBuf & b = s.vis[v];
        b.dev = dev;
        // A chunk of T tokens reads keys as old as pos-T+1-window+1 for its
        // first query, so the ring must retain window + T - 1 entries.
        b.cap = s.d->visit_full_attn[v] ? s.max_seq : (s.window + kInkT - 1);
        b.slots = s.e->state_slots();
        b.kv_stride = (size_t)b.cap * s.kv_dim;
        b.conv_stride = (size_t)s.conv_hist * s.conv_ch;
        b.k = dev_alloc<sycl::half>(s, dev, (size_t)b.slots * b.kv_stride);
        b.v = dev_alloc<sycl::half>(s, dev, (size_t)b.slots * b.kv_stride);
        b.conv = dev_alloc<float>(s, dev, (size_t)b.slots * b.conv_stride);
    }
}

void reset_visits(inkling2_gpu_state & s) {
    for (int v = 0; v < s.n_visit; v++) {
        VisitBuf & b = s.vis[v];
        sycl::queue & q = *s.dv[b.dev].q;
        q.memset(b.k, 0, (size_t)b.slots * b.kv_stride * sizeof(sycl::half));
        q.memset(b.v, 0, (size_t)b.slots * b.kv_stride * sizeof(sycl::half));
        q.memset(b.conv, 0, (size_t)b.slots * b.conv_stride * sizeof(float));
    }
    for (int d = 0; d < s.n_dev; d++) {
        s.dv[d].q->wait();
    }
    s.cur_dev = 0;
}

// Zero one slot's KV ring and conv history (a fresh sequence on that slot).
void reset_visit_slot(inkling2_gpu_state & s, int slot) {    if (slot < 0) {
        return;
    }
    for (int v = 0; v < s.n_visit; v++) {
        VisitBuf & b = s.vis[v];
        if (slot >= b.slots) {
            continue;
        }
        sycl::queue & q = *s.dv[b.dev].q;
        q.memset(b.k_of(slot), 0, b.kv_stride * sizeof(sycl::half));
        q.memset(b.v_of(slot), 0, b.kv_stride * sizeof(sycl::half));
        q.memset(b.conv_of(slot), 0, b.conv_stride * sizeof(float));
    }
    // The per-forward scratch (residual stream, depth blocks, cross-pass bank,
    // controller messages) is shared across slots - a forward re-derives it
    // from the embeddings.  But two forwards in one process must not inherit
    // each other's leftovers: a re-primed sequence at the same positions
    // reproduced its logits only to ~1.0, which is the depth-block history the
    // depth mix would read if `n_blocks` were not reset (it is, but zeroing the
    // buffers too removes any stale-row read from a padded tail).
    for (int p = 0; p < 2; p++) {
        for (int d = 0; d < s.n_dev; d++) {
            const size_t TE = (size_t)kInkT * s.n_embd;
            sycl::queue & q = *s.dv[d].q;
            q.memset(s.cur_d[p][d], 0, TE * sizeof(float));
            q.memset(s.blocks_d[p][d], 0, (size_t)kMaxDepth * TE * sizeof(float));
            q.memset(s.bank_d[p][d], 0, (size_t)kMaxDepth * TE * sizeof(float));
            q.memset(s.mix_d[p][d], 0, 4 * TE * sizeof(float));
            q.memset(s.msg_d[p][d], 0, 4 * TE * sizeof(float));
        }
    }
    for (int d = 0; d < s.n_dev; d++) {
        s.dv[d].q->wait();
    }
}

gemv_seg mkseg(const void * w, uint32_t type, int K, int N, const float * x, float * out, float alpha = 1.f) {
    gemv_seg g{};
    g.w = w;
    g.type = type;
    g.K = K;
    g.n_rows = N;
    g.x = x;
    g.x_stride = K;
    g.out = out;
    g.out_stride = N;
    g.alpha = alpha;
    return g;
}

// One segment launch per equal-type run.  TB is the token count (1 or 32), and
// each segment's x/out arrays are laid out [TB][K] / [TB][N].
void gemv(inkling2_gpu_state & s, int dev, const std::vector<gemv_seg> & segs, int TB) {
    if (segs.empty()) {
        return;
    }
    sycl::queue & q = *s.dv[dev].q;
    std::vector<gemv_seg> group;
    size_t i = 0;
    while (i < segs.size()) {
        const uint32_t t = segs[i].type;
        int rows = 0;
        size_t j = i;
        group.clear();
        while (j < segs.size() && segs[j].type == t) {
            if (segs[j].K % 256 != 0) {
                throw std::runtime_error("inkling2: dense GEMV K is not a 256 multiple");
            }
            rows += segs[j].n_rows;
            group.push_back(segs[j]);
            j++;
        }
        if (TB == 1 || TB == 8 || TB == 16 || TB == 32) {
            const gemv_seg * d = stage_segs(s, dev, group);
            gemv_group_launch(q, t, d, (int)group.size(), rows, TB, 0, 0);
        } else if (TB > 32 && TB % 32 == 0) {
            // The native segment GEMV stages 256 values per token in SLM, so a
            // token block is at most 32.  n_tok_blocks is the intended way to
            // cover a deeper chunk: the kernel walks token block b at
            // TB*b*x_stride, not a pointer-shifted copy.
            const gemv_seg * d = stage_segs(s, dev, group);
            gemv_group_launch(q, t, d, (int)group.size(), rows, 32, 0, TB / 32);
        } else {
            // Batched-decode rows and odd chunk tails: the GEMV kernel only has
            // TB of 1/8/16/32, so run one token per launch rather than let a
            // TB=2..7 shape fall into the 32-token template (it reads 32 rows
            // from a 2-row buffer and faults).
            for (int b = 0; b < TB; b++) {
                std::vector<gemv_seg> one = group;
                for (gemv_seg & g : one) {
                    g.x += (size_t)b * (size_t)g.x_stride;
                    g.out += (size_t)b * (size_t)g.out_stride;
                }
                const gemv_seg * d = stage_segs(s, dev, one);
                gemv_group_launch(q, t, d, (int)one.size(), rows, 1, 0, 0);
            }
        }
        i = j;
    }
}

// oneDNN int8 prefill GEMM for one dense projection.  The raw GGUF weight is
// registered once at create (key = its device pointer); the activation is
// quantized per distinct input, then every GEMM that shares it reuses the view.
bool dgemm(inkling2_gpu_state & s, int dev, const wt & w, const float * x, float * out, int T) {
    if (si::env::flag("PF_INK_NO_DGEMM")) return false; // DIAG
    dnnl_gemm * D = s.e->dnnl_dev_[(size_t)dev].get();
    if (!D) {
        return false;
    }
    act_view v = D->quantize(x, nullptr, w.K, 0, T, w.K, false);
    if (!v.valid()) {
        static int once = 0;
        if (once++ < 3) si::logf("[inkling2] dgemm: quantize invalid K=%d T=%d\n", w.K, T);
        return false;
    }
    const bool ok = D->gemm(v, s.e->wptr(dev, w.data), nullptr, 1.f, T, w.K, out, w.N);
    if (!ok) {
        static int once = 0;
        if (once++ < 3) si::logf("[inkling2] dgemm: gemm failed K=%d N=%d T=%d type=%u\n", w.K, w.N, T, w.type);
    }
    return ok;
}


// Default routed-expert path: raw NVFP4/Q5_K/Q8 planes.  Decode uses the
// single-token device-id kernels; prefill groups pairs by expert with the
// engine's CSR build and the scalar grouped kernels.

void run_experts_scalar(inkling2_gpu_state & s, const inkling2_layer & L, DevBufs & b, int dev, sycl::queue & q,
                        int T, int n_valid, int np, size_t gu_plane, size_t dn_plane) {
    const engine & e = *s.e;
    auto W = [&](const void * p) { return e.wptr(dev, p); };
    auto F = [&](const float * p) { return (const float *)e.wptr(dev, p); };
    const int E = s.n_embd;
    if (T == 1) {
        int32_t ids[kMaxBlocks] = {0};
        float wts[kMaxBlocks] = {0};
        const bool need_host = L.gate_up_type != GGML_TYPE_NVFP4 || L.down_type != GGML_TYPE_NVFP4;
        if (need_host) {
            q.memcpy(ids, b.ids, (size_t)s.topk * sizeof(int32_t));
            q.memcpy(wts, b.wts, (size_t)s.topk * sizeof(float));
            q.wait();
        }
        if (L.gate_up_type == GGML_TYPE_NVFP4) {
            ink_nvfp4_moe_launch(q, W(L.gate_up_data), gu_plane, b.ids,
                                 L.gate_up_scale ? F(L.gate_up_scale) : nullptr, nullptr, b.xn2, b.gu, E,
                                 2 * s.ff, s.topk, 0, 2 * s.ff);
        } else {
            std::vector<gemv_seg> gu;
            for (int j = 0; j < s.topk; j++) {
                const int id = ids[j];
                const float gs = L.gate_up_scale ? L.gate_up_scale[id] : 1.f;
                gu.push_back(mkseg((const char *)W(L.gate_up_data) + (size_t)id * gu_plane, L.gate_up_type, E,
                                   2 * s.ff, b.xn2, b.gu + (size_t)j * 2 * s.ff, gs));
            }
            gemv(s, dev, gu, 1);
        }
        ink_situ_batch_launch(q, b.gu, b.hh, s.topk, s.ff, s.d->situ_beta, s.d->situ_linear_beta);
        if (L.down_type == GGML_TYPE_NVFP4) {
            ink_nvfp4_moe_launch(q, W(L.down_data), dn_plane, b.ids, L.down_scale ? F(L.down_scale) : nullptr,
                                 b.wts, b.hh, b.down, s.ff, E, s.topk, s.ff, E);
        } else if (L.down_type == GGML_TYPE_Q8_0) {
            std::vector<ink_nvfp4_seg> q8;
            for (int j = 0; j < s.topk; j++) {
                const int id = ids[j];
                const float ds = (L.down_scale ? L.down_scale[id] : 1.f) * wts[j];
                q8.push_back({(const char *)W(L.down_data) + (size_t)id * dn_plane, b.hh + (size_t)j * s.ff,
                              b.down + (size_t)j * E, ds});
            }
            const ink_nvfp4_seg * d = stage_nv(s, dev, q8);
            ink_q8_0_gemv_launch(q, d, (int)q8.size(), s.ff, E, 1, s.ff, E);
        }
        ink_reduce_topk_launch(q, b.down, b.acc, s.topk, E);
        return;
    }
    moe_csr_clear_launch(q, b.csr_off, b.csr_cur, b.csr_active, b.csr_nact, s.n_exp);
    moe_csr_count_launch(q, b.ids, np, b.csr_off);
    moe_csr_prefix_launch(q, b.csr_off, b.csr_active, b.csr_nact, s.n_exp);
    moe_csr_scatter_launch(q, b.ids, b.csr_off, b.csr_cur, b.csr_pair, np);
    moe_csr_pos_launch(q, b.csr_pair, b.csr_pos, np);
    ink_csr_prep_launch(q, b.csr_pair, b.wts, b.csr_tok, b.csr_w, b.csr_id, s.topk, np);
    if (L.gate_up_type == GGML_TYPE_NVFP4) {
        ink_nvfp4_csr_gate_up_launch(q, W(L.gate_up_data), gu_plane, b.csr_off, b.csr_tok,
                                     L.gate_up_scale ? F(L.gate_up_scale) : nullptr, b.xn2, b.gu, E, 2 * s.ff, np,
                                     E, s.n_exp);
    } else {
        ink_q5k_csr_gate_up_launch(q, W(L.gate_up_data), gu_plane, b.csr_off, b.csr_tok,
                                   L.gate_up_scale ? F(L.gate_up_scale) : nullptr, b.xn2, b.gu, E, 2 * s.ff, np,
                                   E, s.n_exp);
    }
    ink_situ_batch_launch(q, b.gu, b.hh, np, s.ff, s.d->situ_beta, s.d->situ_linear_beta);
    if (L.down_type == GGML_TYPE_NVFP4) {
        ink_nvfp4_csr_down_launch(q, W(L.down_data), dn_plane, b.csr_off, b.csr_tok, b.csr_id,
                                  L.down_scale ? F(L.down_scale) : nullptr, b.csr_w, b.hh, b.down, s.ff, E, np,
                                  s.ff, s.n_exp);
    } else {
        ink_q8_csr_down_launch(q, W(L.down_data), dn_plane, b.csr_off, b.csr_tok, b.csr_id, nullptr, b.csr_w,
                               b.hh, b.down, s.ff, E, np, s.ff, s.n_exp);
    }
    ink_reduce_csr_launch(q, b.down, b.csr_pos, s.topk, n_valid, E, b.acc);
}

// Batched-decode context: one token per row, each row an independent sequence
// with its own absolute position and KV/conv slot.  Null `bc` means the ordinary
// single-sequence path (prefill chunk or single-token decode).
struct batch_ctx {
    const int32_t * pos = nullptr;
    const int32_t * slot = nullptr;
    int n = 0;
};

// Run one stateful conv over the residual chunk.  In batch mode each row is its
// own sequence and addresses its own conv-state slot, so the conv runs once per
// row (T=1 each); otherwise it is the usual whole-chunk launch.  `state_off` is
// the channel-slice offset inside the per-visit history (k|v|attn|ffn regions).
void run_conv(sycl::queue & q, VisitBuf & vb, const batch_ctx * bc, int slot, const float * x, const float * w,
              const float * dyn, size_t state_off, float * out, int T, int C, int n_heads,int conv_ch, int k,
              int n_valid, bool snap = false) {
    if (bc) {
        for (int r = 0; r < bc->n; r++) {
            const float * rdyn = dyn ? dyn + (size_t)r * k * n_heads : nullptr;
            ink_conv_launch(q, x + (size_t)r * C, w, rdyn, vb.conv_of(bc->slot[r]) + state_off,
                            out + (size_t)r * C, 1, C, conv_ch, k, 1);
            // One row boundary of a verify: record this region's state after
            // row r.  Different run_conv calls own disjoint state_off regions,
            // so row r's snapshot is complete once every call has recorded it.
            if (snap && vb.conv_snap) {
                q.memcpy(vb.conv_snap + (size_t)r * vb.conv_stride + state_off,
                         vb.conv_of(bc->slot[r]) + state_off, (size_t)C * sizeof(float));
            }
        }
        return;
    }
    ink_conv_launch(q, x, w, dyn, vb.conv_of(slot) + state_off, out, T, C, conv_ch, k, n_valid);
}

void run_layer(inkling2_gpu_state & s, int v, int phys, int ip, int pass, int n_blocks, int n_bank, int pos0,
               int T, int n_valid, int slot = 0, const batch_ctx * bc = nullptr) {
    const engine & e = *s.e;
    const inkling2_layer & L = inkling2_layer_of(e.m.layers[(size_t)phys]);
    const int dev = s.e->layer_dev_[(size_t)phys];
    wait_switch(s, dev);
    DevBufs & b = s.dv[dev];
    sycl::queue & q = *b.q;
    const int E = s.n_embd;
    const bool is_swa = s.d->is_swa[phys];
    const int TE = T * E;
    auto W = [&](const void * p) { return e.wptr(dev, p); };
    auto F = [&](const float * p) { return (const float *)e.wptr(dev, p); };
    // ---- attention inputs (depth mix, then the cross-pass controller) ----
    const float * in0 = s.cur;
    const float * in1 = s.cur;
    const float * in2 = s.cur;
    if (L.attn_res_query) {
        ink_mix_launch(q, s.blocks, n_blocks, s.cur, F(L.attn_res_query), s.mix, T, E,
                       L.attn_res_query_count);
        in0 = s.mix;
        in1 = s.mix + (L.attn_res_query_count == 1 ? 0 : (size_t)T * E);
        in2 = s.mix + (L.attn_res_query_count == 1 ? 0 : 2 * (size_t)T * E);
    }
    if (pass > 0 && n_bank >= 0) {
        ink_mix_launch(q, s.bank, n_bank, s.bank_out, F((const float *)L.loop_msg_query.data), s.msg, T, E, 4);
        const int R = L.loop_ctrl_down[0].N;
        ink_ctrl_fused_launch(q, in0, in1, in2, in0, s.msg, F((const float *)L.loop_ctrl_down[0].data),
                              F((const float *)L.loop_ctrl_down[1].data), F((const float *)L.loop_ctrl_down[2].data),
                              F((const float *)L.loop_ctrl_down[3].data), F((const float *)L.loop_ctrl_gain[0].data),
                              F((const float *)L.loop_ctrl_gain[1].data), F((const float *)L.loop_ctrl_gain[2].data),
                              F((const float *)L.loop_ctrl_gain[3].data), F((const float *)L.loop_ctrl_forget[0].data),
                              F((const float *)L.loop_ctrl_forget[1].data),
                              F((const float *)L.loop_ctrl_forget[2].data),
                              F((const float *)L.loop_ctrl_forget[3].data), b.ctrl, T, E, R, 0, 3);
        in0 = b.ctrl;
        in1 = b.ctrl + (size_t)T * E;
        in2 = b.ctrl + 2 * (size_t)T * E;
    }
    if (is_swa) {
        const float * an = F(L.attn_norm);
        if (pass > 0 && n_bank >= 0) {
            rmsnorm_launch(q, in0, an, b.xn0, T, E, s.eps);
            rmsnorm_launch(q, in1, an, b.xn1, T, E, s.eps);
            rmsnorm_launch(q, in2, an, b.xn2, T, E, s.eps);
            in0 = b.xn0;
            in1 = b.xn1;
            in2 = b.xn2;
        } else {
            rmsnorm_launch(q, in0, an, b.xn0, T, E, s.eps);
            in0 = in1 = in2 = b.xn0;
        }
    } else {
        rmsnorm_launch(q, in0, F(L.q_inp_norm), b.xn0, T, E, s.eps);
        rmsnorm_launch(q, in1, F(L.k_inp_norm), b.xn1, T, E, s.eps);
        rmsnorm_launch(q, in2, F(L.v_inp_norm), b.xn2, T, E, s.eps);
        in0 = b.xn0;
        in1 = b.xn1;
        in2 = b.xn2;
    }

    // ---- projections ------------------------------------------------------
    // Dense projections: one activation quantization per input, then the
    // oneDNN int8 GEMMs that share it (the 35B's prefill path).  The scalar
    // segment GEMV remains the fallback when oneDNN is unavailable.
    dnnl_gemm * DG = e.dnnl_dev_[(size_t)dev].get();
    bool d_ok = DG != nullptr;
    if (d_ok) {
        act_view v0 = DG->quantize(in0, nullptr, E, 0, T, E, false);
        if (!v0.valid()) {
            d_ok = false;
        } else {
            d_ok = DG->gemm(v0, e.wptr(dev, L.wq.data), nullptr, 1.f, T, E, b.qq, s.qdim)
                   && DG->gemm(v0, e.wptr(dev, L.attn_rel.data), nullptr, 1.f, T, E, b.rel,
                               s.n_rel * s.n_head)
                   && DG->gemm(v0, e.wptr(dev, L.wgate.data), nullptr, 1.f, T, E, b.qgate, s.qdim);
        }
        if (d_ok) {
            act_view v1 = DG->quantize(in1, nullptr, E, 0, T, E, false);
            d_ok = v1.valid() && DG->gemm(v1, e.wptr(dev, L.wk.data), nullptr, 1.f, T, E, b.kraw, s.kv_dim);
        }
        if (d_ok) {
            act_view v2 = DG->quantize(in2, nullptr, E, 0, T, E, false);
            d_ok = v2.valid() && DG->gemm(v2, e.wptr(dev, L.wv.data), nullptr, 1.f, T, E, b.vraw, s.kv_dim);
        }
    }
    if (!d_ok) {
        static int once = 0;
        if (once++ < 3) si::logf("[inkling2] dense q8 group fell back to gemv\n");
        std::vector<gemv_seg> q8;
        q8.push_back(mkseg(W(L.wq.data), L.wq.type, E, s.qdim, in0, b.qq));
        q8.push_back(mkseg(W(L.wk.data), L.wk.type, E, s.kv_dim, in1, b.kraw));
        q8.push_back(mkseg(W(L.wv.data), L.wv.type, E, s.kv_dim, in2, b.vraw));
        q8.push_back(mkseg(W(L.attn_rel.data), L.attn_rel.type, E, s.n_rel * s.n_head, in0, b.rel));
        q8.push_back(mkseg(W(L.wgate.data), L.wgate.type, E, s.qdim, in0, b.qgate));
        gemv(s, dev, q8, T);
    }
    std::vector<gemv_seg> bf;
    bf.push_back(mkseg(W(L.attn_sink_proj.data), L.attn_sink_proj.type, E, s.n_head, in0, b.sink));
    if (!is_swa) {
        bf.push_back(mkseg(W(L.attn_k_conv_proj.data), L.attn_k_conv_proj.type, E,
                           L.attn_k_conv_proj.N, in1, b.dynk));
        bf.push_back(mkseg(W(L.attn_v_conv_proj.data), L.attn_v_conv_proj.type, E,
                           L.attn_v_conv_proj.N, in2, b.dynv));
    }
    gemv(s, dev, bf, T);

    VisitBuf & vb = s.vis[v];
    // Batched decode: each row is its own sequence with its own conv-state slot,
    // so the stateful conv runs once per row (T=1 each).  The shared dense
    // GEMMs above and the attention below are what the batch amortizes.
    run_conv(q, vb, bc, slot, b.kraw, F((const float *)L.attn_k_conv.data), is_swa ? nullptr : b.dynk, 0, b.kcur,
             T, s.kv_dim, s.n_kv, s.conv_ch, s.conv_k, n_valid, bc && s.dsp_snap);
    run_conv(q, vb, bc, slot, b.vraw, F((const float *)L.attn_v_conv.data), is_swa ? nullptr : b.dynv,
             (size_t)s.kv_dim, b.vcur, T, s.kv_dim, s.n_kv, s.conv_ch, s.conv_k, n_valid, bc && s.dsp_snap);

    for (int t = 0; t < T; t++) {
        const int pos = bc ? bc->pos[t] : pos0 + t;
        s.tau[t] = is_swa ? 1.f
                          : 1.f + s.d->log_scale_alpha *
                                      std::log(std::max(1.f, (float)(pos + 1) / (float)s.d->log_scale_floor));
    }
    ink_clip_launch(q, b.qq, b.kcur, b.rel, b.vcur, F(L.attn_q_clip), F(L.attn_rel_clip), s.tau, T, s.n_head,
                    s.n_kv, s.hd, s.n_rel, s.d->qk_clip, s.d->relative_clip, s.eps);
    if (si::env::flag("PF_INK_SERIAL")) q.wait(); // DIAG: serialize the host-tau consumer
    const char * ax = si::env::str("PF_INK_ATTN_XMX");
    // XMX wins once the key count is large enough to amortize the int8
    // quantize + oneDNN dispatch; below that the scalar kernel is faster.
    const bool xmx_on = !(ax && atoi(ax) == 0);
    const int xmx_min = si::env::i32("PF_INK_ATTN_XMX_MIN", 256);
    bool xmx = false;
    if (bc) {
        // Batched decode always takes the scalar per-row kernel: the XMX path is
        // the prefill chunk form (one linear key range), and a decode row is a
        // single query.  The kernels read per-row pos/slot on the device, so the
        // arrays must be device-accessible: `bc->pos`/`bc->slot` are the caller's
        // host arrays (a std::vector in the scheduler, stack arrays in a
        // harness) and using them here is an out-of-scope host read on Level
        // Zero.  run_chunk already copied them into `s.info` (host USM, which the
        // device can read); that is the copy the kernels must use.
        ink_kv_store_batch_launch(q, b.kcur, b.vcur, vb.k, vb.v, vb.cap, s.info->pos, s.info->slot,
                                  (int64_t)vb.kv_stride, bc->n, s.kv_dim);
        ink_attn_batch_launch(q, b.qq, vb.k, vb.v, b.rel, F(L.attn_rel_bias), b.sink, b.attn, bc->n, s.info->pos,
                              s.info->slot, (int64_t)vb.kv_stride, s.n_head, s.n_kv, s.hd, s.n_rel, s.extent,
                              s.window, s.d->visit_full_attn[v] ? 1 : 0, vb.cap);
    } else {
    ink_kv_store_launch(q, b.kcur, b.vcur, vb.k_of(slot), vb.v_of(slot), vb.cap, pos0, T, s.kv_dim, n_valid);
    if (xmx_on && T > 1) {
        const int pmax = pos0 + n_valid - 1;
        const int start = is_swa ? std::max(0, pos0 - s.window + 1) : 0;
        const int nkeys = pmax - start + 1;
        const int MK = s.xmx_keys;
        if (nkeys >= xmx_min && nkeys <= MK) {
            xmx = ink_attn_xmx_launch(
                q, b.qq, vb.k_of(slot), vb.v_of(slot), b.rel, F(L.attn_rel_bias), b.sink, b.attn, T, s.n_head,
                s.n_kv, s.hd, s.n_rel, s.extent, s.window, is_swa ? 0 : 1, vb.cap, pos0, n_valid, MK, b.xq8, b.xqs,
                b.xk8, b.xv8, b.xks, b.xvs, b.xqk, b.xp8, b.xps, b.xsc, b.xpv);
        }
    }
    if (!xmx) {
        ink_attn_launch(q, b.qq, vb.k_of(slot), vb.v_of(slot), b.rel, F(L.attn_rel_bias), b.sink, b.attn, T,
                        s.n_head, s.n_kv, s.hd, s.n_rel, s.extent, s.window, s.d->visit_full_attn[v] ? 1 : 0,
                        vb.cap, pos0);
    }
    }

    ink_ew_launch(q, 2, b.attn, b.qgate, b.attn, T * s.qdim, 0.f);
    if (!dgemm(s, dev, L.wo, b.attn, b.wo, T)) {
        std::vector<gemv_seg> wo;
        wo.push_back(mkseg(W(L.wo.data), L.wo.type, s.qdim, E, b.attn, b.wo));
        gemv(s, dev, wo, T);
    }
    run_conv(q, vb, bc, slot, b.wo, F((const float *)L.attn_post_conv.data), nullptr, (size_t)2 * s.kv_dim, b.post,
             T, E, 1, s.conv_ch, s.conv_k, n_valid, bc && s.dsp_snap);

    // residual / new depth block
    if (ip % s.d->attn_res_block == 0) {
        ink_ew_launch(q, 0, s.cur, nullptr, s.blocks + (size_t)n_blocks * TE, TE, 0.f);
        ink_ew_launch(q, 0, b.post, nullptr, s.cur, TE, 0.f);
    } else {
        ink_ew_launch(q, 1, s.cur, b.post, s.cur, TE, 0.f);
    }
    if (si::env::i32("PF_INK_DUMP_IP", -1) == ip) {
        auto cs = [&](const float * ptr, size_t n, const char * nm) {
            std::vector<float> hz(n);
            q.memcpy(hz.data(), ptr, n * sizeof(float)).wait();
            double a = 0.0, mx = 0.0;
            for (size_t z = 0; z < n; z++) { a += (double)hz[z] * hz[z]; mx = std::max(mx, (double)std::fabs(hz[z])); }
            std::fprintf(stderr, "[inkdump] ip=%d pass=%d %-6s sum %.5f max %.5f\n", ip, pass, nm, a, mx);
        };
        cs(b.post, (size_t)n_valid * E, "post");
        cs(b.attn, (size_t)n_valid * s.qdim, "attn");
        cs(b.wo, (size_t)n_valid * E, "wo");
        cs(b.acc, (size_t)n_valid * E, "acc");
        cs(b.xn2, (size_t)n_valid * E, "xn2");
    }
    ink_ew_launch(q, 0, s.cur, nullptr, b.ffn_res, TE, 0.f);

    // ---- FFN --------------------------------------------------------------
    const int nb_now = n_blocks + (ip % s.d->attn_res_block == 0 ? 1 : 0);
    ink_mix_launch(q, s.blocks, nb_now, s.cur, F(L.ffn_res_query), s.mix, T, E, 1);
    const float * fm = s.mix;
    if (pass > 0 && n_bank >= 0) {
        const int R = L.loop_ctrl_down[3].N;
        ink_ctrl_fused_launch(q, s.mix, s.mix, s.mix, s.mix, s.msg, F((const float *)L.loop_ctrl_down[0].data),
                              F((const float *)L.loop_ctrl_down[1].data), F((const float *)L.loop_ctrl_down[2].data),
                              F((const float *)L.loop_ctrl_down[3].data), F((const float *)L.loop_ctrl_gain[0].data),
                              F((const float *)L.loop_ctrl_gain[1].data), F((const float *)L.loop_ctrl_gain[2].data),
                              F((const float *)L.loop_ctrl_gain[3].data), F((const float *)L.loop_ctrl_forget[0].data),
                              F((const float *)L.loop_ctrl_forget[1].data),
                              F((const float *)L.loop_ctrl_forget[2].data),
                              F((const float *)L.loop_ctrl_forget[3].data), b.xn2, T, E, R, 3, 1);
        fm = b.xn2;
    }
    rmsnorm_launch(q, fm, F(L.ffn_norm), b.xn2, T, E, s.eps);

    // router
    std::vector<gemv_seg> rg;
    rg.push_back(mkseg(W(L.ffn_gate_inp.data), L.ffn_gate_inp.type, E, s.n_exp, b.xn2, b.router));
    gemv(s, dev, rg, T);
    ink_router_launch(q, b.router, F(L.ffn_exp_probs_b), b.ids, b.wts, T, s.n_exp, s.topk,
                      s.hp->expert_weights_scale, 1e-20f);
    const int np = n_valid * s.topk;
    const size_t gu_plane = (size_t)(2 * s.ff) * quant_row_bytes(L.gate_up_type, E);
    const size_t dn_plane = (size_t)s.n_embd * quant_row_bytes(L.down_type, s.ff);
    const char * eu = si::env::str("PF_INK_EXPERT_U4");
    const bool exp_u4 = !(eu && atoi(eu) == 0); // default on (the faster path)
    if (!exp_u4) {
        run_experts_scalar(s, L, b, dev, q, T, n_valid, np, gu_plane, dn_plane);
    } else {
    const inkling2_gpu_state::LayerBank & bk = s.layer_bank[phys];
    if (!bk.g || !bk.d) {
        throw std::runtime_error("inkling2: u4 expert bank missing");
    }
    act_quant_grp_run(q, b.xn2, E, T, E, b.xq, b.asa, b.xs);
    if (T == 1) {
        ink_pair_scales_launch(q, b.ids, L.gate_up_scale ? F(L.gate_up_scale) : nullptr,
                               L.down_scale ? F(L.down_scale) : nullptr, b.wts, b.gpair, b.dpair, s.topk);
        // Decode: the prefill-shaped grouped kernel is 32-row tiled and wastes
        // seven eighths of each tile at M=1.  Use the engine's u4 GEMV for the
        // fused gate/up, then the raw scalar down (uploaded for this path).
        moe_u4_gemv_launch(q, bk.g, bk.gp, nullptr, b.ids, s.topk, b.xq, b.asa, b.xs, E, 2 * s.ff, b.gu,
                           2 * s.ff, nullptr, s.topk);
        ink_situ_batch_launch(q, b.gu, b.hup, s.topk, s.ff, s.d->situ_beta, s.d->situ_linear_beta, b.gpair);
        // Down: the single-tensor down bank has scale at plane+vb, which is
        // exactly what moe_u4_gemv_launch reads.  top_k=1 makes the activation
        // row the pair id (the h buffer is pair-id ordered).
        act_quant_grp_run(q, b.hup, s.ff, s.topk, s.ff, b.xq, b.asa, b.xs);
        moe_u4_gemv_launch(q, bk.d, bk.dp, nullptr, b.ids, s.topk, b.xq, b.asa, b.xs, s.ff, E, b.down, E,
                           nullptr, 1);
        ink_reduce_pair_launch(q, b.down, b.dpair, s.topk, n_valid, E, b.acc);
    } else {
    moe_csr_clear_launch(q, b.csr_off, b.csr_cur, b.csr_active, b.csr_nact, s.n_exp);
    moe_csr_count_launch(q, b.ids, np, b.csr_off);
    moe_csr_prefix_launch(q, b.csr_off, b.csr_active, b.csr_nact, s.n_exp);
    moe_csr_scatter_launch(q, b.ids, b.csr_off, b.csr_cur, b.csr_pair, np);
    moe_csr_pos_launch(q, b.csr_pair, b.csr_pos, np);
    ink_csr_pair_scales_launch(q, b.csr_off, b.csr_pair, L.gate_up_scale ? F(L.gate_up_scale) : nullptr,
                               L.down_scale ? F(L.down_scale) : nullptr, b.wts, b.gpair, b.dpair, s.n_exp, np);
    // One launch computes every active expert's gate rows, one the up rows, and
    // one the down projection; all three read the resident u4 bank.
    // The engine's grouped prefill quantizer, not moe_actq_launch: the latter's
    // subgroup-maximum reduction hangs IGC on the A770.
        if (!moe_grp_u4_launch(q, bk.g, bk.gp, b.csr_off, b.csr_pair, b.csr_active, b.csr_nact, s.n_exp, b.xq,
                               b.asa, b.xs, b.gu, 2 * s.ff, E, s.ff, s.topk, nullptr, 0) ||
            !moe_grp_u4_launch(q, bk.g, bk.gp, b.csr_off, b.csr_pair, b.csr_active, b.csr_nact, s.n_exp, b.xq,
                               b.asa, b.xs, b.gu + s.ff, 2 * s.ff, E, s.ff, s.topk, nullptr, 1)) {
            throw std::runtime_error("inkling2: u4 gate/up launch declined");
        }
        ink_situ_batch_launch(q, b.gu, b.hup, np, s.ff, s.d->situ_beta, s.d->situ_linear_beta, b.gpair);
        act_quant_grp_run(q, b.hup, s.ff, np, s.ff, b.xq, b.asa, b.xs);
        if (!moe_grp_u4_launch(q, bk.d, bk.dp, b.csr_off, b.csr_pair, b.csr_active, b.csr_nact, s.n_exp, b.xq,
                               b.asa, b.xs, b.down, E, s.ff, E, 1, nullptr, 0, /*single=*/true)) {
            throw std::runtime_error("inkling2: u4 down launch declined");
        }
        ink_reduce_pair_launch(q, b.down, b.dpair, s.topk, n_valid, E, b.acc);
    }
    } // exp_u4
    run_conv(q, vb, bc, slot, b.acc, F((const float *)L.ffn_post_conv.data), nullptr,
             (size_t)2 * s.kv_dim + E, b.post, T, E, 1, s.conv_ch, s.conv_k, n_valid, bc && s.dsp_snap);
    ink_ew_launch(q, 1, b.ffn_res, b.post, s.cur, TE, 0.f);
}

// DSpark target taps: `dflash.target_layers` are *visit* ids.  The last id is
// not a visit - it is the final norm output (the reference's
// t_layer_inp[n_layer]), so the first n_target-1 are captured at the visit's
// layer input and the last at the head input.
int dsp_tap_slot(const inkling2_gpu_state & s, int v) {
    if (!s.dspark_on || !s.dspark) {
        return -1;
    }
    const dflash_hp & hp = s.dspark->hp;
    for (int i = 0; i + 1 < hp.n_tgt_layer; i++) {
        if (hp.tgt_layer[i] == v) {
            return i;
        }
    }
    return -1;
}

// Capture a visit's input residual stream for every row of this forward.  One
// contiguous copy per tap; the taps are host USM so the injection can read them
// from the drafter's queue regardless of which card produced them.
void dspark_capture_visit(inkling2_gpu_state & s, int v, int T) {
    const int slot = dsp_tap_slot(s, v);
    if (slot < 0) {
        return;
    }
    sycl::queue & q = *s.dv[s.cur_dev].q;
    q.memcpy(s.dsp_tap + (size_t)slot * s.dsp_tap_cap * s.n_embd, s.cur, (size_t)T * s.n_embd * sizeof(float));
}

// The final norm output (target_layers' last id), i.e. the head input for every
// row.  Runs the output depth-mix + norm over the whole chunk, not one row: the
// drafter's injection needs every committed token.
void dspark_capture_output(inkling2_gpu_state & s, int T) {
    if (!s.dspark_on) {
        return;
    }
    const int slot = s.dspark->hp.n_tgt_layer - 1;
    // The output mix query / norm are uploaded only to device 0 (they are the
    // head's, and the head runs on device 0).  s.cur is host USM, readable from
    // device 0 regardless of which card produced it, so capture there.
    const int dev = 0;
    sycl::queue & q = s.e->dev_queue(dev);
    DevBufs & b0 = s.dv[dev];
    const float * oq = (const float *)s.e->wptr(dev, inkling2_extras(s.e->m).output_res_query);
    const float * onorm = (const float *)s.e->wptr(dev, s.e->m.output_norm);
    ink_mix_launch(q, s.blocks, s.n_blocks, s.cur, oq, b0.xn1, T, s.n_embd, 1);
    rmsnorm_launch(q, b0.xn1, onorm, b0.xn2, T, s.n_embd, s.eps);
    q.memcpy(s.dsp_tap + (size_t)slot * s.dsp_tap_cap * s.n_embd, b0.xn2, (size_t)T * s.n_embd * sizeof(float));
}

void run_chunk(inkling2_gpu_state & s, const int * toks, const int * img_rows, int T, int n_valid, int pos0,
               bool want_logits, std::vector<float> * out_logits, int slot = 0, batch_ctx * bc = nullptr) {
    engine & e = *s.e;
    const int E = s.n_embd;
    const bool tprof = si::env::flag("PF_INK_TIME");
    auto t0 = std::chrono::steady_clock::now();
    auto mark = [&](const char * what) {
        if (!tprof) {
            return;
        }
        for (int d = 0; d < s.n_dev; d++) {
            e.dev_queue(d).wait();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[inktime] %-10s %.2f ms\\n", what, ms);
        t0 = std::chrono::steady_clock::now();
    };
    const bool intr = si::env::flag("PF_INK_TRACE");
    auto tsum = [&](const char * tag) {
        if (!intr) return;
        const int dev = s.cur_dev;
        sycl::queue & qq = e.dev_queue(dev);
        const int nv = n_valid > 0 ? n_valid : T;
        std::vector<float> hr((size_t)nv * E);
        qq.memcpy(hr.data(), s.cur, hr.size() * sizeof(float)).wait();
        double ss = 0.0;
        for (size_t i = 0; i < hr.size(); i++) ss += (double)hr[i] * (double)hr[i];
        std::fprintf(stderr, "[inktrace] %-8s T=%d nv=%d pos=%d dev=%d sum %.6f\n", tag, T, n_valid, pos0, dev, ss);
    };
    wait_switch(s, 0);

    // The per-row real-token count is device-readable state that outlives a
    // forward.  `row_nr` treats 0 as "use n_real", so the non-batch path (a
    // prefill chunk or a single-token decode) must leave it 0; otherwise a
    // preceding batched decode's n_real_row=1 makes embed_launch decode only
    // the FIRST token of every chunk of the next prefill, silently corrupting
    // it.  Clear the whole row axis first, then the mode sets what it needs.
    for (int r = 0; r < kMaxB; r++) {
        s.info->n_real_row[r] = 0;
        s.info->active[r] = 0;
        s.info->pos[r] = 0;
        s.info->slot[r] = 0;
    }
    if (bc) {
        // Batched decode: T == n_rows, one token per row.  step_info is the
        // per-row description the embed kernel and the device state read; the
        // per-row pos/slot arrays drive attention and the KV/conv slices.
        s.info->n_rows = bc->n;
        s.info->n_real = 1;
        s.info->tpb = 1;
        for (int r = 0; r < bc->n; r++) {
            s.info->tokens[r] = toks[r];
            s.info->img_row[r] = img_rows ? img_rows[r] : -1;
            s.info->pos[r] = bc->pos[r];
            s.info->slot[r] = bc->slot[r];
            s.info->active[r] = 1;
            s.info->n_real_row[r] = 1;
        }
    } else {
        s.info->n_rows = 1;
        s.info->n_real = T;
        s.info->tpb = T;
        s.info->active[0] = 1;
        for (int t = 0; t < T; t++) {
            s.info->tokens[t] = toks[t];
            s.info->img_row[t] = img_rows ? img_rows[t] : -1;
        }
        s.info->pos[0] = pos0; // per-row, not per-token: pos[] is kMaxB wide
        s.info->slot[0] = slot;
    }
    s.info->img_embd = s.img;
    sycl::queue & q0 = e.dev_queue(0);
    const void * temb = e.wptr(0, e.m.tok_embd.data);
    embed_launch(q0, temb, e.m.tok_embd.type, s.info, s.cur, E, quant_row_bytes(e.m.tok_embd.type, E));
    const float * tn = (const float *)e.wptr(0, inkling2_extras(e.m).tok_norm);
    rmsnorm_launch(q0, s.cur, tn, s.cur, T, E, s.eps);
    ink_img_scatter_launch(q0, s.cur, s.img, s.info->img_row, T, E);
    mark("embed");
    tsum("embed");

    s.cur_dev = 0;
    bind_resid(s, 0);
    s.n_blocks = 0;
    s.n_bank = 0;
    std::vector<int> prelude_blocks;
    int v = 0;
    for (int il = 0; il < s.d->core_start; il++, v++) {
        if (s.dspark_on) dspark_capture_visit(s, v, T);
        run_layer(s, v, il, il, 0, s.n_blocks, -1, pos0, T, n_valid, slot, bc);
        if (il % s.d->attn_res_block == 0) {
            s.n_blocks++;
        }
    }
    {
        sycl::queue & qp = e.dev_queue(s.cur_dev);
        ink_ew_launch(qp, 0, s.cur, nullptr, s.prelude, T * E, 0.f);
    }
    mark("prelude");
    tsum("prelude");
    for (int i = 0; i < s.n_blocks; i++) {
        prelude_blocks.push_back(i);
    }
    for (int pass = 0; pass < s.d->loop_passes; pass++) {
        if (pass > 0) {
            const int keep = (int)prelude_blocks.size() + 1;
            s.n_bank = s.n_blocks - keep > 0 ? s.n_blocks - keep : 0;
            const int first_dev = e.layer_dev_[(size_t)s.d->core_start];
            wait_switch(s, first_dev);
            sycl::queue & qb = e.dev_queue(first_dev);
            ink_ew_launch(qb, 0, s.cur, nullptr, s.bank_out, T * E, 0.f);
            if (s.n_bank > 0) {
                ink_ew_launch(qb, 0, s.blocks + (size_t)keep * T * E, nullptr, s.bank, s.n_bank * T * E, 0.f);
            }
            sycl::queue & qs = e.dev_queue(first_dev);
            ink_ew_launch(qs, 0, s.prelude, nullptr, s.cur, T * E, 0.f);
            s.n_blocks = (int)prelude_blocks.size();
        }
        for (int ip = s.d->core_start; ip < s.d->core_end; ip++, v++) {
            if (s.dspark_on) dspark_capture_visit(s, v, T);
            run_layer(s, v, ip, ip, pass, s.n_blocks, pass > 0 ? s.n_bank : -1, pos0, T, n_valid, slot, bc);
            if (si::env::flag("PF_INK_SERIAL")) e.dev_queue(s.cur_dev).wait(); // DIAG
            if (intr) {
                sycl::queue & qq = e.dev_queue(s.cur_dev);
                const int nv = n_valid > 0 ? n_valid : T;
                std::vector<float> hr((size_t)nv * E);
                qq.memcpy(hr.data(), s.cur, hr.size() * sizeof(float)).wait();
                double ss = 0.0;
                for (size_t z = 0; z < hr.size(); z++) ss += (double)hr[z] * (double)hr[z];
                std::fprintf(stderr, "[inktr] p%d ip=%d dev=%d sum %.6f\n", pass, ip, s.cur_dev, ss);
            }
            if (ip % s.d->attn_res_block == 0) {
                s.n_blocks++;
            }
        }
        tsum(pass == 0 ? "pass0" : (pass == 1 ? "pass1" : "pass2"));
        mark(pass == 0 ? "pass0" : (pass == 1 ? "pass1" : "pass2"));
    }
    s.n_bank = 0;
    for (int il = s.d->core_end; il < s.d->n_phys; il++, v++) {
        if (tprof) std::fprintf(stderr, "[inktime] post-l%d start\n", il);
        if (s.dspark_on) dspark_capture_visit(s, v, T);
        run_layer(s, v, il, il, 0, s.n_blocks, -1, pos0, T, n_valid, slot, bc);
        if (tprof) std::fprintf(stderr, "[inktime] post-l%d done\n", il);
        if (il % s.d->attn_res_block == 0) {
            s.n_blocks++;
        }
    }
    tsum("post");
    mark("post");
    // final-norm tap for every row (even when this chunk does not need logits)
    if (s.dspark_on) {
        dspark_capture_output(s, T);
    }

    if (!want_logits) {
        return;
    }
    for (int d = 0; d < s.n_dev; d++) {
        e.dev_queue(d).wait();
    }
    sycl::queue & q = e.dev_queue(0);
    // Only the last token's logits are needed, but `mix`/`rmsnorm` address a row
    // by (depth block, token index) over the whole chunk.  Running them on one
    // row means the depth-block pointer must be offset to that token; the block
    // layout is [block][token][embd], so add `last` embd-row strides.  The old
    // form did the whole T=1024 chunk (471 ms measured on a 4.8k prefill, ~4%).
    const float * oq = (const float *)e.wptr(0, inkling2_extras(e.m).output_res_query);
    const float * onorm = (const float *)e.wptr(0, e.m.output_norm);
    if (bc) {
        // Batched decode: every row is a live sequence and the sampler reads
        // each row's logits, so mix/norm/head run on all n_rows.  The head GEMM
        // is one M=n_rows launch with out_stride = vocab, writing directly into
        // the engine's d_logits (row-major [kMaxB][vocab]); the softcap runs on
        // device afterwards.  A full sync makes the result readable by
        // fetch_logits with no further device work.
        for (int r = 0; r < bc->n; r++) {
            ink_mix_row_launch(q, s.blocks, s.n_blocks, s.cur, oq, s.mix + (size_t)r * E, r, E, T);
        }
        if (tprof) std::fprintf(stderr, "[inktime] bh-mix done\n");
        rmsnorm_launch(q, s.mix, onorm, s.dv[0].xn0, bc->n, E, s.eps);
        if (tprof) std::fprintf(stderr, "[inktime] bh-norm done\n");
        std::vector<gemv_seg> hs;
        hs.push_back(mkseg(e.wptr(0, e.m.output.data), e.m.output.type, E, s.vocab, s.dv[0].xn0, s.batch_logits));
        gemv(s, 0, hs, bc->n);
        if (tprof) std::fprintf(stderr, "[inktime] bh-gemv done\n");
        if (s.d->final_softcap > 0.f) {
            ink_ew_launch(q, 6, s.batch_logits, nullptr, s.batch_logits, bc->n * s.vocab, s.d->final_softcap);
        }
        if (tprof) std::fprintf(stderr, "[inktime] bh-softcap done\n");
        for (int d = 0; d < s.n_dev; d++) {
            e.dev_queue(d).wait();
        }
        if (tprof) std::fprintf(stderr, "[inktime] bh-wait done\n");
        mark("output");
        return;
    }
    const int last = (n_valid > 0 ? n_valid : T) - 1;
    ink_mix_row_launch(q, s.blocks, s.n_blocks, s.cur, oq, s.mix, last, E, T);
    rmsnorm_launch(q, s.mix, onorm, s.dv[0].xn0, 1, E, s.eps);
    std::vector<gemv_seg> hs;
    hs.push_back(mkseg(e.wptr(0, e.m.output.data), e.m.output.type, E, s.vocab, s.dv[0].xn0, s.dv[0].logits));
    gemv(s, 0, hs, 1);
    q.memcpy(s.h_logits, s.dv[0].logits, (size_t)s.vocab * sizeof(float));
    q.wait();
    out_logits->assign(s.h_logits, s.h_logits + s.vocab);
    if (s.d->final_softcap > 0.f) {
        const float cap = s.d->final_softcap;
        for (float & z : *out_logits) {
            z = cap * std::tanh(z / cap);
        }
    }
    mark("output");
}

// Batched-decode entry point: n_rows independent sequences, one token each, in


// ---------------------------------------------------------------------------
// Architecture-owned exact-prefix cache.  A prompt that extends the snapshot
// resumes after the common token prefix; a fully cached prompt reuses the
// cached final logits.
bool ink_gpu_pc_enabled() {
    const char * e = si::env::str("PF_PREFIX_CACHE");
    return !(e && atoi(e) == 0);
}

size_t ink_gpu_prefix(const inkling2_cache * c, const model & m, const std::vector<int> & prompt) {
    if (!c || !ink_gpu_pc_enabled() || c->model != &m || c->tokens.empty()) {
        return 0;
    }
    if (c->tokens.size() > prompt.size()) {
        return 0;
    }
    size_t n = c->tokens.size();
    size_t i = 0;
    while (i < n && c->tokens[i] == prompt[i]) {
        i++;
    }
    return i;
}

bool ink_gpu_pc_restore(inkling2_gpu_state & s, const inkling2_cache & c, size_t n) {
    size_t need_cv = 0;
    for (int v = 0; v < s.n_visit; v++) {
        need_cv += (size_t)s.conv_hist * s.conv_ch;
        if (s.d->visit_full_attn[v]) {
            if ((int)n > s.vis[v].cap) {
                return false;
            }
        } else if (c.cap[(size_t)v] != s.vis[v].cap) {
            return false;
        }
    }
    if (c.conv.size() != need_cv) {
        return false;
    }
    size_t off = 0, coff = 0;
    for (int v = 0; v < s.n_visit; v++) {
        VisitBuf & b = s.vis[v];
        sycl::queue & q = *s.dv[b.dev].q;
        const bool full = s.d->visit_full_attn[v] != 0;
        // The cache's layout per visit is [k cells][v cells], with the ring's
        // full capacity for a sliding-window visit and the prompt's length for
        // a full-attention one (see ink_gpu_pc_snapshot).
        const size_t ring = (size_t)(full ? (int)n : c.cap[(size_t)v]) * s.kv_dim;
        // The cells the sequence actually wrote: positions 0..n-1 land in the
        // cells 0..n-1 while the ring is not full yet.
        const size_t written = std::min((size_t)n * s.kv_dim, ring);
        q.memcpy(b.k_of(0), c.kv.data() + off, written * sizeof(uint16_t));
        q.memcpy(b.v_of(0), c.kv.data() + off + ring, written * sizeof(uint16_t));
        // The cells the sequence never wrote must be zeroed, not restored: a
        // fresh run leaves them zeroed (reset_visits) and the sliding-window
        // attention reads them, so a restore that put the previous run's
        // leftovers there made a resumed sequence attend to stale keys.  That
        // showed up as a degenerate continuation after a cache hit - the
        // cached ring held the stale tail, the attention summed it in, and the
        // model produced "1.1.1.1..." instead of the answer.
        if (written < ring) {
            q.memset(b.k_of(0) + written, 0, (ring - written) * sizeof(uint16_t));
            q.memset(b.v_of(0) + written, 0, (ring - written) * sizeof(uint16_t));
        }
        off += 2 * ring;
        q.memcpy(b.conv_of(0), c.conv.data() + coff, (size_t)s.conv_hist * s.conv_ch * sizeof(float));
        coff += (size_t)s.conv_hist * s.conv_ch;
    }
    for (int d = 0; d < s.n_dev; d++) {
        s.dv[d].q->wait();
    }
    return true;
}

void ink_gpu_pc_snapshot(inkling2_gpu_state & s, const model & m, const std::vector<int> & prompt,
                         const std::vector<float> & logits, inkling2_cache & c) {
    if (!ink_gpu_pc_enabled()) {
        return;
    }
    const size_t n = prompt.size();
    size_t kv_sz = 0, cv_sz = 0;
    for (int v = 0; v < s.n_visit; v++) {
        const int len = s.d->visit_full_attn[v] ? (int)n : s.vis[v].cap;
        kv_sz += (size_t)2 * len * s.kv_dim;
        cv_sz += (size_t)s.conv_hist * s.conv_ch;
    }
    const size_t bytes = kv_sz * 2 + cv_sz * 4 + logits.size() * 4;
    if (bytes > (size_t)1024 * 1024 * 1024) {
        return;
    }
    c.model = &m;
    c.tokens = prompt;
    c.len = (int)n;
    c.cap.resize((size_t)s.n_visit);
    c.kv.resize(kv_sz);
    c.conv.resize(cv_sz);
    c.logits = logits;
    size_t off = 0, coff = 0;
    for (int v = 0; v < s.n_visit; v++) {
        VisitBuf & b = s.vis[v];
        sycl::queue & q = *s.dv[b.dev].q;
        const int len = s.d->visit_full_attn[v] ? (int)n : b.cap;
        c.cap[(size_t)v] = len;
        const size_t cells = (size_t)len * s.kv_dim;
        q.memcpy(c.kv.data() + off, b.k_of(0), cells * sizeof(uint16_t));
        off += cells;
        q.memcpy(c.kv.data() + off, b.v_of(0), cells * sizeof(uint16_t));
        off += cells;
        q.memcpy(c.conv.data() + coff, b.conv_of(0), (size_t)s.conv_hist * s.conv_ch * sizeof(float));
        coff += (size_t)s.conv_hist * s.conv_ch;
    }
    // The per-forward scratch (residual stream, depth blocks, cross-pass bank,
    // controller messages) is shared across slots - a forward re-derives it
    // from the embeddings.  But two forwards in one process must not inherit
    // each other's leftovers: a re-primed sequence at the same positions
    // reproduced its logits only to ~1.0, which is the depth-block history the
    // depth mix would read if `n_blocks` were not reset (it is, but zeroing the
    // buffers too removes any stale-row read from a padded tail).
    for (int p = 0; p < 2; p++) {
        for (int d = 0; d < s.n_dev; d++) {
            const size_t TE = (size_t)kInkT * s.n_embd;
            sycl::queue & q = *s.dv[d].q;
            q.memset(s.cur_d[p][d], 0, TE * sizeof(float));
            q.memset(s.blocks_d[p][d], 0, (size_t)kMaxDepth * TE * sizeof(float));
            q.memset(s.bank_d[p][d], 0, (size_t)kMaxDepth * TE * sizeof(float));
            q.memset(s.mix_d[p][d], 0, 4 * TE * sizeof(float));
            q.memset(s.msg_d[p][d], 0, 4 * TE * sizeof(float));
        }
    }
    for (int d = 0; d < s.n_dev; d++) {
        s.dv[d].q->wait();
    }
}

} // namespace

// a single forward that amortises the shared dense GEMMs and the expert pass.
// Per-row pos/slot drive attention and the KV/conv slices; logits land in the
// engine's d_logits as [n_rows][vocab] (row-major), readable by fetch_logits.
void inkling2_gpu_decode_batch(inkling2_gpu_state & s, const int32_t * tokens, const int32_t * poss,
                               const int32_t * slots, int n_rows) {
    if (n_rows <= 0) {
        return;
    }
    int toks[kMaxB];
    int ir[kMaxB];
    for (int r = 0; r < n_rows; r++) {
        toks[r] = tokens[r];
        ir[r] = -1;
    }
    batch_ctx bc;
    bc.pos = poss;
    bc.slot = slots;
    bc.n = n_rows;
    run_chunk(s, toks, ir, n_rows, n_rows, 0, true, nullptr, 0, &bc);
}

// Prefill one prompt into `slot`'s KV/conv ring and leave its final logits in
// the engine's d_logits row 0.  The 2-sequence harness and any model-owned
// scheduler path prime each slot here before decode_batch drives them together.
void inkling2_gpu_prefill_slot(inkling2_gpu_state & s, const std::vector<int> & prompt, int slot) {
    if (prompt.empty()) {
        return;
    }
    const int E = s.n_embd;
    (void)E;
    int chunk = std::max(1, std::min(kInkT, si::env::i32("PF_INK_CHUNK", kInkT)));
    if (chunk > 32) {
        chunk = (chunk / 32) * 32;
    }
    std::vector<float> logits;
    int pos = 0;
    while (pos < (int)prompt.size()) {
        const int rem = (int)prompt.size() - pos;
        int T = chunk;
        if (rem < chunk) {
            if (rem > 32) {
                T = std::min(chunk, ((rem + 31) / 32) * 32);
            } else if (rem > 16) {
                T = 32;
            } else if (rem > 8) {
                T = 16;
            } else if (rem > 1) {
                T = 8;
            } else {
                T = 1;
            }
        }
        const int n_valid = std::min(T, rem);
        int toks[kInkT];
        int ir[kInkT];
        for (int t = 0; t < T; t++) {
            toks[t] = prompt[(size_t)(pos + std::min(t, n_valid - 1))];
            ir[t] = -1;
        }
        const bool last = pos + n_valid == (int)prompt.size();
        logits.clear();
        run_chunk(s, toks, ir, T, n_valid, pos, last, &logits, slot);
        pos += n_valid;
    }
    // Mirror the scheduler contract: after prefill the first token's logits are
    // in d_logits row 0 (fetch_logits(0|fetch_greedy_argmax(0) read it).
    if (!logits.empty() && s.batch_logits) {
        sycl::queue & q = s.e->dev_queue(0);
        q.memcpy(s.batch_logits, logits.data(), (size_t)s.vocab * sizeof(float)).wait();
    }
}

// ---------------------------------------------------------------------------
// DSpark drafter (a DFLASH GGUF with a markov head).
//
// The drafter is a 3-layer block-diffusion model that reads four target-hidden
// taps per token (visits 5/23/41 and the final norm output).  Its own K/V ring
// is filled by `dspark_inject` from those taps through per-layer ctx mixes, and
// one non-causal block forward over [anchor, mask x nmax] produces the draft
// candidates.  The emitted stream is made exact by the *target's* greedy verify:
// every cycle's last emitted token is the target's own argmax, so acceptance can
// only skip work.
static bool dspark_gemm(dnnl_gemm * D, const wt & w, const float * x, int xs, float * out, int os, int M,
                        const float * up = nullptr, int us = 0) {
    if (!D || !w.data) {
        return false;
    }
    const act_view av = D->quantize(x, up, xs, us, M, w.K, /*do_split=*/true);
    return D->gemm(av, w.data, nullptr, 1.0f, M, w.K, out, os);
}

static bool dspark_gemm_head(dnnl_gemm * D, const void * key, const wt & head, const float * x, float * out, int os,
                             int M) {
    if (!D || !key) {
        return false;
    }
    const act_view av = D->quantize(x, nullptr, head.K, 0, M, head.K, /*do_split=*/true);
    return D->gemm(av, key, nullptr, 1.0f, M, head.K, out, os);
}

// Load the DSpark drafter, register its weights in the device-0 int8 store, and
// size its block/ring/verify scratch.  Called after the per-device tables and
// visit rings exist.  Returns false (and leaves plain decode) on any mismatch.
static bool dspark_setup(inkling2_gpu_state & s) {
    engine & e = *s.e;
    if (!e.draft_requested_ || e.dfl.dflash_path_.empty()) {
        return false;
    }
    auto dm = std::make_unique<dflash_model>();
    try {
        dm->load(e.dfl.dflash_path_, s.n_embd, s.vocab);
    } catch (const std::exception & ex) {
        si::logf("[dspark] drafter rejected: %s - plain decode\n", ex.what());
        return false;
    }
    if (!dm->hp.is_dspark) {
        si::logf("[dspark] %s is not a DSpark markov-head drafter - plain decode\n", e.dfl.dflash_path_.c_str());
        return false;
    }
    const dflash_hp & hp = dm->hp;
    // The drafter runs on the second card when there is one: it is independent
    // of the target's output head, and card 0 already holds the prelude/head
    // scratch on top of its expert banks.
    s.dsp_dev = 0; // the drafter shares device 0 with the target tok_embd (anchor gather)
    // The target ids are *visit* ids and the last one is the final norm output.
    if (hp.n_tgt_layer < 2 || hp.tgt_layer[hp.n_tgt_layer - 1] != s.n_visit) {
        si::logf("[dspark] target_layers' last id %d != visit count %d - plain decode\n",
                 hp.tgt_layer[hp.n_tgt_layer - 1], s.n_visit);
        return false;
    }
    for (int i = 0; i + 1 < hp.n_tgt_layer; i++) {
        if (hp.tgt_layer[i] < 0 || hp.tgt_layer[i] >= s.n_visit) {
            si::logf("[dspark] target visit %d is out of range - plain decode\n", hp.tgt_layer[i]);
            return false;
        }
    }
    if (hp.block_size < 2 || hp.block_size > kMaxB) {
        si::logf("[dspark] block_size %d outside [2,%d] - plain decode\n", hp.block_size, kMaxB);
        return false;
    }
    if (hp.sample_from_anchor) {
        // column 0 would be a prediction slot with its own markov bias; every
        // Inkling DSpark export uses sample_from_anchor=false (the anchor is a
        // bonus slot).  Refuse rather than emit a mis-indexed block.
        si::logf("[dspark] sample_from_anchor=true is not the supported layout - plain decode\n");
        return false;
    }
    if (!dm->markov_ctx_mix || !dm->markov_ctx_norm || !dm->mask_embd || !dm->tok_norm) {
        si::logf("[dspark] drafter lacks markov context / mask / embed norm - plain decode\n");
        return false;
    }
    dnnl_gemm * D = e.dnnl_for(s.dsp_dev);
    if (!D) {
        si::logf("[dspark] device 0 has no oneDNN store - plain decode\n");
        return false;
    }
    dm->upload_f32(e.dev_queue(s.dsp_dev));
    // every f32 tensor the kernels read must have a device copy
    auto has_dev = [&](const void * p) { return p && dm->weights.ptr(p) != nullptr; };
    if (!has_dev(dm->output_norm) || !has_dev(dm->tok_norm) || !has_dev(dm->mask_embd) || !has_dev(dm->markov_ctx_norm)) {
        si::logf("[dspark] a drafter norm/mask tensor has no device copy - plain decode\n");
        return false;
    }
    int failed = 0;
    auto add = [&](const wt & w) {
        if (!w.data) {
            return;
        }
        if (!(D->has_weight(w.data) || D->add_weight(w.data, w.data, w.type, w.K, w.N))) {
            failed++;
        }
    };
    add(dm->joint_proj);
    add(dm->markov_w2);
    for (int l = 0; l < hp.n_layer; l++) {
        const dflash_layer_t & L = dm->layers[(size_t)l];
        add(L.wq);
        add(L.wk);
        add(L.wv);
        add(L.wo);
        add(L.ffn_gate);
        add(L.ffn_up);
        add(L.ffn_down);
        add(L.wk_ctx);
        add(L.wv_ctx);
    }
    // the shared target LM head
    // The engine registers every converted tensor with its *host* pointer as
    // the store key (engine.cpp add_weight(t.data, t.data, ...)).
    const void * hk = e.m.output.data;
    if (!D->has_weight(hk) && !D->add_weight(hk, e.m.output.data, e.m.output.type, e.m.output.K, e.m.output.N)) {
        failed++;
    }
    if (failed) {
        si::logf("[dspark] %d drafter tensors have no int8 store - plain decode\n", failed);
        return false;
    }

    s.dspark = std::move(dm);
    s.dsp_head_key = hk;
    s.dsp_block = hp.block_size;
    const int kmax = e.dfl.df_kmax_ > 0 ? e.dfl.df_kmax_ : 5;
    s.dsp_nmax = std::max(1, std::min({kmax, hp.block_size - 1, kMaxB - 1}));
    s.dsp_n_target = hp.n_tgt_layer;
    s.dsp_kv_bytes = 2;
    s.dsp_splits = 8;
    // Per-layer ring: an SWA layer only ever reads window+n_max cells, a
    // full-attention layer reads the whole context.  Sizing every layer for the
    // context would cost >3 GiB at ctx 131072.
    size_t ring_elems = 0;
    for (int l = 0; l < hp.n_layer; l++) {
        const bool swa_l = hp.swa > 0 && l < 16 && hp.layer_swa[l];
        const int need = swa_l ? hp.swa + s.dsp_nmax + 2 : s.max_seq + s.dsp_nmax + 2;
        s.dsp_ring_l[l] = ((need + 31) / 32) * 32;
        s.dsp_ring = std::max(s.dsp_ring, s.dsp_ring_l[l]);
        s.dsp_koff_l[l] = ring_elems;
        ring_elems += (size_t)s.dsp_ring_l[l] * (size_t)(s.n_kv * s.hd);
    }
    const int M = s.dsp_nmax + 1;
    const int E = s.n_embd;
    const int nh = s.n_head * s.hd;
    const int nkv = s.n_kv * s.hd;
    const int R = hp.markov_rank;
    const int nv = std::min(s.vocab, hp.n_vocab); // markov_w2 is the unpadded vocab
    s.dsp_h = dev_alloc<float>(s, s.dsp_dev, (size_t)M * E);
    s.dsp_b = dev_alloc<float>(s, s.dsp_dev, (size_t)M * E);
    s.dsp_c = dev_alloc<float>(s, s.dsp_dev, (size_t)M * E);
    s.dsp_qkv = dev_alloc<float>(s, s.dsp_dev, (size_t)M * (nh + 2 * nkv));
    s.dsp_gu = dev_alloc<float>(s, s.dsp_dev, (size_t)M * 2 * hp.n_ff);
    s.dsp_partials = dev_alloc<float>(s, s.dsp_dev, (size_t)M * s.n_head * s.dsp_splits * (2 + s.hd));
    s.dsp_ctx = dev_alloc<float>(s, s.dsp_dev, (size_t)E);
    s.dsp_frnn = dev_alloc<float>(s, s.dsp_dev, (size_t)E);
    s.dsp_anchor = dev_alloc<float>(s, s.dsp_dev, (size_t)E);
    s.dsp_joint = dev_alloc<float>(s, s.dsp_dev, (size_t)3 * R);
    s.dsp_state = dev_alloc<float>(s, s.dsp_dev, (size_t)R);
    s.dsp_markov = dev_alloc<float>(s, s.dsp_dev, (size_t)R);
    s.dsp_w1 = dev_alloc<float>(s, s.dsp_dev, (size_t)R);
    s.dsp_bias = dev_alloc<float>(s, s.dsp_dev, (size_t)nv);
    s.dsp_logit = dev_alloc<float>(s, s.dsp_dev, (size_t)nv);
    s.dsp_vocab_pad = (int)std::max<size_t>((size_t)nv, (size_t)e.m.output.N);
    s.dsp_head = dev_alloc<float>(s, s.dsp_dev, (size_t)M * (size_t)s.dsp_vocab_pad);
    s.dsp_tok = dev_alloc<int32_t>(s, s.dsp_dev, (size_t)M);
    s.dsp_pos = dev_alloc<int32_t>(s, s.dsp_dev, (size_t)M);
    s.dsp_next = dev_alloc<int32_t>(s, s.dsp_dev, (size_t)M);
    s.dsp_kring = dev_alloc<uint8_t>(s, s.dsp_dev, ring_elems * (size_t)s.dsp_kv_bytes);
    s.dsp_vring = dev_alloc<uint8_t>(s, s.dsp_dev, ring_elems * (size_t)s.dsp_kv_bytes);
    e.dev_queue(s.dsp_dev).memset(s.dsp_kring, 0, ring_elems * (size_t)s.dsp_kv_bytes);
    e.dev_queue(s.dsp_dev).memset(s.dsp_vring, 0, ring_elems * (size_t)s.dsp_kv_bytes);
    // the markov_w1 rows are gathered on the device; the GGUF mmap is host-only
    // `dm` was moved into s.dspark above: read the tensor from s.dspark, not dm.
    const wt & w1 = s.dspark->markov_w1;
    s.dsp_w1_table = dev_alloc<uint8_t>(s, s.dsp_dev, (size_t)hp.n_vocab * quant_row_bytes(w1.type, R));
    e.dev_queue(s.dsp_dev).memcpy(s.dsp_w1_table, w1.data, (size_t)hp.n_vocab * quant_row_bytes(w1.type, R));
    // tap ring: four target taps for every row of a prefill chunk
    s.dsp_tap_cap = kInkT;
    s.dsp_tap = host_alloc<float>(s, (size_t)s.dsp_n_target * s.dsp_tap_cap * E);
    // verify rollback snapshot: one copy of a visit's conv state per draft row
    // (block_size rows at most), not kMaxB - 48 visits x 32 x 78 KB would be
    // ~120 MB/card on top of an already full budget.
    for (int v = 0; v < s.n_visit; v++) {
        s.vis[v].conv_snap = dev_alloc<float>(s, s.vis[v].dev, (size_t)(s.dsp_block + 1) * s.vis[v].conv_stride);
    }
    for (int d = 0; d < s.n_dev; d++) {
        e.dev_queue(d).wait();
    }
    s.dspark_on = true;
    si::logf("[dspark] %s: %d layers, n_embd %d, %d/%d heads x%d, block %d (n_max %d), markov rank %d, "
             "target visits [%d,%d,%d,%d], ring %d, device 0\n",
             e.dfl.dflash_path_.c_str(), hp.n_layer, E, s.n_head, s.n_kv, s.hd, s.dsp_block, s.dsp_nmax, R,
             hp.tgt_layer[0], hp.tgt_layer[1], hp.tgt_layer[2], hp.tgt_layer[3], s.dsp_ring);
    return true;
}

// Inject `n_rows` committed tokens' target taps into the drafter's K/V ring.
// `pos0` is the first row's absolute position; the taps are the slot-major
// [target][row][E] block the last forward captured at row 0.  Rows are chunked
// to the block scratch (a prefill chunk can be 1024 tokens).
static void dspark_inject(inkling2_gpu_state & s, int n_rows, int pos0) {
    if (!s.dspark_on || n_rows <= 0) {
        return;
    }
    engine & e = *s.e;
    for (int d = 0; d < s.n_dev; d++) {
        e.dev_queue(d).wait(); // the tap capture writes
    }
    dflash_model & dm = *s.dspark;
    const dflash_hp & hp = dm.hp;
    dnnl_gemm * D = e.dnnl_for(s.dsp_dev);
    sycl::queue & q = e.dev_queue(s.dsp_dev);
    const int E = s.n_embd;
    const int nkv = s.n_kv * s.hd;
    const int cap = s.dsp_tap_cap;
    const float * taps = s.dsp_tap;
    const int step = s.dsp_nmax + 1;
    for (int off = 0; off < n_rows; off += step) {
        const int nr = std::min(step, n_rows - off);
        std::vector<int32_t> pos((size_t)nr);
        for (int r = 0; r < nr; r++) {
            pos[(size_t)r] = pos0 + off + r;
        }
        q.memcpy(s.dsp_pos, pos.data(), (size_t)nr * sizeof(int32_t));
        for (int l = 0; l < hp.n_layer; l++) {
            const dflash_layer_t & L = dm.layers[(size_t)l];
            for (int r = 0; r < nr; r++) {
                dspark_ctx_mix_launch(q, taps, off + r, s.dsp_n_target, dm.dev_f32(L.ctx_mix),
                                      s.dsp_b + (size_t)r * E, E, E, (size_t)cap * E);
            }
            rmsnorm_launch(q, s.dsp_b, dm.dev_f32(L.ctx_norm), s.dsp_b, nr, E, hp.rms_eps);
            // K/V at the committed positions: wk_ctx/wv_ctx, k_ctx_norm, rope
            if (!dspark_gemm(D, L.wk_ctx, s.dsp_b, E, s.dsp_qkv, nkv, nr) ||
                !dspark_gemm(D, L.wv_ctx, s.dsp_b, E, s.dsp_qkv + nkv, nkv, nr)) {
                si::logf("[dspark] injection GEMM failed\n");
                return;
            }
            df_qknorm_rope_store_launch(
                q, s.dsp_qkv, s.dsp_qkv, s.dsp_qkv + nkv, nullptr, dm.dev_f32(L.k_ctx_norm),
                (uint8_t *)s.dsp_kring + s.dsp_koff_l[l] * (size_t)s.dsp_kv_bytes,
                (uint8_t *)s.dsp_vring + s.dsp_koff_l[l] * (size_t)s.dsp_kv_bytes, s.dsp_pos, nr,
                s.n_head, s.n_kv, s.hd, hp.n_rot, hp.rope_base, hp.rms_eps, s.dsp_ring_l[l], s.dsp_kv_bytes,
                /*do_q=*/false, nkv, /*do_norm=*/true);
        }
    }
    // f_rnn for the *next* anchor: the markov context of the last committed row
    dspark_ctx_mix_launch(q, taps, n_rows - 1, s.dsp_n_target, dm.dev_f32(dm.markov_ctx_mix), s.dsp_ctx, E, E,
                          (size_t)cap * E);
    rmsnorm_launch(q, s.dsp_ctx, dm.dev_f32(dm.markov_ctx_norm), s.dsp_frnn, 1, E, hp.rms_eps);
}

// One draft block: [anchor, mask x n_max] at positions pos..pos+n_max.
// Returns n_max candidate tokens (the prediction of each block row 0..n_max-1).
static std::vector<int> dspark_draft(inkling2_gpu_state & s, int pos, int anchor_tok) {
    std::vector<int> out;
    if (!s.dspark_on) {
        return out;
    }
    engine & e = *s.e;
    dflash_model & dm = *s.dspark;
    const dflash_hp & hp = dm.hp;
    dnnl_gemm * D = e.dnnl_for(s.dsp_dev);
    sycl::queue & q = e.dev_queue(s.dsp_dev);
    const int E = s.n_embd;
    const int nh = s.n_head * s.hd;
    const int nkv = s.n_kv * s.hd;
    const int qkvs = nh + 2 * nkv;
    const int ff = hp.n_ff;
    const int R = hp.markov_rank;
    const int nv = std::min(s.vocab, hp.n_vocab);
    const int M = s.dsp_nmax + 1;
    const int kvb = s.dsp_kv_bytes;
    const float attn_scale = 1.0f / std::sqrt((float)s.hd);
    // tokens (row 0 = anchor; rows 1.. are the learned mask embeddings, so the
    // ids are unused) and positions
    std::vector<int32_t> tok((size_t)M, 0), bpos((size_t)M);
    tok[0] = anchor_tok;
    for (int r = 0; r < M; r++) {
        bpos[(size_t)r] = pos + r;
    }
    q.memcpy(s.dsp_tok, tok.data(), (size_t)M * sizeof(int32_t));
    q.memcpy(s.dsp_pos, bpos.data(), (size_t)M * sizeof(int32_t));
    // block input: norm(anchor embedding) then the learned mask rows.  The
    // anchor embedding is dequantized on the host: the target's token table is
    // uploaded to the embedding partition, not necessarily the drafter's device,
    // and e.wptr would refuse a cross-partition pointer.  One row is 2304 floats.
    {
        std::vector<float> anchor((size_t)E);
        dequantize_row(e.m.tok_embd.type,
                       (const char *)e.m.tok_embd.data + (size_t)anchor_tok * e.m.tok_embd_row_bytes,
                       anchor.data(), (int64_t)E);
        q.memcpy(s.dsp_anchor, anchor.data(), (size_t)E * sizeof(float));
    }
    dspark_block_input_launch(q, s.dsp_anchor, dm.dev_f32(dm.mask_embd), dm.dev_f32(dm.tok_norm), s.dsp_h, M, E,
                              hp.rms_eps);
    for (int l = 0; l < hp.n_layer; l++) {
        const dflash_layer_t & L = dm.layers[(size_t)l];
        rmsnorm_launch(q, s.dsp_h, dm.dev_f32(L.attn_norm), s.dsp_b, M, E, hp.rms_eps);
        if (!dspark_gemm(D, L.wq, s.dsp_b, E, s.dsp_qkv, qkvs, M) ||
            !dspark_gemm(D, L.wk, s.dsp_b, E, s.dsp_qkv + nh, qkvs, M) ||
            !dspark_gemm(D, L.wv, s.dsp_b, E, s.dsp_qkv + nh + nkv, qkvs, M)) {
            si::logf("[dspark] block qkv GEMM failed\n");
            return out;
        }
        uint8_t * kb = (uint8_t *)s.dsp_kring + s.dsp_koff_l[l] * (size_t)kvb;
        uint8_t * vb = (uint8_t *)s.dsp_vring + s.dsp_koff_l[l] * (size_t)kvb;
        df_qknorm_rope_store_launch(q, s.dsp_qkv, s.dsp_qkv + nh, s.dsp_qkv + nh + nkv, dm.dev_f32(L.q_norm),
                                    dm.dev_f32(L.k_norm), kb, vb, s.dsp_pos, M, s.n_head, s.n_kv, s.hd, hp.n_rot,
                                    hp.rope_base, hp.rms_eps, s.dsp_ring_l[l], kvb, /*do_q=*/true, qkvs,
                                    /*do_norm=*/true);
        const int swa = (hp.swa > 0 && l < 16 && hp.layer_swa[l]) ? hp.swa : 0;
        df_attn_launch(q, s.dsp_qkv, kb, vb, s.dsp_partials, s.dsp_pos, M, M, s.n_head, s.n_kv, s.hd,
                       s.dsp_ring_l[l], swa, s.dsp_splits, attn_scale, kvb, qkvs, /*block_uniform=*/true);
        df_attn_combine_launch(q, s.dsp_partials, s.dsp_b, M, s.n_head, s.hd, s.dsp_splits, nullptr);
        if (!dspark_gemm(D, L.wo, s.dsp_b, nh, s.dsp_c, E, M)) {
            si::logf("[dspark] block wo GEMM failed\n");
            return out;
        }
        df_add_launch(q, s.dsp_c, s.dsp_h, s.dsp_c, M, E); // attn + residual
        rmsnorm_launch(q, s.dsp_c, dm.dev_f32(L.ffn_norm), s.dsp_b, M, E, hp.rms_eps);
        if (!dspark_gemm(D, L.ffn_gate, s.dsp_b, E, s.dsp_gu, 2 * ff, M) ||
            !dspark_gemm(D, L.ffn_up, s.dsp_b, E, s.dsp_gu + ff, 2 * ff, M) ||
            !dspark_gemm(D, L.ffn_down, s.dsp_gu, 2 * ff, s.dsp_b, E, M, s.dsp_gu + ff, 2 * ff)) {
            si::logf("[dspark] block FFN GEMM failed\n");
            return out;
        }
        df_add_launch(q, s.dsp_b, s.dsp_c, s.dsp_h, M, E); // ffn + (attn + residual)
    }
    // the shared target head on the (un-normed) block hidden is the markov base
    rmsnorm_launch(q, s.dsp_h, dm.dev_f32(dm.output_norm), s.dsp_b, M, E, hp.rms_eps);
    if (!dspark_gemm_head(D, s.dsp_head_key, e.m.output, s.dsp_b, s.dsp_head, s.dsp_vocab_pad, M)) {
        si::logf("[dspark] block head GEMM failed\n");
        return out;
    }
    // Column 0 is the anchor's own (unbiased) logits and is not a prediction
    // slot (`dflash.sample_from_anchor = false`); columns 1.. get the markov
    // bias and the RNN chain.  The chain conditions each step on the previous
    // column's drawn token, starting from the anchor token.
    q.memset(s.dsp_state, 0, (size_t)R * sizeof(float));
    for (int i = 1; i < M; i++) {
        const int32_t * prev = (i == 1) ? s.dsp_tok : (s.dsp_next + (i - 1));
        dspark_gather_launch(q, s.dsp_w1_table, dm.markov_w1.type, quant_row_bytes(dm.markov_w1.type, R), prev,
                             s.dsp_w1, R);
        // joint_in reuses the (now dead) gate/up scratch: 2R+2E <= M*2*ff here
        dspark_pack_joint_launch(q, s.dsp_state, s.dsp_w1, s.dsp_h + (size_t)i * E, s.dsp_frnn, s.dsp_gu, E, R, true);
        if (!dspark_gemm(D, dm.joint_proj, s.dsp_gu, dm.joint_proj.K, s.dsp_joint, 3 * R, 1)) {
            si::logf("[dspark] joint_proj GEMM failed\n");
            return out;
        }
        df_add_launch(q, s.dsp_joint, dm.dev_f32(dm.joint_proj_bias), s.dsp_joint, 1, 3 * R);
        dspark_rnn_state_launch(q, s.dsp_joint, s.dsp_state, s.dsp_markov, 1, R);
        if (!dspark_gemm(D, dm.markov_w2, s.dsp_markov, R, s.dsp_bias, nv, 1)) {
            si::logf("[dspark] markov_w2 GEMM failed\n");
            return out;
        }
        dspark_logit_fold_launch(q, s.dsp_head + (size_t)i * s.dsp_vocab_pad, s.dsp_bias,
                                 dm.dev_f32(dm.markov_w2_bias), s.dsp_logit, 1, nv, hp.final_softcap,
                                 s.dsp_next + i, true, s.dsp_vocab_pad);
    }
    // Column i predicts the token after block position i; column 0 is the
    // anchor itself (unbiased) and is not a candidate, so the drafted tokens
    // are columns 1..M-1.
    std::vector<int32_t> nxt((size_t)M, 0);
    q.memcpy(nxt.data(), s.dsp_next, (size_t)M * sizeof(int32_t)).wait();
    out.resize((size_t)s.dsp_nmax);
    for (int r = 0; r < s.dsp_nmax; r++) {
        out[(size_t)r] = nxt[(size_t)r + 1];
    }
    return out;
}

// Restore every visit's conv state to "after verify row j".
static void dspark_rollback(inkling2_gpu_state & s, int j) {
    if (!s.dspark_on || j < 0) {
        return;
    }
    for (int v = 0; v < s.n_visit; v++) {
        VisitBuf & b = s.vis[v];
        if (!b.conv_snap) {
            continue;
        }
        sycl::queue & q = *s.dv[b.dev].q;
        q.memcpy(b.conv_of(0), b.conv_snap + (size_t)j * b.conv_stride, b.conv_stride * sizeof(float));
    }
    for (int d = 0; d < s.n_dev; d++) {
        s.e->dev_queue(d).wait();
    }
}


void inkling2_gpu_reset_slot(inkling2_gpu_state & s, int slot) { reset_visit_slot(s, slot); }

static void u4_dims(int K, int N, size_t & vb, size_t & sb, size_t & pl) {
    const int G = si::w4_group();
    const int ng = K / G;
    vb = (size_t)N * (size_t)(K / 2);
    sb = (size_t)ng * (size_t)N * 2;
    pl = vb + 2 * sb;
}

inkling2_gpu_state * inkling2_gpu_create(engine & e) {
    auto * s = new inkling2_gpu_state();
    s->e = &e;
    s->hp = &e.m.hp;
    s->d = &inkling2_hp(e.m.hp);
    s->n_embd = e.m.hp.n_embd;
    s->n_head = e.m.hp.n_head;
    s->n_kv = e.m.hp.n_head_kv;
    s->hd = e.m.hp.head_dim;
    s->kv_dim = s->d->kv_dim;
    s->qdim = s->n_head * s->hd;
    s->n_rel = s->d->n_relative;
    s->extent = s->d->relative_extent;
    s->window = s->d->sliding_window;
    s->conv_k = s->d->conv_k;
    s->conv_hist = s->d->conv_hist;
    s->conv_ch = s->d->conv_channels;
    s->n_exp = e.m.hp.n_expert;
    s->topk = e.m.hp.n_expert_used;
    s->ff = e.m.hp.n_ff_exp;
    s->vocab = e.m.hp.n_vocab;
    s->max_seq = e.max_seq;
    s->eps = e.m.hp.rms_eps;
    s->n_visit = s->d->n_visit;
    s->n_dev = e.multi_dev ? (int)e.dev_queues_.size() : 1;
    for (int d = 0; d < s->n_dev; d++) {
        s->dv[d].q = &e.dev_queue(d);
        alloc_dev_bufs(*s, d);
    }
    for (int p = 0; p < 2; p++) {
        for (int d = 0; d < s->n_dev; d++) {
            s->cur_d[p][d] = dev_alloc<float>(*s, d, (size_t)kInkT * s->n_embd);
            s->blocks_d[p][d] = dev_alloc<float>(*s, d, (size_t)kMaxDepth * kInkT * s->n_embd);
            s->bank_d[p][d] = dev_alloc<float>(*s, d, (size_t)kMaxDepth * kInkT * s->n_embd);
            s->prelude_d[p][d] = dev_alloc<float>(*s, d, (size_t)kInkT * s->n_embd);
            s->bank_out_d[p][d] = dev_alloc<float>(*s, d, (size_t)kInkT * s->n_embd);
            s->mix_d[p][d] = dev_alloc<float>(*s, d, 4 * (size_t)kInkT * s->n_embd);
            s->msg_d[p][d] = dev_alloc<float>(*s, d, 4 * (size_t)kInkT * s->n_embd);
        }
    }
    s->res_stage = host_alloc<float>(*s, (size_t)(3 + 2 * kMaxDepth) * kInkT * s->n_embd);
    bind_resid(*s, 0);
    s->tau = host_alloc<float>(*s, kInkT);
    s->info_p[0] = host_alloc<step_info>(*s, 1);
    s->info_p[1] = host_alloc<step_info>(*s, 1);
    s->info = s->info_p[0];
    std::memset(s->info, 0, sizeof(step_info));
    s->h_logits = host_alloc<float>(*s, (size_t)s->vocab);
    s->batch_logits = e.d_logits; // engine's [kMaxB][vocab] batch-decode rows
    s->img = dev_alloc<float>(*s, 0, (size_t)kMaxImgTokens * s->n_embd);
    s->img_cap = (size_t)kMaxImgTokens * s->n_embd;
    alloc_visits(*s);
    // Dense prefill goes through the engine's oneDNN int8 GEMM table.  The
    // engine's multi-device branch may already have created one per card with
    // the generic layer tensors; register the Inkling extras against their raw
    // device pointers (the raw upload stays: the expert kernels still use it).
    if (dnnl_gemm_enabled(e.dev_queue(0))) {
        if (e.dnnl_dev_.size() < (size_t)s->n_dev) {
            e.dnnl_dev_.resize((size_t)s->n_dev);
        }
        for (int d = 0; d < s->n_dev; d++) {
            if (!e.dnnl_dev_[(size_t)d]) {
                e.dnnl_dev_[(size_t)d] = std::make_unique<dnnl_gemm>(e.dev_queue(d));
                dnnl_register_queue(e.dev_queue(d), e.dnnl_dev_[(size_t)d].get());
            }
            dnnl_gemm * D = e.dnnl_dev_[(size_t)d].get();
            int dense_reg = 0, dense_try = 0;
            for (int il = 0; il < s->d->n_phys; il++) {
                if (e.layer_dev_[(size_t)il] != d) {
                    continue;
                }
                const inkling2_layer & L = inkling2_layer_of(e.m.layers[(size_t)il]);
                const wt * ws[6] = {&L.wq, &L.wk, &L.wv, &L.wo, &L.wgate, &L.attn_rel};
                for (const wt * w : ws) {
                    const void * key = e.wptr(d, w->data);
                    if (key && !D->has_weight(key)) {
                        dense_try++;
                        if (D->add_weight(key, w->data, w->type, w->K, w->N)) {
                            dense_reg++;
                        }
                    }
                }
            }
            si::logf("[inkling2] device %d: dense oneDNN int8 %d/%d registered\n", d, dense_reg, dense_try);
            {
                // Pack each raw expert plane into the engine's native u4 bank:
                // gate/up fused into one plane (vals gate then up, then the
                // interleaved f16 scale/off planes), down into its own plane.
                // moe_grp_u4_launch then reads the whole layer in one launch.
                const auto t0 = std::chrono::steady_clock::now();
                size_t reg = 0;
                for (int il = 0; il < s->d->n_phys; il++) {
                    if (e.layer_dev_[(size_t)il] != d) {
                        continue;
                    }
                    const inkling2_layer & L = inkling2_layer_of(e.m.layers[(size_t)il]);
                    const int G = si::w4_group();
                    const int ng = s->n_embd / G;
                    size_t vbh, sbh, plh;
                    u4_dims(s->n_embd, s->ff, vbh, sbh, plh);
                    const size_t gp = 2 * vbh + 2 * (size_t)ng * (size_t)(2 * s->ff) * 2;
                    size_t vbd, sbd, pld;
                    u4_dims(s->ff, s->n_embd, vbd, sbd, pld);
                    const size_t gu_plane = (size_t)(2 * s->ff) * quant_row_bytes(L.gate_up_type, s->n_embd);
                    const size_t dn_plane = (size_t)s->n_embd * quant_row_bytes(L.down_type, s->ff);
                    std::vector<uint8_t> hg((size_t)s->n_exp * gp), hd((size_t)s->n_exp * pld);
                    std::atomic<int> bad{0};
                    std::vector<std::thread> th;
                    const int NT = 8;
                    for (int w = 0; w < NT; w++) {
                        th.emplace_back([&, w] {
                            si::w4t sg, su, sd;
                            for (int x = w; x < s->n_exp; x += NT) {
                                const void * pg = (const char *)L.gate_up_data + (size_t)x * gu_plane;
                                const void * pu = (const char *)L.gate_up_data + (size_t)x * gu_plane +
                                                  (size_t)s->ff * quant_row_bytes(L.gate_up_type, s->n_embd);
                                const void * pd = (const char *)L.down_data + (size_t)x * dn_plane;
                                if (!si::w4_pack_any(L.gate_up_type, pg, s->n_embd, s->ff, sg) ||
                                    !si::w4_pack_any(L.gate_up_type, pu, s->n_embd, s->ff, su) ||
                                    !si::w4_pack_any(L.down_type, pd, s->ff, s->n_embd, sd)) {
                                    bad = 1;
                                    return;
                                }
                                uint8_t * dg = hg.data() + (size_t)x * gp;
                                std::memcpy(dg, sg.vals.data(), vbh);
                                std::memcpy(dg + vbh, su.vals.data(), vbh);
                                uint16_t * sc = (uint16_t *)(dg + 2 * vbh);
                                uint16_t * of = sc + (size_t)ng * (size_t)(2 * s->ff);
                                for (int g = 0; g < ng; g++) {
                                    std::memcpy(sc + (size_t)g * 2 * s->ff, sg.scale.data() + (size_t)g * s->ff,
                                                (size_t)s->ff * 2);
                                    std::memcpy(sc + (size_t)g * 2 * s->ff + s->ff,
                                                su.scale.data() + (size_t)g * s->ff, (size_t)s->ff * 2);
                                    std::memcpy(of + (size_t)g * 2 * s->ff, sg.off.data() + (size_t)g * s->ff,
                                                (size_t)s->ff * 2);
                                    std::memcpy(of + (size_t)g * 2 * s->ff + s->ff,
                                                su.off.data() + (size_t)g * s->ff, (size_t)s->ff * 2);
                                }
                                uint8_t * dd = hd.data() + (size_t)x * pld;
                                std::memcpy(dd, sd.vals.data(), vbd);
                                std::memcpy(dd + vbd, sd.scale.data(), (size_t)sbd);
                                std::memcpy(dd + vbd + sbd, sd.off.data(), (size_t)sbd);
                            }
                        });
                    }
                    for (auto & t : th) {
                        t.join();
                    }
                    if (bad) {
                        throw std::runtime_error("inkling2: failed to pack a routed expert into u4");
                    }
                    s->layer_bank[il].g = dev_alloc<uint8_t>(*s, d, hg.size());
                    s->layer_bank[il].d = dev_alloc<uint8_t>(*s, d, hd.size());
                    s->layer_bank[il].gp = gp;
                    s->layer_bank[il].dp = pld;
                    e.dev_queue(d).memcpy(s->layer_bank[il].g, hg.data(), hg.size()).wait();
                    e.dev_queue(d).memcpy(s->layer_bank[il].d, hd.data(), hd.size()).wait();
                    reg += 1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                si::logf("[inkling2] device %d: dense int8 + %zu expert u4 banks (%.1f s)\n", d, reg, ms / 1000.0);
            }
        }
    }
    // The DSpark drafter is file-gated: load it only after the per-device
    // oneDNN tables and the visit rings exist.  A failure leaves plain decode -
    // a drafter that cannot allocate device buffers must never take down the
    // target forward (it is a speed feature, not a correctness dependency).
    if (!e.dfl.dflash_path_.empty()) {
        try {
            if (!dspark_setup(*s)) {
                si::logf("[dspark] drafter setup declined - plain decode\n");
            }
        } catch (const std::exception & ex) {
            si::logf("[dspark] drafter setup failed: %s - plain decode\n", ex.what());
            s->dspark_on = false;
        }
    }
    si::logf("[inkling2] GPU forward: %d devices, %d visits, ctx %d, f16 KV, chunk %d\n", s->n_dev, s->n_visit,
             s->max_seq, kInkT);
    return s;
}

void inkling2_gpu_destroy(inkling2_gpu_state * s) {
    if (!s) {
        return;
    }
    free_state(*s);
    delete s;
}

std::vector<int> inkling2_gpu_generate(model & m, tokenizer & tk, const std::vector<int> & prompt, const mm_prompt * mm,
                                      const gen_params & gp, const std::function<bool(int)> & cb,
                                      std::vector<float> * first_logits, size_t * cached_tokens,
                                      inkling2_gpu_state & s, inkling2_cache * cache) {
    (void)m;
    if (cached_tokens) {
        *cached_tokens = 0;
    }
    if (prompt.empty()) {
        return {};
    }
    const int E = s.n_embd;
    const bool has_media = mm && !mm->img_row.empty()
                           && std::any_of(mm->img_row.begin(), mm->img_row.end(), [](int r) { return r >= 0; });
    engine & e = *s.e;
    // Speculation needs every prompt token's target taps injected into the
    // drafter's own ring; the prefix cache restores the target KV but not that
    // ring, so a DSpark run prefills the whole prompt (the DFlash driver has the
    // same policy) and media prompts stay on the plain path.
    const bool spec = s.dspark_on && !has_media && gp.speculative_greedy();
    const size_t pc_n = (has_media || spec) ? 0 : ink_gpu_prefix(cache, m, prompt);
    reset_visits(s);
    size_t pc_ok = 0;
    if (pc_n > 0 && ink_gpu_pc_restore(s, *cache, pc_n)) {
        pc_ok = pc_n;
        if (cached_tokens) {
            *cached_tokens = pc_n;
        }
        si::logf("[inkling2] prefix reuse %zu/%zu tokens\n", pc_n, prompt.size());
    }
    // Upload the projector rows once; the chunk's scatter picks the ones it needs.
    if (has_media && !mm->embd.empty()) {
        const size_t rows = mm->embd.size();
        if (rows > s.img_cap) {
            rows; // kMaxImgTokens bounds the engine already; leave the allocation as is
        }
        s.dv[0].q->memcpy(s.img, mm->embd.data(), rows * sizeof(float)).wait();
    }

    int chunk = std::max(1, std::min(kInkT, si::env::i32("PF_INK_CHUNK", kInkT)));
    if (chunk > 32) {
        chunk = (chunk / 32) * 32; // dense GEMV sub-blocks are 32 tokens
    }
    std::vector<float> logits;
    int logits_pos = -1;
    if (pc_ok == prompt.size() && cache && !cache->logits.empty()) {
        logits = cache->logits;
        logits_pos = (int)prompt.size() - 1;
    } else {
        int pos = (int)pc_ok;
        while (pos < (int)prompt.size()) {
            const int rem = (int)prompt.size() - pos;
            int T = chunk;
            if (rem < chunk) {
                if (rem > 32) {
                    T = std::min(chunk, ((rem + 31) / 32) * 32);
                } else if (rem > 16) {
                    T = 32;
                } else if (rem > 8) {
                    T = 16;
                } else if (rem > 1) {
                    T = 8;
                } else {
                    T = 1;
                }
            }
            const int n_valid = std::min(T, rem);
            int toks[kInkT];
            int ir[kInkT];
            for (int t = 0; t < T; t++) {
                const int src = pos + std::min(t, n_valid - 1);
                toks[t] = prompt[(size_t)src];
                ir[t] = -1;
                if (mm && (size_t)src < mm->img_row.size()) {
                    ir[t] = mm->img_row[(size_t)src];
                }
            }
            const bool last = pos + n_valid == (int)prompt.size();
            logits.clear();
            run_chunk(s, toks, ir, T, n_valid, pos, last, &logits);
            // feed this chunk's taps into the drafter before moving on
            if (spec) {
                dspark_inject(s, n_valid, pos);
            }
            pos += n_valid;
            if (last) {
                logits_pos = (int)prompt.size() - 1;
            }
        }
        if (cache && !has_media && !spec && !logits.empty()) {
            ink_gpu_pc_snapshot(s, m, prompt, logits, *cache);
        }
    }
    if (first_logits) {
        *first_logits = logits;
    }
    (void)logits_pos;

    sampler_state ss;
    ss.seed(gp.seed ? gp.seed : std::random_device{}());
    std::vector<int> ids = prompt;
    std::vector<int> out;
    int pos = (int)prompt.size();
    for (int step = 0; step < gp.max_tokens; step++) {
        // The margin of the row that picks this token (the near-tie oracle's
        // measurement).  Taken before sample_token, which may fold a penalty or
        // a bias into the row.
        if (e.spec_margin_on_) {
            e.note_margin_of(logits.data(), (int)logits.size());
        }
        int tok = sample_token(logits.data(), (int)logits.size(), gp, ids, ss);
        if (!gp.ignore_eos && (tok == tk.eos_id || tok == tk.eot_id)) {
            break;
        }
        out.push_back(tok);
        if (cb && !cb(tok)) {
            break;
        }
        ids.push_back(tok);
        if (step + 1 >= gp.max_tokens) {
            break;
        }
        if (spec) {
            // ---- DSpark speculative loop ----
            // The anchor `tok` at `pos` is emitted but not yet in the target KV.
            // Draft up to n_max candidates, verify the whole block in ONE
            // batched forward (row r's argmax predicts the token after candidate
            // r-1), emit the greedy-matching prefix, and take row j's argmax as
            // the bonus.  The batched and single-row GEMMs sum in a different
            // order, so this is greedy-equivalent in intent, not byte-guaranteed
            // - the same contract MTP and DFlash2 record.
            while ((int)out.size() < gp.max_tokens && pos < s.max_seq - 1) {
                std::vector<int> cand = dspark_draft(s, pos, tok);
                if (cand.empty()) {
                    break;
                }
                const int n = 1 + (int)cand.size();
                std::vector<int32_t> vt((size_t)n), vp((size_t)n), vs((size_t)n, 0);
                vt[0] = tok;
                vp[0] = pos;
                for (int r = 0; r < (int)cand.size(); r++) {
                    vt[(size_t)r + 1] = cand[(size_t)r];
                    vp[(size_t)r + 1] = pos + 1 + r;
                }
                s.dsp_snap = true;
                inkling2_gpu_decode_batch(s, vt.data(), vp.data(), vs.data(), n);
                s.dsp_snap = false;
                e.mtp.verify.ensure(e.dev_queue(0));
                mtp_argmax_launch(e.dev_queue(0), s.batch_logits, s.vocab, e.mtp.verify.d_argmax, nullptr, n);
                e.dev_queue(0).memcpy(e.mtp.h_argmax, e.mtp.verify.d_argmax, (size_t)n * sizeof(int32_t)).wait();
                int j = 0;
                while (j < (int)cand.size() && e.mtp.h_argmax[j] == cand[(size_t)j]) {
                    j++;
                }
                const int bonus = (int)e.mtp.h_argmax[j];
                // The margin of every verify row this cycle emitted from: the
                // oracle that separates a near-tie flip from a confident one.
                // cand[r] is row r's argmax (that is what the accept test
                // compared) and the bonus is row j's argmax, so row r's margin
                // belongs to the (r+1)-th emitted token of this cycle.
                std::vector<float> row_margin;
                if (e.spec_margin_on_) {
                    const int nrows = j + 1;
                    std::vector<float> host((size_t)nrows * (size_t)s.vocab);
                    e.dev_queue(0).memcpy(host.data(), s.batch_logits, host.size() * sizeof(float)).wait();
                    row_margin.resize((size_t)nrows);
                    for (int r = 0; r < nrows; r++) {
                        row_margin[(size_t)r] = specq::top2_margin(host.data() + (size_t)r * (size_t)s.vocab, s.vocab);
                    }
                }
                if (si::env::flag("PF_DSPARK_STEP")) {
                    static int tot = 0, cyc = 0; tot += j; cyc++;
                    std::fprintf(stderr, "[dstep] pos=%d acc=%d bonus=%d | acc_rate=%.2f (%d/%d)\n", pos, j, bonus, (double)tot/cyc, tot, cyc);
                }
                bool stop = false;
                for (int r = 0; r < j && !stop; r++) {
                    if ((int)out.size() >= gp.max_tokens) {
                        break;
                    }
                    const int ct = cand[(size_t)r];
                    if (e.spec_margin_on_) {
                        e.note_margin(row_margin[(size_t)r]);
                    }
                    out.push_back(ct);
                    ids.push_back(ct);
                    if ((!gp.ignore_eos && (ct == tk.eos_id || ct == tk.eot_id)) || (cb && !cb(ct))) {
                        stop = true;
                    }
                }
                if (stop) {
                    break;
                }
                // Restore the target to the accepted prefix.  The verify wrote
                // pos..pos+j (anchor + accepted candidates + one stale row); the
                // plain step below rewrites pos+j with the last accepted token.
                // The emitted stream is greedy-equivalent in INTENT, not
                // byte-identical: the bonus comes from the BATCHED verify's
                // argmax, which sums in a different order than the single-row
                // forward a plain decode uses, so a near tie can flip and the
                // continuation branches.  The batched verify only decided HOW
                // MANY candidates to take; the tokens it kept are the target's
                // own argmax on each row.
                dspark_rollback(s, j);
                dspark_inject(s, j + 1, pos);
                pos += j + 1;
                if ((int)out.size() >= gp.max_tokens) {
                    break;
                }
                tok = bonus;
                if (e.spec_margin_on_) {
                    e.note_margin(row_margin[(size_t)j]);
                }
                out.push_back(tok);
                ids.push_back(tok);
                if ((!gp.ignore_eos && (tok == tk.eos_id || tok == tk.eot_id)) || (cb && !cb(tok))) {
                    break;
                }
            }
            return out;
        }
        int toks[1] = {tok};
        int ir[1] = {-1};
        logits.clear();
        run_chunk(s, toks, ir, 1, 1, pos++, true, &logits);
    }
    return out;
}

} // namespace si
