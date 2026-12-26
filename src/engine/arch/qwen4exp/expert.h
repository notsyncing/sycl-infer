#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "state.h"

namespace si {

struct moe_t;

// Routed-expert bank layout the layer's plan resolves to: raw gate/up planes,
// the full-resident fused-u4 gate/up bank, or the on-demand u4 slot bank.
enum class q4_moe_bank_kind { raw, u4_full, u4_slots };

// Per-layer routed-expert dispatch policy, resolved once from the mode/dec
// shape, the layer's weight types, the bank's properties, the queue's device
// profile (via dev::profile_flag) and the PF_* A/B overrides.  The dispatch
// code reads this instead of re-evaluating compound conditions per branch.
struct q4_moe_plan {
    bool dec = false;
    q4_moe_bank_kind bank_kind = q4_moe_bank_kind::raw;
    bool bank_cb4 = false;
    bool bank_q5sb = false;
    bool u4_down = false;
    bool cb4_down = false;
    bool grp_off = false;
    bool grp_up_ok = false;
    bool dpas_cap = false;
    bool dpas_on = false;
    bool dpas_down = false;
    bool dpas_cb4 = false;
    bool dpas_guq5 = false;
    bool dpas_dn_on = false;
    bool dpas_dnq5 = false;
    bool q5sb_kernel = false;
    bool u4_decg = false;
    bool tiled_gu = false;
    bool tiled_dn = false;
    bool q5_gate_up = false;
    int xmx = 0;
    int xmx_tile = 0;
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
};

// Explicit capture set for the moved expert dispatch (the per-layer pointers,
// dimensions, device/queue and bank the forward's lambdas used to capture).
// Pointers are the layer's own device/view buffers; the bank pointer is the
// resolved qwen4exp_state::q4_bank_t for this layer.
struct q4_expert_ctx {
    sycl::queue * q = nullptr;
    int il = 0;
    int dev = 0;
    int np = 0;
    int n_tok = 0;
    int k = 0;
    int n_act = 0;
    int n_embd = 0;
    int n_ff_exp = 0;
    int n_expert = 0;
    const qwen4exp_state::q4_bank_t * bank = nullptr;
    const moe_t * moe = nullptr;
    const int32_t * tile_prefix = nullptr;
    int tile_n = 0;
    const float * mixed = nullptr;
    const int32_t * ids_out = nullptr;
    struct act_view {
        int8_t * xq = nullptr;
        uint16_t * asa = nullptr;
        float * xs = nullptr;
        float * h = nullptr;
        float * gu = nullptr;
        float * acc = nullptr;
        const int32_t * ids = nullptr;
        const int32_t * off = nullptr;
        const int32_t * pair = nullptr;
        const int32_t * active = nullptr;
        const int32_t * nact = nullptr;
        int8_t * csr_xq = nullptr;
        uint16_t * csr_asa = nullptr;
        float * csr_xs = nullptr;
        uint16_t * csr_corr = nullptr;
    } A;
    // Decode FFN-tail fusion inputs (one-pass single-token path only).  When
    // fuse_tail is set and the down launcher accepts the shape, q4_moe_down()
    // writes block_out directly and skips A.acc; otherwise it zeros A.acc if
    // it was not pre-zeroed and returns false so the caller runs the tail.
    bool fuse_tail = false;
    bool acc_zeroed = false;
    // Prefill down consumes the f32 routed hidden tile directly (DPAS OCL
    // fused quantize+AP-pack); quant_h was skipped.  A failed down path
    // quantizes A.h into csr_xq/asa/xs before falling back.
    bool down_from_h = false;
    const float * wts = nullptr;
    const float * shared = nullptr;
    const float * sgate_pre = nullptr;
    float * block_out = nullptr;
    // rank -> active-list index written by the fused router CSR (PF_MOE_*_FAST2
    // and the old fused kernel).  Null means the fused down maps the pair by
    // scanning the CSR instead.
    const int32_t * pos = nullptr;
};

q4_moe_plan q4_resolve_moe_plan(bool dec, const moe_t & moe, const qwen4exp_state::q4_bank_t & bank,
                                const sycl::queue & qd);

} // namespace si
