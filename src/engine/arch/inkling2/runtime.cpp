#include "log.h"

// Inkling-2-Mini's arch_ops hooks.  The forward owns the whole request path
// (KV rings, prefix cache, multimodal prompt), so the row is the deepseek41
// shape: setup creates the GPU state, generate dispatches to host or GPU.
#include <stdexcept>

#include "engine.h"
#include "arch/registry_internal.h"
#include "arch/inkling2/forward.h"

namespace si {

void arch_ops_registry::inkling2_setup(engine & e) {
    if (!e.ink2x_.cache) {
        e.ink2x_.cache = std::make_shared<inkling2_cache>();
    }
    // The per-visit KV ring is `slots * cap * kv_dim * 2` per visit, several
    // hundred MB per slot at long context, on top of the u4 expert banks.  A
    // default `serve` (max_slots 16) therefore over-commits device memory
    // (ctx 8192 + 16 slots died with DEVICE_LOST).  Decode cannot exceed
    // max_decode_rows rows anyway, so cap the slot axis (and thus admission and
    // the visit rings) to it; --max-slots can still ask for fewer.
    e.cap_state_slots(4);
    if (e.cpu_mode) {
        return;
    }
    const char * eg = si::env::str("PF_INK_GPU");
    const bool gpu_default = !(eg && atoi(eg) == 0);
    if (!gpu_default) {
        return;
    }
    if (!e.multi_dev) {
        si::logf("[inkling2] --device gpu without a layer map: using the host forward "
                 "(pass --layer-map 0-11:gpu.0,12-23:gpu.1)\n");
        return;
    }
    for (int d : e.dev_kind_) {
        if (d != 0) {
            si::logf("[inkling2] the GPU forward needs an all-GPU --layer-map; using the host forward\n");
            return;
        }
    }
    e.ink2x_.gpu = inkling2_gpu_create(e);
}

void arch_ops_registry::inkling2_draft_setup(engine & e, const std::string & path) {
    // Inkling-2's DSpark drafter is loaded by the arch's own GPU setup: its
    // weights go into the per-device oneDNN stores that setup creates, and its
    // target taps are captured by the model-owned forward.  Nothing generic can
    // be sized before those exist, so the arch owns the drafter end to end.
    si::logf("[dspark] %s: drafter %s loaded by the arch forward\n", e.mp_->key, path.c_str());
}

void arch_ops_registry::inkling2_destroy(engine & e) {
    if (e.ink2x_.gpu) {
        inkling2_gpu_destroy(e.ink2x_.gpu);
        e.ink2x_.gpu = nullptr;
    }
}

std::vector<int> arch_ops_registry::inkling2_generate(engine & e, const std::vector<int> & prompt,
                                                      const mm_prompt * mm, const gen_params & gp,
                                                      const std::function<bool(int)> & cb,
                                                      std::vector<float> * first_logits, size_t * cached_tokens) {    size_t cached = 0;
    std::vector<int> out;
    auto run = [&](const mm_prompt * mmp) {
        if (e.ink2x_.gpu) {
            return inkling2_gpu_generate(e.m, e.tk, prompt, mmp, gp, cb, first_logits, &cached, *e.ink2x_.gpu,
                                         e.ink2x_.cache.get());
        }
        return si::inkling2_generate(e.m, e.tk, prompt, mmp, gp, cb, first_logits, &cached,
                                     e.ink2x_.cache.get());
    };
    if (!mm) {
        out = run(nullptr);
    } else {
        if (!mm->has_encoded_embd()) {
            throw std::runtime_error("multimodal: the prompt has media rows but no encoder output "
                                     "(image/video need --mmproj)");
        }
        // Both forwards read image embeddings from host memory.
        mm_prompt local;
        const mm_prompt * mmp = mm;
        if (mm->embd.empty() && mm->d_embd && mm->n_img > 0) {
            local = *mm;
            const size_t rows = (size_t)(mm->n_rows > 0 ? mm->n_rows : (int)mm->img_row.size());
            local.embd.resize(rows * (size_t)e.m.hp.n_embd);
            e.q.memcpy(local.embd.data(), mm->d_embd, local.embd.size() * sizeof(float)).wait();
            local.d_embd = nullptr;
            mmp = &local;
        }
        out = run(mmp);
    }
    if (cached_tokens) {
        *cached_tokens = cached;
    }
    return out;
}

// Model-owned prefill: run a prompt on one slot's KV/conv ring and leave its
// final logits in d_logits row 0 (the engine's post-prefill contract).  Only the
// GPU forward has per-slot rings; the host forward has one global state, so a
// host run of prefill_text is a no-op here (the harness/registry path needs the
// GPU forward).
void arch_ops_registry::inkling2_prefill_text(engine & e, const std::vector<int> & toks, int slot, int n, int start,
                                              prefill_watch *) {
    if (!e.ink2x_.gpu) {
        throw std::runtime_error("inkling2: prefill_text needs the GPU forward "
                                 "(use --layer-map 0-11:gpu.0,12-23:gpu.1)");
    }
    // start == 0 means a fresh sequence on this slot: its short-convolution
    // history (and KV ring) must begin empty.  The single-sequence generate path
    // zeroes every visit up front; a slot addressed by index instead needs its
    // own zeroing here, or the first tokens read another sequence's conv state.
    if (start == 0) {
        inkling2_gpu_reset_slot(*e.ink2x_.gpu, slot);
    }
    std::vector<int> prompt(toks.begin() + start, toks.begin() + start + n);
    inkling2_gpu_prefill_slot(*e.ink2x_.gpu, prompt, slot);
}

// Model-owned batched decode over the GPU forward: n_rows independent
// sequences, one token each, in a single forward.  Per-row logits land in
// d_logits ([n_rows][vocab]); the sampler reads them with fetch_logits (or
// fetch_greedy_argmax) per row.
void arch_ops_registry::inkling2_decode_batch(engine & e, const int32_t * tokens, const int32_t * poss,
                                              const int32_t * slots, int n_rows) {
    if (!e.ink2x_.gpu) {
        throw std::runtime_error("inkling2: decode_batch needs the GPU forward "
                                 "(use --layer-map 0-11:gpu.0,12-23:gpu.1)");
    }
    inkling2_gpu_decode_batch(*e.ink2x_.gpu, tokens, poss, slots, n_rows);
}

void arch_ops_registry::inkling2_slot_zero(engine & e, int slot) {
    if (e.ink2x_.gpu) {
        inkling2_gpu_reset_slot(*e.ink2x_.gpu, slot);
    }
}

} // namespace si
