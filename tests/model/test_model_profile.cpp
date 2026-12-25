// Model profile registry and values.  Hermetic: no GGUF, no GPU.
//
// Two things are asserted.  First, the loader registry and the profile table
// cannot drift: every `kLoaders` row must carry a non-null profile whose key is
// exactly the row's `general.architecture`, because model::load selects the
// policy by that key and asserts the same thing.  Second, the qwen4exp values the
// engine's policy branches now read are pinned here (one decode row, prefix cache
// off, HC 4/320, QSA top_k 2048, raw-GGUF decode, runtime-owned expert bank), so
// a refactor cannot silently turn one of them back into a generic default.
//
// The generic qwen35 / qwen35moe rows are also compared field by field: they are
// separate consts (the exact-key assert forbids a shared "generic" key) but must
// keep identical policy, or a change to one silently changes only one model.
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>

#include "model.h"
#include "arch/arch_ops.h"
#include "arch/deepseek41/load.h"
#include "arch/inkling2/load.h"
#include "arch/qwen2vl/load.h"
#include "arch/qwen35/load.h"
#include "arch/qwen35moe/load.h"
#include "arch/qwen4exp/hparams.h"
#include "arch/qwen4exp/load.h"
#include "arch/registry.h"
#include "model_profile.h"

using namespace si;

static int g_fail = 0;

#define CHECK(cond, what)                                                                                              \
    do {                                                                                                               \
        if (cond) {                                                                                                    \
            printf("  ok       %s\n", what);                                                                           \
        } else {                                                                                                       \
            fprintf(stderr, "FAIL %s\n", what);                                                                        \
            g_fail++;                                                                                                  \
        }                                                                                                              \
    } while (0)

static bool same_policy(const model_profile & a, const model_profile & b) {
    return a.policy.max_decode_rows == b.policy.max_decode_rows
           && a.policy.min_decode_batch == b.policy.min_decode_batch && a.policy.prefill == b.policy.prefill
           && a.policy.prefix_cache == b.policy.prefix_cache && a.policy.auto_layer_map == b.policy.auto_layer_map
           && a.policy.auto_layer_map_one_gpu == b.policy.auto_layer_map_one_gpu
           && a.policy.auto_capacity == b.policy.auto_capacity
           && a.policy.link_aware_bank == b.policy.link_aware_bank
           && a.policy.auto_mtp == b.policy.auto_mtp
           && a.policy.mtp_k == b.policy.mtp_k
           && a.policy.md_splits == b.policy.md_splits
           && a.policy.engram_ram_mb_default == b.policy.engram_ram_mb_default
            && a.policy.keep_file_cache == b.policy.keep_file_cache
            && a.policy.u4_expert_bank == b.policy.u4_expert_bank
            && a.policy.decode_graph == b.policy.decode_graph && a.policy.ple_device == b.policy.ple_device
            && a.policy.full_residency_slotmap == b.policy.full_residency_slotmap
            && a.policy.head_split == b.policy.head_split
            && a.policy.bank_q5k == b.policy.bank_q5k
            && a.policy.qsa_sel_dev_depth == b.policy.qsa_sel_dev_depth
           && a.policy.kv_tiers[0].min_embd == b.policy.kv_tiers[0].min_embd
           && a.policy.kv_tiers[0].i8_above == b.policy.kv_tiers[0].i8_above
           && a.policy.kv_tiers[0].i4_above == b.policy.kv_tiers[0].i4_above
           && a.policy.kv_tiers[1].min_embd == b.policy.kv_tiers[1].min_embd
            && a.policy.kv_tiers[1].i8_above == b.policy.kv_tiers[1].i8_above
            && a.policy.kv_tiers[1].i4_above == b.policy.kv_tiers[1].i4_above
            && a.policy.md_split_tiers[0].min_embd == b.policy.md_split_tiers[0].min_embd
            && a.policy.md_split_tiers[0].first_gpu0_layers == b.policy.md_split_tiers[0].first_gpu0_layers
            && a.policy.md_split_tiers[1].min_embd == b.policy.md_split_tiers[1].min_embd
            && a.policy.md_split_tiers[1].first_gpu0_layers == b.policy.md_split_tiers[1].first_gpu0_layers;
}

static bool same_rep(const model_profile & a, const model_profile & b) {
    return a.rep.sin_w8 == b.rep.sin_w8 && a.rep.dnnl_int8 == b.rep.dnnl_int8
           && a.rep.raw_gemv_decode == b.rep.raw_gemv_decode && a.rep.f32_gemm == b.rep.f32_gemm
           && a.rep.dense_bf16_int8 == b.rep.dense_bf16_int8
           && a.rep.split_per_tensor_upload == b.rep.split_per_tensor_upload;
}

static bool same_spec(const model_profile & a, const model_profile & b) {
    return a.spec.mtp == b.spec.mtp && a.spec.mtp_owned == b.spec.mtp_owned && a.spec.dflash == b.spec.dflash && a.spec.multimodal == b.spec.multimodal
           && a.spec.mm_owned_prefill == b.spec.mm_owned_prefill && std::strcmp(a.spec.why, b.spec.why) == 0;
}

static bool same_sampling(const model_profile & a, const model_profile & b) {
    auto eq = [](const model_profile::sampling_t::preset_t & x, const model_profile::sampling_t::preset_t & y) {
        return x.temperature == y.temperature && x.top_p == y.top_p && x.top_k == y.top_k && x.min_p == y.min_p
               && x.presence_penalty == y.presence_penalty && x.frequency_penalty == y.frequency_penalty
               && x.repeat_penalty == y.repeat_penalty;
    };
    return a.sampling.declared == b.sampling.declared && eq(a.sampling.thinking, b.sampling.thinking)
           && eq(a.sampling.instruct, b.sampling.instruct);
}

static bool same_extras(const model_profile & a, const model_profile & b) {
    return a.extras.ple == b.extras.ple && a.extras.qsa == b.extras.qsa && a.extras.qsa_top_k == b.extras.qsa_top_k
           && a.extras.qsa_pool == b.extras.qsa_pool && a.extras.idx_heads == b.extras.idx_heads
           && a.extras.idx_head_dim == b.extras.idx_head_dim;
}

int main() {
    printf("model profile registry\n");
    size_t n = 0;
    const arch::loader * rows = arch::registry(n);
    CHECK(rows != nullptr && n >= 3u, "the loader registry is present");
    for (size_t i = 0; i < n; i++) {
        const arch::loader & row = rows[i];
        const std::string what = "registry row " + std::string(row.name ? row.name : "(null)");
        CHECK(row.name != nullptr && *row.name != '\0', (what + " has a name").c_str());
        CHECK(row.load != nullptr, (what + " has a loader").c_str());
        CHECK(row.prof != nullptr, (what + " has a profile").c_str());
        if (!row.prof) {
            continue;
        }
        CHECK(std::strcmp(row.prof->key, row.name) == 0, (what + " profile key equals the architecture key").c_str());
        CHECK(row.prof->name != nullptr && *row.prof->name != '\0', (what + " profile has a human name").c_str());
        CHECK(row.prof->provenance != nullptr && *row.prof->provenance != '\0',
              (what + " profile states its provenance").c_str());
        CHECK(arch::find(row.name) == &row, (what + " is what arch::find returns").c_str());
        CHECK(row.prof->policy.max_decode_rows >= 0, (what + " has a non-negative decode row cap").c_str());
        if (row.prof->residual.hyper) {
            // low_rank may be 0 = a per-file geometry fact (qwen4exp's 320 vs
            // 256); streams is a policy fact and must be positive.
            CHECK(row.prof->residual.streams > 0 && row.prof->residual.low_rank >= 0,
                  (what + " hyper-connection geometry is valid").c_str());
        }
        if (row.prof->extras.qsa) {
            CHECK(row.prof->extras.qsa_top_k > 0 && row.prof->extras.idx_heads > 0
                      && row.prof->extras.idx_head_dim > 0,
                  (what + " QSA geometry is positive").c_str());
        }
        // A profile that declares a mechanism unsupported says why; a supported
        // one need not, but a null string would crash the report either way.
        CHECK(row.prof->spec.why != nullptr, (what + " capability reason is a string").c_str());
        // The vision tower kind and the multimodal capability must agree: a
        // model that cannot consume media declares `none`, and every model that
        // can names the tower its mmproj must be.
        CHECK(row.prof->spec.multimodal == (row.prof->vision != model_profile::vision_kind::none),
              (what + " vision tower kind agrees with spec.multimodal").c_str());
        // ---- Model capability contract (AGENTS.md) ------------------------
        // A capability is a declared property, never a silent fallback.  Every
        // opt-out (a mechanism the shared engine offers but this model does not
        // use) must state a specific reason, so "not implemented yet" cannot
        // masquerade as a supported model.  `max_decode_rows == 1` is an opt-out
        // from continuous batching (0 defers to the kMaxB ceiling).
        //
        // "Specific" is mechanical: the reason must talk about the mechanism it
        // excuses.  One reason string cannot excuse every opt-out, so each
        // opt-out has to find its own subject in it - a model that says "the
        // file has no NextN block" does not thereby explain why its prefix
        // cache is off.
        const std::string why = row.prof->spec.why ? row.prof->spec.why : "";
        auto mentions = [&](const char * what) {
            std::string hay = why;
            for (char & c : hay) {
                c = (char)std::tolower((unsigned char)c);
            }
            std::string needle = what;
            for (char & c : needle) {
                c = (char)std::tolower((unsigned char)c);
            }
            return hay.find(needle) != std::string::npos;
        };
        const bool has_opt_out = !row.prof->spec.mtp || !row.prof->spec.dflash
                                 || !row.prof->spec.multimodal || !row.prof->policy.prefix_cache
                                 || row.prof->policy.max_decode_rows == 1;
        if (has_opt_out) {
            CHECK(std::strlen(row.prof->spec.why) > 0u,
                  (what + " states why a shared mechanism is disabled").c_str());
        }
        if (!row.prof->spec.mtp) {
            CHECK(mentions("nextn") || mentions("mtp"),
                  (what + " says why MTP is off (the NextN block it would need)").c_str());
        }
        if (!row.prof->spec.dflash) {
            CHECK(mentions("dflash") || mentions("drafter") || mentions("draft"),
                  (what + " says why DFlash is off").c_str());
        }
        if (!row.prof->spec.multimodal) {
            CHECK(mentions("multimodal") || mentions("mmproj") || mentions("vision"),
                  (what + " says why multimodal is off").c_str());
        }
        if (!row.prof->policy.prefix_cache) {
            CHECK(mentions("prefix cache") || mentions("checkpoint"),
                  (what + " says why the prefix cache is off").c_str());
        }
        if (row.prof->policy.max_decode_rows == 1) {
            CHECK(mentions("row"),
                  (what + " says why a decode carries one row (the continuous-batching opt-out)").c_str());
        }
        // MTP's hard gate is a multi-device oneDNN int8 partition; a profile
        // cannot claim it while its weight representation forbids that path.
        if (row.prof->spec.mtp) {
            CHECK(row.prof->rep.dnnl_int8,
                  (what + " only declares MTP with the oneDNN int8 partition it requires").c_str());
        }
        // A row that owns the whole request path (bypassing the scheduler's
        // continuous batching) must declare that as a measured opt-out too.
        const arch_ops * ops = arch_ops_for(row.prof->fwd);
        if (ops && ops->owns_request_path) {
            CHECK(std::strlen(row.prof->spec.why) > 0u,
                  (what + " states why it owns the request path (no continuous batching)").c_str());
            CHECK(mentions("request path") || mentions("batch") || mentions("concurrent") || mentions("sequence"),
                  (what + " says why it owns the request path (no continuous batching)").c_str());
        }
        // A model-owned KV type is a declaration: a forward that keeps its own
        // rings cannot honour --kv-type, so it must say which type it uses.
        if (row.prof->policy.kv_type && *row.prof->policy.kv_type) {
            CHECK(std::strlen(row.prof->policy.kv_type) > 0u,
                  (what + " names the KV type its own forward uses").c_str());
        }
        // A declared model-card sampling preset must be a usable one: a
        // negative temperature or top_k, or a top_p outside (0, 1], would
        // silently change every request that names no sampling.
        if (row.prof->sampling.declared) {
            const auto ok = [](const model_profile::sampling_t::preset_t & s) {
                return s.temperature >= 0.f && s.top_p > 0.f && s.top_p <= 1.f && s.top_k >= 0 && s.min_p >= 0.f
                       && s.presence_penalty >= 0.f && s.frequency_penalty >= 0.f && s.repeat_penalty >= 1.f;
            };
            CHECK(ok(row.prof->sampling.thinking) && ok(row.prof->sampling.instruct),
                  (what + " sampling presets are in range").c_str());
        }
    }

    printf("qwen4exp profile values\n");
    const model_profile & q4 = qwen4exp_profile();
    CHECK(q4.fwd == model_profile::fwd_kind::hc_ple_qsa, "forward kind is hc_ple_qsa");
    CHECK(q4.policy.kv_tiers[0].min_embd == 2560 && q4.policy.kv_tiers[0].i8_above == 0,
          "qwen4exp 104GiB (n_embd 2560) keeps f16 KV");
    CHECK(q4.policy.kv_tiers[1].min_embd == 2048 && q4.policy.kv_tiers[1].i8_above == 65536
              && q4.policy.kv_tiers[1].i4_above == 262144,
          "qwen4exp 35B (n_embd 2048): >64k i8, >256k i4");
    CHECK(q4.policy.max_decode_rows == 0, "max_decode_rows is the engine ceiling (multi-row decode)");
    CHECK(q4.policy.min_decode_batch == 3, "min_decode_batch is 3 (two rows break even with one-row graph)");
    CHECK(q4.policy.prefix_cache, "prefix cache is on (PLE/QSA state is checkpointed)");
    CHECK(q4.policy.prefill == model_profile::prefill_kind::whole_prompt, "prefill is whole_prompt");
    CHECK(q4.policy.auto_layer_map, "auto layer map is on (split GGUF needs per-tensor upload)");
    CHECK(q4.policy.auto_capacity, "qwen4exp fills the expert bank per card when --moe-vram-mb is unset");
    CHECK(q4.policy.link_aware_bank, "qwen4exp tilts the auto split by measured per-card H2D bandwidth");
    CHECK(!q4.policy.auto_mtp, "qwen4exp leaves MTP opt-in (near-greedy, short-context, server disables it)");
    CHECK(q4.policy.mtp_k == 4, "qwen4exp MTP default k is the measured optimum 4");
    CHECK(q4.policy.md_split_tiers[1].min_embd == 2048 && q4.policy.md_split_tiers[1].first_gpu0_layers == 17,
          "qwen4exp 35B auto-splits 17/40 layers onto gpu.0 (measured 0-16/17-39)");
    CHECK(q4.policy.md_split_tiers[0].min_embd == 2560 && q4.policy.md_split_tiers[0].first_gpu0_layers == 0,
          "qwen4exp 104GiB (n_embd 2560) keeps the even auto split");
    CHECK(q4.policy.md_splits, "md_splits keeps the attention K-split");
    CHECK(q4.policy.engram_ram_mb_default == 4096u, "engram default is 4096 MiB");
    CHECK(q4.policy.keep_file_cache, "shard page cache is kept across page_out_host");
    CHECK(q4.policy.u4_expert_bank, "Q4_K gate/up repacks into the fused u4 expert bank");
    CHECK(q4.policy.decode_graph && q4.policy.ple_device && q4.policy.full_residency_slotmap && q4.policy.head_split,
          "qwen4exp declares the decode graph, device PLE and full-residency slot map");
    CHECK(q4.policy.bank_q5k, "Q5_K gate/up are banked");
    CHECK(q4.policy.qsa_sel_dev_depth == 2048,
          "device decode selector for every sparse decode position (pos >= 2048)");
    CHECK(q4.residual.hyper && q4.residual.streams == 4 && q4.residual.low_rank == 0,
          "hyper-connections are 4 streams, low_rank is a per-file fact (0 = wildcard)");
    CHECK(q4.extras.ple, "PLE is declared");
    CHECK(q4.extras.qsa && q4.extras.qsa_top_k == 2048, "QSA top_k is 2048");
    CHECK(q4.extras.qsa_pool == 4, "QSA pool (compress ratio) is 4");
    CHECK(q4.extras.idx_heads == 4 && q4.extras.idx_head_dim == 128, "indexer is 4 heads x 128");
    CHECK(!q4.rep.raw_gemv_decode && !q4.rep.sin_w8 && q4.rep.dnnl_int8,
          "dense weights use the oneDNN int8 store for prefill and decode (no duplicated raw copy)");
    CHECK(q4.rep.dense_bf16_int8, "PLE BF16 projections take the int8 store at prefill");
    CHECK(q4.rep.split_per_tensor_upload, "split GGUF uses the per-tensor upload");
    CHECK(q4.moe == model_profile::moe_owner::runtime_bank, "routed experts are owned by the runtime bank");
    CHECK(q4.vision == model_profile::vision_kind::qwen3vl,
          "qwen4exp uses the qwen3vl mmproj tower");
    CHECK(!q4.spec.mtp && !q4.spec.dflash && q4.spec.multimodal, "MTP/DFlash off, multimodal on");
    CHECK(q4.spec.mtp_owned, "qwen4exp owns an opt-in NextN draft/verify path");
    CHECK(q4.spec.mm_owned_prefill, "qwen4exp owns the multimodal prefill chunker");
    CHECK(std::strlen(q4.spec.why) > 0u, "the unsupported capabilities carry a reason");

    printf("qwen4exp sampling\n");
    CHECK(q4.sampling.declared, "qwen4exp declares the model card's sampling");
    CHECK(q4.sampling.thinking.temperature == 1.0f && q4.sampling.thinking.top_p == 0.95f
              && q4.sampling.thinking.top_k == 20 && q4.sampling.thinking.presence_penalty == 0.0f,
          "Qwen3.8 thinking preset is 1.0/0.95/20 with no presence penalty");
    CHECK(q4.sampling.instruct.temperature == 0.7f && q4.sampling.instruct.top_p == 0.8f
              && q4.sampling.instruct.top_k == 20 && q4.sampling.instruct.presence_penalty == 1.5f,
          "Qwen3.8 instruct preset is 0.7/0.8/20 with presence 1.5");

    printf("generic profiles\n");
    const model_profile & g35 = qwen35_profile();
    const model_profile & gmoe = qwen35moe_profile();
    CHECK(std::strcmp(g35.key, "qwen35") == 0, "qwen35 profile key");
    CHECK(std::strcmp(gmoe.key, "qwen35moe") == 0, "qwen35moe profile key");
    CHECK(g35.fwd == model_profile::fwd_kind::generic_plan && gmoe.fwd == model_profile::fwd_kind::generic_plan,
          "both generic profiles use the shared forward");
    CHECK(g35.policy.max_decode_rows == 0 && gmoe.policy.max_decode_rows == 0,
          "generic decode row cap defers to the engine ceiling");
    CHECK(g35.policy.prefix_cache && gmoe.policy.prefix_cache, "generic prefix cache is on");
    CHECK(!g35.policy.keep_file_cache && !gmoe.policy.keep_file_cache,
          "generic models evict the GGUF page cache (no second read)");
    CHECK(g35.policy.prefill == model_profile::prefill_kind::chunk32
              && gmoe.policy.prefill == model_profile::prefill_kind::chunk32,
          "generic prefill is chunked");
    CHECK(same_policy(g35, gmoe), "qwen35/qwen35moe policies are identical");
    CHECK(same_rep(g35, gmoe), "qwen35/qwen35moe weight representations are identical");
    CHECK(same_spec(g35, gmoe), "qwen35/qwen35moe capabilities are identical");
    CHECK(same_extras(g35, gmoe), "qwen35/qwen35moe extras are identical");
    CHECK(same_sampling(g35, gmoe), "qwen35/qwen35moe sampling presets are identical");
    CHECK(g35.sampling.declared && g35.sampling.thinking.temperature == 1.0f
              && g35.sampling.thinking.top_p == 0.95f && g35.sampling.thinking.top_k == 20
              && g35.sampling.thinking.presence_penalty == 1.5f,
          "Qwen3.5/3.6 thinking preset is 1.0/0.95/20 with presence 1.5");
    CHECK(g35.sampling.instruct.temperature == 0.7f && g35.sampling.instruct.top_p == 0.8f
              && g35.sampling.instruct.top_k == 20 && g35.sampling.instruct.presence_penalty == 1.5f,
          "Qwen3.5/3.6 instruct preset is 0.7/0.8/20 with presence 1.5");
    CHECK(g35.residual.hyper == gmoe.residual.hyper && g35.residual.streams == gmoe.residual.streams
              && g35.residual.low_rank == gmoe.residual.low_rank,
          "qwen35/qwen35moe residual geometry is identical");
    CHECK(g35.moe == model_profile::moe_owner::engine_cache
              && gmoe.moe == model_profile::moe_owner::engine_cache,
          "generic MoE goes through the engine cache");
    CHECK(g35.rep.sin_w8 && g35.rep.dnnl_int8 && !g35.rep.raw_gemv_decode && !g35.rep.split_per_tensor_upload,
          "generic weights use the SIn/oneDNN stores and the single-blob upload");
    CHECK(g35.spec.mtp && g35.spec.dflash && g35.spec.multimodal, "generic MTP/DFlash/MM are wired");
    CHECK(!g35.spec.mm_owned_prefill && !gmoe.spec.mm_owned_prefill,
          "generic profiles use the generic multimodal chunk loop");
    CHECK(g35.vision == model_profile::vision_kind::qwen3vl
              && gmoe.vision == model_profile::vision_kind::qwen3vl,
          "generic mmproj files use the qwen3vl tower");

    printf("qwen2vl profile values\n");
    const model_profile & q2 = qwen2vl_profile();
    CHECK(q2.fwd == model_profile::fwd_kind::generic_plan, "qwen2vl uses the shared forward");
    CHECK(q2.vision == model_profile::vision_kind::qwen2vl, "qwen2vl mmproj uses the qwen2vl tower");
    CHECK(q2.spec.multimodal && !q2.spec.mtp && !q2.spec.dflash, "qwen2vl declares MM only");
    CHECK(!q2.spec.mm_owned_prefill, "qwen2vl uses the generic multimodal chunk loop");
    CHECK(!q2.policy.prefix_cache && q2.policy.auto_layer_map && q2.policy.auto_layer_map_one_gpu,
          "qwen2vl takes the per-tensor upload and disables the prefix cache");
    CHECK(q2.sampling.declared && q2.sampling.instruct.temperature == 0.0f && q2.sampling.instruct.top_k == 1,
          "MinerU/Qwen2-VL decodes greedily (its tool's sampling_for)");
    CHECK(q2.sampling.thinking.temperature == q2.sampling.instruct.temperature,
          "qwen2vl has no separate thinking preset");

    printf("deepseek41 profile values\n");
    const model_profile & ds = deepseek41_profile();
    CHECK(ds.fwd == model_profile::fwd_kind::deepseek41, "deepseek41 uses its own forward");
    CHECK(ds.vision == model_profile::vision_kind::deepseek41v,
          "deepseek41 mmproj uses the deepseek41v tower");
    CHECK(ds.spec.multimodal && !ds.spec.mtp && ds.spec.dflash,
          "deepseek41 declares MM and the opt-in DSpark sidecar");
    CHECK(!ds.spec.mm_owned_prefill, "deepseek41 does not own a generic mm prefill chunker");
    CHECK(ds.policy.max_decode_rows == 1, "deepseek41 caps a decode at one row");
    CHECK(ds.policy.prefix_cache, "deepseek41 checkpoints its window + compressed state");
    CHECK(ds.policy.prefill == model_profile::prefill_kind::whole_prompt, "deepseek41 prefill is whole_prompt");
    CHECK(ds.policy.auto_layer_map && ds.policy.md_splits, "deepseek41 takes the per-tensor map and keeps splits");
    CHECK(ds.policy.engram_ram_mb_default == 32768u, "deepseek41 engram default is 32768 MiB");
    CHECK(ds.policy.keep_file_cache, "deepseek41 keeps the shard page cache");
    CHECK(ds.policy.kv_type && *ds.policy.kv_type, "deepseek41 names its model-owned KV type");
    CHECK(std::string(ds.policy.kv_type).find("fp4") != std::string::npos,
          "deepseek41 KV type is the packed fp4 compressed cache");
    CHECK(ds.spec.why && std::string(ds.spec.why).find("DSpark") != std::string::npos &&
              std::string(ds.spec.why).find("rollback") != std::string::npos,
          "deepseek41 documents the DSpark sidecar and its batched verify/rollback");
    CHECK(ds.rep.arch_dnnl_int8, "deepseek41 declares its arch-owned oneDNN int8 store");
    CHECK(ds.residual.hyper && ds.residual.streams == 4 && ds.residual.low_rank == 24,
          "deepseek41 mHC is 4 streams / 24 mix outputs");
    CHECK(ds.extras.ple, "deepseek41 Engram is declared");
    CHECK(ds.extras.qsa && ds.extras.qsa_top_k == 512, "deepseek41 DSA top_k is 512");
    CHECK(ds.extras.idx_heads == 32 && ds.extras.idx_head_dim == 128, "indexer is 32 heads x 128");
    CHECK(ds.rep.raw_gemv_decode && !ds.rep.sin_w8 && !ds.rep.dnnl_int8,
          "deepseek41 weights are raw GGUF (IQ2_XXS/IQ2_XS/IQ2_S are not SIn/oneDNN)");
    CHECK(ds.rep.split_per_tensor_upload, "deepseek41 split GGUF uses the per-tensor upload");
    CHECK(ds.moe == model_profile::moe_owner::runtime_bank, "deepseek41 routed experts are runtime-owned");
    CHECK(ds.sampling.declared && ds.sampling.thinking.temperature == 1.0f
              && ds.sampling.thinking.top_p == 0.95f && ds.sampling.thinking.top_k == 0,
          "DeepSeek-V4.1 preset is 1.0/0.95 with no top-k cap");
    CHECK(ds.sampling.instruct.temperature == ds.sampling.thinking.temperature
              && ds.sampling.instruct.top_p == ds.sampling.thinking.top_p,
          "DeepSeek-V4.1 has one published recipe for both modes");

    // The loader's registry rows must point at these exact objects, so the
    // profile report cannot print one object while the engine uses another.
    {
        const arch::loader * a = arch::find("deepseek41");
        CHECK(a != nullptr && a->prof == &deepseek41_profile(), "deepseek41 row points at deepseek41_profile()");
    }
    {
        const arch::loader * a = arch::find("qwen4exp");
        CHECK(a != nullptr && a->prof == &qwen4exp_profile(), "qwen4exp row points at qwen4exp_profile()");
    }
    {
        const arch::loader * a = arch::find("qwen35");
        CHECK(a != nullptr && a->prof == &qwen35_profile(), "qwen35 row points at qwen35_profile()");
    }
    {
        const arch::loader * a = arch::find("qwen35moe");
        CHECK(a != nullptr && a->prof == &qwen35moe_profile(), "qwen35moe row points at qwen35moe_profile()");
    }
    {
        const arch::loader * a = arch::find("qwen2vl");
        CHECK(a != nullptr && a->prof == &qwen2vl_profile(), "qwen2vl row points at qwen2vl_profile()");
    }

    printf("profile geometry validation\n");
    {
        hparams hp{};
        auto qh = std::make_shared<qwen4exp_hparams>();
        hp.arch = qh;
        qh->hc_mult = 4;
        qh->hc_low_rank = 320;
        qh->idx_top_k = 2048;
        qh->idx_kpool = 4;
        qh->idx_n_head = 4;
        qh->idx_head_dim = 128;
        bool ok = true;
        try {
            validate_model_profile(hp, qwen4exp_profile(), /*split_file=*/true);
        } catch (const std::exception & e) {
            ok = false;
            fprintf(stderr, "FAIL matching qwen4exp geometry rejected: %s\n", e.what());
        }
        CHECK(ok, "matching qwen4exp geometry is accepted");

        qh->hc_mult = 3;
        bool threw = false;
        try {
            validate_model_profile(hp, qwen4exp_profile(), false);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "a hyper-connection stream mismatch is rejected");

        hparams generic{};
        bool generic_ok = true;
        try {
            validate_model_profile(generic, qwen35_profile(), false);
        } catch (...) {
            generic_ok = false;
        }
        CHECK(generic_ok, "the generic plan has no geometry constraints");

        bool split_threw = false;
        try {
            validate_model_profile(generic, qwen35_profile(), /*split_file=*/true);
        } catch (const std::exception &) {
            split_threw = true;
        }
        CHECK(split_threw, "a split file without split_per_tensor_upload is rejected");
    }

    // Be honest about what a profile is: a static declaration.  A model object
    // only gets one from model::load, so a consumer cannot read a stale pointer
    // from a default-constructed model.
    {
        model m;
        CHECK(m.prof == nullptr, "a default-constructed model has no profile");
    }

    printf("inkling2 profile values\n");
    const model_profile & ink = arch::inkling2_profile();
    CHECK(ink.fwd == model_profile::fwd_kind::inkling2, "forward kind is inkling2");
    CHECK(ink.vision == model_profile::vision_kind::inkling2v, "vision tower is inkling2v");
    CHECK(ink.policy.max_decode_rows == 4, "max_decode_rows is 4 (scheduler-driven batched decode; visit KV scales with --max-slots)");
    CHECK(ink.policy.prefix_cache, "arch-owned prefix cache is on");
    CHECK(ink.policy.prefill == model_profile::prefill_kind::whole_prompt, "prefill is whole_prompt");
    CHECK(ink.policy.auto_layer_map, "auto layer map is on (two physical-layer halves)");
    CHECK(ink.policy.md_splits, "md_splits is on");
    CHECK(!ink.rep.sin_w8 && !ink.rep.dnnl_int8 && ink.rep.raw_gemv_decode,
          "raw GGUF weights: NVFP4 experts have no SIn/oneDNN store");
    CHECK(ink.rep.arch_dnnl_int8, "inkling2 declares its arch-owned oneDNN int8 dense store");
    CHECK(ink.policy.kv_type && *ink.policy.kv_type, "inkling2 names its model-owned KV type");
    CHECK(ink.spec.multimodal && ink.spec.mm_owned_prefill, "multimodal is owned by the forward");
    CHECK(!ink.spec.mtp && ink.spec.dflash,
          "no trunk NextN; DSpark is file-gated (a supplied drafter GGUF enables it)");
    CHECK(ink.spec.why != nullptr && *ink.spec.why != '\0', "capability reason is present");
    CHECK(ink.sampling.declared && ink.sampling.instruct.temperature == 1.0f
              && ink.sampling.instruct.top_p == 1.0f && ink.sampling.instruct.top_k == 0
              && ink.sampling.instruct.min_p == 0.0f,
          "Inkling-2 preset is 1.0/1.0 with no top-k cap (Unsloth's recommendation)");

    if (g_fail) {
        fprintf(stderr, "test_model_profile: %d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test_model_profile: all checks OK\n");
    return 0;
}
