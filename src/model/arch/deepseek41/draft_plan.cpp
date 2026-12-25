#include "arch/deepseek41/draft_plan.h"

#include <algorithm>
#include <cstring>

namespace si {

namespace {

void set_why(std::string * why, const std::string & msg) {
    if (why) {
        *why = msg;
    }
}

} // namespace

bool ds41_dspark_validate_geometry(const ds41_dspark_hp & hp, int target_n_embd, int target_n_vocab,
                                   std::string * why) {
    auto fail = [&](const std::string & msg) {
        set_why(why, msg);
        return false;
    };
    if (hp.n_layer <= 0 || hp.n_layer > 16) {
        return fail("block_count must be 1..16 (got " + std::to_string(hp.n_layer) + ")");
    }
    if (target_n_embd > 0 && hp.n_embd != target_n_embd) {
        return fail("embedding_length " + std::to_string(hp.n_embd) + " does not match target " +
                    std::to_string(target_n_embd));
    }
    if (hp.n_embd <= 0 || (hp.n_embd % 32) != 0) {
        return fail("embedding_length must be a positive multiple of 32");
    }
    if (target_n_vocab > 0 && hp.n_vocab != target_n_vocab) {
        return fail("target vocabulary " + std::to_string(hp.n_vocab) + " does not match target " +
                    std::to_string(target_n_vocab));
    }
    if (hp.n_vocab <= 0) {
        return fail("vocab must be positive");
    }
    if (hp.n_ff_exp <= 0 || (hp.n_ff_exp % 32) != 0) {
        return fail("expert feed_forward_length must be a positive multiple of 32");
    }
    if (hp.n_ff_shexp <= 0 || (hp.n_ff_shexp % 32) != 0) {
        return fail("shared feed_forward_length must be a positive multiple of 32");
    }
    if (hp.n_head_kv != 1) {
        return fail("MLA attention must have head_count_kv=1 (got " + std::to_string(hp.n_head_kv) + ")");
    }
    if (hp.n_head <= 0 || hp.head_dim <= 0 || (hp.head_dim % 32) != 0) {
        return fail("head geometry must have positive head_count and head_dim multiple of 32");
    }
    if (hp.n_rot <= 0 || hp.n_rot > hp.head_dim || hp.rot_off != hp.head_dim - hp.n_rot) {
        return fail("rope.dimension_count must satisfy 0 < n_rot <= head_dim and offset = head_dim - n_rot");
    }
    if (hp.q_lora_rank <= 0) {
        return fail("q_lora_rank must be positive");
    }
    if (hp.out_group_count <= 0 || hp.out_lora_rank <= 0 || (hp.n_head % hp.out_group_count) != 0) {
        return fail("output groups/rank invalid or head_count not divisible by group_count");
    }
    if (hp.sliding_window <= 0) {
        return fail("attention.sliding_window must be positive");
    }
    if (hp.rope_base <= 0.f || hp.rms_eps <= 0.f) {
        return fail("rope base and rms epsilon must be positive");
    }
    if (hp.hc_mult <= 0 || hp.hc_mult > 8 || hp.hc_sinkhorn <= 0 || hp.hc_eps <= 0.f) {
        return fail("hyper_connection geometry invalid");
    }
    if (!hp.single_pass) {
        return fail("hyper_connection.single_pass must be 1 for the DeepSeek-V4.1 DSpark backbone");
    }
    if (hp.block_size < 2 || hp.block_size > 16) {
        return fail("block_size must be 2..16 (got " + std::to_string(hp.block_size) + ")");
    }
    if (!hp.sample_from_anchor) {
        return fail("sample_from_anchor=false is not supported by this implementation");
    }
    if (hp.n_target <= 0 || hp.n_target > 16) {
        return fail("target_layers must have 1..16 entries");
    }
    if (hp.noise_token_id < 0 || hp.noise_token_id >= hp.n_vocab) {
        return fail("noise token id out of range");
    }
    if (hp.markov_rank <= 0) {
        return fail("markov rank must be positive");
    }
    if (hp.n_expert <= 0 || hp.n_expert_used <= 0 || hp.n_expert_used > hp.n_expert || hp.n_expert_shared != 1) {
        return fail("expert counts invalid (need expert_count>0, 1<=used<=count, shared_count=1)");
    }
    if (hp.expert_scale <= 0.f) {
        return fail("expert_weights_scale must be positive");
    }
    if (hp.gating_func != 4) {
        return fail("expert_gating_func must be 4 (sqrt-softplus)");
    }
    if (hp.has_f_rnn || hp.has_mask_embd) {
        return fail("the former DSpark f_rnn/mask_embd layout is not supported by this DSV4.1 forward");
    }
    for (int i = 0; i < hp.n_layer; i++) {
        if (hp.swiglu_clamp_exp[i] <= 0.f || hp.swiglu_clamp_shexp[i] <= 0.f) {
            return fail("swiglu clamp must be positive for every layer");
        }
    }
    return true;
}

bool ds41_dspark_check_target(const ds41_dspark_hp & hp, const ds41_dspark_target_facts & tf, std::string * why) {
    auto fail = [&](const std::string & msg) {
        set_why(why, msg);
        return false;
    };
    if (!tf.has_dspark) {
        return fail("target GGUF does not declare deepseek41.dspark metadata");
    }
    if (hp.n_layer > tf.n_layer) {
        return fail("drafter has more layers than the target");
    }
    if (tf.block_size > 0 && hp.block_size != tf.block_size) {
        return fail("dflash.block_size " + std::to_string(hp.block_size) + " != target dspark.block_size " +
                    std::to_string(tf.block_size));
    }
    if (tf.noise_token_id >= 0 && hp.noise_token_id != tf.noise_token_id) {
        return fail("drafter noise token id " + std::to_string(hp.noise_token_id) + " != target dspark.noise_token_id " +
                    std::to_string(tf.noise_token_id));
    }
    if (tf.markov_rank > 0 && hp.markov_rank != tf.markov_rank) {
        return fail("markov rank " + std::to_string(hp.markov_rank) + " != target dspark.markov_rank " +
                    std::to_string(tf.markov_rank));
    }
    if (tf.expert_count > 0 && hp.n_expert != tf.expert_count) {
        return fail("expert_count " + std::to_string(hp.n_expert) + " != target dspark.expert_count " +
                    std::to_string(tf.expert_count));
    }
    if (tf.expert_used > 0 && hp.n_expert_used != tf.expert_used) {
        return fail("expert_used_count " + std::to_string(hp.n_expert_used) + " != target dspark.expert_used_count " +
                    std::to_string(tf.expert_used));
    }
    if (tf.n_target > 0) {
        if (hp.n_target != tf.n_target) {
            return fail("target_layers count " + std::to_string(hp.n_target) + " != target dspark.target_layers count " +
                        std::to_string(tf.n_target));
        }
        for (int i = 0; i < hp.n_target; i++) {
            if (hp.target_layers[i] != tf.target_layers[i]) {
                return fail("target_layers[" + std::to_string(i) + "] " + std::to_string(hp.target_layers[i]) +
                            " != target dspark.target_layers " + std::to_string(tf.target_layers[i]));
            }
        }
    }
    for (int i = 0; i < hp.n_target; i++) {
        const int l = hp.target_layers[i];
        if (l < 0 || l >= tf.n_layer) {
            return fail("target layer " + std::to_string(l) + " out of range for a " + std::to_string(tf.n_layer) +
                        "-layer target");
        }
        for (int j = 0; j < i; j++) {
            if (hp.target_layers[j] == l) {
                return fail("duplicate target layer " + std::to_string(l));
            }
        }
    }
    if (tf.n_embd > 0 && hp.n_embd != tf.n_embd) {
        return fail("drafter embedding_length differs from target");
    }
    if (tf.n_vocab > 0 && hp.n_vocab != tf.n_vocab) {
        return fail("drafter vocab differs from target");
    }
    return true;
}

bool ds41_dspark_make_plan(const ds41_dspark_hp & hp, const ds41_dspark_target_facts & tf, int ndev, int forced_dev,
                           const size_t layer_bytes[16], size_t global_bytes, ds41_dspark_plan * out,
                           std::string * why) {
    auto fail = [&](const std::string & msg) {
        set_why(why, msg);
        return false;
    };
    if (!out) {
        return fail("null plan output");
    }
    std::string werr;
    if (!ds41_dspark_validate_geometry(hp, tf.n_embd, tf.n_vocab, &werr)) {
        return fail(werr);
    }
    if (!ds41_dspark_check_target(hp, tf, &werr)) {
        return fail(werr);
    }
    if (ndev <= 0 || ndev > 8) {
        return fail("device count must be 1..8");
    }
    if (forced_dev >= ndev) {
        return fail("forced draft device out of range");
    }
    ds41_dspark_plan p;
    p.n_layer = hp.n_layer;
    p.n_target = hp.n_target;
    p.block_size = hp.block_size;
    p.n_draft = hp.block_size;
    p.ring = hp.sliding_window;
    p.n_embd = hp.n_embd;
    p.n_ff_exp = hp.n_ff_exp;
    p.n_ff_shexp = hp.n_ff_shexp;
    p.n_head = hp.n_head;
    p.head_dim = hp.head_dim;
    p.n_rot = hp.n_rot;
    p.rot_off = hp.rot_off;
    p.q_lora_rank = hp.q_lora_rank;
    p.out_group_count = hp.out_group_count;
    p.out_lora_rank = hp.out_lora_rank;
    p.n_expert = hp.n_expert;
    p.n_expert_used = hp.n_expert_used;
    p.markov_rank = hp.markov_rank;
    for (int i = 0; i < hp.n_target; i++) {
        p.target_layers[i] = hp.target_layers[i];
    }
    p.ndev = ndev;
    p.global_dev = 0;
    p.global_bytes = global_bytes;
    for (int i = 0; i < hp.n_layer; i++) {
        p.layer_bytes[i] = layer_bytes ? layer_bytes[i] : 0;
    }
    if (forced_dev >= 0) {
        p.global_dev = 0; // fc/markov/output norms always live on device 0 (the LM head's card)
        for (int i = 0; i < hp.n_layer; i++) {
            p.layer_dev[i] = forced_dev;
            p.bytes_dev[forced_dev] += p.layer_bytes[i];
        }
        p.bytes_dev[0] += global_bytes;
        *out = p;
        return true;
    }
    if (ndev == 1) {
        for (int i = 0; i < hp.n_layer; i++) {
            p.layer_dev[i] = 0;
            p.bytes_dev[0] += p.layer_bytes[i];
        }
        p.bytes_dev[0] += global_bytes;
        *out = p;
        return true;
    }
    // Contiguous balanced partition: dynamic programming over (layers, devices),
    // minimizing the maximum per-device byte load.  Global tensors always live
    // on device 0.  n_layer <= 16 and ndev <= 8, so the table is tiny.
    const int L = hp.n_layer;
    const size_t kInf = (size_t)-1;
    size_t dp[17][9];
    int cut[17][9];
    for (int i = 0; i <= L; i++) {
        for (int d = 0; d <= ndev; d++) {
            dp[i][d] = kInf;
            cut[i][d] = 0;
        }
    }
    dp[0][0] = 0;
    for (int d = 1; d <= ndev; d++) {
        for (int i = 0; i <= L; i++) {
            for (int j = 0; j <= i; j++) {
                if (dp[j][d - 1] == kInf) {
                    continue;
                }
                size_t sum = 0;
                for (int k = j; k < i; k++) {
                    sum += p.layer_bytes[k];
                }
                if (d == 1) {
                    sum += global_bytes;
                }
                const size_t cand = std::max(dp[j][d - 1], sum);
                if (cand < dp[i][d]) {
                    dp[i][d] = cand;
                    cut[i][d] = j;
                }
            }
        }
    }
    if (dp[L][ndev] == kInf) {
        return fail("no partition");
    }
    int i = L;
    for (int d = ndev; d >= 1; d--) {
        const int j = cut[i][d];
        for (int k = j; k < i; k++) {
            p.layer_dev[k] = d - 1;
            p.bytes_dev[d - 1] += p.layer_bytes[k];
        }
        i = j;
    }
    p.bytes_dev[0] += global_bytes;
    *out = p;
    return true;
}

} // namespace si
