#pragma once
// DSpark drafter placement and geometry plan for DeepSeek-V4.1-Flash.
//
// The sidecar's three stages are ~2.4 GiB of MXFP4 experts each, so on a
// 2x16 GiB host they cannot live on one card next to the trunk bank.  The plan
// assigns contiguous stage ranges to the engine's GPU partitions, balancing
// the per-device weight bytes (the global fc/markov tensors live on device 0).
// The target-state reserve and bank sizing read `bytes_dev` back from here.
#include <cstddef>
#include <string>

#include "arch/deepseek41/dspark_hp.h"

namespace si {

// The facts the trunk declares for its DSpark drafter:
//   deepseek41.dspark.{block_size,noise_token_id,markov_rank,target_layers,
//                      expert_count,expert_used_count}
// plus the trunk geometry.  A sidecar that disagrees is rejected rather than
// silently running with mismatched taps or a noise token the trunk never saw.
struct ds41_dspark_target_facts {
    int n_layer = 0;
    int n_embd = 0;
    int n_vocab = 0;
    bool has_dspark = false;
    int block_size = 0;
    int noise_token_id = -1;
    int markov_rank = 0;
    int expert_count = 0;
    int expert_used = 0;
    int n_target = 0;
    int target_layers[16] = {0};
};

bool ds41_dspark_check_target(const ds41_dspark_hp & hp, const ds41_dspark_target_facts & tf, std::string * why);

struct ds41_dspark_plan {
    int n_layer = 0;
    int n_target = 0;
    int block_size = 0;
    int n_draft = 0; // sample_from_anchor: block_size input rows -> block_size drafts
    int ring = 0;    // sliding-window main-KV ring positions
    int n_embd = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int n_head = 0, head_dim = 0, n_rot = 0, rot_off = 0;
    int q_lora_rank = 0, out_group_count = 0, out_lora_rank = 0;
    int n_expert = 0, n_expert_used = 0, markov_rank = 0;
    int target_layers[16] = {0};

    int ndev = 0;
    int global_dev = 0;
    int layer_dev[16] = {0};
    size_t layer_bytes[16] = {0};
    size_t global_bytes = 0;
    size_t bytes_dev[8] = {0}; // global + layers assigned to each device
};

// Validate the drafter against the trunk facts and build the device plan.
// `forced_dev < 0` picks the balanced contiguous partition; `>= 0` puts every
// stage (and the global tensors) on that one device (for A/B or single-GPU).
bool ds41_dspark_make_plan(const ds41_dspark_hp & hp, const ds41_dspark_target_facts & tf, int ndev, int forced_dev,
                           const size_t layer_bytes[16], size_t global_bytes, ds41_dspark_plan * out,
                           std::string * why);

} // namespace si
