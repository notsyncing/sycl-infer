#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace si {

// Inkling-2-Mini's GPU forward state, opaque outside forward_gpu.cpp.
struct inkling2_gpu_state;

// One exact-prefix snapshot of the model-owned state.  The KV rings are stored
// as f16 (the device format; the host oracle converts on restore) and the
// short-convolution history as f32.  A prompt that extends the cached token list
// resumes after its common prefix; a fully cached prompt reuses the cached
// final logits.
struct inkling2_cache {
    const void * model = nullptr;
    std::vector<int> tokens;
    std::vector<int> cap;       // per visit
    std::vector<uint16_t> kv;   // visit-major: k then v, cap*kv_dim each
    std::vector<float> conv;    // visit-major: hist*conv_ch
    std::vector<float> logits;
    int len = 0;
    uint64_t bytes() const {
        return kv.size() * sizeof(uint16_t) + conv.size() * sizeof(float) + logits.size() * sizeof(float);
    }
};

struct inkling2_state {
    // The GPU implementation of the model-owned forward; null on a CPU run or
    // when PF_INK_GPU=0.
    inkling2_gpu_state * gpu = nullptr;
    // The architecture's own prefix cache (PF_PREFIX_CACHE, default on).
    std::shared_ptr<inkling2_cache> cache;
};

} // namespace si
