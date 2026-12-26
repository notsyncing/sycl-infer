// DeepSeek-V4.1-Flash Engram table cache wrapper.
//
// The cache implementation is the shared architecture-neutral engram_cache in
// src/engine/engram_cache.{h,cpp}; this header keeps the architecture's
// historical type names, RAM-budget env resolution and option defaults.  The
// Engram n-gram hash/apply logic stays in the forward files.
#pragma once

#include "engine/engram_cache.h"

namespace si {

using ds41_engram_options = engram_options;
using ds41_engram_window = engram_window;

struct ds41_engram_cache : engram_cache {
    // Model profile default (32768 MiB for ds41) + PF_DS41_ENGRAM_MB override.
    // A negative override leaves the profile default in place.
    static size_t resolve_ram_mb(size_t profile_default_mb);
    // PF_DS41_ENGRAM_* switches -> shared cache options.  Defaults preserve the
    // architecture's historical disk-backed behavior (auto selects io_uring for
    // the 32 GiB RAM tier on the 126 GiB table; pread/direct/25% RAM clamp, 16
    // worker threads and 128 queue depth unchanged).
    static ds41_engram_options options_from_env(int nthreads_default = 16);

    void init(const model & m, const wt & table, int head_dim, size_t ram_mb, int nthreads = 16) {
        engram_cache::init(m, table, head_dim, ram_mb, options_from_env(nthreads));
    }
};

} // namespace si
