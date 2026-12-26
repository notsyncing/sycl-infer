#include "engram_cache.h"

#include <algorithm>
#include <cstdlib>

#include "common/env.h"

namespace si {

size_t ds41_engram_cache::resolve_ram_mb(size_t profile_default_mb) {
    size_t mb = profile_default_mb;
    if (const char * es = si::env::str("PF_DS41_ENGRAM_MB")) {
        const long v = atol(es);
        if (v >= 0) {
            mb = (size_t)v;
        }
    }
    return mb;
}

ds41_engram_options ds41_engram_cache::options_from_env(int nthreads_default) {
    ds41_engram_options o;
    o.log_tag = "ds41";
    o.pread = si::env::i32("PF_DS41_ENGRAM_PREAD", 1) != 0;
    o.prefetch = si::env::i32("PF_DS41_ENGRAM_PREFETCH", 0) != 0;
    o.dontneed = si::env::i32("PF_DS41_ENGRAM_DONTNEED", 1) != 0;
    o.mlock = si::env::i32("PF_DS41_ENGRAM_MLOCK", 0) != 0;
    int uring_override = -1;
    if (const char * e = si::env::str("PF_DS41_ENGRAM_IOURING")) {
        uring_override = std::atoi(e) != 0 ? 1 : 0;
    }
    int auto_override = -1;
    if (const char * e = si::env::str("PF_DS41_ENGRAM_IO_AUTO")) {
        auto_override = std::atoi(e) != 0 ? 1 : 0;
    }
    if (uring_override == 0) {
        o.io_policy = engram_io_policy::pread;
    } else if (uring_override == 1) {
        o.io_policy = engram_io_policy::uring;
    } else if (auto_override == 0) {
        o.io_policy = engram_io_policy::uring;
    } else {
        o.io_policy = engram_io_policy::autoselect;
    }
    o.direct = si::env::i32("PF_DS41_ENGRAM_DIRECT", 1) != 0;
    o.threads = std::max(1, std::min(16, nthreads_default));
    o.uring_depth = std::max(1, std::min(1024, si::env::i32("PF_DS41_ENGRAM_IOURING_DEPTH", 128)));
    o.clamp_ram = true;
    o.mincore = false;
    o.parde = true;
    o.hit_threads = 1;
    o.hit_min_rows = 512;
    o.parallel_miss_min_rows = 65;
    o.min_cap_rows = 1024;
    o.capacity_tag_bytes = sizeof(int64_t);
    return o;
}

} // namespace si
