#include "kernels.h"
#include "kernel_utils.h"
#include "device/device_profile.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace si {

using namespace sycl;
using namespace si::kd;

// ---------------------------------------------------------------------------
void embed_launch(queue & q, const void * table, uint32_t type, const step_info * info, float * out, int n_embd,
                  size_t row_bytes, int max_rows) {
    // n_embd is not necessarily a multiple of 256: Qwen2-VL's 896 is 3.5
    // superblocks, and truncating to 3 left the last 128 embedding values
    // unwritten.  The partial superblock is a prefix of the block types whose
    // group is 32 (Q8_0/Q5_0/Q5_1), so the guard below is all it needs.
    const int sb_bytes = superblock_bytes(type);
    // Fixed persistent grid: the token-row count is device-side state, so the
    // launch shape cannot depend on it (a captured graph replays the fixed
    // extent).  A decode step (1 row) used to schedule kMaxB*kMaxT*n_sb*256
    // work-items = 8192 work-groups just to look up 2048 values (~19 us/call);
    // here a fixed grid of wgs*256 threads loops over the active elements
    // (`n_rows * tpb * n_embd`, device-read) so decode touches 8 work-groups
    // and a max 1024-token chunk iterates 64 elements per thread.
    const si::dev::profile & dp = si::dev::for_queue(q);
    if (!si::dev::profile_flag(q, "PF_EMBED_PERSIST", dp.decode.embed_persist != 0)) {
        const int n_sb = (n_embd + 255) / 256;
        q.parallel_for(nd_range<1>((size_t)kMaxB * kMaxT * n_sb * 256, 256), [=](nd_item<1> it) {
            const int g = it.get_group(0);
            const int t = g / n_sb;
            const int sb = g % n_sb;
            const int tid = it.get_local_id(0);
            const int row = t / info->tpb;
            if (row >= info->n_rows || (t - row * info->tpb) >= row_nr(info, row)) {
                return;
            }
            const int col = sb * 256 + tid;
            if (col >= n_embd) {
                return;
            }
            const int ir = info->img_row[t];
            if (info->img_embd && ir >= 0) {
                out[(size_t)t * n_embd + sb * 256 + tid] = info->img_embd[(size_t)ir * n_embd + sb * 256 + tid];
                return;
            }
            const int tok = info->tokens[t];
            const char * rowp = (const char *)table + (size_t)tok * row_bytes + (size_t)sb * sb_bytes;
            out[(size_t)t * n_embd + sb * 256 + tid] = dequant_elem_sb(type, rowp, tid);
        });
        return;
    }
    int wgs = si::dev::profile_int(q, "PF_EMBED_WGS", dp.shape.embed_wgs);
    if (wgs < 1) {
        wgs = 1;
    }
    if (max_rows > 0) {
        const int n_sb = (n_embd + 255) / 256;
        wgs = std::min(wgs, std::max(1, max_rows * n_sb));
    }
    constexpr int EWG = 256;
    const int total_threads = wgs * EWG;
    q.parallel_for(nd_range<1>((size_t)total_threads, EWG), [=](nd_item<1> it) {
        const int gtid = (int)(it.get_group(0) * EWG + it.get_local_id(0));
        const int tpb = info->tpb;
        if (tpb <= 0) {
            return;
        }
        int max_t = info->n_rows * tpb;
        if (max_t > kMaxB * kMaxT) {
            max_t = kMaxB * kMaxT;
        }
        const int total = max_t * n_embd;
        for (int idx = gtid; idx < total; idx += total_threads) {
            const int t = idx / n_embd;
            const int col = idx - t * n_embd;
            // per-row real count: a chunk-batched row may be partial
            const int row = t / tpb;
            if (row >= info->n_rows || (t - row * tpb) >= row_nr(info, row)) {
                continue;
            }
            // multimodal: tokens whose embedding was produced by the vision
            // encoder are copied verbatim instead of looked up in the table
            const int ir = info->img_row[t];
            if (info->img_embd && ir >= 0) {
                out[idx] = info->img_embd[(size_t)ir * n_embd + col];
                continue;
            }
            const int tok = info->tokens[t];
            const int sb = col >> 8;
            const int tid = col & 255;
            const char * rowp = (const char *)table + (size_t)tok * row_bytes + (size_t)sb * sb_bytes;
            out[idx] = dequant_elem_sb(type, rowp, tid);
        }
    });
}

} // namespace si
