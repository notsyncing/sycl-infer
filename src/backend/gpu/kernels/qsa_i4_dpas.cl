// QSA i4 KV attention kernels for Xe-HPG (A770): mixed s8 x i4 DPAS for K
// scores plus f16 DPAS (intel_sub_group_f16_f16_matrix_mad_k16) for P*V.
//
// A 32-thread workgroup is four SG8 subgroups.  K scores use the mixed
// intel_sub_group_i8_i4_matrix_mad_k32 builtin (8 query heads x 8 keys x 32
// dims); one 32-key chunk assigns all four subgroups an 8-key tile, then the
// f32 softmax over 32 keys runs four-way across the subgroups.  P*V tailors the
// f16 DPAS M/N/K axes to (8 output dims x 8 query heads x 16 keys): each
// subgroup owns 64 output dims (two 32-dim scale groups), each lane owns one
// head and accumulates eight float8 tiles in f32.  P is scaled per key/group
// and rounded to f16; V nibbles are exact small integers, so the added error is
// below the i8 query quantisation that this path already carries.
//
// qsa_i4_dpas: sparse direct attention over an explicit selected-key list.
// Each task is (row, kv_head, split); keys arrive in 32-key chunks with tail
// validity skips, and the per-split f32 partials match attn_combine.
//
// qsa_i4_dense_dpas: dense causal paged attention over the contiguous prefix
// [0, pos+1) for step_info rows/tokens (prefill chunks and dense decode).  It
// replaces the classic scalar i4 unpack path for dense QSA positions below
// idx_top_k: on A770 a 1024-token prefill chunk at max_nkv 1024/2048 measured
// 4.29/12.8 ms classic vs 0.95/2.43 ms here, with 3.6e-4 max relative error
// against the classic partials (same i8 query quantisation tolerance).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define HD 256
#define BS 32
#define NQ 8

static inline uint pv_pack_h2(float a, float b) {
    const half ha = (half)a;
    const half hb = (half)b;
    return (uint)as_ushort(ha) | ((uint)as_ushort(hb) << 16);
}

static inline uint pv_pack_i2h(int a, int b) {
    return pv_pack_h2((float)a, (float)b);
}

static inline int pv_nib(uint w, int j) {
    const int n = (int)((w >> (j * 4)) & 0xFu);
    return (n ^ 8) - 8;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_i4_dpas(
    __global const float *qbuf,
    __global const uchar *kpool,
    __global const uchar *vpool,
    __global const half *ksc,
    __global const half *vsc,
    __global float *partials,
    __global const int *src_table,
    __global const int *sel,
    __global const int *counts,
    int row_stride,
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_splits,
    int n_rows,
    int fixed_count,
    float scale,
    __global const int *dyn_nsel,
    __global int *info)
{
    __local uint q8_s[8][8][8];
    __local float qsc_s[8][8];
    __local float sc_s[8][36];
    __local float pr_s[8][36];
    __local float vs_s[8][36];
    __local uint voff_s[32];
    __local float qsum_s[4][9];
    __local float sm_s[8];
    __local float sl_s[8];
    __local float corr_s[8];
    __local float newm_s[8];

    const int tid = (int)get_local_id(0);
    const int sg = tid >> 3;
    const int lane = tid & 7;
    const int hpg = n_head / n_head_kv;
    const int task = (int)get_group_id(0);
    const int per_row = n_head_kv * n_splits;
    const int total_tasks = n_rows * per_row;
    const int active = task < total_tasks;
    int row = 0, kvh = 0, sp_s = 0, t0 = 0, t1 = 0, my_chunks = 0;
    if (active) {
        row = task / per_row;
        const int rem = task % per_row;
        kvh = rem / n_splits;
        sp_s = rem % n_splits;
        const int nkv = dyn_nsel != 0 ? dyn_nsel[0] : (fixed_count > 0 ? fixed_count : counts[row]);
        if (info != 0 && task == 0 && tid == 0) {
            info[0] = 1;
            info[1] = 1;
            info[2] = 1;
            info[3] = nkv - 1;
            info[3 + 32] = 1;
            info[3 + 64] = 0;
            info[3 + 96] = 1;
        }
        const int chunk = (nkv + n_splits - 1) / n_splits;
        t0 = sp_s * chunk;
        t1 = min(t0 + chunk, nkv);
        my_chunks = t1 > t0 ? (t1 - t0 + 31) / 32 : 0;
    }
    if (tid < 8) {
        sm_s[tid] = -INFINITY;
        sl_s[tid] = 0.f;
    }
    const int h0 = kvh * hpg;
    if (active && hpg == 8) {
        for (int p = tid; p < 64; p += 32) {
            const int g = p & 7;
            const int m = p >> 3;
            const __global float *qrow = qbuf + ((size_t)row * (size_t)n_head + (size_t)(h0 + m)) * 2 * head_dim;
            float v[32];
            float mx = 0.f;
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const float4 x = *((const __global float4 *)(qrow + g * 32 + b * 4));
                v[b * 4 + 0] = x.s0; v[b * 4 + 1] = x.s1;
                v[b * 4 + 2] = x.s2; v[b * 4 + 3] = x.s3;
                mx = fmax(mx, fmax(fmax(fabs(x.s0), fabs(x.s1)), fmax(fabs(x.s2), fabs(x.s3))));
            }
            const float qs = mx > 0.f ? mx / 127.f : 1.f;
            qsc_s[g][m] = qs;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint word = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int q = (int)rint(v[k * 4 + j] / qs);
                    q = max(-127, min(127, q));
                    word |= ((uint)(uchar)(char)q) << (j * 8);
                }
                q8_s[g][m][k] = word;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Each lane l of every subgroup owns query head h = l; acc is 8 float8
    // tiles = 64 output dims of this subgroup's 64-dim slice.
    float8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = (float8)(0.f);

    const int sel_base = row * row_stride;

    for (int c = 0; c < my_chunks; c++) {
        const int key_base = t0 + c * 32;
        const int rem_valid = t1 - key_base;
        const int valid_keys = min(rem_valid, 32);
        if (sg * 8 < valid_keys) {
            const int kidx = sg * 8 + lane;
            const int key_pos = key_base + kidx;
            const int valid = key_pos < t1;
            const __global uchar *krow = kpool;
            uint voff = 0;
            half8 kh = (half8)(0,0,0,0,0,0,0,0);
            half8 vh = (half8)(0,0,0,0,0,0,0,0);
            if (valid) {
                const int sp = sel[sel_base + key_pos];
                const int kb = src_table[sp >> 5];
                const int ko = sp & 31;
                const size_t unit = (size_t)kb * (size_t)n_head_kv + (size_t)kvh;
                const size_t rowi = unit * BS + (size_t)ko;
                krow = kpool + rowi * 128u;
                voff = (uint)(rowi * 128u);
                kh = *((const __global half8 *)(ksc + rowi * NQ));
                vh = *((const __global half8 *)(vsc + rowi * NQ));
            }
            voff_s[kidx] = voff;
            vs_s[0][kidx] = (float)vh.s0; vs_s[1][kidx] = (float)vh.s1;
            vs_s[2][kidx] = (float)vh.s2; vs_s[3][kidx] = (float)vh.s3;
            vs_s[4][kidx] = (float)vh.s4; vs_s[5][kidx] = (float)vh.s5;
            vs_s[6][kidx] = (float)vh.s6; vs_s[7][kidx] = (float)vh.s7;
            float ksf[8];
            ksf[0] = (float)kh.s0; ksf[1] = (float)kh.s1;
            ksf[2] = (float)kh.s2; ksf[3] = (float)kh.s3;
            ksf[4] = (float)kh.s4; ksf[5] = (float)kh.s5;
            ksf[6] = (float)kh.s6; ksf[7] = (float)kh.s7;
            float sc[8];
#pragma unroll
            for (int m = 0; m < 8; m++) sc[m] = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) {
                const int8 av = (int8)(q8_s[g][0][lane], q8_s[g][1][lane],
                                       q8_s[g][2][lane], q8_s[g][3][lane],
                                       q8_s[g][4][lane], q8_s[g][5][lane],
                                       q8_s[g][6][lane], q8_s[g][7][lane]);
                int4 bv = (int4)(0, 0, 0, 0);
                if (valid) {
                    const uint4 w = *((const __global uint4 *)(krow + g * 16));
                    bv = (int4)((int)w.s0, (int)w.s1, (int)w.s2, (int)w.s3);
                }
                const int8 cacc = intel_sub_group_i8_i4_matrix_mad_k32(
                        av, bv, (int8)(0, 0, 0, 0, 0, 0, 0, 0));
                sc[0] += (float)cacc.s0 * (qsc_s[g][0] * ksf[g]);
                sc[1] += (float)cacc.s1 * (qsc_s[g][1] * ksf[g]);
                sc[2] += (float)cacc.s2 * (qsc_s[g][2] * ksf[g]);
                sc[3] += (float)cacc.s3 * (qsc_s[g][3] * ksf[g]);
                sc[4] += (float)cacc.s4 * (qsc_s[g][4] * ksf[g]);
                sc[5] += (float)cacc.s5 * (qsc_s[g][5] * ksf[g]);
                sc[6] += (float)cacc.s6 * (qsc_s[g][6] * ksf[g]);
                sc[7] += (float)cacc.s7 * (qsc_s[g][7] * ksf[g]);
            }
#pragma unroll
            for (int m = 0; m < 8; m++) sc_s[m][kidx] = valid ? sc[m] * scale : -INFINITY;
        } else {
            const int kidx = sg * 8 + lane;
#pragma unroll
            for (int m = 0; m < 8; m++) sc_s[m][kidx] = -INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Parallel softmax across all four subgroups: each subgroup owns 8 of
        // the 32 keys for every head; every thread scans the full 32-key row
        // (SLM is fast) to get the identical new max/corr without an extra
        // cross-subgroup barrier, then exponentials run 4x wider.
        {
            const int h = lane;
            const int k0 = sg * 8;
            const __local float *srow = &sc_s[h][0];
            float cmax = -INFINITY;
#pragma unroll 2
            for (int b = 0; b < 8; b++) {
                const float4 m = *((const __local float4 *)(srow + b * 4));
                cmax = fmax(cmax, fmax(fmax(m.s0, m.s1), fmax(m.s2, m.s3)));
            }
            const float oldm = sm_s[h];
            const float newm = fmax(oldm, cmax);
            const float corr = exp(fmax(oldm - newm, -100.f));
            const float4 s0 = *((const __local float4 *)(srow + k0));
            const float4 s1 = *((const __local float4 *)(srow + k0 + 4));
            float e0 = exp(fmax(s0.s0 - newm, -100.f));
            float e1 = exp(fmax(s0.s1 - newm, -100.f));
            float e2 = exp(fmax(s0.s2 - newm, -100.f));
            float e3 = exp(fmax(s0.s3 - newm, -100.f));
            float e4 = exp(fmax(s1.s0 - newm, -100.f));
            float e5 = exp(fmax(s1.s1 - newm, -100.f));
            float e6 = exp(fmax(s1.s2 - newm, -100.f));
            float e7 = exp(fmax(s1.s3 - newm, -100.f));
            if (k0 + 0 >= valid_keys) e0 = 0.f;
            if (k0 + 1 >= valid_keys) e1 = 0.f;
            if (k0 + 2 >= valid_keys) e2 = 0.f;
            if (k0 + 3 >= valid_keys) e3 = 0.f;
            if (k0 + 4 >= valid_keys) e4 = 0.f;
            if (k0 + 5 >= valid_keys) e5 = 0.f;
            if (k0 + 6 >= valid_keys) e6 = 0.f;
            if (k0 + 7 >= valid_keys) e7 = 0.f;
            *((__local float4 *)(&pr_s[h][k0 + 0])) = (float4)(e0, e1, e2, e3);
            *((__local float4 *)(&pr_s[h][k0 + 4])) = (float4)(e4, e5, e6, e7);
            const float sumq = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
            qsum_s[sg][h] = sumq;
            if (sg == 0) {
                corr_s[h] = corr;
                newm_s[h] = newm;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        {
            const float corr = corr_s[lane];
            if (sg == 0) {
                const float tot = qsum_s[0][lane] + qsum_s[1][lane] + qsum_s[2][lane] + qsum_s[3][lane];
                sl_s[lane] = sl_s[lane] * corr + tot;
                sm_s[lane] = newm_s[lane];
            }
            if (c > 0) {
#pragma unroll
                for (int t = 0; t < 8; t++) acc[t] *= corr;
            }
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                if (hk * 16 >= valid_keys) break;
                const uint v0off = voff_s[hk * 16 + 2 * lane];
                const uint v1off = voff_s[hk * 16 + 2 * lane + 1];
#pragma unroll
                for (int gi = 0; gi < 2; gi++) {
                    const int gg = sg * 2 + gi;
                    const int kb0 = hk * 16;
                    const uint byte_off = (uint)(sg * 32 + gi * 16);
                    const uint4 vw0 = *((const __global uint4 *)(vpool + v0off + byte_off));
                    const uint4 vw1 = *((const __global uint4 *)(vpool + v1off + byte_off));
                    int8 b;
                    {
                        const __local float *prow = &pr_s[lane][kb0];
                        const __local float *vrow_ = &vs_s[gg][kb0];
#pragma unroll 2
                        for (int q4 = 0; q4 < 4; q4++) {
                            const float4 p4 = *((const __local float4 *)(prow + q4 * 4));
                            const float4 v4 = *((const __local float4 *)(vrow_ + q4 * 4));
                            const uint lo = pv_pack_h2(p4.s0 * v4.s0, p4.s1 * v4.s1);
                            const uint hi = pv_pack_h2(p4.s2 * v4.s2, p4.s3 * v4.s3);
                            b[q4 * 2 + 0] = (int)lo;
                            b[q4 * 2 + 1] = (int)hi;
                        }
                    }
#define PV_TILE(T, W0, W1) do { \
                        const int ti = gi * 4 + (T); \
                        int8 a; \
                        a.s0 = (int)pv_pack_i2h(pv_nib((W0), 0), pv_nib((W1), 0)); \
                        a.s1 = (int)pv_pack_i2h(pv_nib((W0), 1), pv_nib((W1), 1)); \
                        a.s2 = (int)pv_pack_i2h(pv_nib((W0), 2), pv_nib((W1), 2)); \
                        a.s3 = (int)pv_pack_i2h(pv_nib((W0), 3), pv_nib((W1), 3)); \
                        a.s4 = (int)pv_pack_i2h(pv_nib((W0), 4), pv_nib((W1), 4)); \
                        a.s5 = (int)pv_pack_i2h(pv_nib((W0), 5), pv_nib((W1), 5)); \
                        a.s6 = (int)pv_pack_i2h(pv_nib((W0), 6), pv_nib((W1), 6)); \
                        a.s7 = (int)pv_pack_i2h(pv_nib((W0), 7), pv_nib((W1), 7)); \
                        acc[ti] = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc[ti]); \
                    } while (0)
                    PV_TILE(0, vw0.s0, vw1.s0);
                    PV_TILE(1, vw0.s1, vw1.s1);
                    PV_TILE(2, vw0.s2, vw1.s2);
                    PV_TILE(3, vw0.s3, vw1.s3);
#undef PV_TILE
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
        const int pstride = 2 + head_dim;
        const size_t rows_base = (size_t)row * (size_t)n_head;
        if (tid < 8) {
            const size_t head = (size_t)(h0 + tid);
            __global float *part = partials + (rows_base + head) * (size_t)n_splits * (size_t)pstride
                          + (size_t)sp_s * (size_t)pstride;
            part[0] = sm_s[tid];
            part[1] = sl_s[tid];
        }
        const int l = lane;
        const size_t head = (size_t)(h0 + l);
        __global float *part = partials + (rows_base + head) * (size_t)n_splits * (size_t)pstride
                      + (size_t)sp_s * (size_t)pstride;
#pragma unroll
        for (int ti = 0; ti < 8; ti++) {
            const float8 av = acc[ti];
            const int base = 2 + sg * 64 + ti * 8;
            part[base + 0] = av.s0;
            part[base + 1] = av.s1;
            part[base + 2] = av.s2;
            part[base + 3] = av.s3;
            part[base + 4] = av.s4;
            part[base + 5] = av.s5;
            part[base + 6] = av.s6;
            part[base + 7] = av.s7;
        }
    }
}

typedef struct {
    int n_rows;
    int n_real;
    int tpb;
    int pos[32];
    int n_real_row[32];
    int slot[32];
    int active[32];
} DenseInfo;

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void qsa_i4_dense_dpas(
    __global const float *qbuf,
    __global const uchar *kpool,
    __global const uchar *vpool,
    __global const half *ksc,
    __global const half *vsc,
    __global float *partials,
    __global const int *tables,
    __global const DenseInfo *info,
    int max_blocks,
    int n_head_kv,
    int n_splits,
    int n_real,
    float scale)
{
    __local uint q8_s[8][8][8];
    __local float qsc_s[8][8];
    __local float sc_s[8][36];
    __local float pr_s[8][36];
    __local float vs_s[8][36];
    __local uint voff_s[32];
    __local float qsum_s[4][9];
    __local float sm_s[8];
    __local float sl_s[8];
    __local float corr_s[8];
    __local float newm_s[8];
    __local int meta[8];
    __local ulong pbuf[6];
    __local float meta_f[1];

    const int tid = (int)get_local_id(0);
    const int sg = tid >> 3;
    const int lane = tid & 7;
    const int hpg = 8;
    const int head_dim = HD;
    const int n_head = 8 * n_head_kv;
    const int task = (int)get_group_id(0);
    const int per_token = n_head_kv * n_splits;
    const int rowt = task / per_token;
    const int rem = task % per_token;
    const int kvh = rem / n_splits;
    const int sp_s = rem % n_splits;
    const int rr = rowt / n_real;
    const int tt = rowt - rr * n_real;
    const int h0 = kvh * 8;
    const int tpb_val = info->tpb;
    const int row = rr * tpb_val + tt;
    int rnr = info->n_real_row[rr];
    if (rnr <= 0) rnr = n_real;
    const int valid_task = (rr < info->n_rows && info->active[rr] && tt < rnr);
    const int nkv = valid_task ? (info->pos[rr] + tt + 1) : 0;
    const int chunk = (nkv + n_splits - 1) / n_splits;
    const int t0 = sp_s * chunk;
    const int t1 = min(t0 + chunk, nkv);
    const int my_chunks = t1 > t0 ? (t1 - t0 + 31) / 32 : 0;
    const int slot_i = info->slot[rr];
    const __global int *table = tables + (size_t)slot_i * (size_t)max_blocks;
    if (tid == 0) {
        meta[0] = row;
        meta[1] = h0;
        meta[2] = sp_s;
        meta[3] = kvh;
        meta[4] = t0;
        meta[5] = t1;
        meta[6] = n_splits;
        pbuf[0] = (ulong)partials;
        pbuf[1] = (ulong)table;
        pbuf[2] = (ulong)kpool;
        pbuf[3] = (ulong)ksc;
        pbuf[4] = (ulong)vsc;
        pbuf[5] = (ulong)vpool;
        meta_f[0] = scale;
    }
    if (tid < 8) {
        sm_s[tid] = -INFINITY;
        sl_s[tid] = 0.f;
    }
    if (valid_task) {
        for (int p = tid; p < 64; p += 32) {
            const int g = p & 7;
            const int m = p >> 3;
            const __global float *qrow = qbuf + ((size_t)row * (size_t)n_head + (size_t)(h0 + m)) * 2 * head_dim;
            float v[32];
            float mx = 0.f;
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const float4 x = *((const __global float4 *)(qrow + g * 32 + b * 4));
                v[b * 4 + 0] = x.s0; v[b * 4 + 1] = x.s1;
                v[b * 4 + 2] = x.s2; v[b * 4 + 3] = x.s3;
                mx = fmax(mx, fmax(fmax(fabs(x.s0), fabs(x.s1)), fmax(fabs(x.s2), fabs(x.s3))));
            }
            const float qs = mx > 0.f ? mx / 127.f : 1.f;
            qsc_s[g][m] = qs;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                uint word = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int q = (int)rint(v[k * 4 + j] / qs);
                    q = max(-127, min(127, q));
                    word |= ((uint)(uchar)(char)q) << (j * 8);
                }
                q8_s[g][m][k] = word;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = (float8)(0.f);

    for (int c = 0; c < my_chunks; c++) {
        const int kvh_c = meta[3];
        const int t0_c = meta[4];
        const int t1_c = meta[5];
        const __global int *table = (__global const int *)pbuf[1];
        const __global uchar *kp_c = (__global const uchar *)pbuf[2];
        const __global half *ks_c = (__global const half *)pbuf[3];
        const __global half *vs_c = (__global const half *)pbuf[4];
        const int key_base = t0_c + c * 32;
        const int rem_valid = t1_c - key_base;
        const int valid_keys = min(rem_valid, 32);
        if (sg * 8 < valid_keys) {
            const int kidx = sg * 8 + lane;
            const int key_pos = key_base + kidx;
            const int valid = key_pos < t1_c;
            const __global uchar *krow = kp_c;
            uint voff = 0;
            half8 kh = (half8)(0,0,0,0,0,0,0,0);
            half8 vh = (half8)(0,0,0,0,0,0,0,0);
            if (valid) {
                const int kb = table[key_pos >> 5];
                const int ko = key_pos & 31;
                const size_t unit = (size_t)kb * (size_t)n_head_kv + (size_t)kvh_c;
                const size_t rowi = unit * BS + (size_t)ko;
                krow = kp_c + rowi * 128u;
                voff = (uint)(rowi * 128u);
                kh = *((const __global half8 *)(ks_c + rowi * NQ));
                vh = *((const __global half8 *)(vs_c + rowi * NQ));
            }
            voff_s[kidx] = voff;
            vs_s[0][kidx] = (float)vh.s0; vs_s[1][kidx] = (float)vh.s1;
            vs_s[2][kidx] = (float)vh.s2; vs_s[3][kidx] = (float)vh.s3;
            vs_s[4][kidx] = (float)vh.s4; vs_s[5][kidx] = (float)vh.s5;
            vs_s[6][kidx] = (float)vh.s6; vs_s[7][kidx] = (float)vh.s7;
            float ksf[8];
            ksf[0] = (float)kh.s0; ksf[1] = (float)kh.s1;
            ksf[2] = (float)kh.s2; ksf[3] = (float)kh.s3;
            ksf[4] = (float)kh.s4; ksf[5] = (float)kh.s5;
            ksf[6] = (float)kh.s6; ksf[7] = (float)kh.s7;
            float sc[8];
#pragma unroll
            for (int m = 0; m < 8; m++) sc[m] = 0.f;
#pragma unroll
            for (int g = 0; g < 8; g++) {
                const int8 av = (int8)(q8_s[g][0][lane], q8_s[g][1][lane],
                                       q8_s[g][2][lane], q8_s[g][3][lane],
                                       q8_s[g][4][lane], q8_s[g][5][lane],
                                       q8_s[g][6][lane], q8_s[g][7][lane]);
                int4 bv = (int4)(0, 0, 0, 0);
                if (valid) {
                    const uint4 w = *((const __global uint4 *)(krow + g * 16));
                    bv = (int4)((int)w.s0, (int)w.s1, (int)w.s2, (int)w.s3);
                }
                const int8 cacc = intel_sub_group_i8_i4_matrix_mad_k32(
                        av, bv, (int8)(0, 0, 0, 0, 0, 0, 0, 0));
                sc[0] += (float)cacc.s0 * (qsc_s[g][0] * ksf[g]);
                sc[1] += (float)cacc.s1 * (qsc_s[g][1] * ksf[g]);
                sc[2] += (float)cacc.s2 * (qsc_s[g][2] * ksf[g]);
                sc[3] += (float)cacc.s3 * (qsc_s[g][3] * ksf[g]);
                sc[4] += (float)cacc.s4 * (qsc_s[g][4] * ksf[g]);
                sc[5] += (float)cacc.s5 * (qsc_s[g][5] * ksf[g]);
                sc[6] += (float)cacc.s6 * (qsc_s[g][6] * ksf[g]);
                sc[7] += (float)cacc.s7 * (qsc_s[g][7] * ksf[g]);
            }
#pragma unroll
            for (int m = 0; m < 8; m++) sc_s[m][kidx] = valid ? sc[m] * meta_f[0] : -INFINITY;
        } else {
            const int kidx = sg * 8 + lane;
#pragma unroll
            for (int m = 0; m < 8; m++) sc_s[m][kidx] = -INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Parallel softmax across all four subgroups: each subgroup owns 8 of
        // the 32 keys for every head; every thread scans the full 32-key row
        // (SLM is fast) to get the identical new max/corr without an extra
        // cross-subgroup barrier, then exponentials run 4x wider.
        {
            const int h = lane;
            const int k0 = sg * 8;
            const __local float *srow = &sc_s[h][0];
            float cmax = -INFINITY;
#pragma unroll 2
            for (int b = 0; b < 8; b++) {
                const float4 m = *((const __local float4 *)(srow + b * 4));
                cmax = fmax(cmax, fmax(fmax(m.s0, m.s1), fmax(m.s2, m.s3)));
            }
            const float oldm = sm_s[h];
            const float newm = fmax(oldm, cmax);
            const float corr = exp(fmax(oldm - newm, -100.f));
            const float4 s0 = *((const __local float4 *)(srow + k0));
            const float4 s1 = *((const __local float4 *)(srow + k0 + 4));
            float e0 = exp(fmax(s0.s0 - newm, -100.f));
            float e1 = exp(fmax(s0.s1 - newm, -100.f));
            float e2 = exp(fmax(s0.s2 - newm, -100.f));
            float e3 = exp(fmax(s0.s3 - newm, -100.f));
            float e4 = exp(fmax(s1.s0 - newm, -100.f));
            float e5 = exp(fmax(s1.s1 - newm, -100.f));
            float e6 = exp(fmax(s1.s2 - newm, -100.f));
            float e7 = exp(fmax(s1.s3 - newm, -100.f));
            if (k0 + 0 >= valid_keys) e0 = 0.f;
            if (k0 + 1 >= valid_keys) e1 = 0.f;
            if (k0 + 2 >= valid_keys) e2 = 0.f;
            if (k0 + 3 >= valid_keys) e3 = 0.f;
            if (k0 + 4 >= valid_keys) e4 = 0.f;
            if (k0 + 5 >= valid_keys) e5 = 0.f;
            if (k0 + 6 >= valid_keys) e6 = 0.f;
            if (k0 + 7 >= valid_keys) e7 = 0.f;
            *((__local float4 *)(&pr_s[h][k0 + 0])) = (float4)(e0, e1, e2, e3);
            *((__local float4 *)(&pr_s[h][k0 + 4])) = (float4)(e4, e5, e6, e7);
            const float sumq = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
            qsum_s[sg][h] = sumq;
            if (sg == 0) {
                corr_s[h] = corr;
                newm_s[h] = newm;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        {
            const __global uchar *vp_c = (__global const uchar *)pbuf[5];
            const float corr = corr_s[lane];
            if (sg == 0) {
                const float tot = qsum_s[0][lane] + qsum_s[1][lane] + qsum_s[2][lane] + qsum_s[3][lane];
                sl_s[lane] = sl_s[lane] * corr + tot;
                sm_s[lane] = newm_s[lane];
            }
            if (c > 0) {
#pragma unroll
                for (int t = 0; t < 8; t++) acc[t] *= corr;
            }
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                if (hk * 16 >= valid_keys) break;
                const uint v0off = voff_s[hk * 16 + 2 * lane];
                const uint v1off = voff_s[hk * 16 + 2 * lane + 1];
#pragma unroll
                for (int gi = 0; gi < 2; gi++) {
                    const int gg = sg * 2 + gi;
                    const int kb0 = hk * 16;
                    const uint byte_off = (uint)(sg * 32 + gi * 16);
                    const uint4 vw0 = *((const __global uint4 *)(vp_c + v0off + byte_off));
                    const uint4 vw1 = *((const __global uint4 *)(vp_c + v1off + byte_off));
                    int8 b;
                    {
                        const __local float *prow = &pr_s[lane][kb0];
                        const __local float *vrow_ = &vs_s[gg][kb0];
#pragma unroll
                        for (int q4 = 0; q4 < 4; q4++) {
                            const float4 p4 = *((const __local float4 *)(prow + q4 * 4));
                            const float4 v4 = *((const __local float4 *)(vrow_ + q4 * 4));
                            const uint lo = pv_pack_h2(p4.s0 * v4.s0, p4.s1 * v4.s1);
                            const uint hi = pv_pack_h2(p4.s2 * v4.s2, p4.s3 * v4.s3);
                            b[q4 * 2 + 0] = (int)lo;
                            b[q4 * 2 + 1] = (int)hi;
                        }
                    }
#define PV_TILE(T, W0, W1) do { \
                        const int ti = gi * 4 + (T); \
                        int8 a; \
                        a.s0 = (int)pv_pack_i2h(pv_nib((W0), 0), pv_nib((W1), 0)); \
                        a.s1 = (int)pv_pack_i2h(pv_nib((W0), 1), pv_nib((W1), 1)); \
                        a.s2 = (int)pv_pack_i2h(pv_nib((W0), 2), pv_nib((W1), 2)); \
                        a.s3 = (int)pv_pack_i2h(pv_nib((W0), 3), pv_nib((W1), 3)); \
                        a.s4 = (int)pv_pack_i2h(pv_nib((W0), 4), pv_nib((W1), 4)); \
                        a.s5 = (int)pv_pack_i2h(pv_nib((W0), 5), pv_nib((W1), 5)); \
                        a.s6 = (int)pv_pack_i2h(pv_nib((W0), 6), pv_nib((W1), 6)); \
                        a.s7 = (int)pv_pack_i2h(pv_nib((W0), 7), pv_nib((W1), 7)); \
                        acc[ti] = intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc[ti]); \
                    } while (0)
                    PV_TILE(0, vw0.s0, vw1.s0);
                    PV_TILE(1, vw0.s1, vw1.s1);
                    PV_TILE(2, vw0.s2, vw1.s2);
                    PV_TILE(3, vw0.s3, vw1.s3);
#undef PV_TILE
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int pstride = 2 + head_dim;
        const int row_o = meta[0];
        const int h0_o = meta[1];
        const int sp_o = meta[2];
        const int nsp_o = meta[6];
        __global float *pbase = (__global float *)pbuf[0];
        const size_t rows_base = (size_t)row_o * (size_t)n_head;
        if (tid < 8) {
            const size_t head = (size_t)(h0_o + tid);
            __global float *part = pbase + (rows_base + head) * (size_t)nsp_o * (size_t)pstride
                          + (size_t)sp_o * (size_t)pstride;
            part[0] = sm_s[tid];
            part[1] = sl_s[tid];
        }
        const int l = lane;
        const size_t head = (size_t)(h0_o + l);
        __global float *part = pbase + (rows_base + head) * (size_t)nsp_o * (size_t)pstride
                      + (size_t)sp_o * (size_t)pstride;
#pragma unroll
        for (int ti = 0; ti < 8; ti++) {
            const float8 av = acc[ti];
            const int base = 2 + sg * 64 + ti * 8;
            part[base + 0] = av.s0;
            part[base + 1] = av.s1;
            part[base + 2] = av.s2;
            part[base + 3] = av.s3;
            part[base + 4] = av.s4;
            part[base + 5] = av.s5;
            part[base + 6] = av.s6;
            part[base + 7] = av.s7;
        }
    }
}
