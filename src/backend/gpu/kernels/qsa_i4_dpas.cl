// QSA sparse direct attention for i4 KV on A770: mixed s8 x i4 DPAS
// (`intel_sub_group_i8_i4_matrix_mad_k32`, SG8, M=8 query heads of one KV head,
// N=8 selected keys, K=32 = one per-32-dim scale group) for the K dot tiles,
// with each key's packed V nibbles unpacked once per subgroup (not once per
// query-head pair) and accumulated in registers.
//
// The compiler's `i8_i4` builtin consumes signed i4 nibbles on this stack
// (measured on A770: nibble 0xF multiplies as -1), so the packed two's
// complement KV nibbles are passed directly (no +8 bias / offset correction).
// V stays elementwise: softmax weights are per-(head,key) f32 and V has a
// per-32 scale per key, so folding either into an int/f16 DPAS operand would
// add another quantization step; the remote A/B measured this hybrid at
// 3.15 ms/layer (320 rows, nsp=8) vs 5.67 ms for the HPT2 unpack+simd direct
// kernel, so only the K stage moved to DPAS.  Signatures are fixed to the
// qwen4exp geometry (head_dim 256, block 32, 8 query heads per KV head).
//
// One 32-thread work-group handles one (row, kv_head, split) task: subgroup 0
// runs the K DPAS score tiles, all 32 lanes run softmax/V on the 8-key chunk.
// Per-key softmax is chunked (8 keys) with the same m/l/acc rescale layout the
// combine kernel expects; the only numerical cost vs the classic oracle is the
// 32-dim query int8 quantization shared with the i8 DP4A path.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define HD 256
#define BS 32
#define NQ 8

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
    __local float sc_s[8][8];
    __local float pr_s[8][8];
    __local float sm_s[8];
    __local float sl_s[8];
    __local float corr_s[8];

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
            // step_info prefix: n_rows, n_real, tpb, pos[kMaxB],
            // n_real_row[kMaxB], slot[kMaxB], active[kMaxB] (kMaxB == 32).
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
        my_chunks = t1 > t0 ? (t1 - t0 + 7) / 8 : 0;
    }
    if (tid < 8) {
        sm_s[tid] = -INFINITY;
        sl_s[tid] = 0.f;
        corr_s[tid] = 1.f;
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
            for (int d = 0; d < 32; d++) {
                const float x = qrow[g * 32 + d];
                v[d] = x;
                mx = fmax(mx, fabs(x));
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

    float acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; h++) {
#pragma unroll
        for (int d = 0; d < 8; d++) acc[h][d] = 0.f;
    }

    for (int c = 0; c < my_chunks; c++) {
        if (sg == 0) {
            const int key_pos = t0 + c * 8 + lane;
            const int valid = key_pos < t1;
            const __global uchar *krow = kpool;
            const __global half *ksrow = ksc;
            if (valid) {
                const int sp = sel[(size_t)row * (size_t)row_stride + (size_t)key_pos];
                const int kb = src_table[sp >> 5];
                const int ko = sp & 31;
                const size_t unit = (size_t)kb * (size_t)n_head_kv + (size_t)kvh;
                krow = kpool + ((unit * BS + (size_t)ko)) * 128u;
                ksrow = ksc + ((unit * BS + (size_t)ko)) * NQ;
            } else {
                ksrow = ksc;
            }
            float ksf[8];
#pragma unroll
            for (int g = 0; g < 8; g++) ksf[g] = valid ? (float)ksrow[g] : 0.f;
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
                    const __global uint *bp = (const __global uint *)(krow + g * 16);
                    bv = (int4)((int)bp[0], (int)bp[1], (int)bp[2], (int)bp[3]);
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
            for (int m = 0; m < 8; m++) sc_s[m][lane] = valid ? sc[m] * scale : -INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 8) {
            const int h = tid;
            float cmax = -INFINITY;
#pragma unroll
            for (int k = 0; k < 8; k++) cmax = fmax(cmax, sc_s[h][k]);
            const float oldm = sm_s[h];
            const float newm = fmax(oldm, cmax);
            const float corr = (oldm == -INFINITY) ? 0.f : exp(oldm - newm);
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const float s = sc_s[h][k];
                const float e = (s == -INFINITY) ? 0.f : exp(s - newm);
                pr_s[h][k] = e;
                sum += e;
            }
            sm_s[h] = newm;
            sl_s[h] = sl_s[h] * corr + sum;
            corr_s[h] = corr;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (c > 0) {
#pragma unroll
            for (int h = 0; h < 8; h++) {
                const float corr = corr_s[h];
#pragma unroll
                for (int d = 0; d < 8; d++) acc[h][d] *= corr;
            }
        }
        const int dgrp = tid >> 2;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int key_pos = t0 + c * 8 + k;
            if (key_pos >= t1) break;
            const int sp = sel[(size_t)row * (size_t)row_stride + (size_t)key_pos];
            const int kb = src_table[sp >> 5];
            const int ko = sp & 31;
            const size_t unit = (size_t)kb * (size_t)n_head_kv + (size_t)kvh;
            const __global uchar *vrow = vpool + ((unit * BS + (size_t)ko)) * 128u;
            const float vs = (float)vsc[((unit * BS + (size_t)ko)) * NQ + dgrp];
            const uint word = *((const __global uint *)(vrow + tid * 4));
            float nv[8];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const uint nib = (word >> (n * 4)) & 0xFu;
                nv[n] = (float)((int)(nib ^ 8u) - 8);
            }
#pragma unroll
            for (int h = 0; h < 8; h++) {
                const float pw = pr_s[h][k] * vs;
#pragma unroll
                for (int d = 0; d < 8; d++) acc[h][d] = fma(nv[d], pw, acc[h][d]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
        const int pstride = 2 + head_dim;
        const size_t rows_base = (size_t)row * (size_t)n_head;
#pragma unroll
        for (int h = 0; h < 8; h++) {
            const size_t head = (size_t)(h0 + h);
            __global float *part = partials + (rows_base + head) * (size_t)n_splits * (size_t)pstride
                          + (size_t)sp_s * (size_t)pstride;
            if (tid == 0) {
                part[0] = sm_s[h];
                part[1] = sl_s[h];
            }
#pragma unroll
            for (int d = 0; d < 8; d++) part[2 + tid * 8 + d] = acc[h][d];
        }
    }
}
