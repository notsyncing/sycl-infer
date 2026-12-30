// Dense native grouped-int8 GEMM (Q8_0 native store) for A770 / Xe-HPG.
// Weights are the native Q8_0 representation read as signed int8 [N][K] plus
// the native f16 scale per 32 values [ng][N]; activations are the engine's
// per-32 grouped int8 view [M][K] with f16 scales [M][ng].  No re-quantization
// happens here: the values are the GGUF Q8_0 qs and d verbatim.
//
// Measured A770 (K=2048, N=16384, M=512): ~6.5 T-MAC/s for the Q8 and BF16
// kernels; old oneDNN grouped int8 JIT reaches ~24-28 T-MAC/s.  The remaining
// gap is SG8/256-GRF occupancy and the per-32 f32 scale epilogue (the peak
// diagnostic kernel without the epilogue reaches ~9.8 T-MAC/s).  PF_DENSE_OCL_WG
// tunes the workgroup shape; PF_DENSE_Q8_DNNL=1 keeps the lossless oneDNN
// grouped GEMM over the same native Q8 values/scales as a measured A/B path.
//
// 64 threads = 8 SG8 subgroups; workgroup tile 64 rows x 128 columns staged in
// SLM per 32-value group (padded stride 9 dwords avoids local bank conflicts),
// each subgroup computing a 32x32 MT4/NT4 DPAS tile.  The 8x8x32 int8 DPAS
// accumulates one 32-group then applies the row/column f16 scales in float,
// which is the exact Q8_0 dequant semantics.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef DENSE_WG
#define DENSE_WG 32
#endif

static inline int8 dense_unpack_u4_16(uint4 v) {
    ulong u0 = (ulong)v.x, u1 = (ulong)v.y, u2 = (ulong)v.z, u3 = (ulong)v.w;
    u0 = (u0 | (u0 << 16)) & 0x0000FFFF0000FFFFUL;
    u0 = (u0 | (u0 << 8)) & 0x00FF00FF00FF00FFUL;
    u0 = (u0 | (u0 << 4)) & 0x0F0F0F0F0F0F0F0FUL;
    u1 = (u1 | (u1 << 16)) & 0x0000FFFF0000FFFFUL;
    u1 = (u1 | (u1 << 8)) & 0x00FF00FF00FF00FFUL;
    u1 = (u1 | (u1 << 4)) & 0x0F0F0F0F0F0F0F0FUL;
    u2 = (u2 | (u2 << 16)) & 0x0000FFFF0000FFFFUL;
    u2 = (u2 | (u2 << 8)) & 0x00FF00FF00FF00FFUL;
    u2 = (u2 | (u2 << 4)) & 0x0F0F0F0F0F0F0F0FUL;
    u3 = (u3 | (u3 << 16)) & 0x0000FFFF0000FFFFUL;
    u3 = (u3 | (u3 << 8)) & 0x00FF00FF00FF00FFUL;
    u3 = (u3 | (u3 << 4)) & 0x0F0F0F0F0F0F0F0FUL;
    return (int8)((int)(uint)u0, (int)(uint)(u0 >> 32), (int)(uint)u1, (int)(uint)(u1 >> 32),
                  (int)(uint)u2, (int)(uint)(u2 >> 32), (int)(uint)u3, (int)(uint)(u3 >> 32));
}

static inline void dense_interleave4(uint x, uint *o0, uint *o1) {
    const uint lo = x & 0x0F0F0F0Fu;
    const uint hi = (x >> 4) & 0x0F0F0F0Fu;
    *o0 = (lo & 0xFFu) | ((hi & 0xFFu) << 8) | ((lo & 0xFF00u) << 8) | ((hi & 0xFF00u) << 16);
    *o1 = ((lo >> 16) & 0xFFu) | (((hi >> 16) & 0xFFu) << 8) | (((lo >> 16) & 0xFF00u) << 8) |
          (hi & 0xFF000000u);
}

static inline uint dense_spread4_bits(uint x) {
    x = (x | (x << 14)) & 0x00030003u;
    return (x | (x << 7)) & 0x01010101u;
}

static inline uint dense_himask_nib(uint hw, int j) {
    const uint lo = (hw >> (uint)(2 * j)) & 3u;
    const uint hi = (hw >> (uint)(16 + 2 * j)) & 3u;
    return (lo & 1u) | ((hi & 1u) << 1) | ((lo & 2u) << 1) | ((hi & 2u) << 2);
}

static inline uint dense_k5_himask(uint hw, int j) {
    const uint m0 = ((hw >> (uint)(2 * j)) & 1u) << 4;
    const uint m1 = ((hw >> (uint)(16 + 2 * j)) & 1u) << 12;
    const uint m2 = ((hw >> (uint)(2 * j + 1)) & 1u) << 20;
    const uint m3 = ((hw >> (uint)(16 + 2 * j + 1)) & 1u) << 28;
    return (m0 | m1) | (m2 | m3);
}

static inline uint dense_q3_himask(uint hw, int j) {
    return dense_k5_himask(hw, j) >> 2;
}

static inline uint dense_spread_pairs(uint h) {
    uint x = (h | (h << 12)) & 0x000F000Fu;
    return (x | (x << 6)) & 0x03030303u;
}

static inline uint dense_spread_pairs8(uint h) {
    return dense_spread_pairs(h) << 4;
}

static inline uint dense_sub32_bytes(uint u) {
    return (u + 0x60606060u) ^ 0x80808080u;
}

__constant ushort kDenseCb4Lut16[256] = {
0x8181, 0x8198, 0x81ad, 0x81bf, 0x81cf, 0x81dd, 0x81ea, 0x81f6, 0x8101, 0x810d, 0x8119, 0x8126, 0x8135, 0x8145, 0x8159, 0x8171, 0x9881, 0x9898, 0x98ad, 0x98bf, 0x98cf, 0x98dd, 0x98ea, 0x98f6, 0x9801, 0x980d, 0x9819, 0x9826, 0x9835, 0x9845, 0x9859, 0x9871, 0xad81, 0xad98, 0xadad, 0xadbf, 0xadcf, 0xaddd, 0xadea, 0xadf6, 0xad01, 0xad0d, 0xad19, 0xad26, 0xad35, 0xad45, 0xad59, 0xad71, 0xbf81, 0xbf98, 0xbfad, 0xbfbf, 0xbfcf, 0xbfdd, 0xbfea, 0xbff6, 0xbf01, 0xbf0d, 0xbf19, 0xbf26, 0xbf35, 0xbf45, 0xbf59, 0xbf71, 0xcf81, 0xcf98, 0xcfad, 0xcfbf, 0xcfcf, 0xcfdd, 0xcfea, 0xcff6, 0xcf01, 0xcf0d, 0xcf19, 0xcf26, 0xcf35, 0xcf45, 0xcf59, 0xcf71, 0xdd81, 0xdd98, 0xddad, 0xddbf, 0xddcf, 0xdddd, 0xddea, 0xddf6, 0xdd01, 0xdd0d, 0xdd19, 0xdd26, 0xdd35, 0xdd45, 0xdd59, 0xdd71, 0xea81, 0xea98, 0xeaad, 0xeabf, 0xeacf, 0xeadd, 0xeaea, 0xeaf6, 0xea01, 0xea0d, 0xea19, 0xea26, 0xea35, 0xea45, 0xea59, 0xea71, 0xf681, 0xf698, 0xf6ad, 0xf6bf, 0xf6cf, 0xf6dd, 0xf6ea, 0xf6f6, 0xf601, 0xf60d, 0xf619, 0xf626, 0xf635, 0xf645, 0xf659, 0xf671, 0x0181, 0x0198, 0x01ad, 0x01bf, 0x01cf, 0x01dd, 0x01ea, 0x01f6, 0x0101, 0x010d, 0x0119, 0x0126, 0x0135, 0x0145, 0x0159, 0x0171, 0x0d81, 0x0d98, 0x0dad, 0x0dbf, 0x0dcf, 0x0ddd, 0x0dea, 0x0df6, 0x0d01, 0x0d0d, 0x0d19, 0x0d26, 0x0d35, 0x0d45, 0x0d59, 0x0d71, 0x1981, 0x1998, 0x19ad, 0x19bf, 0x19cf, 0x19dd, 0x19ea, 0x19f6, 0x1901, 0x190d, 0x1919, 0x1926, 0x1935, 0x1945, 0x1959, 0x1971, 0x2681, 0x2698, 0x26ad, 0x26bf, 0x26cf, 0x26dd, 0x26ea, 0x26f6, 0x2601, 0x260d, 0x2619, 0x2626, 0x2635, 0x2645, 0x2659, 0x2671, 0x3581, 0x3598, 0x35ad, 0x35bf, 0x35cf, 0x35dd, 0x35ea, 0x35f6, 0x3501, 0x350d, 0x3519, 0x3526, 0x3535, 0x3545, 0x3559, 0x3571, 0x4581, 0x4598, 0x45ad, 0x45bf, 0x45cf, 0x45dd, 0x45ea, 0x45f6, 0x4501, 0x450d, 0x4519, 0x4526, 0x4535, 0x4545, 0x4559, 0x4571, 0x5981, 0x5998, 0x59ad, 0x59bf, 0x59cf, 0x59dd, 0x59ea, 0x59f6, 0x5901, 0x590d, 0x5919, 0x5926, 0x5935, 0x5945, 0x5959, 0x5971, 0x7181, 0x7198, 0x71ad, 0x71bf, 0x71cf, 0x71dd, 0x71ea, 0x71f6, 0x7101, 0x710d, 0x7119, 0x7126, 0x7135, 0x7145, 0x7159, 0x7171
};
__constant uint kDenseMask4[16] = {
0x00000000, 0x000000ff, 0x0000ff00, 0x0000ffff, 0x00ff0000, 0x00ff00ff, 0x00ffff00, 0x00ffffff, 0xff000000, 0xff0000ff, 0xff00ff00, 0xff00ffff, 0xffff0000, 0xffff00ff, 0xffffff00, 0xffffffff
};

#define DENSE_STORE_TILE(MT, NT, ACC)                                                              \
    do {                                                                                           \
        _Pragma("unroll") for (int i_ = 0; i_ < (MT); i_++) {                                      \
            const int row0_ = m0 + i_ * 8;                                                        \
            _Pragma("unroll") for (int j_ = 0; j_ < (NT); j_++) {                                  \
                const int n_ = n0 + j_ * 8 + l;                                                   \
                if (n_ >= N) continue;                                                            \
                const float8 a_ = (ACC)[i_][j_];                                                  \
                DENSE_STORE_ROW_(0, a_.s0);                                                       \
                DENSE_STORE_ROW_(1, a_.s1);                                                       \
                DENSE_STORE_ROW_(2, a_.s2);                                                       \
                DENSE_STORE_ROW_(3, a_.s3);                                                       \
                DENSE_STORE_ROW_(4, a_.s4);                                                       \
                DENSE_STORE_ROW_(5, a_.s5);                                                       \
                DENSE_STORE_ROW_(6, a_.s6);                                                       \
                DENSE_STORE_ROW_(7, a_.s7);                                                       \
            }                                                                                     \
        }                                                                                         \
    } while (0)

#define DENSE_STORE_ROW_(S, FV)                                                                    \
    do {                                                                                           \
        const int row__ = row0_ + (S);                                                             \
        if (row__ < M) {                                                                           \
            float v__ = alpha * (FV);                                                              \
            const long o__ = (long)row__ * (long)out_stride + n_;                                  \
            if (has_res) v__ += RES[o__];                                                          \
            C[o__] = v__;                                                                          \
        }                                                                                          \
    } while (0)


#ifndef DENSE_COMPACT
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_i8_gemm(
    const __global char* W,        // [N][K] int8 (native Q8_0 qs)
    const __global half* SC,       // [ng][N] f16 (native Q8_0 d)
    const __global char* XQ,       // [M][K] int8 grouped activation
    const __global half* ASA,      // [M][ng] f16 activation scales
    __global float* C,             // [M][out_stride] f32
    const __global float* RES,     // [M][out_stride] or null
    int out_stride, int M, int K, int N, int ng, int nbn, float alpha, int has_res) {
    // Padded SLM: A is [8 row-groups][8 kblocks][9 dwords] (row 8 padded),
    // B is [128 columns][9 dwords].  Each lane loads 8 dwords at stride 9 ->
    // conflict-free banks.
    __local uint sA[8 * 8 * 9];
    __local uint sB[128 * 9];
    const int wg = (int)get_local_size(0);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int nsub = (int)get_num_sub_groups();
    const int nsn = nsub >> 1;      // N subgroups per workgroup (2 M groups)
    const int tileN = nsn * 32;
    const int l = (int)get_sub_group_local_id();
    const int gid = (int)get_group_id(0);
    const int bm = gid / nbn;
    const int bn = gid - bm * nbn;
    const int mrow0 = bm * 64;
    const int ncol0 = bn * tileN;
    const int sm = sg / nsn;        // 0..1 -> 32-row block
    const int sn = sg - sm * nsn;   // 0..nsn-1 -> 32-col block
    const int mbase = sm * 32;
    const int nbase = sn * 32;

    float8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = (float8)0.0f;

    for (int g = 0; g < ng; g++) {
        // Stage A: one thread per row of the 64-row tile, transposed into the
        // DPAS layout lane=4-kblock, 8 rows per 8-row group.
        for (int rl = tid; rl < 64; rl += wg) {
            const int row = mrow0 + rl;
            uint w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
            if (row < M) {
                const __global uint4* xp = (const __global uint4*)(XQ + (long)row * (long)K + (long)g * 32);
                const uint4 a0 = *xp;
                const uint4 a1 = *(xp + 1);
                w0 = a0.x; w1 = a0.y; w2 = a0.z; w3 = a0.w;
                w4 = a1.x; w5 = a1.y; w6 = a1.z; w7 = a1.w;
            }
            const int grp = rl >> 3, rr = rl & 7;
            const int base = grp * 72 + rr;
            sA[base + 9 * 0] = w0;
            sA[base + 9 * 1] = w1;
            sA[base + 9 * 2] = w2;
            sA[base + 9 * 3] = w3;
            sA[base + 9 * 4] = w4;
            sA[base + 9 * 5] = w5;
            sA[base + 9 * 6] = w6;
            sA[base + 9 * 7] = w7;
        }
        // Stage B: 64 threads load two columns each.
        for (int cc = tid; cc < tileN; cc += wg) {
            const int col = ncol0 + cc;
            uint w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
            if (col < N) {
                const __global uint4* wp = (const __global uint4*)(W + (long)col * (long)K + (long)g * 32);
                const uint4 b0 = *wp;
                const uint4 b1 = *(wp + 1);
                w0 = b0.x; w1 = b0.y; w2 = b0.z; w3 = b0.w;
                w4 = b1.x; w5 = b1.y; w6 = b1.z; w7 = b1.w;
            }
            __local uint* dst = sB + cc * 9;
            dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
            dst[4] = w4; dst[5] = w5; dst[6] = w6; dst[7] = w7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int8 bv[4];
        float stv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int cl = nbase + j * 8 + l;
            const __local uint* bp = sB + cl * 9;
            bv[j] = (int8)(bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6], bp[7]);
            const int n = ncol0 + cl;
            stv[j] = (n < N) ? (float)SC[(long)g * (long)N + n] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int ag = sm * 4 + i;
            const __local uint* ap = sA + ag * 72 + l * 9;
            const int8 av = (int8)(ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7]);
            const int row0 = mrow0 + mbase + i * 8;
            float8 asav = (float8)0.0f;
            if (row0 < M) {
                asav.s0 = (float)ASA[(long)(row0 + 0) * ng + g];
                asav.s1 = (row0 + 1 < M) ? (float)ASA[(long)(row0 + 1) * ng + g] : 0.0f;
                asav.s2 = (row0 + 2 < M) ? (float)ASA[(long)(row0 + 2) * ng + g] : 0.0f;
                asav.s3 = (row0 + 3 < M) ? (float)ASA[(long)(row0 + 3) * ng + g] : 0.0f;
                asav.s4 = (row0 + 4 < M) ? (float)ASA[(long)(row0 + 4) * ng + g] : 0.0f;
                asav.s5 = (row0 + 5 < M) ? (float)ASA[(long)(row0 + 5) * ng + g] : 0.0f;
                asav.s6 = (row0 + 6 < M) ? (float)ASA[(long)(row0 + 6) * ng + g] : 0.0f;
                asav.s7 = (row0 + 7 < M) ? (float)ASA[(long)(row0 + 7) * ng + g] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], (int8)0);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                const float8 t = asav * stv[j];
                acc[i][j] = mad(t, f, acc[i][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int cl = nbase + j * 8 + l;
            const int n = ncol0 + cl;
            if (n >= N) continue;
            const int row0 = mrow0 + mbase + i * 8;
            const float8 a8 = acc[i][j];
            const long base = (long)n * (long)out_stride;
            (void)base;
#define STORE_ROW(MR_, FV_)                                                          \
            do {                                                                         \
                const int row_ = row0 + (MR_);                                           \
                if (row_ < M) {                                                          \
                    float v_ = alpha * (FV_);                                            \
                    const long o_ = (long)row_ * (long)out_stride + n;                   \
                    if (has_res) v_ += RES[o_];                                          \
                    C[o_] = v_;                                                          \
                }                                                                        \
            } while (0)
            STORE_ROW(0, a8.s0); STORE_ROW(1, a8.s1); STORE_ROW(2, a8.s2); STORE_ROW(3, a8.s3);
            STORE_ROW(4, a8.s4); STORE_ROW(5, a8.s5); STORE_ROW(6, a8.s6); STORE_ROW(7, a8.s7);
#undef STORE_ROW
        }
    }
}

// Diagnostic only (PF_DENSE_OCL_PEAK=1): same loads/DPAS but accumulates int8
// across all groups with no per-group float scale, to separate DPAS issue from
// epilogue cost.  Output is not numerically meaningful (only for timing).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_i8_peak(
    const __global char* W, const __global half* SC,
    const __global char* XQ, const __global half* ASA,
    __global float* C, const __global float* RES,
    int out_stride, int M, int K, int N, int ng, int nbn, float alpha, int has_res) {
    __local uint sA[8 * 8 * 9];
    __local uint sB[128 * 9];
    const int wg = (int)get_local_size(0);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int nsub = (int)get_num_sub_groups();
    const int nsn = nsub >> 1;
    const int tileN = nsn * 32;
    const int l = (int)get_sub_group_local_id();
    const int gid = (int)get_group_id(0);
    const int bm = gid / nbn;
    const int bn = gid - bm * nbn;
    const int mrow0 = bm * 64, ncol0 = bn * tileN;
    const int sm = sg / nsn, sn = sg - sm * nsn;
    const int mbase = sm * 32, nbase = sn * 32;
    int8 cacc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) cacc[i][j] = (int8)0;
    for (int g = 0; g < ng; g++) {
        for (int rl = tid; rl < 64; rl += wg) {
            const int row = mrow0 + rl;
            uint w0=0,w1=0,w2=0,w3=0,w4=0,w5=0,w6=0,w7=0;
            if (row < M) {
                const __global uint4* xp = (const __global uint4*)(XQ + (long)row*K + (long)g*32);
                uint4 a0=*xp, a1=*(xp+1);
                w0=a0.x;w1=a0.y;w2=a0.z;w3=a0.w;w4=a1.x;w5=a1.y;w6=a1.z;w7=a1.w;
            }
            const int grp=rl>>3, rr=rl&7, base=grp*72+rr;
            sA[base+9*0]=w0;sA[base+9*1]=w1;sA[base+9*2]=w2;sA[base+9*3]=w3;
            sA[base+9*4]=w4;sA[base+9*5]=w5;sA[base+9*6]=w6;sA[base+9*7]=w7;
        }
        for (int cc = tid; cc < tileN; cc += wg) {
            const int col = ncol0 + cc;
            uint w0=0,w1=0,w2=0,w3=0,w4=0,w5=0,w6=0,w7=0;
            if (col < N) {
                const __global uint4* wp = (const __global uint4*)(W + (long)col*K + (long)g*32);
                uint4 b0=*wp, b1=*(wp+1);
                w0=b0.x;w1=b0.y;w2=b0.z;w3=b0.w;w4=b1.x;w5=b1.y;w6=b1.z;w7=b1.w;
            }
            __local uint* dst = sB + cc*9;
            dst[0]=w0;dst[1]=w1;dst[2]=w2;dst[3]=w3;dst[4]=w4;dst[5]=w5;dst[6]=w6;dst[7]=w7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int8 bv[4];
#pragma unroll
        for (int j=0;j<4;j++) {
            const __local uint* bp = sB + (nbase + j*8 + l)*9;
            bv[j] = (int8)(bp[0],bp[1],bp[2],bp[3],bp[4],bp[5],bp[6],bp[7]);
        }
#pragma unroll
        for (int i=0;i<4;i++) {
            const __local uint* ap = sA + (sm*4+i)*72 + l*9;
            const int8 av = (int8)(ap[0],ap[1],ap[2],ap[3],ap[4],ap[5],ap[6],ap[7]);
#pragma unroll
            for (int j=0;j<4;j++)
                cacc[i][j] = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], cacc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (int i=0;i<4;i++)
#pragma unroll
        for (int j=0;j<4;j++) {
            const int n = ncol0 + nbase + j*8 + l;
            if (n >= N) continue;
            const int row0 = mrow0 + mbase + i*8;
            const int8 a8 = cacc[i][j];
            for (int m=0;m<8;m++) { const int row=row0+m; if(row<M) C[(long)row*out_stride+n]=(float)((int*)&a8)[m]; }
        }
}

// Native BF16 dense GEMM: raw BF16 weights [N][K], f32 activations rounded
// RTNE to BF16 (the XMX operand type), f32 accumulation.
static inline uint bf16_round(float v) {
    uint b = as_uint(v);
    return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_bf16_gemm(
    const __global char* W,        // [N][K] raw bf16 (K elements = 2*K bytes)
    const __global float* X,       // [M][x_stride] f32
    __global float* C,             // [M][out_stride] f32
    const __global float* RES,
    int x_stride, int out_stride, int M, int K, int N, int ng, int nbn, float alpha, int has_res) {
    __local uint sA[8 * 8 * 9];
    __local uint sB[128 * 9];
    const int wg = (int)get_local_size(0);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int nsub = (int)get_num_sub_groups();
    const int nsn = nsub >> 1;
    const int tileN = nsn * 32;
    const int l = (int)get_sub_group_local_id();
    const int gid = (int)get_group_id(0);
    const int bm = gid / nbn;
    const int bn = gid - bm * nbn;
    const int mrow0 = bm * 64, ncol0 = bn * tileN;
    const int sm = sg / nsn, sn = sg - sm * nsn;
    const int mbase = sm * 32, nbase = sn * 32;
    float8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = (float8)0.0f;
    for (int g = 0; g < ng; g++) {
        for (int rl = tid; rl < 64; rl += wg) {
            const int row = mrow0 + rl;
            uint w[8];
#pragma unroll
            for (int q = 0; q < 8; q++) w[q] = 0;
            if (row < M) {
                const __global float* xr = X + (long)row * x_stride + (long)g * 16;
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const uint lo = bf16_round(xr[2 * q]);
                    const uint hi = bf16_round(xr[2 * q + 1]);
                    w[q] = lo | (hi << 16);
                }
            }
            const int grp = rl >> 3, rr = rl & 7, base = grp * 72 + rr;
#pragma unroll
            for (int q = 0; q < 8; q++) sA[base + 9 * q] = w[q];
        }
        for (int cc = tid; cc < tileN; cc += wg) {
            const int col = ncol0 + cc;
            uint w[8];
#pragma unroll
            for (int q = 0; q < 8; q++) w[q] = 0;
            if (col < N) {
                const __global uint4* wp =
                    (const __global uint4*)(W + (long)col * (long)K * 2 + (long)g * 32);
                const uint4 b0 = *wp;
                const uint4 b1 = *(wp + 1);
                w[0] = b0.x; w[1] = b0.y; w[2] = b0.z; w[3] = b0.w;
                w[4] = b1.x; w[5] = b1.y; w[6] = b1.z; w[7] = b1.w;
            }
            __local uint* dst = sB + cc * 9;
#pragma unroll
            for (int q = 0; q < 8; q++) dst[q] = w[q];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int8 bv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const __local uint* bp = sB + (nbase + j * 8 + l) * 9;
            bv[j] = (int8)(bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6], bp[7]);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const __local uint* ap = sA + (sm * 4 + i) * 72 + l * 9;
            const int8 av = (int8)(ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6], ap[7]);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[i][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(av, bv[j], acc[i][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n = ncol0 + nbase + j * 8 + l;
            if (n >= N) continue;
            const int row0 = mrow0 + mbase + i * 8;
            const float8 a8 = acc[i][j];
#define STORE_ROW_BF(MR_, FV_)                                                       \
            do {                                                                         \
                const int row_ = row0 + (MR_);                                           \
                if (row_ < M) {                                                          \
                    float v_ = alpha * (FV_);                                            \
                    const long o_ = (long)row_ * (long)out_stride + n;                   \
                    if (has_res) v_ += RES[o_];                                          \
                    C[o_] = v_;                                                          \
                }                                                                        \
            } while (0)
            STORE_ROW_BF(0, a8.s0); STORE_ROW_BF(1, a8.s1); STORE_ROW_BF(2, a8.s2); STORE_ROW_BF(3, a8.s3);
            STORE_ROW_BF(4, a8.s4); STORE_ROW_BF(5, a8.s5); STORE_ROW_BF(6, a8.s6); STORE_ROW_BF(7, a8.s7);
#undef STORE_ROW_BF
        }
    }
}

// ---------------------------------------------------------------------------
// Fast direct-global grouped-int8 DPAS GEMM over a packed activation plane.
// The weight store IS the native Q8_0 layout ([N][K] signed int8 rows plus
// per-32-group f16 scales [ng][N]); nothing is re-quantized or copied.  The
// activation xq [M][K] is repacked to the DPAS A layout AP[k4][Mpad][4]
// (`k4 = k/4`, 32-byte aligned per row block) and its per-group scales are
// transposed to f32 ASAT[ng][Mpad]; AXT[ng][Mpad] = asa * xs carries the group
// sums for offset-bearing 4/5-bit formats.
//
// The prior SLM-tiled kernel was limited by its 64x64 tile and scalarised SLM
// loads (~6 T-MAC/s).  This form reads B directly from the row-major weight
// plane with one 32-byte load per column per group (the layout the DPAS B
// operand wants), packs A once per call, and uses MT/NT register tiling with a
// 256-GRF build.  Task order puts M tiles adjacent to the same N tile so the
// weight block is shared through L2 by concurrently-resident sub-groups.
// ---------------------------------------------------------------------------
#ifndef DENSE_MT
#define DENSE_MT 4
#endif
#ifndef DENSE_NT
#define DENSE_NT 4
#endif

__kernel void dense_pack_ap_i8(
    const __global char * XQ, const __global half * ASA, const __global float * XS,
    __global char * AP, __global float * ASAT, __global float * AXT,
    int M, int Mpad, int K, int ng, int has_xs) {
    const long ap_dwords = (long)(K / 4) * (long)Mpad;
    const long sc_entries = (long)ng * (long)Mpad;
    const long idx = (long)get_global_id(0);
    if (idx < ap_dwords) {
        const int k4 = (int)(idx / Mpad);
        const int m = (int)(idx - (long)k4 * Mpad);
        uint v = 0;
        if (m < M) {
            const __global char * p = XQ + (long)m * (long)K + (long)k4 * 4;
            v = *((const __global uint *)p);
        }
        *((__global uint *)(AP + idx * 4)) = v;
    } else if (idx < ap_dwords + sc_entries) {
        const long sidx = idx - ap_dwords;
        const int g = (int)(sidx / Mpad);
        const int m = (int)(sidx - (long)g * Mpad);
        float av = 0.f, xv = 0.f;
        if (m < M) {
            av = (float)ASA[(long)m * (long)ng + g];
            if (has_xs) xv = XS[(long)m * (long)ng + g];
        }
        ASAT[(long)g * Mpad + m] = av;
        AXT[(long)g * Mpad + m] = av * xv;
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_s8_gemm_ap(
    const __global char * AP, const __global float * ASAT,
    const __global char * W, const __global half * SC,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx,
    float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int sgid = (int)get_sub_group_id();
    const int nsub = (int)get_num_sub_groups();
    const int task = (int)get_group_id(0) * nsub + sgid;
    if (task >= my * nx) return;
    const int nxi = task / my;
    const int myi = task - nxi * my;
    const int m0 = myi * (DENSE_MT * 8);
    const int n0 = nxi * (DENSE_NT * 8);
    const int8 zero8 = (int8)0;
    float8 acc[DENSE_MT][DENSE_NT];
#pragma unroll
    for (int i = 0; i < DENSE_MT; i++)
#pragma unroll
        for (int j = 0; j < DENSE_NT; j++) acc[i][j] = (float8)0.0f;

    for (int g = 0; g < ng; g++) {
        int8 bv[DENSE_NT];
        float wsf[DENSE_NT];
#pragma unroll
        for (int j = 0; j < DENSE_NT; j++) {
            const int n = n0 + j * 8 + l;
            const int nl = (n < N) ? n : (N - 1);
            bv[j] = *((const __global int8 *)(W + (long)nl * (long)K + (long)g * 32));
            wsf[j] = (n < N) ? (float)SC[(long)g * (long)N + n] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < DENSE_MT; i++) {
            if (m0 + i * 8 >= M) continue;
            const int mr = m0 + i * 8;
            const int8 av = *((const __global int8 *)(AP + ((long)(g * 8 + l) * (long)Mpad + mr) * 4));
            const float8 asa8 = vload8(0, ASAT + (long)g * Mpad + mr);
#pragma unroll
            for (int j = 0; j < DENSE_NT; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * wsf[j], acc[i][j]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < DENSE_MT; i++) {
        const int row0 = m0 + i * 8;
#pragma unroll
        for (int j = 0; j < DENSE_NT; j++) {
            const int n = n0 + j * 8 + l;
            if (n >= N) continue;
            const float8 a = acc[i][j];
#define DENSE_S8_STORE(S, FV)                                                              \
            do {                                                                           \
                const int row_ = row0 + (S);                                               \
                if (row_ < M) {                                                            \
                    float v_ = alpha * (FV);                                               \
                    const long o_ = (long)row_ * (long)out_stride + n;                     \
                    if (has_res) v_ += RES[o_];                                            \
                    C[o_] = v_;                                                            \
                }                                                                          \
            } while (0)
            DENSE_S8_STORE(0, a.s0); DENSE_S8_STORE(1, a.s1); DENSE_S8_STORE(2, a.s2); DENSE_S8_STORE(3, a.s3);
            DENSE_S8_STORE(4, a.s4); DENSE_S8_STORE(5, a.s5); DENSE_S8_STORE(6, a.s6); DENSE_S8_STORE(7, a.s7);
#undef DENSE_S8_STORE
        }
    }
}

// ---------------------------------------------------------------------------
// Native-width 4/5-bit and codebook dense DPAS kernels over the same packed
// activation planes (AP int8 + ASAT f32 = asa, AXT f32 = asa*xs).  Each lane
// decodes its own weight column/group from the native value planes in
// registers, so no dense int8 expansion copy is ever built; the DPAS B operand
// is consumed as signed int8 (values fit by construction).  MT/NT are 8/2: a
// B column block decoded once feeds 64 activation rows, halving the decode and
// weight-stream cost per MAC against a 4/4 tile while keeping the same 128
// accumulator registers.
// ---------------------------------------------------------------------------
#ifndef U4_MT
#define U4_MT 8
#endif
#ifndef U4_NT
#define U4_NT 2
#endif
#ifndef K5_MT
#define K5_MT 8
#endif
#ifndef K5_NT
#define K5_NT 2
#endif
#ifndef CB4_MT
#define CB4_MT 8
#endif
#ifndef CB4_NT
#define CB4_NT 2
#endif
#ifndef Q6_MT
#define Q6_MT 8
#endif
#ifndef Q6_NT
#define Q6_NT 2
#endif
#ifndef Q3_MT
#define Q3_MT 8
#endif
#ifndef Q3_NT
#define Q3_NT 2
#endif
#ifndef IQ3S_MT
#define IQ3S_MT 8
#endif
#ifndef IQ3S_NT
#define IQ3S_NT 2
#endif

// 16 packed u4 bytes -> 32 signed-int8 bytes (8 dwords) in element order; the
// packed bytes hold even element in the low nibble and odd in the high nibble.
// ---- Q4_K / Q4_0 / Q4_1 native u4 store (vals + f16 step + f16 off) --------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_u4_gemm_ap(
    const __global char * AP, const __global float * ASAT, const __global float * AXT,
    const __global uchar * W, const __global half * SC, const __global half * OFF,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (U4_MT * 8), n0 = nxi * (U4_NT * 8);
    const int8 zero8 = (int8)0;
    const int kh = K / 2;
    float8 acc[U4_MT][U4_NT];
#pragma unroll
    for (int i = 0; i < U4_MT; i++)
#pragma unroll
        for (int j = 0; j < U4_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0, * ax0 = AXT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * wj[U4_NT];
    const __global half * scj[U4_NT], * ofj[U4_NT];
#pragma unroll
    for (int j = 0; j < U4_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        wj[j] = W + (long)ns * (long)kh;
        scj[j] = SC + ns;
        ofj[j] = OFF + ns;
    }
    for (int g = 0; g < ng; g++) {
        int8 bv[U4_NT];
        float stv[U4_NT], ofv[U4_NT];
#pragma unroll
        for (int j = 0; j < U4_NT; j++) {
            const uint4 raw = *((const __global uint4 *)(wj[j] + (long)g * 16));
            bv[j] = dense_unpack_u4_16(raw);
            stv[j] = (float)scj[j][(long)g * (long)N];
            ofv[j] = (float)ofj[j][(long)g * (long)N];
        }
#pragma unroll
        for (int i = 0; i < U4_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
            const float8 ax8 = vload8(0, ax0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < U4_NT; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
                acc[i][j] = mad(ax8, ofv[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
        ax0 += as_step;
    }
    DENSE_STORE_TILE(U4_MT, U4_NT, acc);
}

// ---- Dedicated mixed s8 x i4 DPAS Q4_K/u4 variant -------------------------
// OpenCL on this A770 exposes only intel_sub_group_i8_i4_matrix_mad_k32 (K=32,
// signed i4 nibbles) and intel_sub_group_i8_i8_matrix_mad_k32; there is no
// pure i4/u4 OpenCL builtin (the pure u4 x u4 K=64 form exists only through
// SYCL ESIMD).  To consume the native u4 nibbles directly without an unpack,
// flip each nibble's top bit (XOR 0x88 per byte): the signed value becomes
// s = q - 8, so step*q + off = step*s + (8*step + off), and the extra
// (asa*xs)*(8*step+off) term is folded into the existing offset epilogue.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_u4_i4_gemm_ap(
    const __global char * AP, const __global float * ASAT, const __global float * AXT,
    const __global uchar * W, const __global half * SC, const __global half * OFF,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (U4_MT * 8), n0 = nxi * (U4_NT * 8);
    const int8 zero8 = (int8)0;
    const int kh = K / 2;
    float8 acc[U4_MT][U4_NT];
#pragma unroll
    for (int i = 0; i < U4_MT; i++)
#pragma unroll
        for (int j = 0; j < U4_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0, * ax0 = AXT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * wj[U4_NT];
    const __global half * scj[U4_NT], * ofj[U4_NT];
#pragma unroll
    for (int j = 0; j < U4_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        wj[j] = W + (long)ns * (long)kh;
        scj[j] = SC + ns;
        ofj[j] = OFF + ns;
    }
    for (int g = 0; g < ng; g++) {
        int4 bv[U4_NT];
        float stv[U4_NT], ofv[U4_NT];
#pragma unroll
        for (int j = 0; j < U4_NT; j++) {
            const uint4 raw = *((const __global uint4 *)(wj[j] + (long)g * 16));
            bv[j] = (int4)((int)(raw.x ^ 0x88888888u), (int)(raw.y ^ 0x88888888u),
                           (int)(raw.z ^ 0x88888888u), (int)(raw.w ^ 0x88888888u));
            stv[j] = (float)scj[j][(long)g * (long)N];
            ofv[j] = (float)ofj[j][(long)g * (long)N] + 8.0f * stv[j];
        }
#pragma unroll
        for (int i = 0; i < U4_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
            const float8 ax8 = vload8(0, ax0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < U4_NT; j++) {
                const int8 r = intel_sub_group_i8_i4_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
                acc[i][j] = mad(ax8, ofv[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
        ax0 += as_step;
    }
    DENSE_STORE_TILE(U4_MT, U4_NT, acc);
}

// ---- Q5_K / Q5_0 / Q5_1 native k5 store (u4 vals + hi bit plane + step/off) -
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_k5_gemm_ap(
    const __global char * AP, const __global float * ASAT, const __global float * AXT,
    const __global uchar * W, const __global uchar * HI,
    const __global half * SC, const __global half * OFF,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (K5_MT * 8), n0 = nxi * (K5_NT * 8);
    const int8 zero8 = (int8)0;
    const int kh = K / 2, kh8 = K / 8;
    float8 acc[K5_MT][K5_NT];
#pragma unroll
    for (int i = 0; i < K5_MT; i++)
#pragma unroll
        for (int j = 0; j < K5_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0, * ax0 = AXT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * wj[K5_NT], * hij[K5_NT];
    const __global half * scj[K5_NT], * ofj[K5_NT];
#pragma unroll
    for (int j = 0; j < K5_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        wj[j] = W + (long)ns * (long)kh;
        hij[j] = HI + (long)ns * (long)kh8;
        scj[j] = SC + ns;
        ofj[j] = OFF + ns;
    }
    for (int g = 0; g < ng; g++) {
        int8 bv[K5_NT];
        float stv[K5_NT], ofv[K5_NT];
#pragma unroll
        for (int j = 0; j < K5_NT; j++) {
            const uint4 raw = *((const __global uint4 *)(wj[j] + (long)g * 16));
            const uint hw = *((const __global uint *)(hij[j] + (long)g * 4));
            uint d[8];
            dense_interleave4(raw.x, &d[0], &d[1]);
            dense_interleave4(raw.y, &d[2], &d[3]);
            dense_interleave4(raw.z, &d[4], &d[5]);
            dense_interleave4(raw.w, &d[6], &d[7]);
#pragma unroll
            for (int q = 0; q < 8; q++) d[q] |= dense_k5_himask(hw, q);
            bv[j] = (int8)((int)d[0], (int)d[1], (int)d[2], (int)d[3],
                           (int)d[4], (int)d[5], (int)d[6], (int)d[7]);
            stv[j] = (float)scj[j][(long)g * (long)N];
            ofv[j] = (float)ofj[j][(long)g * (long)N];
        }
#pragma unroll
        for (int i = 0; i < K5_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
            const float8 ax8 = vload8(0, ax0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < K5_NT; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
                acc[i][j] = mad(ax8, ofv[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
        ax0 += as_step;
    }
    DENSE_STORE_TILE(K5_MT, K5_NT, acc);
}

#endif

#ifndef DENSE_WIDE
#ifndef K5S_MT
#define K5S_MT 4
#endif
#ifndef K5S_NT
#define K5S_NT 2
#endif

static inline void dense_ld_local_i8K(const __local uint * p, int8 * out) {
    const __local uint4 * v = (const __local uint4 *)p;
    const uint4 a0 = v[0], a1 = v[1];
    *out = (int8)((int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w,
                  (int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w);
}

// Q5 native store, workgroup-shared decoded B: NSUB subgroups handle different
// M tiles for the same N tile; all workgroup threads cooperatively decode the
// B columns into SLM once per group.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_k5_gemm_sb(
    const __global char * AP, const __global float * ASAT, const __global float * AXT,
    const __global uchar * W, const __global uchar * HI,
    const __global half * SC, const __global half * OFF,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int sgid = (int)get_sub_group_id();
    const int nsub = (int)get_num_sub_groups();
    const int tid = (int)get_local_id(0);
    const int wg = (int)get_local_size(0);
    const int gid = (int)get_group_id(0);
    const int myw = (my + nsub - 1) / nsub;
    const int mwx = gid % myw;
    const int nxi = gid / myw;
    const int myi = mwx * nsub + sgid;
    const bool active = (myi < my);
    const int m0 = myi * (K5S_MT * 8), n0 = nxi * (K5S_NT * 8);
    const int8 zero8 = (int8)0;
    const int kh = K / 2, kh8 = K / 8;
    const int ncols = K5S_NT * 8;
    const int sbuf_words = ncols * 12;
    __local uint sB[2 * K5S_NT * 8 * 12];

    float8 acc[K5S_MT][K5S_NT];
#pragma unroll
    for (int i = 0; i < K5S_MT; i++)
#pragma unroll
        for (int j = 0; j < K5S_NT; j++) acc[i][j] = (float8)0.0f;

    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const __global float * as0 = ASAT + m0, * ax0 = AXT + m0;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const long as_step = (long)Mpad;
    const __global half * scj[K5S_NT], * ofj[K5S_NT];
#pragma unroll
    for (int j = 0; j < K5S_NT; j++) {
        int n = n0 + j * 8 + l;
        n = (n < N) ? n : (N - 1);
        scj[j] = SC + n;
        ofj[j] = OFF + n;
    }

#define K5S_DECODE(GG, SLOT)                                                                       \
    do {                                                                                           \
        const int sb_base = (SLOT) * sbuf_words;                                                   \
        for (int t = tid; t < ncols * 4; t += wg) {                                                \
            const int cc = t >> 2, chunk = t & 3;                                                  \
            const int jj = cc >> 3, ll = cc & 7;                                                   \
            int ns = n0 + cc;                                                                      \
            ns = (ns < N) ? ns : (N - 1);                                                          \
            const uint raw = *((const __global uint *)(W + (long)ns * (long)kh + (long)(GG) * 16 + chunk * 4)); \
            const uint hw = *((const __global uint *)(HI + (long)ns * (long)kh8 + (long)(GG) * 4)); \
            uint d0, d1;                                                                           \
            dense_interleave4(raw, &d0, &d1);                                                      \
            d0 |= dense_k5_himask(hw, 2 * chunk);                                                  \
            d1 |= dense_k5_himask(hw, 2 * chunk + 1);                                              \
            __local uint * dst = sB + sb_base + (jj * 8 + ll) * 12 + chunk * 2;                    \
            dst[0] = d0;                                                                           \
            dst[1] = d1;                                                                           \
        }                                                                                          \
    } while (0)

    K5S_DECODE(0, 0);
    barrier(CLK_LOCAL_MEM_FENCE);
    int slot = 0;
    for (int g = 0; g < ng; g++) {
        if (g + 1 < ng) K5S_DECODE(g + 1, slot ^ 1);
        if (active) {
            int8 bv[K5S_NT];
            float stv[K5S_NT], ofv[K5S_NT];
            const __local uint * sb = sB + slot * sbuf_words;
#pragma unroll
            for (int j = 0; j < K5S_NT; j++) {
                const __local uint * bp = sb + (j * 8 + l) * 12;
                const __local uint4 * v = (const __local uint4 *)bp;
                const uint4 a0 = v[0], a1 = v[1];
                bv[j] = (int8)((int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w,
                               (int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w);
                stv[j] = (float)scj[j][(long)g * (long)N];
                ofv[j] = (float)ofj[j][(long)g * (long)N];
            }
#pragma unroll
            for (int i = 0; i < K5S_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
                const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
                const float8 asa8 = vload8(0, as0 + (long)i * 8);
                const float8 ax8 = vload8(0, ax0 + (long)i * 8);
#pragma unroll
                for (int j = 0; j < K5S_NT; j++) {
                    const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                    const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                              (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                    acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
                    acc[i][j] = mad(ax8, ofv[j], acc[i][j]);
                }
            }
            ap0 += ap_step;
            as0 += as_step;
            ax0 += as_step;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        slot ^= 1;
    }
#undef K5S_DECODE

    if (!active) return;
    DENSE_STORE_TILE(K5S_MT, K5S_NT, acc);
}

#endif

#ifndef DENSE_COMPACT
// ---- IQ4_XS / IQ4_NL codebook 4-bit store (idx + f16 scale) -----------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_cb4_gemm_ap(
    const __global char * AP, const __global float * ASAT,
    const __global uchar * IDX, const __global half * SC,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (CB4_MT * 8), n0 = nxi * (CB4_NT * 8);
    const int8 zero8 = (int8)0;
    const int kh = K / 2;
    float8 acc[CB4_MT][CB4_NT];
#pragma unroll
    for (int i = 0; i < CB4_MT; i++)
#pragma unroll
        for (int j = 0; j < CB4_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * wj[CB4_NT];
    const __global half * scj[CB4_NT];
#pragma unroll
    for (int j = 0; j < CB4_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        wj[j] = IDX + (long)ns * (long)kh;
        scj[j] = SC + ns;
    }
    for (int g = 0; g < ng; g++) {
        int8 bv[CB4_NT];
        float stv[CB4_NT];
#pragma unroll
        for (int j = 0; j < CB4_NT; j++) {
            const uint4 v = *((const __global uint4 *)(wj[j] + (long)g * 16));
            uint d[8];
            d[0] = (uint)kDenseCb4Lut16[v.x & 0xFFu] | ((uint)kDenseCb4Lut16[(v.x >> 8) & 0xFFu] << 16);
            d[1] = (uint)kDenseCb4Lut16[(v.x >> 16) & 0xFFu] | ((uint)kDenseCb4Lut16[(v.x >> 24) & 0xFFu] << 16);
            d[2] = (uint)kDenseCb4Lut16[v.y & 0xFFu] | ((uint)kDenseCb4Lut16[(v.y >> 8) & 0xFFu] << 16);
            d[3] = (uint)kDenseCb4Lut16[(v.y >> 16) & 0xFFu] | ((uint)kDenseCb4Lut16[(v.y >> 24) & 0xFFu] << 16);
            d[4] = (uint)kDenseCb4Lut16[v.z & 0xFFu] | ((uint)kDenseCb4Lut16[(v.z >> 8) & 0xFFu] << 16);
            d[5] = (uint)kDenseCb4Lut16[(v.z >> 16) & 0xFFu] | ((uint)kDenseCb4Lut16[(v.z >> 24) & 0xFFu] << 16);
            d[6] = (uint)kDenseCb4Lut16[v.w & 0xFFu] | ((uint)kDenseCb4Lut16[(v.w >> 8) & 0xFFu] << 16);
            d[7] = (uint)kDenseCb4Lut16[(v.w >> 16) & 0xFFu] | ((uint)kDenseCb4Lut16[(v.w >> 24) & 0xFFu] << 16);
            bv[j] = (int8)((int)d[0], (int)d[1], (int)d[2], (int)d[3],
                           (int)d[4], (int)d[5], (int)d[6], (int)d[7]);
            stv[j] = (float)scj[j][(long)g * (long)N];
        }
#pragma unroll
        for (int i = 0; i < CB4_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < CB4_NT; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
    }
    DENSE_STORE_TILE(CB4_MT, CB4_NT, acc);
}

// ---- Q6_K native planes (lo4 + hi2 + per-16 int8 scales + f16 d) -----------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_q6_gemm_ap(
    const __global char * AP, const __global float * ASAT,
    const __global uchar * LO4, const __global uchar * HI2,
    const __global char * PS, const __global half * PD,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (Q6_MT * 8), n0 = nxi * (Q6_NT * 8);
    const int8 zero8 = (int8)0;
    const int kh = K / 2, kh4 = K / 4, nblk = K / 256, k16 = K / 16;
    float8 acc[Q6_MT][Q6_NT];
#pragma unroll
    for (int i = 0; i < Q6_MT; i++)
#pragma unroll
        for (int j = 0; j < Q6_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * loj[Q6_NT], * h2j[Q6_NT];
    const __global char * psj[Q6_NT];
    const __global half * pdj[Q6_NT];
#pragma unroll
    for (int j = 0; j < Q6_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        loj[j] = LO4 + (long)ns * (long)kh;
        h2j[j] = HI2 + (long)ns * (long)kh4;
        psj[j] = PS + (long)ns * (long)k16;
        pdj[j] = PD + (long)ns * (long)nblk;
    }
    for (int g = 0; g < ng; g++) {
        int8 blo[Q6_NT], bhi[Q6_NT];
        float st0[Q6_NT], st1[Q6_NT];
#pragma unroll
        for (int j = 0; j < Q6_NT; j++) {
            const uint4 raw = *((const __global uint4 *)(loj[j] + (long)g * 16));
            const uint2 rawh = *((const __global uint2 *)(h2j[j] + (long)g * 8));
            uint d[8];
            dense_interleave4(raw.x, &d[0], &d[1]);
            dense_interleave4(raw.y, &d[2], &d[3]);
            dense_interleave4(raw.z, &d[4], &d[5]);
            dense_interleave4(raw.w, &d[6], &d[7]);
#pragma unroll
            for (int jj = 0; jj < 8; jj++) {
                const uint hbyte = (jj < 4) ? ((rawh.x >> (uint)(8 * jj)) & 0xFFu)
                                            : ((rawh.y >> (uint)(8 * (jj - 4))) & 0xFFu);
                d[jj] = dense_sub32_bytes(d[jj] | dense_spread_pairs8(hbyte));
            }
            blo[j] = (int8)((int)d[0], (int)d[1], (int)d[2], (int)d[3], 0, 0, 0, 0);
            bhi[j] = (int8)(0, 0, 0, 0, (int)d[4], (int)d[5], (int)d[6], (int)d[7]);
            const float dval = (float)pdj[j][(long)(g >> 3)];
            st0[j] = dval * (float)psj[j][(long)(2 * g)];
            st1[j] = dval * (float)psj[j][(long)(2 * g + 1)];
        }
#pragma unroll
        for (int i = 0; i < Q6_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const int8 av0 = (l < 4) ? av : zero8;
            const int8 av1 = (l >= 4) ? av : zero8;
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < Q6_NT; j++) {
                const int8 r0 = intel_sub_group_i8_i8_matrix_mad_k32(av0, blo[j], zero8);
                const float8 f0 = (float8)((float)r0.s0, (float)r0.s1, (float)r0.s2, (float)r0.s3,
                                           (float)r0.s4, (float)r0.s5, (float)r0.s6, (float)r0.s7);
                acc[i][j] = mad(f0, asa8 * st0[j], acc[i][j]);
                const int8 r1 = intel_sub_group_i8_i8_matrix_mad_k32(av1, bhi[j], zero8);
                const float8 f1 = (float8)((float)r1.s0, (float)r1.s1, (float)r1.s2, (float)r1.s3,
                                           (float)r1.s4, (float)r1.s5, (float)r1.s6, (float)r1.s7);
                acc[i][j] = mad(f1, asa8 * st1[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
    }
    DENSE_STORE_TILE(Q6_MT, Q6_NT, acc);
}

// ---- Q3_K native planes (2-bit vals + split high bit + per-16 f16 scale) ---
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_q3_gemm_ap(
    const __global char * AP, const __global float * ASAT,
    const __global uchar * VALS, const __global uchar * HI, const __global half * SC,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (Q3_MT * 8), n0 = nxi * (Q3_NT * 8);
    const int8 zero8 = (int8)0;
    const int k4 = K / 4, k8 = K / 8;
    float8 acc[Q3_MT][Q3_NT];
#pragma unroll
    for (int i = 0; i < Q3_MT; i++)
#pragma unroll
        for (int j = 0; j < Q3_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * vj[Q3_NT], * hj[Q3_NT];
    const __global half * scj[Q3_NT];
#pragma unroll
    for (int j = 0; j < Q3_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        vj[j] = VALS + (long)ns * (long)k4;
        hj[j] = HI + (long)ns * (long)k8;
        scj[j] = SC + ns;
    }
    for (int g = 0; g < ng; g++) {
        int8 blo[Q3_NT], bhi[Q3_NT];
        float st0[Q3_NT], st1[Q3_NT];
#pragma unroll
        for (int j = 0; j < Q3_NT; j++) {
            const uint2 vb = *((const __global uint2 *)(vj[j] + (long)g * 8));
            const uint hw = *((const __global uint *)(hj[j] + (long)g * 4));
            uint d[8];
#pragma unroll
            for (int jj = 0; jj < 8; jj++) {
                const uint byte = (jj < 4) ? ((vb.x >> (uint)(8 * jj)) & 0xFFu)
                                           : ((vb.y >> (uint)(8 * (jj - 4))) & 0xFFu);
                const uint q2 = dense_spread_pairs(byte);
                const uint u = q2 | dense_q3_himask(hw, jj);
                d[jj] = (u + 0x7C7C7C7Cu) ^ 0x80808080u;
            }
            blo[j] = (int8)((int)d[0], (int)d[1], (int)d[2], (int)d[3], 0, 0, 0, 0);
            bhi[j] = (int8)(0, 0, 0, 0, (int)d[4], (int)d[5], (int)d[6], (int)d[7]);
            st0[j] = (float)scj[j][(long)(2 * g) * (long)N];
            st1[j] = (float)scj[j][(long)(2 * g + 1) * (long)N];
        }
#pragma unroll
        for (int i = 0; i < Q3_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const int8 av0 = (l < 4) ? av : zero8;
            const int8 av1 = (l >= 4) ? av : zero8;
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < Q3_NT; j++) {
                const int8 r0 = intel_sub_group_i8_i8_matrix_mad_k32(av0, blo[j], zero8);
                const float8 f0 = (float8)((float)r0.s0, (float)r0.s1, (float)r0.s2, (float)r0.s3,
                                           (float)r0.s4, (float)r0.s5, (float)r0.s6, (float)r0.s7);
                acc[i][j] = mad(f0, asa8 * st0[j], acc[i][j]);
                const int8 r1 = intel_sub_group_i8_i8_matrix_mad_k32(av1, bhi[j], zero8);
                const float8 f1 = (float8)((float)r1.s0, (float)r1.s1, (float)r1.s2, (float)r1.s3,
                                           (float)r1.s4, (float)r1.s5, (float)r1.s6, (float)r1.s7);
                acc[i][j] = mad(f1, asa8 * st1[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
    }
    DENSE_STORE_TILE(Q3_MT, Q3_NT, acc);
}

// ---- IQ3_S raw 110-byte blocks: in-kernel 512-entry codebook decode ---------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_iq3s_gemm_ap(
    const __global char * AP, const __global float * ASAT,
    const __global uchar * BLOCKS, const __global uint * LUT,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (IQ3S_MT * 8), n0 = nxi * (IQ3S_NT * 8);
    const int8 zero8 = (int8)0;
    const int nblk = K / 256;
    const long rb = (long)nblk * 110;
    float8 acc[IQ3S_MT][IQ3S_NT];
#pragma unroll
    for (int i = 0; i < IQ3S_MT; i++)
#pragma unroll
        for (int j = 0; j < IQ3S_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * rowj[IQ3S_NT];
#pragma unroll
    for (int j = 0; j < IQ3S_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        rowj[j] = BLOCKS + (long)ns * rb;
    }
    for (int g = 0; g < ng; g++) {
        int8 bv[IQ3S_NT];
        float stv[IQ3S_NT];
        const int gl = g & 7, gpair = gl >> 1, ghalf = gl & 1;
#pragma unroll
        for (int j = 0; j < IQ3S_NT; j++) {
            const __global uchar * blk = rowj[j] + (long)(g >> 3) * 110;
            const __global uchar * qs = blk + 2 + gpair * 16 + ghalf * 8;
            const uint qs0 = (uint)qs[0] | ((uint)qs[1] << 8) | ((uint)qs[2] << 16) | ((uint)qs[3] << 24);
            const uint qs1 = (uint)qs[4] | ((uint)qs[5] << 8) | ((uint)qs[6] << 16) | ((uint)qs[7] << 24);
            const uint qhb = (uint)blk[66 + gpair * 2 + ghalf];
            const uint sg0 = (uint)blk[74 + gpair * 8 + ghalf * 4];
            const uint sg1 = (uint)blk[75 + gpair * 8 + ghalf * 4];
            const uint sg2 = (uint)blk[76 + gpair * 8 + ghalf * 4];
            const uint sg3 = (uint)blk[77 + gpair * 8 + ghalf * 4];
            uint w[8];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint qword = (q < 2) ? qs0 : qs1;
                const uint qsh = (q & 1) * 16;
                const uint sbyte = (q == 0) ? sg0 : (q == 1 ? sg1 : (q == 2 ? sg2 : sg3));
                const uint idx1 = ((qword >> qsh) & 0xFFu) | (((qhb >> (2 * q)) & 1u) << 8);
                const uint idx2 = ((qword >> (qsh + 8)) & 0xFFu) | (((qhb >> (2 * q + 1)) & 1u) << 8);
                const uint g1 = LUT[idx1] & 0x0F0F0F0Fu;
                const uint g2 = LUT[idx2] & 0x0F0F0F0Fu;
                const uint m1 = kDenseMask4[sbyte & 15u];
                const uint m2 = kDenseMask4[sbyte >> 4];
                w[2 * q] = (g1 ^ m1) + (m1 & 0x01010101u);
                w[2 * q + 1] = (g2 ^ m2) + (m2 & 0x01010101u);
            }
            bv[j] = (int8)((int)w[0], (int)w[1], (int)w[2], (int)w[3],
                           (int)w[4], (int)w[5], (int)w[6], (int)w[7]);
            const uint dbits = (uint)blk[0] | ((uint)blk[1] << 8);
            const float df = (float)as_half((ushort)dbits);
            const uint sb = (uint)blk[106 + (gl >> 1)];
            const uint nib = (gl & 1) ? (sb >> 4) : (sb & 0xFu);
            stv[j] = df * (float)(1 + 2 * nib);
        }
#pragma unroll
        for (int i = 0; i < IQ3S_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < IQ3S_NT; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
    }
    DENSE_STORE_TILE(IQ3S_MT, IQ3S_NT, acc);
}

// ---------------------------------------------------------------------------
// Offset-correction GEMM for u4/k5 stores:  corr[m][n] = sum_g
// f16(corrsrc[m][g]) * f16(off[g][n]), accumulated in f32 with the native f16
// XMX DPAS (products of two f16 values are exact in f32) and folded straight
// into out = alpha*(main + corr) + residual.  oneDNN's f16 matmul for the same
// K=64 correction ran at ~1.1 T-MAC/s (0.49 ms at M=512,N=16384); this kernel
// reads the [g][N] off plane with coalesced lane loads and packs the f16
// activation plane once per call.
// ---------------------------------------------------------------------------
__kernel void dense_pack_f16_ap(
    const __global ushort * SRC, __global uint * AP2,
    int M, int Mpad, int ng, int ngpad) {
    const long idx = (long)get_global_id(0);
    const long total = (long)(ngpad / 2) * (long)Mpad;
    if (idx >= total) return;
    const int kp = (int)(idx / Mpad);
    const int m = (int)(idx - (long)kp * Mpad);
    uint v = 0;
    if (m < M) {
        const int k0 = 2 * kp;
        const uint lo = (k0 < ng) ? (uint)SRC[(long)m * (long)ng + k0] : 0u;
        const uint hi = (k0 + 1 < ng) ? (uint)SRC[(long)m * (long)ng + k0 + 1] : 0u;
        v = lo | (hi << 16);
    }
    AP2[idx] = v;
}

#ifndef CORR_MT
#define CORR_MT 8
#endif
#ifndef CORR_NT
#define CORR_NT 2
#endif

// Transpose [ng][N] f16 offset plane into the f16-DPAS B layout [N][ngpad]
// (row-major per column, zero-padded to a multiple of 16).  Work-group 32
// threads handles a 32-column x 4-group tile with coalesced reads along N and
// 8-byte stores along the packed K dimension.
__kernel void dense_pack_off_f16(
    const __global ushort * OFF, __global ushort * OFFB,
    int N, int ng, int ngpad, int ngx) {
    const int t = (int)get_local_id(0);
    const int gid = (int)get_group_id(0);
    const int gx = gid % ngx, gy = gid / ngx;
    const int n0 = gx * 32, k0 = gy * 4;
    __local ushort st[4][33];
#pragma unroll
    for (int it = 0; it < 4; it++) {
        const int idx = t + it * 32;
        const int ky = idx >> 5, nx = idx & 31;
        const int kn = k0 + ky, nn = n0 + nx;
        st[ky][nx] = (kn < ng && nn < N) ? OFF[(long)kn * (long)N + nn] : (ushort)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int it = 0; it < 4; it++) {
        const int idx = t + it * 32;
        const int nx = idx >> 2, ky = idx & 3;
        const int nw = n0 + nx, kw = k0 + ky;
        if (nw < N && kw < ngpad) OFFB[(long)nw * (long)ngpad + kw] = st[ky][nx];
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_corr_f16_gemm(
    const __global uint * AP2, const __global ushort * OFF,
    const __global float * MAIN, const __global float * RES,
    __global float * C, int main_stride, int out_stride,
    int Mpad, int M, int N, int ng, int ngpad, int my, int nx,
    float alpha, int has_main, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (CORR_MT * 8), n0 = nxi * (CORR_NT * 8);
    float8 acc[CORR_MT][CORR_NT];
#pragma unroll
    for (int i = 0; i < CORR_MT; i++)
#pragma unroll
        for (int j = 0; j < CORR_NT; j++) acc[i][j] = (float8)0.0f;
    const int ngrp = ngpad / 16;
    for (int g16 = 0; g16 < ngrp; g16++) {
        int8 bv[CORR_NT];
#pragma unroll
        for (int j = 0; j < CORR_NT; j++) {
            const int n = n0 + j * 8 + l;
            const int nl = (n < N) ? n : (N - 1);
            bv[j] = (n < N)
                        ? *((const __global int8 *)(OFF + (long)nl * (long)ngpad + (long)g16 * 16))
                        : (int8)0;
        }
#pragma unroll
        for (int i = 0; i < CORR_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int mr = m0 + i * 8;
            const int8 av = *((const __global int8 *)(AP2 + (long)(g16 * 8 + l) * (long)Mpad + mr));
#pragma unroll
            for (int j = 0; j < CORR_NT; j++)
                acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(av, bv[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < CORR_MT; i++) {
        const int row0 = m0 + i * 8;
#pragma unroll
        for (int j = 0; j < CORR_NT; j++) {
            const int n = n0 + j * 8 + l;
            if (n >= N) continue;
            const float8 a = acc[i][j];
#define DENSE_CORR_STORE(S, FV)                                                                     \
            do {                                                                                    \
                const int row_ = row0 + (S);                                                        \
                if (row_ < M) {                                                                     \
                    const long o_ = (long)row_ * (long)out_stride + n;                              \
                    float v_ = (FV);                                                                \
                    if (has_main) v_ += MAIN[(long)row_ * (long)main_stride + n];                    \
                    v_ *= alpha;                                                                    \
                    if (has_res) v_ += RES[o_];                                                     \
                    C[o_] = v_;                                                                     \
                }                                                                                   \
            } while (0)
            DENSE_CORR_STORE(0, a.s0); DENSE_CORR_STORE(1, a.s1); DENSE_CORR_STORE(2, a.s2); DENSE_CORR_STORE(3, a.s3);
            DENSE_CORR_STORE(4, a.s4); DENSE_CORR_STORE(5, a.s5); DENSE_CORR_STORE(6, a.s6); DENSE_CORR_STORE(7, a.s7);
#undef DENSE_CORR_STORE
        }
    }
}


// ---------------------------------------------------------------------------
// Q2_0 (type 42) native 18-byte block: 2-bit codes decode to signed int8
// (code-1 in {-1,0,1,2}) via a 256-entry byte LUT and one f16 d scale per 64
// values (duplicated across the two 32-value activation groups).  0.28125
// B/weight, no int8 expansion, exact native grid.
// ---------------------------------------------------------------------------
#ifndef Q2_MT
#define Q2_MT 8
#endif
#ifndef Q2_NT
#define Q2_NT 2
#endif

__constant uint kDenseQ2Lut[256] = {
0xffffffff, 0xffffff00, 0xffffff01, 0xffffff02, 0xffff00ff, 0xffff0000, 0xffff0001, 0xffff0002, 0xffff01ff, 0xffff0100, 0xffff0101, 0xffff0102, 0xffff02ff, 0xffff0200, 0xffff0201, 0xffff0202, 0xff00ffff, 0xff00ff00, 0xff00ff01, 0xff00ff02, 0xff0000ff, 0xff000000, 0xff000001, 0xff000002, 0xff0001ff, 0xff000100, 0xff000101, 0xff000102, 0xff0002ff, 0xff000200, 0xff000201, 0xff000202, 0xff01ffff, 0xff01ff00, 0xff01ff01, 0xff01ff02, 0xff0100ff, 0xff010000, 0xff010001, 0xff010002, 0xff0101ff, 0xff010100, 0xff010101, 0xff010102, 0xff0102ff, 0xff010200, 0xff010201, 0xff010202, 0xff02ffff, 0xff02ff00, 0xff02ff01, 0xff02ff02, 0xff0200ff, 0xff020000, 0xff020001, 0xff020002, 0xff0201ff, 0xff020100, 0xff020101, 0xff020102, 0xff0202ff, 0xff020200, 0xff020201, 0xff020202, 0x00ffffff, 0x00ffff00, 0x00ffff01, 0x00ffff02, 0x00ff00ff, 0x00ff0000, 0x00ff0001, 0x00ff0002, 0x00ff01ff, 0x00ff0100, 0x00ff0101, 0x00ff0102, 0x00ff02ff, 0x00ff0200, 0x00ff0201, 0x00ff0202, 0x0000ffff, 0x0000ff00, 0x0000ff01, 0x0000ff02, 0x000000ff, 0x00000000, 0x00000001, 0x00000002, 0x000001ff, 0x00000100, 0x00000101, 0x00000102, 0x000002ff, 0x00000200, 0x00000201, 0x00000202, 0x0001ffff, 0x0001ff00, 0x0001ff01, 0x0001ff02, 0x000100ff, 0x00010000, 0x00010001, 0x00010002, 0x000101ff, 0x00010100, 0x00010101, 0x00010102, 0x000102ff, 0x00010200, 0x00010201, 0x00010202, 0x0002ffff, 0x0002ff00, 0x0002ff01, 0x0002ff02, 0x000200ff, 0x00020000, 0x00020001, 0x00020002, 0x000201ff, 0x00020100, 0x00020101, 0x00020102, 0x000202ff, 0x00020200, 0x00020201, 0x00020202, 0x01ffffff, 0x01ffff00, 0x01ffff01, 0x01ffff02, 0x01ff00ff, 0x01ff0000, 0x01ff0001, 0x01ff0002, 0x01ff01ff, 0x01ff0100, 0x01ff0101, 0x01ff0102, 0x01ff02ff, 0x01ff0200, 0x01ff0201, 0x01ff0202, 0x0100ffff, 0x0100ff00, 0x0100ff01, 0x0100ff02, 0x010000ff, 0x01000000, 0x01000001, 0x01000002, 0x010001ff, 0x01000100, 0x01000101, 0x01000102, 0x010002ff, 0x01000200, 0x01000201, 0x01000202, 0x0101ffff, 0x0101ff00, 0x0101ff01, 0x0101ff02, 0x010100ff, 0x01010000, 0x01010001, 0x01010002, 0x010101ff, 0x01010100, 0x01010101, 0x01010102, 0x010102ff, 0x01010200, 0x01010201, 0x01010202, 0x0102ffff, 0x0102ff00, 0x0102ff01, 0x0102ff02, 0x010200ff, 0x01020000, 0x01020001, 0x01020002, 0x010201ff, 0x01020100, 0x01020101, 0x01020102, 0x010202ff, 0x01020200, 0x01020201, 0x01020202, 0x02ffffff, 0x02ffff00, 0x02ffff01, 0x02ffff02, 0x02ff00ff, 0x02ff0000, 0x02ff0001, 0x02ff0002, 0x02ff01ff, 0x02ff0100, 0x02ff0101, 0x02ff0102, 0x02ff02ff, 0x02ff0200, 0x02ff0201, 0x02ff0202, 0x0200ffff, 0x0200ff00, 0x0200ff01, 0x0200ff02, 0x020000ff, 0x02000000, 0x02000001, 0x02000002, 0x020001ff, 0x02000100, 0x02000101, 0x02000102, 0x020002ff, 0x02000200, 0x02000201, 0x02000202, 0x0201ffff, 0x0201ff00, 0x0201ff01, 0x0201ff02, 0x020100ff, 0x02010000, 0x02010001, 0x02010002, 0x020101ff, 0x02010100, 0x02010101, 0x02010102, 0x020102ff, 0x02010200, 0x02010201, 0x02010202, 0x0202ffff, 0x0202ff00, 0x0202ff01, 0x0202ff02, 0x020200ff, 0x02020000, 0x02020001, 0x02020002, 0x020201ff, 0x02020100, 0x02020101, 0x02020102, 0x020202ff, 0x02020200, 0x02020201, 0x02020202
};

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void dense_q2_gemm_ap(
    const __global char * AP, const __global float * ASAT,
    const __global uchar * BLOCKS,
    __global float * C, const __global float * RES,
    int out_stride, int Mpad, int M, int K, int N, int ng, int my, int nx, float alpha, int has_res) {
    const int l = (int)get_sub_group_local_id();
    const int task = (int)get_group_id(0) * (int)get_num_sub_groups() + (int)get_sub_group_id();
    if (task >= my * nx) return;
    const int nxi = task / my, myi = task - nxi * my;
    const int m0 = myi * (Q2_MT * 8), n0 = nxi * (Q2_NT * 8);
    const int8 zero8 = (int8)0;
    const int nblk = K / 64;
    const long rb = (long)nblk * 18;
    float8 acc[Q2_MT][Q2_NT];
#pragma unroll
    for (int i = 0; i < Q2_MT; i++)
#pragma unroll
        for (int j = 0; j < Q2_NT; j++) acc[i][j] = (float8)0.0f;
    const __global char * ap0 = AP + ((long)l * (long)Mpad + m0) * 4;
    const long ap_step = (long)8 * (long)Mpad * 4;
    const __global float * as0 = ASAT + m0;
    const long as_step = (long)Mpad;
    const __global uchar * rowj[Q2_NT];
#pragma unroll
    for (int j = 0; j < Q2_NT; j++) {
        const int n = n0 + j * 8 + l;
        const int ns = (n < N) ? n : (N - 1);
        rowj[j] = BLOCKS + (long)ns * rb;
    }
    for (int g = 0; g < ng; g++) {
        int8 bv[Q2_NT];
        float stv[Q2_NT];
#pragma unroll
        for (int j = 0; j < Q2_NT; j++) {
            const __global uchar * blk = rowj[j] + (long)(g >> 1) * 18;
            const __global uchar * qs = blk + 2 + (g & 1) * 8;
            uint d[8];
#pragma unroll
            for (int q = 0; q < 8; q++) d[q] = kDenseQ2Lut[qs[q]];
            bv[j] = (int8)((int)d[0], (int)d[1], (int)d[2], (int)d[3],
                           (int)d[4], (int)d[5], (int)d[6], (int)d[7]);
            const uint dbits = (uint)blk[0] | ((uint)blk[1] << 8);
            stv[j] = (float)as_half((ushort)dbits);
        }
#pragma unroll
        for (int i = 0; i < Q2_MT; i++) {
#ifdef DENSE_TAIL_GUARD
            if (m0 + i * 8 >= M) continue;
#endif
            const int8 av = *((const __global int8 *)(ap0 + (long)i * 32));
            const float8 asa8 = vload8(0, as0 + (long)i * 8);
#pragma unroll
            for (int j = 0; j < Q2_NT; j++) {
                const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
                const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                          (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
                acc[i][j] = mad(f, asa8 * stv[j], acc[i][j]);
            }
        }
        ap0 += ap_step;
        as0 += as_step;
    }
    DENSE_STORE_TILE(Q2_MT, Q2_NT, acc);
}

// ---- IQ3_S M=1 GEMV (one thread per output column, model-free) -------------
__kernel void dense_iq3s_gemv(
    const __global char * XQ, const __global half * ASA,
    const __global uchar * BLOCKS, const __global uint * LUT,
    __global float * C, const __global float * RES,
    int N, int K, int ng, float alpha, int has_res) {
    const int n = (int)get_global_id(0);
    if (n >= N) return;
    const int nblk = K / 256;
    const long rb = (long)nblk * 110;
    const __global uchar * row = BLOCKS + (long)n * rb;
    float acc = 0.f;
    for (int g = 0; g < ng; g++) {
        const __global uchar * blk = row + (long)(g >> 3) * 110;
        const int gl = g & 7, gpair = gl >> 1, ghalf = gl & 1;
        const __global uchar * qs = blk + 2 + gpair * 16 + ghalf * 8;
        const uint qs0 = (uint)qs[0] | ((uint)qs[1] << 8) | ((uint)qs[2] << 16) | ((uint)qs[3] << 24);
        const uint qs1 = (uint)qs[4] | ((uint)qs[5] << 8) | ((uint)qs[6] << 16) | ((uint)qs[7] << 24);
        const uint qhb = (uint)blk[66 + gpair * 2 + ghalf];
        const uint sg0 = (uint)blk[74 + gpair * 8 + ghalf * 4];
        const uint sg1 = (uint)blk[75 + gpair * 8 + ghalf * 4];
        const uint sg2 = (uint)blk[76 + gpair * 8 + ghalf * 4];
        const uint sg3 = (uint)blk[77 + gpair * 8 + ghalf * 4];
        uint w[8];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint qword = (q < 2) ? qs0 : qs1;
            const uint qsh = (q & 1) * 16;
            const uint sbyte = (q == 0) ? sg0 : (q == 1 ? sg1 : (q == 2 ? sg2 : sg3));
            const uint idx1 = ((qword >> qsh) & 0xFFu) | (((qhb >> (2 * q)) & 1u) << 8);
            const uint idx2 = ((qword >> (qsh + 8)) & 0xFFu) | (((qhb >> (2 * q + 1)) & 1u) << 8);
            const uint g1 = LUT[idx1] & 0x0F0F0F0Fu;
            const uint g2 = LUT[idx2] & 0x0F0F0F0Fu;
            const uint m1 = kDenseMask4[sbyte & 15u];
            const uint m2 = kDenseMask4[sbyte >> 4];
            w[2 * q] = (g1 ^ m1) + (m1 & 0x01010101u);
            w[2 * q + 1] = (g2 ^ m2) + (m2 & 0x01010101u);
        }
        const __global signed char * xg = (const __global signed char *)(XQ + (long)g * 32);
        int dot = 0;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const uint v = w[q];
            dot += (int)(signed char)(v & 0xFFu) * (int)xg[4 * q];
            dot += (int)(signed char)((v >> 8) & 0xFFu) * (int)xg[4 * q + 1];
            dot += (int)(signed char)((v >> 16) & 0xFFu) * (int)xg[4 * q + 2];
            dot += (int)(signed char)((v >> 24) & 0xFFu) * (int)xg[4 * q + 3];
        }
        const uint dbits = (uint)blk[0] | ((uint)blk[1] << 8);
        const float df = (float)as_half((ushort)dbits);
        const uint sb = (uint)blk[106 + gpair];
        const uint nib = (gl & 1) ? (sb >> 4) : (sb & 0xFu);
        acc += (float)ASA[g] * (df * (float)(1 + 2 * nib)) * (float)dot;
    }
    float v = alpha * acc;
    if (has_res) v += RES[n];
    C[n] = v;
}
#endif
