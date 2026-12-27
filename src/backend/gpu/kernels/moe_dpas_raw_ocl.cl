// 256-GRF OpenCL/L0 DPAS kernel for qwen4exp's raw Q5_K/Q6_K routed-expert
// projections.  Q5_K gate/up (K=2048, N=512, two banks -> N2=1024) and Q5_K /
// Q6_K down (K=512, N=2048).  Weights stay in the GGUF raw block layout: the
// kernel decodes one 32-value group per lane/column into signed int8 and feeds
// the DPAS SG8 K32 int8 builtin; scales are applied in the fp32 epilogue.
//
//   Q5_K: w = d*sc*q - dmin*m = step*q + off, q in 0..31 (fits signed int8)
//   Q6_K: w = d*sc*(v-32), v in 0..63; two per-16 scales -> two K32 DPAS
//         calls with the other 16-lane half zeroed (exact per-segment scale).
//
// Activation AP is [K/4][M_stride][4] int8, asaT/axT are [ng][M_stride] f32
// (axT = asa * sum_x_group).  Weight plane rows are raw block rows: 176 B per
// 256 values (Q5_K), 210 B per 256 values (Q6_K).
#ifndef MT
#define MT 2
#endif
#ifndef NT
#define NT 4
#endif
#ifndef QTYPE
#define QTYPE 5
#endif
#ifndef PRELOAD_HDR
#define PRELOAD_HDR 1
#endif
#ifndef NOROWP
#define NOROWP 0
#endif
#ifndef PRELOAD_QH
#define PRELOAD_QH 1
#endif
#ifndef FUSE_GU
#define FUSE_GU 0
#endif
#ifndef NXI_MAJOR
#define NXI_MAJOR 0
#endif

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline void q5_scale_min(uint s0, uint s1, uint s2, int sb, int* sc8, int* mi8) {
  const int sh = (sb & 3) * 8;
  if (sb < 4) {
    *sc8 = (int)((s0 >> sh) & 63U);
    *mi8 = (int)((s1 >> sh) & 63U);
  } else {
    const uint qsb = (s1 >> sh) & 0xFFU;
    const uint qs4 = (s2 >> sh) & 0xFFU;
    const uint qm4 = (s0 >> sh) & 0xFFU;
    *sc8 = (int)((qs4 & 0xFU) | ((qm4 >> 6) << 4));
    *mi8 = (int)((qs4 >> 4) | ((qsb >> 6) << 4));
  }
}

static inline uint4 raw_load16(const __global uchar* p) {
  const __global ushort* h = (const __global ushort*)p;
  const ushort4 a = vload4(0, h);
  const ushort4 b = vload4(0, h + 4);
  uint4 v;
  v.x = (uint)a.x | ((uint)a.y << 16);
  v.y = (uint)a.z | ((uint)a.w << 16);
  v.z = (uint)b.x | ((uint)b.y << 16);
  v.w = (uint)b.z | ((uint)b.w << 16);
  return v;
}

static inline const __global uchar* raw_col_ptr(const __global uchar* bank,
    const __global uchar* bank_b, unsigned long pstride, unsigned long pstride_b,
    int e, int row_bytes, int n0, int l, int N, int N2, int j) {
#if FUSE_GU
  const int n = n0 + l + j * N;
#else
  const int n = n0 + j * 8 + l;
#endif
  const int nn = (n < N2) ? n : (N2 - 1);
  const int hi = (nn >= N);
  const __global uchar* base = (hi && bank_b) ? bank_b : bank;
  const unsigned long stride = (hi && bank_b) ? pstride_b : pstride;
  const int col = hi ? (nn - N) : nn;
  return base + (long)e * (long)stride + (long)col * (long)row_bytes;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_raw_kq(
    const __global uchar* bank,
    const __global uchar* bank_b,
    unsigned long pstride,
    unsigned long pstride_b,
    const __global char* AP,
    const __global float* asaT,
    const __global float* axT,
    const __global int* tile_e,
    const __global int* tile_aprow,
    const __global int* tile_outrow,
    const __global int* tile_valid,
    __global float* C,
    const __global int* pair,
    const __global int* cfg,
    int K, int N, int N2, int ng, int nx,
    int direct, int out_stride) {
  const int l = get_sub_group_local_id();
  const int sgid = get_sub_group_id();
  const int nsub = get_num_sub_groups();
  const int M_stride = cfg[0];
  const int ntiles = cfg[1];
  const int task = (int)get_group_id(0) * nsub + sgid;
  if (task >= ntiles * nx) return;
#if NXI_MAJOR
  const int nxi = task / ntiles;
  const int tile = task - nxi * ntiles;
#else
  const int tile = task / nx;
  const int nxi = task - tile * nx;
#endif
  const int e = tile_e[tile];
  const int m0 = tile_aprow[tile];
  const int orow = tile_outrow[tile];
  const int valid = tile_valid[tile];
  const int n0 = nxi * (FUSE_GU ? ((NT / 2) * 8) : (NT * 8));
  const int row_bytes = (K / 256) * (QTYPE == 5 ? 176 : 210);
  const int8 zero8 = (int8)0;

#if NOROWP == 0
  const __global uchar* rowp[NT];
#pragma unroll
  for (int j = 0; j < NT; j++)
    rowp[j] = raw_col_ptr(bank, bank_b, pstride, pstride_b, e, row_bytes, n0, l, N, N2, j);
#define RAWP(J) rowp[(J)]
#else
#define RAWP(J) raw_col_ptr(bank, bank_b, pstride, pstride_b, e, row_bytes, n0, l, N, N2, (J))
#endif

  float8 acc[MT][NT];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) acc[i][j] = (float8)0;

  const int nblk = K / 256;
#if QTYPE == 5
  uint4 qhl5[NT], qhh5[NT];
#if PRELOAD_HDR
  uint4 hdr5[NT];
  float d5[NT], dm5[NT];
#endif
  for (int blk = 0; blk < nblk; blk++) {
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const __global uchar* blkptr = RAWP(j) + (long)blk * 176;
      qhl5[j] = *((const __global uint4*)(blkptr + 16));
      qhh5[j] = *((const __global uint4*)(blkptr + 32));
#if PRELOAD_HDR
      hdr5[j] = *((const __global uint4*)blkptr);
      const __global half* hp = (const __global half*)blkptr;
      d5[j] = (float)hp[0];
      dm5[j] = (float)hp[1];
#endif
    }
#if QTYPE == 5
#pragma unroll
#endif
    for (int sp = 0; sp < 4; sp++) {
      // Load the two 16-byte qs halves once; low-nibble (even sb) and
      // high-nibble (odd sb) groups share the same 32 bytes.
      uint4 qs0[NT], qs1[NT];
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const __global uchar* blkptr = RAWP(j) + (long)blk * 176 + 48 + sp * 32;
        qs0[j] = *((const __global uint4*)blkptr);
        qs1[j] = *((const __global uint4*)(blkptr + 16));
      }
#pragma unroll
      for (int eo = 0; eo < 2; eo++) {
        const int sb = sp * 2 + eo;
        const int g = blk * 8 + sb;
        const int sh = eo ? 4 : 0;
        int8 bv[NT];
        float stv[NT], ofv[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
          int sc8 = 0, mi8 = 0;
#if PRELOAD_HDR
          q5_scale_min(hdr5[j].y, hdr5[j].z, hdr5[j].w, sb, &sc8, &mi8);
          stv[j] = d5[j] * (float)sc8;
          ofv[j] = -(dm5[j] * (float)mi8);
#else
          const __global uchar* blkptr = RAWP(j) + (long)blk * 176;
          const uint4 hh = *((const __global uint4*)blkptr);
          const __global half* hp = (const __global half*)blkptr;
          q5_scale_min(hh.y, hh.z, hh.w, sb, &sc8, &mi8);
          stv[j] = (float)hp[0] * (float)sc8;
          ofv[j] = -((float)hp[1] * (float)mi8);
#endif
          uint w[8];
#pragma unroll
          for (int kh = 0; kh < 2; kh++) {
            const uint4 qs4 = (kh == 0) ? qs0[j] : qs1[j];
            const uint qa[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
            const uint4 qhx = (kh == 0) ? qhl5[j] : qhh5[j];
            const uint ha[4] = {qhx.x, qhx.y, qhx.z, qhx.w};
#pragma unroll
            for (int ww = 0; ww < 4; ww++) {
              const uint nib = (sh == 0) ? (qa[ww] & 0x0F0F0F0FU) : ((qa[ww] >> 4) & 0x0F0F0F0FU);
              const uint hi = ((ha[ww] >> sb) & 0x01010101U) << 4;
              w[kh * 4 + ww] = nib | hi;
            }
          }
          bv[j] = (int8)((int)w[0], (int)w[1], (int)w[2], (int)w[3],
                         (int)w[4], (int)w[5], (int)w[6], (int)w[7]);
        }
#pragma unroll
        for (int i = 0; i < MT; i++) {
          if (i * 8 >= valid) continue;
          const int8 av = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                                  (long)(m0 + i * 8) * 4);
          const float8 asav = vload8(0, asaT + (long)g * M_stride + (long)(m0 + i * 8));
          const float8 axv = vload8(0, axT + (long)g * M_stride + (long)(m0 + i * 8));
#pragma unroll
          for (int j = 0; j < NT; j++) {
            const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
            const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                      (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
            acc[i][j] = mad(asav * stv[j], f, acc[i][j]);
            acc[i][j] = mad(axv, ofv[j], acc[i][j]);
          }
        }
      }
    }
  }
#else
  const uchar4 m15 = (uchar4)(15, 15, 15, 15);
  const uchar4 m3 = (uchar4)(3, 3, 3, 3);
  const uchar4 c32 = (uchar4)(32, 32, 32, 32);
  float d6[NT];
  for (int blk = 0; blk < nblk; blk++) {
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const __global uchar* blkptr = RAWP(j) + (long)blk * 210;
      const __global half* hp = (const __global half*)(blkptr + 208);
      d6[j] = (float)*hp;
    }
    for (int hb = 0; hb < 2; hb++) {
#if PRELOAD_QH
      uint4 qh0[NT], qh1[NT];
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const __global uchar* blkptr = RAWP(j) + (long)blk * 210;
        qh0[j] = raw_load16(blkptr + 128 + hb * 32);
        qh1[j] = raw_load16(blkptr + 128 + hb * 32 + 16);
      }
#endif
      for (int sub = 0; sub < 4; sub++) {
        const int sb = hb * 4 + sub;
        const int g = blk * 8 + sb;
        const int nib = (sub >> 1) * 4;
        const int qhs = 2 * sub;
        const uchar4 nv = (uchar4)(nib, nib, nib, nib);
        const uchar4 qv = (uchar4)(qhs, qhs, qhs, qhs);
        int8 blo[NT], bhi[NT];
        float st0[NT], st1[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
          const __global uchar* blkptr = RAWP(j) + (long)blk * 210;
          const int sci0 = hb * 8 + 2 * sub;
          const int sc0b = (int)blkptr[192 + sci0];
          const int sc1b = (int)blkptr[192 + sci0 + 1];
          const float sc0 = (float)((sc0b >= 128) ? (sc0b - 256) : sc0b);
          const float sc1 = (float)((sc1b >= 128) ? (sc1b - 256) : sc1b);
          st0[j] = d6[j] * sc0;
          st1[j] = d6[j] * sc1;
          uint w[8];
#pragma unroll
          for (int kh = 0; kh < 2; kh++) {
            const uint4 ql4 = raw_load16(blkptr + hb * 64 + ((sub & 1) ? 32 : 0) + kh * 16);
#if PRELOAD_QH
            const uint4 qh4 = (kh == 0) ? qh0[j] : qh1[j];
#else
            const uint4 qh4 = raw_load16(blkptr + 128 + hb * 32 + kh * 16);
#endif
            const uint qa[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
            const uint ha[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
#pragma unroll
            for (int ww = 0; ww < 4; ww++) {
              const uchar4 qb = as_uchar4(qa[ww]);
              const uchar4 hb4 = as_uchar4(ha[ww]);
              const uchar4 v = ((qb >> nv) & m15) | (((hb4 >> qv) & m3) << 4);
              const uchar4 sv = v - c32;
              w[kh * 4 + ww] = as_uint(sv);
            }
          }
          blo[j] = (int8)((int)w[0], (int)w[1], (int)w[2], (int)w[3], 0, 0, 0, 0);
          bhi[j] = (int8)(0, 0, 0, 0, (int)w[4], (int)w[5], (int)w[6], (int)w[7]);
        }
#pragma unroll
        for (int i = 0; i < MT; i++) {
          if (i * 8 >= valid) continue;
          const int8 av = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                                  (long)(m0 + i * 8) * 4);
          const float8 asav = vload8(0, asaT + (long)g * M_stride + (long)(m0 + i * 8));
#pragma unroll
          for (int j = 0; j < NT; j++) {
            const int8 r0 = intel_sub_group_i8_i8_matrix_mad_k32(av, blo[j], zero8);
            const float8 f0 = (float8)((float)r0.s0, (float)r0.s1, (float)r0.s2, (float)r0.s3,
                                       (float)r0.s4, (float)r0.s5, (float)r0.s6, (float)r0.s7);
            acc[i][j] = mad(asav * st0[j], f0, acc[i][j]);
            const int8 r1 = intel_sub_group_i8_i8_matrix_mad_k32(av, bhi[j], zero8);
            const float8 f1 = (float8)((float)r1.s0, (float)r1.s1, (float)r1.s2, (float)r1.s3,
                                       (float)r1.s4, (float)r1.s5, (float)r1.s6, (float)r1.s7);
            acc[i][j] = mad(asav * st1[j], f1, acc[i][j]);
          }
        }
      }
    }
  }
#endif

#pragma unroll
  for (int i = 0; i < MT; i++) {
    if (i * 8 >= valid) continue;
    const int row = orow + i * 8;
#if FUSE_GU
    const int half_nt = NT / 2;
#pragma unroll
    for (int jj = 0; jj < half_nt; jj++) {
      const int col = n0 + jj * 8 + l;
      if (col >= N) continue;
      const float8 ga = acc[i][jj];
      const float8 ua = acc[i][jj + half_nt];
#define RAW_FUSE_STORE(S, FIELD) \
      do { \
        if (i * 8 + (S) < valid) { \
          const int pid = pair[row + (S)]; \
          const float gv = ga.FIELD, uv = ua.FIELD; \
          C[(long)pid * (long)out_stride + col] = (gv / (1.0f + exp(-gv))) * uv; \
        } \
      } while (0)
      RAW_FUSE_STORE(0, s0); RAW_FUSE_STORE(1, s1); RAW_FUSE_STORE(2, s2); RAW_FUSE_STORE(3, s3);
      RAW_FUSE_STORE(4, s4); RAW_FUSE_STORE(5, s5); RAW_FUSE_STORE(6, s6); RAW_FUSE_STORE(7, s7);
#undef RAW_FUSE_STORE
    }
    continue;
#endif
    if (direct) {
      long dst[8];
#pragma unroll
      for (int ss = 0; ss < 8; ss++) {
        const int pid = (i * 8 + ss < valid) ? (pair ? pair[row + ss] : (row + ss)) : 0;
        dst[ss] = (long)pid * (long)out_stride;
      }
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const int n = n0 + j * 8 + l;
        if (n >= N2) continue;
        const float8 a = acc[i][j];
        if (i * 8 + 0 < valid) C[dst[0] + n] = (float)a.s0;
        if (i * 8 + 1 < valid) C[dst[1] + n] = (float)a.s1;
        if (i * 8 + 2 < valid) C[dst[2] + n] = (float)a.s2;
        if (i * 8 + 3 < valid) C[dst[3] + n] = (float)a.s3;
        if (i * 8 + 4 < valid) C[dst[4] + n] = (float)a.s4;
        if (i * 8 + 5 < valid) C[dst[5] + n] = (float)a.s5;
        if (i * 8 + 6 < valid) C[dst[6] + n] = (float)a.s6;
        if (i * 8 + 7 < valid) C[dst[7] + n] = (float)a.s7;
      }
    } else {
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const int n = n0 + j * 8 + l;
        if (n >= N2) continue;
        const float8 a = acc[i][j];
        if (i * 8 + 0 < valid) C[(long)(row + 0) * (long)N2 + n] = (float)a.s0;
        if (i * 8 + 1 < valid) C[(long)(row + 1) * (long)N2 + n] = (float)a.s1;
        if (i * 8 + 2 < valid) C[(long)(row + 2) * (long)N2 + n] = (float)a.s2;
        if (i * 8 + 3 < valid) C[(long)(row + 3) * (long)N2 + n] = (float)a.s3;
        if (i * 8 + 4 < valid) C[(long)(row + 4) * (long)N2 + n] = (float)a.s4;
        if (i * 8 + 5 < valid) C[(long)(row + 5) * (long)N2 + n] = (float)a.s5;
        if (i * 8 + 6 < valid) C[(long)(row + 6) * (long)N2 + n] = (float)a.s6;
        if (i * 8 + 7 < valid) C[(long)(row + 7) * (long)N2 + n] = (float)a.s7;
      }
    }
  }
}
