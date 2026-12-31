// Native GGUF-layout Q4_K / IQ4_XS routed-expert gate/up DPAS kernel,
// Intel Xe-HPG (A770, 256-GRF).  Reads the raw 144-byte Q4_K / 136-byte
// IQ4_XS superblocks directly (no fused-u4 expansion copy): each task is one
// (expert, MT*8 pair rows) x (NT/2*8 channels per projection) tile, each
// 8-lane sub-group owns a column pair, and the int8 DPAS K32 builtin runs
// against the pre-quantized AP activation tile.  Q4_K groups use the native
// split-nibble byte layout (low nibble = group 2c, high = 2c+1); IQ4_XS
// groups expand the signed codebook through a packed two-value LUT in
// registers.  Scales are applied in the fp32 epilogue:
//   Q4_K : w = d*sc*q - dmin*mi  ->  asa*d*sc*dot(q) - (asa*sum_x)*dmin*mi
//   IQ4_XS: w = d*(ls-32)*lut[idx] -> asa*d*(ls-32)*dot(lut[idx])
// The fused gate/up epilogue writes silu(gate)*up at pair rows (same output
// contract as the fused u4 bank / raw Q5_K paths).
#ifndef MT
#define MT 4
#endif
#ifndef NT
#define NT 4
#endif
#ifndef QTYPE
#define QTYPE 12
#endif
#ifndef FUSE_GU
#define FUSE_GU 1
#endif

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline void q4_scale_min(uint s0, uint s1, uint s2, int sb, int* sc8, int* mi8) {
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

#if QTYPE == 23
// IQ4_XS / IQ4_NL codebook (kvalues_iq4nl) packed two signed int8 per input
// byte: low nibble is element j (low byte), high nibble element j+16.
__constant ushort kCb4Lut16[256] = {
0x8181, 0x8198, 0x81ad, 0x81bf, 0x81cf, 0x81dd, 0x81ea, 0x81f6, 0x8101, 0x810d, 0x8119, 0x8126, 0x8135, 0x8145, 0x8159, 0x8171, 0x9881, 0x9898, 0x98ad, 0x98bf, 0x98cf, 0x98dd, 0x98ea, 0x98f6, 0x9801, 0x980d, 0x9819, 0x9826, 0x9835, 0x9845, 0x9859, 0x9871, 0xad81, 0xad98, 0xadad, 0xadbf, 0xadcf, 0xaddd, 0xadea, 0xadf6, 0xad01, 0xad0d, 0xad19, 0xad26, 0xad35, 0xad45, 0xad59, 0xad71, 0xbf81, 0xbf98, 0xbfad, 0xbfbf, 0xbfcf, 0xbfdd, 0xbfea, 0xbff6, 0xbf01, 0xbf0d, 0xbf19, 0xbf26, 0xbf35, 0xbf45, 0xbf59, 0xbf71, 0xcf81, 0xcf98, 0xcfad, 0xcfbf, 0xcfcf, 0xcfdd, 0xcfea, 0xcff6, 0xcf01, 0xcf0d, 0xcf19, 0xcf26, 0xcf35, 0xcf45, 0xcf59, 0xcf71, 0xdd81, 0xdd98, 0xddad, 0xddbf, 0xddcf, 0xdddd, 0xddea, 0xddf6, 0xdd01, 0xdd0d, 0xdd19, 0xdd26, 0xdd35, 0xdd45, 0xdd59, 0xdd71, 0xea81, 0xea98, 0xeaad, 0xeabf, 0xeacf, 0xeadd, 0xeaea, 0xeaf6, 0xea01, 0xea0d, 0xea19, 0xea26, 0xea35, 0xea45, 0xea59, 0xea71, 0xf681, 0xf698, 0xf6ad, 0xf6bf, 0xf6cf, 0xf6dd, 0xf6ea, 0xf6f6, 0xf601, 0xf60d, 0xf619, 0xf626, 0xf635, 0xf645, 0xf659, 0xf671, 0x0181, 0x0198, 0x01ad, 0x01bf, 0x01cf, 0x01dd, 0x01ea, 0x01f6, 0x0101, 0x010d, 0x0119, 0x0126, 0x0135, 0x0145, 0x0159, 0x0171, 0x0d81, 0x0d98, 0x0dad, 0x0dbf, 0x0dcf, 0x0ddd, 0x0dea, 0x0df6, 0x0d01, 0x0d0d, 0x0d19, 0x0d26, 0x0d35, 0x0d45, 0x0d59, 0x0d71, 0x1981, 0x1998, 0x19ad, 0x19bf, 0x19cf, 0x19dd, 0x19ea, 0x19f6, 0x1901, 0x190d, 0x1919, 0x1926, 0x1935, 0x1945, 0x1959, 0x1971, 0x2681, 0x2698, 0x26ad, 0x26bf, 0x26cf, 0x26dd, 0x26ea, 0x26f6, 0x2601, 0x260d, 0x2619, 0x2626, 0x2635, 0x2645, 0x2659, 0x2671, 0x3581, 0x3598, 0x35ad, 0x35bf, 0x35cf, 0x35dd, 0x35ea, 0x35f6, 0x3501, 0x350d, 0x3519, 0x3526, 0x3535, 0x3545, 0x3559, 0x3571, 0x4581, 0x4598, 0x45ad, 0x45bf, 0x45cf, 0x45dd, 0x45ea, 0x45f6, 0x4501, 0x450d, 0x4519, 0x4526, 0x4535, 0x4545, 0x4559, 0x4571, 0x5981, 0x5998, 0x59ad, 0x59bf, 0x59cf, 0x59dd, 0x59ea, 0x59f6, 0x5901, 0x590d, 0x5919, 0x5926, 0x5935, 0x5945, 0x5959, 0x5971, 0x7181, 0x7198, 0x71ad, 0x71bf, 0x71cf, 0x71dd, 0x71ea, 0x71f6, 0x7101, 0x710d, 0x7119, 0x7126, 0x7135, 0x7145, 0x7159, 0x7171
};
// Four input bytes -> {low-nibble codebook word, high-nibble codebook word}
// packed into a ulong (low 32 bits = elements 0..3, high 32 = elements 16..19
// of the raw group).  Two lookups per byte produce both nibble values.
static inline ulong iq4_pair_words(uint x) {
  const uint u0 = (uint)kCb4Lut16[x & 0xffu];
  const uint u1 = (uint)kCb4Lut16[(x >> 8) & 0xffu];
  const uint u2 = (uint)kCb4Lut16[(x >> 16) & 0xffu];
  const uint u3 = (uint)kCb4Lut16[x >> 24];
  const uint lo = (u0 & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24);
  const uint hi = (u0 >> 8) | ((u1 >> 8) << 8) | ((u2 >> 8) << 16) | ((u3 >> 8) << 24);
  return (ulong)lo | ((ulong)hi << 32);
}
#endif

static inline const __global uchar* raw_col_ptr(const __global uchar* bank,
    const __global uchar* bank_b, unsigned long pstride, unsigned long pstride_b,
    int e, int row_bytes, int n0, int l, int N, int j) {
#if FUSE_GU
  const int half_nt = NT / 2;
  const int jj = j % half_nt;
  const int up = j >= half_nt;
  const int col = n0 + jj * 8 + l;
  const int cc = (col < N) ? col : (N - 1);
  const __global uchar* base = up ? bank_b : bank;
  const unsigned long stride = up ? pstride_b : pstride;
  return base + (long)e * (long)stride + (long)cc * (long)row_bytes;
#else
  const int n = n0 + j * 8 + l;
  const int nn = (n < 2 * N) ? n : (2 * N - 1);
  const int hi = (nn >= N);
  const __global uchar* base = (hi && bank_b) ? bank_b : bank;
  const unsigned long stride = (hi && bank_b) ? pstride_b : pstride;
  const int col = hi ? (nn - N) : nn;
  return base + (long)e * (long)stride + (long)col * (long)row_bytes;
#endif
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
  const int tile = task / nx;
  const int nxi = task - tile * nx;
  const int e = tile_e[tile];
  const int m0 = tile_aprow[tile];
  const int orow = tile_outrow[tile];
  const int valid = tile_valid[tile];
#if FUSE_GU
  const int n0 = nxi * ((NT / 2) * 8);
#else
  const int n0 = nxi * (NT * 8);
#endif
#if QTYPE == 12
  const int row_bytes = (K / 256) * 144;
#else
  const int row_bytes = (K / 256) * 136;
#endif
  const int8 zero8 = (int8)0;

  const __global uchar* rowp[NT];
#pragma unroll
  for (int j = 0; j < NT; j++)
    rowp[j] = raw_col_ptr(bank, bank_b, pstride, pstride_b, e, row_bytes, n0, l, N, j);
#define RAWP(J) rowp[(J)]

  float8 acc[MT][NT];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) acc[i][j] = (float8)0;

  const int nblk = K / 256;
#if QTYPE == 12
  uint4 qs0[NT], qs1[NT];
  for (int blk = 0; blk < nblk; blk++) {
    uint4 hdr[NT];
    float d4[NT], dm4[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const __global uchar* blkptr = RAWP(j) + (long)blk * 144;
      hdr[j] = *((const __global uint4*)blkptr);
      const __global half* hp = (const __global half*)blkptr;
      d4[j] = (float)hp[0];
      dm4[j] = (float)hp[1];
    }
#pragma unroll
    for (int sp = 0; sp < 4; sp++) {
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const __global uchar* qptr = RAWP(j) + (long)blk * 144 + 16 + sp * 32;
        qs0[j] = *((const __global uint4*)qptr);
        qs1[j] = *((const __global uint4*)(qptr + 16));
      }
#pragma unroll
      for (int eo = 0; eo < 2; eo++) {
        const int sb = sp * 2 + eo;
        const int g = blk * 8 + sb;
        const uint sh = eo ? 4u : 0u;
        int8 bv[NT];
        float stv[NT], ofv[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
          int sc8 = 0, mi8 = 0;
          q4_scale_min(hdr[j].y, hdr[j].z, hdr[j].w, sb, &sc8, &mi8);
          stv[j] = d4[j] * (float)sc8;
          ofv[j] = -(dm4[j] * (float)mi8);
          uint w[8];
#pragma unroll
          for (int kh = 0; kh < 2; kh++) {
            const uint4 qs4 = (kh == 0) ? qs0[j] : qs1[j];
            const uint qa[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
            for (int ww = 0; ww < 4; ww++) {
              const uint x = qa[ww];
              w[kh * 4 + ww] = (sh == 0) ? (x & 0x0F0F0F0Fu) : ((x >> 4) & 0x0F0F0F0Fu);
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
#else // QTYPE == 23 (IQ4_XS)
  for (int blk = 0; blk < nblk; blk++) {
    uint2 hdr[NT];
    float d4[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const __global uchar* blkptr = RAWP(j) + (long)blk * 136;
      hdr[j] = *((const __global uint2*)blkptr);
      const __global half* hp = (const __global half*)blkptr;
      d4[j] = (float)hp[0];
    }
#pragma unroll
    for (int ib = 0; ib < 8; ib++) {
      const int g = blk * 8 + ib;
      int8 bv[NT];
      float stv[NT];
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const uint sl = (hdr[j].y >> (4 * ib)) & 0xFu;
        const uint sh = ((hdr[j].x >> 16) >> (2 * ib)) & 3u;
        const int ls = (int)(sl | (sh << 4));
        stv[j] = d4[j] * (float)(ls - 32);
        const __global uchar* qptr = RAWP(j) + (long)blk * 136 + 8 + ib * 16;
        const uint2 a = *((const __global uint2*)qptr);
        const uint2 b = *((const __global uint2*)(qptr + 8));
        const ulong p0 = iq4_pair_words(a.x);
        const ulong p1 = iq4_pair_words(a.y);
        const ulong p2 = iq4_pair_words(b.x);
        const ulong p3 = iq4_pair_words(b.y);
        bv[j] = (int8)((int)(uint)p0, (int)(uint)p1, (int)(uint)p2, (int)(uint)p3,
                       (int)(uint)(p0 >> 32), (int)(uint)(p1 >> 32),
                       (int)(uint)(p2 >> 32), (int)(uint)(p3 >> 32));
      }
#pragma unroll
      for (int i = 0; i < MT; i++) {
        if (i * 8 >= valid) continue;
        const int8 av = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                                (long)(m0 + i * 8) * 4);
        const float8 asav = vload8(0, asaT + (long)g * M_stride + (long)(m0 + i * 8));
#pragma unroll
        for (int j = 0; j < NT; j++) {
          const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8);
          const float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                                    (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
          acc[i][j] = mad(asav * stv[j], f, acc[i][j]);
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
#define RAW4_FUSE_STORE(S, FIELD) \
      do { \
        if (i * 8 + (S) < valid) { \
          const int pid = pair[row + (S)]; \
          const float gv = ga.FIELD, uv = ua.FIELD; \
          C[(long)pid * (long)out_stride + col] = (gv / (1.0f + exp(-gv))) * uv; \
        } \
      } while (0)
      RAW4_FUSE_STORE(0, s0); RAW4_FUSE_STORE(1, s1); RAW4_FUSE_STORE(2, s2); RAW4_FUSE_STORE(3, s3);
      RAW4_FUSE_STORE(4, s4); RAW4_FUSE_STORE(5, s5); RAW4_FUSE_STORE(6, s6); RAW4_FUSE_STORE(7, s7);
#undef RAW4_FUSE_STORE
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
