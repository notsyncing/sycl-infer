// Grouped u4 x s8 DPAS gate/up expert GEMM for qwen4exp, Intel Xe-HPG (A770).
// Weights: per-expert plane bank[e]: vals [N2][K/2] nibbles (low=even K),
// f16 step [ng][N2], f16 off [ng][N2].  Activations: AP [K/4][M_stride][4]
// int8, asaT/axT [ng][M_stride] f32 (ax = asa * sum_x_group).
// DPAS is the OpenCL SG8 int8xint8 K32 builtin; nibbles (0..15) are expanded
// in registers to signed int8 (Xe-HPG also exposes the mixed s8 x u4 builtin,
// but this kernel keeps the int8 builtin).
#ifndef MT
#define MT 4
#endif
#ifndef NT
#define NT 4
#endif
#ifndef WITH_OFF
#define WITH_OFF 1
#endif
#ifndef PREUNPACK
#define PREUNPACK 0
#endif
#ifndef CORE_ONLY
#define CORE_ONLY 0
#endif
#ifndef PIPE
#define PIPE 0
#endif
#ifndef IOUTER
#define IOUTER 0
#endif
#ifndef SPLITEPI
#define SPLITEPI 0
#endif
#ifndef PIPE_SCALE_PREFETCH
#define PIPE_SCALE_PREFETCH 1
#endif
#ifndef CB4
#define CB4 0
#endif
#ifndef FUSE_GU
#define FUSE_GU 0
#endif
#ifndef DIRECT_PAIR
#define DIRECT_PAIR 0
#endif

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline uint exp16_lo(uint x) {
  uint y = x & 0xFFFFu;
  return (y & 0xFu) | ((y & 0xF0u) << 4) | ((y & 0xF00u) << 8) | ((y & 0xF000u) << 12);
}
static inline uint exp16_hi(uint x) {
  uint y = x >> 16;
  return (y & 0xFu) | ((y & 0xF0u) << 4) | ((y & 0xF00u) << 8) | ((y & 0xF000u) << 12);
}
static inline ulong spread_nibbles(uint x) {
  ulong v = (ulong)x;
  v = (v | (v << 16)) & 0x0000FFFF0000FFFFUL;
  v = (v | (v << 8)) & 0x00FF00FF00FF00FFUL;
  v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0FUL;
  return v;
}
// 16 packed u4 bytes -> 32 signed-int8 bytes (8 dwords) for one DPAS B operand.
static inline int8 unpack_u4_16(uint4 v) {
  ulong u0 = spread_nibbles(v.x), u1 = spread_nibbles(v.y);
  ulong u2 = spread_nibbles(v.z), u3 = spread_nibbles(v.w);
  return (int8)((int)(uint)u0, (int)(uint)(u0 >> 32), (int)(uint)u1, (int)(uint)(u1 >> 32),
                (int)(uint)u2, (int)(uint)(u2 >> 32), (int)(uint)u3, (int)(uint)(u3 >> 32));
}
#if CB4
// IQ4_XS / IQ4_NL codebook (kvalues_iq4nl) packed two signed int8 per input
// byte: low nibble is even k (low byte), high nibble odd k (high byte).
__constant ushort kCb4Lut16[256] = {
0x8181, 0x8198, 0x81ad, 0x81bf, 0x81cf, 0x81dd, 0x81ea, 0x81f6, 0x8101, 0x810d, 0x8119, 0x8126, 0x8135, 0x8145, 0x8159, 0x8171, 0x9881, 0x9898, 0x98ad, 0x98bf, 0x98cf, 0x98dd, 0x98ea, 0x98f6, 0x9801, 0x980d, 0x9819, 0x9826, 0x9835, 0x9845, 0x9859, 0x9871, 0xad81, 0xad98, 0xadad, 0xadbf, 0xadcf, 0xaddd, 0xadea, 0xadf6, 0xad01, 0xad0d, 0xad19, 0xad26, 0xad35, 0xad45, 0xad59, 0xad71, 0xbf81, 0xbf98, 0xbfad, 0xbfbf, 0xbfcf, 0xbfdd, 0xbfea, 0xbff6, 0xbf01, 0xbf0d, 0xbf19, 0xbf26, 0xbf35, 0xbf45, 0xbf59, 0xbf71, 0xcf81, 0xcf98, 0xcfad, 0xcfbf, 0xcfcf, 0xcfdd, 0xcfea, 0xcff6, 0xcf01, 0xcf0d, 0xcf19, 0xcf26, 0xcf35, 0xcf45, 0xcf59, 0xcf71, 0xdd81, 0xdd98, 0xddad, 0xddbf, 0xddcf, 0xdddd, 0xddea, 0xddf6, 0xdd01, 0xdd0d, 0xdd19, 0xdd26, 0xdd35, 0xdd45, 0xdd59, 0xdd71, 0xea81, 0xea98, 0xeaad, 0xeabf, 0xeacf, 0xeadd, 0xeaea, 0xeaf6, 0xea01, 0xea0d, 0xea19, 0xea26, 0xea35, 0xea45, 0xea59, 0xea71, 0xf681, 0xf698, 0xf6ad, 0xf6bf, 0xf6cf, 0xf6dd, 0xf6ea, 0xf6f6, 0xf601, 0xf60d, 0xf619, 0xf626, 0xf635, 0xf645, 0xf659, 0xf671, 0x0181, 0x0198, 0x01ad, 0x01bf, 0x01cf, 0x01dd, 0x01ea, 0x01f6, 0x0101, 0x010d, 0x0119, 0x0126, 0x0135, 0x0145, 0x0159, 0x0171, 0x0d81, 0x0d98, 0x0dad, 0x0dbf, 0x0dcf, 0x0ddd, 0x0dea, 0x0df6, 0x0d01, 0x0d0d, 0x0d19, 0x0d26, 0x0d35, 0x0d45, 0x0d59, 0x0d71, 0x1981, 0x1998, 0x19ad, 0x19bf, 0x19cf, 0x19dd, 0x19ea, 0x19f6, 0x1901, 0x190d, 0x1919, 0x1926, 0x1935, 0x1945, 0x1959, 0x1971, 0x2681, 0x2698, 0x26ad, 0x26bf, 0x26cf, 0x26dd, 0x26ea, 0x26f6, 0x2601, 0x260d, 0x2619, 0x2626, 0x2635, 0x2645, 0x2659, 0x2671, 0x3581, 0x3598, 0x35ad, 0x35bf, 0x35cf, 0x35dd, 0x35ea, 0x35f6, 0x3501, 0x350d, 0x3519, 0x3526, 0x3535, 0x3545, 0x3559, 0x3571, 0x4581, 0x4598, 0x45ad, 0x45bf, 0x45cf, 0x45dd, 0x45ea, 0x45f6, 0x4501, 0x450d, 0x4519, 0x4526, 0x4535, 0x4545, 0x4559, 0x4571, 0x5981, 0x5998, 0x59ad, 0x59bf, 0x59cf, 0x59dd, 0x59ea, 0x59f6, 0x5901, 0x590d, 0x5919, 0x5926, 0x5935, 0x5945, 0x5959, 0x5971, 0x7181, 0x7198, 0x71ad, 0x71bf, 0x71cf, 0x71dd, 0x71ea, 0x71f6, 0x7101, 0x710d, 0x7119, 0x7126, 0x7135, 0x7145, 0x7159, 0x7171
};
static inline int8 unpack_weights_16(uint4 v) {
  const uint b0 = v.x & 0xffu, b1 = (v.x >> 8) & 0xffu, b2 = (v.x >> 16) & 0xffu, b3 = v.x >> 24;
  const uint b4 = v.y & 0xffu, b5 = (v.y >> 8) & 0xffu, b6 = (v.y >> 16) & 0xffu, b7 = v.y >> 24;
  const uint b8 = v.z & 0xffu, b9 = (v.z >> 8) & 0xffu, b10 = (v.z >> 16) & 0xffu, b11 = v.z >> 24;
  const uint b12 = v.w & 0xffu, b13 = (v.w >> 8) & 0xffu, b14 = (v.w >> 16) & 0xffu, b15 = v.w >> 24;
  const uint o0 = (uint)kCb4Lut16[b0] | ((uint)kCb4Lut16[b1] << 16);
  const uint o1 = (uint)kCb4Lut16[b2] | ((uint)kCb4Lut16[b3] << 16);
  const uint o2 = (uint)kCb4Lut16[b4] | ((uint)kCb4Lut16[b5] << 16);
  const uint o3 = (uint)kCb4Lut16[b6] | ((uint)kCb4Lut16[b7] << 16);
  const uint o4 = (uint)kCb4Lut16[b8] | ((uint)kCb4Lut16[b9] << 16);
  const uint o5 = (uint)kCb4Lut16[b10] | ((uint)kCb4Lut16[b11] << 16);
  const uint o6 = (uint)kCb4Lut16[b12] | ((uint)kCb4Lut16[b13] << 16);
  const uint o7 = (uint)kCb4Lut16[b14] | ((uint)kCb4Lut16[b15] << 16);
  return (int8)((int)o0, (int)o1, (int)o2, (int)o3, (int)o4, (int)o5, (int)o6, (int)o7);
}
#else
static inline int8 unpack_weights_16(uint4 v) { return unpack_u4_16(v); }
#endif

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_gu_u4(
    const __global uchar* bank, unsigned long gp,
    const __global char* AP,
    const __global float* asaT, const __global float* axT,
    const __global int* tile_e, const __global int* tile_aprow,
    const __global int* tile_outrow, const __global int* tile_valid,
    __global float* C,
    const __global int* pair_out, int out_stride,
    const __global int* cfg,
    int K, int N2, int ng, int nx) {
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
  const int n0 = nxi * (FUSE_GU ? ((NT / 2) * 8) : (NT * 8));
  const __global uchar* wptr = bank + (long)e * (long)gp;
  const long vb = PREUNPACK ? ((long)N2 * (long)K) : ((long)N2 * (long)(K / 2));
  const long sb = (long)ng * (long)N2 * 2;
  const __global half* scp = (const __global half*)(wptr + vb);
  const __global half* ofp = (const __global half*)(wptr + vb + sb);
  const int8 zero8 = (int8)0;
#if CORE_ONLY
  int8 cacc[MT][NT];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) cacc[i][j] = (int8)0;
  for (int g = 0; g < ng; g++) {
    int8 av[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
      av[i] = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                      (long)(m0 + i * 8) * 4);
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      int nl = (n < N2) ? n : (N2 - 1);
#if PREUNPACK
      int8 b = *(__global const int8*)(wptr + (long)nl * (long)K + (long)g * 32);
#else
      const __global uint4* bp =
          (const __global uint4*)(wptr + (long)nl * (long)(K / 2) + (long)g * 16);
      int8 b = unpack_weights_16(*bp);
#endif
#pragma unroll
      for (int i = 0; i < MT; i++) {
        if (i * 8 >= valid) continue;
        cacc[i][j] = intel_sub_group_i8_i8_matrix_mad_k32(av[i], b, cacc[i][j]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < MT; i++) {
    if (i * 8 >= valid) continue;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      if (n >= N2) continue;
      int row = orow + i * 8;
      if (i * 8 + 0 < valid) C[(long)(row + 0) * N2 + n] = (float)cacc[i][j].s0;
      if (i * 8 + 1 < valid) C[(long)(row + 1) * N2 + n] = (float)cacc[i][j].s1;
      if (i * 8 + 2 < valid) C[(long)(row + 2) * N2 + n] = (float)cacc[i][j].s2;
      if (i * 8 + 3 < valid) C[(long)(row + 3) * N2 + n] = (float)cacc[i][j].s3;
      if (i * 8 + 4 < valid) C[(long)(row + 4) * N2 + n] = (float)cacc[i][j].s4;
      if (i * 8 + 5 < valid) C[(long)(row + 5) * N2 + n] = (float)cacc[i][j].s5;
      if (i * 8 + 6 < valid) C[(long)(row + 6) * N2 + n] = (float)cacc[i][j].s6;
      if (i * 8 + 7 < valid) C[(long)(row + 7) * N2 + n] = (float)cacc[i][j].s7;
    }
  }
#else
  float8 acc[MT][NT];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) acc[i][j] = (float8)0;
#if PIPE
#define DPAS_LOAD_GROUP(RB, SV, OFV, GG) do { \
    for (int j = 0; j < NT; j++) { \
      int n = n0 + j * 8 + l; \
      int nl = (n < N2) ? n : (N2 - 1); \
      const __global uint4* bp = \
          (const __global uint4*)(wptr + (long)nl * (long)(K / 2) + (long)(GG) * 16); \
      RB[j] = *bp; \
      if (PIPE_SCALE_PREFETCH) { \
        SV[j] = (float)scp[(long)(GG) * N2 + nl]; \
        OFV[j] = (float)ofp[(long)(GG) * N2 + nl]; \
      } \
    } \
  } while (0)
#if IOUTER
#define DPAS_COMPUTE_GROUP(RB, SV, OFV, GG) do { \
    int8 bv[NT]; \
    for (int j = 0; j < NT; j++) bv[j] = unpack_weights_16(RB[j]); \
    for (int i = 0; i < MT; i++) { \
      if (i * 8 >= valid) continue; \
      int8 av = *(__global const int8*)(AP + (long)((GG) * 8 + l) * (long)M_stride * 4 + \
                                        (long)(m0 + i * 8) * 4); \
      float8 asav = vload8(0, asaT + (long)(GG) * M_stride + (long)(m0 + i * 8)); \
      float8 axv = vload8(0, axT + (long)(GG) * M_stride + (long)(m0 + i * 8)); \
      for (int j = 0; j < NT; j++) { \
        int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv[j], zero8); \
        float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3, \
                            (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7); \
        float stv_ = SV[j]; \
        float ofv_ = OFV[j]; \
        if (!PIPE_SCALE_PREFETCH) { \
          int n_ = n0 + j * 8 + l; \
          int nl_ = (n_ < N2) ? n_ : (N2 - 1); \
          stv_ = (float)scp[(long)(GG) * N2 + nl_]; \
          ofv_ = (float)ofp[(long)(GG) * N2 + nl_]; \
        } \
        float8 t = asav * stv_; \
        acc[i][j] = mad(t, f, acc[i][j]); \
        acc[i][j] = mad(axv, ofv_, acc[i][j]); \
      } \
    } \
  } while (0)
#else
#define DPAS_COMPUTE_GROUP(RB, SV, OFV, GG) do { \
    int8 av[MT]; \
    float8 asav[MT]; \
    float8 axv[MT]; \
    for (int i = 0; i < MT; i++) { \
      if (i * 8 >= valid) continue; \
      av[i] = *(__global const int8*)(AP + (long)((GG) * 8 + l) * (long)M_stride * 4 + \
                                      (long)(m0 + i * 8) * 4); \
      asav[i] = vload8(0, asaT + (long)(GG) * M_stride + (long)(m0 + i * 8)); \
      axv[i] = vload8(0, axT + (long)(GG) * M_stride + (long)(m0 + i * 8)); \
    } \
    for (int j = 0; j < NT; j++) { \
      int8 b = unpack_weights_16(RB[j]); \
      float st = SV[j]; \
      float of = OFV[j]; \
      if (!PIPE_SCALE_PREFETCH) { \
        int n_ = n0 + j * 8 + l; \
        int nl_ = (n_ < N2) ? n_ : (N2 - 1); \
        st = (float)scp[(long)(GG) * N2 + nl_]; \
        of = (float)ofp[(long)(GG) * N2 + nl_]; \
      } \
      for (int i = 0; i < MT; i++) { \
        if (i * 8 >= valid) continue; \
        int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av[i], b, zero8); \
        float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3, \
                            (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7); \
        float8 t = asav[i] * st; \
        acc[i][j] = mad(t, f, acc[i][j]); \
        acc[i][j] = mad(axv[i], of, acc[i][j]); \
      } \
    } \
  } while (0)
#endif
#if PIPE == 2
  uint4 r0[NT], r1[NT], r2[NT], r3[NT];
  float st0[NT], of0[NT], st1[NT], of1[NT];
  float st2[NT], of2[NT], st3[NT], of3[NT];
  if (ng > 0) {
    DPAS_LOAD_GROUP(r0, st0, of0, 0);
    if (ng > 1) DPAS_LOAD_GROUP(r1, st1, of1, 1);
    if (ng > 2) DPAS_LOAD_GROUP(r2, st2, of2, 2);
    if (ng > 3) DPAS_LOAD_GROUP(r3, st3, of3, 3);
    for (int g = 0; g < ng; g += 4) {
      if (g < ng) {
        DPAS_COMPUTE_GROUP(r0, st0, of0, g);
        if (g + 4 < ng) DPAS_LOAD_GROUP(r0, st0, of0, g + 4);
      }
      if (g + 1 < ng) {
        DPAS_COMPUTE_GROUP(r1, st1, of1, g + 1);
        if (g + 5 < ng) DPAS_LOAD_GROUP(r1, st1, of1, g + 5);
      }
      if (g + 2 < ng) {
        DPAS_COMPUTE_GROUP(r2, st2, of2, g + 2);
        if (g + 6 < ng) DPAS_LOAD_GROUP(r2, st2, of2, g + 6);
      }
      if (g + 3 < ng) {
        DPAS_COMPUTE_GROUP(r3, st3, of3, g + 3);
        if (g + 7 < ng) DPAS_LOAD_GROUP(r3, st3, of3, g + 7);
      }
    }
  }
#else
  uint4 r0[NT], r1[NT];
  float st0[NT], of0[NT], st1[NT], of1[NT];
  if (ng > 0) {
    DPAS_LOAD_GROUP(r0, st0, of0, 0);
    int g = 0;
    for (; g + 1 < ng; g += 2) {
      DPAS_LOAD_GROUP(r1, st1, of1, g + 1);
      DPAS_COMPUTE_GROUP(r0, st0, of0, g);
      if (g + 2 < ng) DPAS_LOAD_GROUP(r0, st0, of0, g + 2);
      DPAS_COMPUTE_GROUP(r1, st1, of1, g + 1);
    }
    if (g < ng) DPAS_COMPUTE_GROUP(r0, st0, of0, g);
  }
#endif
#undef DPAS_LOAD_GROUP
#undef DPAS_COMPUTE_GROUP
#elif SPLITEPI
  for (int g = 0; g < ng; g++) {
    int8 b[NT];
    float stv[NT];
    float ofv[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      int nl = (n < N2) ? n : (N2 - 1);
      const __global uint4* bp =
          (const __global uint4*)(wptr + (long)nl * (long)(K / 2) + (long)g * 16);
      b[j] = unpack_weights_16(*bp);
      stv[j] = (float)scp[(long)g * N2 + nl];
      ofv[j] = (float)ofp[(long)g * N2 + nl];
    }
    int8 av[MT];
    float8 asav[MT], axv[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
      av[i] = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                      (long)(m0 + i * 8) * 4);
      asav[i] = vload8(0, asaT + (long)g * M_stride + (long)(m0 + i * 8));
      axv[i] = vload8(0, axT + (long)g * M_stride + (long)(m0 + i * 8));
    }
    int8 rr[MT][NT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
#pragma unroll
      for (int j = 0; j < NT; j++)
        rr[i][j] = intel_sub_group_i8_i8_matrix_mad_k32(av[i], b[j], zero8);
    }
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
#pragma unroll
      for (int j = 0; j < NT; j++) {
        int8 r = rr[i][j];
        float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                            (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
        float8 t = asav[i] * stv[j];
        acc[i][j] = mad(t, f, acc[i][j]);
        acc[i][j] = mad(axv[i], ofv[j], acc[i][j]);
      }
    }
  }
#elif IOUTER
  for (int g = 0; g < ng; g++) {
    int8 b[NT];
    float stv[NT];
#if WITH_OFF
    float ofv[NT];
#endif
#pragma unroll
    for (int j = 0; j < NT; j++) {
#if FUSE_GU
      const int half_nt = NT / 2;
      const int jj = j % half_nt;
      const int up = j >= half_nt;
      int n = n0 + jj * 8 + l + (up ? (N2 / 2) : 0);
#else
      int n = n0 + j * 8 + l;
#endif
      int nl = (n < N2) ? n : (N2 - 1);
#if PREUNPACK
      b[j] = *(__global const int8*)(wptr + (long)nl * (long)K + (long)g * 32);
#else
      const __global uint4* bp =
          (const __global uint4*)(wptr + (long)nl * (long)(K / 2) + (long)g * 16);
      b[j] = unpack_weights_16(*bp);
#endif
      stv[j] = (float)scp[(long)g * N2 + nl];
#if WITH_OFF
      ofv[j] = (float)ofp[(long)g * N2 + nl];
#endif
    }
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
      int8 av = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                        (long)(m0 + i * 8) * 4);
      float8 asav = vload8(0, asaT + (long)g * M_stride + (long)(m0 + i * 8));
#if WITH_OFF
      float8 axv = vload8(0, axT + (long)g * M_stride + (long)(m0 + i * 8));
#endif
      int8 rr[NT];
#pragma unroll
      for (int j = 0; j < NT; j++)
        rr[j] = intel_sub_group_i8_i8_matrix_mad_k32(av, b[j], zero8);
#pragma unroll
      for (int j = 0; j < NT; j++) {
        int8 r = rr[j];
        float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                            (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
        float8 t = asav * stv[j];
        acc[i][j] = mad(t, f, acc[i][j]);
#if WITH_OFF
        acc[i][j] = mad(axv, ofv[j], acc[i][j]);
#endif
      }
    }
  }
#else
  for (int g = 0; g < ng; g++) {
    int8 av[MT];
    float8 asav[MT];
#if WITH_OFF
    float8 axv[MT];
#endif
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
      av[i] = *(__global const int8*)(AP + (long)(g * 8 + l) * (long)M_stride * 4 +
                                      (long)(m0 + i * 8) * 4);
      asav[i] = vload8(0, asaT + (long)g * M_stride + (long)(m0 + i * 8));
#if WITH_OFF
      axv[i] = vload8(0, axT + (long)g * M_stride + (long)(m0 + i * 8));
#endif
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      int nl = (n < N2) ? n : (N2 - 1);
#if PREUNPACK
      int8 b = *(__global const int8*)(wptr + (long)nl * (long)K + (long)g * 32);
#else
      const __global uint4* bp =
          (const __global uint4*)(wptr + (long)nl * (long)(K / 2) + (long)g * 16);
      int8 b = unpack_weights_16(*bp);
#endif
      float st = (float)scp[(long)g * N2 + nl];
#if WITH_OFF
      float of = (float)ofp[(long)g * N2 + nl];
#endif
#pragma unroll
      for (int i = 0; i < MT; i++) {
        if (i * 8 >= valid) continue;
        int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av[i], b, zero8);
        float8 f = (float8)((float)r.s0, (float)r.s1, (float)r.s2, (float)r.s3,
                            (float)r.s4, (float)r.s5, (float)r.s6, (float)r.s7);
#if WITH_OFF
        float8 t = asav[i] * st;
        acc[i][j] = mad(t, f, acc[i][j]);
        acc[i][j] = mad(axv[i], of, acc[i][j]);
#else
        float8 t = asav[i] * st;
        acc[i][j] = mad(t, f, acc[i][j]);
#endif
      }
    }
  }
#endif
#pragma unroll
  for (int i = 0; i < MT; i++) {
    if (i * 8 >= valid) continue;
    const int row = orow + i * 8;
#if FUSE_GU
    long dstb[8];
#pragma unroll
    for (int ss = 0; ss < 8; ss++)
      dstb[ss] = (i * 8 + ss < valid)
                     ? (long)pair_out[row + ss] * (long)out_stride
                     : 0L;
    const int half_nt = NT / 2;
#pragma unroll
    for (int jj = 0; jj < half_nt; jj++) {
      const int col = n0 + jj * 8 + l;
      if (col >= N2 / 2) continue;
      const float8 ga = acc[i][jj];
      const float8 ua = acc[i][jj + half_nt];
#define U4_FUSE_STORE(S, FIELD) \
      do { \
        if (i * 8 + (S) < valid) { \
          const float gv = ga.FIELD, uv = ua.FIELD; \
          C[dstb[S] + col] = (gv / (1.0f + exp(-gv))) * uv; \
        } \
      } while (0)
      U4_FUSE_STORE(0, s0); U4_FUSE_STORE(1, s1); U4_FUSE_STORE(2, s2); U4_FUSE_STORE(3, s3);
      U4_FUSE_STORE(4, s4); U4_FUSE_STORE(5, s5); U4_FUSE_STORE(6, s6); U4_FUSE_STORE(7, s7);
#undef U4_FUSE_STORE
    }
#elif DIRECT_PAIR
    long dstb[8];
#pragma unroll
    for (int ss = 0; ss < 8; ss++)
      dstb[ss] = (i * 8 + ss < valid)
                     ? (long)pair_out[row + ss] * (long)out_stride
                     : 0L;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      if (n >= N2) continue;
      if (i * 8 + 0 < valid) C[dstb[0] + n] = acc[i][j].s0;
      if (i * 8 + 1 < valid) C[dstb[1] + n] = acc[i][j].s1;
      if (i * 8 + 2 < valid) C[dstb[2] + n] = acc[i][j].s2;
      if (i * 8 + 3 < valid) C[dstb[3] + n] = acc[i][j].s3;
      if (i * 8 + 4 < valid) C[dstb[4] + n] = acc[i][j].s4;
      if (i * 8 + 5 < valid) C[dstb[5] + n] = acc[i][j].s5;
      if (i * 8 + 6 < valid) C[dstb[6] + n] = acc[i][j].s6;
      if (i * 8 + 7 < valid) C[dstb[7] + n] = acc[i][j].s7;
    }
#else
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      if (n >= N2) continue;
      if (i * 8 + 0 < valid) C[(long)(row + 0) * N2 + n] = acc[i][j].s0;
      if (i * 8 + 1 < valid) C[(long)(row + 1) * N2 + n] = acc[i][j].s1;
      if (i * 8 + 2 < valid) C[(long)(row + 2) * N2 + n] = acc[i][j].s2;
      if (i * 8 + 3 < valid) C[(long)(row + 3) * N2 + n] = acc[i][j].s3;
      if (i * 8 + 4 < valid) C[(long)(row + 4) * N2 + n] = acc[i][j].s4;
      if (i * 8 + 5 < valid) C[(long)(row + 5) * N2 + n] = acc[i][j].s5;
      if (i * 8 + 6 < valid) C[(long)(row + 6) * N2 + n] = acc[i][j].s6;
      if (i * 8 + 7 < valid) C[(long)(row + 7) * N2 + n] = acc[i][j].s7;
    }
#endif
  }
#endif
}

// Adds sum_g axT[g][row] * off[g][col] to C (the per-group offset term).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_add_off(
    const __global uchar* bank, unsigned long gp,
    const __global float* axT, int M_stride,
    const __global int* tile_e, const __global int* tile_aprow,
    const __global int* tile_outrow, const __global int* tile_valid,
    __global float* C,
    int K, int N2, int ng, int ntiles, int nx) {
  const int l = get_sub_group_local_id();
  const int sgid = get_sub_group_id();
  const int nsub = get_num_sub_groups();
  const int task = (int)get_group_id(0) * nsub + sgid;
  if (task >= ntiles * nx) return;
  const int tile = task / nx;
  const int nxi = task - tile * nx;
  const int e = tile_e[tile];
  const int m0 = tile_aprow[tile];
  const int orow = tile_outrow[tile];
  const int valid = tile_valid[tile];
  const int n0 = nxi * (NT * 8);
  const __global uchar* wptr = bank + (long)e * (long)gp;
  const long vb = PREUNPACK ? ((long)N2 * (long)K) : ((long)N2 * (long)(K / 2));
  const long sb = (long)ng * (long)N2 * 2;
  const __global half* ofp = (const __global half*)(wptr + vb + sb);
  float8 offacc[MT][NT];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) offacc[i][j] = (float8)0;
  for (int g = 0; g < ng; g++) {
#if NT > 0
    float of[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      int nl = (n < N2) ? n : (N2 - 1);
      of[j] = (float)ofp[(long)g * N2 + nl];
    }
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if (i * 8 >= valid) continue;
      float8 ax8 = vload8(0, axT + (long)g * M_stride + (long)(m0 + i * 8));
#pragma unroll
      for (int j = 0; j < NT; j++) offacc[i][j] += of[j] * ax8;
    }
#endif
  }
#pragma unroll
  for (int i = 0; i < MT; i++) {
    if (i * 8 >= valid) continue;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      if (n >= N2) continue;
      int row = orow + i * 8;
      float8 v = offacc[i][j];
      if (i * 8 + 0 < valid) C[(long)(row + 0) * N2 + n] += v.s0;
      if (i * 8 + 1 < valid) C[(long)(row + 1) * N2 + n] += v.s1;
      if (i * 8 + 2 < valid) C[(long)(row + 2) * N2 + n] += v.s2;
      if (i * 8 + 3 < valid) C[(long)(row + 3) * N2 + n] += v.s3;
      if (i * 8 + 4 < valid) C[(long)(row + 4) * N2 + n] += v.s4;
      if (i * 8 + 5 < valid) C[(long)(row + 5) * N2 + n] += v.s5;
      if (i * 8 + 6 < valid) C[(long)(row + 6) * N2 + n] += v.s6;
      if (i * 8 + 7 < valid) C[(long)(row + 7) * N2 + n] += v.s7;
    }
  }
}
