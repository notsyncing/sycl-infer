#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef MT
#define MT 4
#endif
#ifndef NT
#define NT 4
#endif
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_f16_dpas(const __global int* AP, const __global half* B, __global float* C,
                            int M, int N, int K, int Mp, const __global int* olim, int k0, int qkflag, int addc) {
  const int l = get_sub_group_local_id();
  const int sgid = get_sub_group_id();
  const int nsub = get_num_sub_groups();
  const int task = (int)get_group_id(0) * nsub + sgid;
  const int tileM = MT * 8, tileN = NT * 8;
  const int ntN = (N + tileN - 1) / tileN;
  const int ntM = (M + tileM - 1) / tileM;
  if (task >= ntM * ntN) return;
  const int m0 = (task / ntN) * tileM;
  const int n0 = (task % ntN) * tileN;
  int ng = K / 16;
  if (olim) {
    int maxlim = 0;
    const int rend = (m0 + tileM < M) ? (m0 + tileM) : M;
    for (int r = m0; r < rend; r++) {
      int v = olim[r];
      if (v > maxlim) maxlim = v;
    }
    const int rel = maxlim - k0;
    if (rel <= 0) return;
    if (qkflag) {
      if (n0 >= rel) return;
    } else {
      const int ngk = (rel + 15) / 16;
      if (ngk < ng) ng = ngk;
      if (ng <= 0) return;
    }
  }
  float8 acc[MT][NT];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) acc[i][j] = (float8)(0.f);
  for (int g = 0; g < ng; g++) {
    int8 av[MT];
#pragma unroll
    for (int i = 0; i < MT; i++)
      av[i] = *(__global const int8*)(AP + (size_t)(g * 8 + l) * (size_t)Mp + (size_t)(m0 + i * 8));
    int8 bv[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      bv[j] = (n < N) ? *(__global const int8*)(B + (size_t)n * (size_t)K + g * 16) : (int8)0;
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int j = 0; j < NT; j++)
        acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(av[i], bv[j], acc[i][j]);
  }
#pragma unroll
  for (int i = 0; i < MT; i++) {
    int rbase = m0 + i * 8;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      int n = n0 + j * 8 + l;
      if (n < N) {
#define STORE_ROW(S) \
        if (rbase + (S) < M) { \
          if (addc) C[(size_t)(rbase + (S)) * N + n] += acc[i][j].s##S; \
          else C[(size_t)(rbase + (S)) * N + n] = acc[i][j].s##S; \
        }
        STORE_ROW(0) STORE_ROW(1) STORE_ROW(2) STORE_ROW(3)
        STORE_ROW(4) STORE_ROW(5) STORE_ROW(6) STORE_ROW(7)
#undef STORE_ROW
      }
    }
  }
}
