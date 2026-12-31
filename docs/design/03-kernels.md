# 设计 03：SYCL Kernel 库与 CPU kernel 库

覆盖 `src/backend/gpu/kernels/` 下所有 SYCL kernel 与 `kernel_utils.h`；CPU 后端的同构主机实现
在 `src/backend/cpu/kernels/`（见 §14）。公开启动 API 见 `kernels.h`；量化数学与 SIn/DP4A
见 [02-quantization.md](02-quantization.md)；kernel 如何被编排见 [04-engine.md](04-engine.md)。

---

## 1. 组织约定

* **一个 kernel 一个编译单元**（`.cpp`），kernel 体不放进头文件。
* 启动函数声明在 `kernels.h`，命名 `*_launch`。
* 共享设备辅助在 `kernel_utils.h` 的 `si::kd` 命名空间。
* 典型前缀：

```cpp
#include "kernels.h"
#include "kernel_utils.h"
namespace si {
using namespace sycl;
using namespace si::kd;
...
}
```

* 所有 kernel 从 host-USM 的 `step_info*` 读逐步状态（图重放安全），见
  [04-engine.md](04-engine.md)。**逐步状态一个都不许在主机侧读**：那是图捕获时会被冻结成 0 的量
  （`xq.cpp` 的注释与 `embed_launch` 的固定网格都是同一原因）。
* 启动函数里的设备查询一律走缓存（见 §1.3）。

### 1.1 `step_info` 与 `gemv_seg`

```cpp
struct step_info {                 // kernels.h:76-119
    int32_t n_rows, n_real, tpb;   // 行数、每行 token 数、每行 buffer 的 token 槽数
    int32_t n_real_row[kMaxB];     // 模式 2 每行真实 token 数（最后一行可不足 kMaxT）；0 = 用 n_real
    int32_t pos[kMaxB], slot[kMaxB], active[kMaxB];
    int32_t tokens[kMaxB * kMaxT];
    int32_t pc_active, pc_stride; float * pc_base;   // 前缀缓存快照
    int32_t pc_row_slot[kPcMapLen];
    int32_t mtp_dt, mtp_dry;       // MTP：逐 token 快照 / dry verify（算但不写回递归状态）
    int32_t mrope_on, mrope_sections[4];             // 多模态
    int32_t mrope[4*kMaxB*kMaxT];
    const float * img_embd; int32_t img_row[kMaxB*kMaxT];
};
```

**`n_real_row` 是模式 2 的一部分**：chunk-batched prefill 的最后一行可以是部分行，因此每个"这一行有多少
个真实 token"的判断都必须走 `row_nr(info, r)`（`kernel_utils.h:127-130`，`n_real_row[r] > 0 ? n_real_row[r]
: n_real`），而不是直接读 `info->n_real`。漏掉它就是 mode-2 prefill 的老 bug：`embed`/`attn`/`gdn`/`conv`
多算一段 token，行缓冲里留下一段陈旧状态。

`gemv_seg`（`kernels.h:36-73`）描述一个权重矩阵的应用：`w/type/K/n_rows/dev`、输入 `x/x_stride`（可选
`act_up` 做 `silu(x)*up`）、输出 `out/out_stride`（可选 `residual`）、`alpha`、可选 fp32 `meta32`
（预先抽好的 per-32 `(scale, min)`，让 decode GEMV 跳过 6-bit scale 解码），三条互斥的权重来源字段：
SIn int8 的 `w8`（配 `x8/xmeta/xsumq`，见 §5.3）、oneDNN 转换后的 `wi8/wsc`（行主序 int8 + 每行一个
fp32 scale，M=1 解码直接读，见 §5.2）、`w_raw`（原始 GGUF 字节，只给 `PF_MTP_LAYER_EXACT` 的 fp32
参考路径用，因为它必须跟着 segment 走：`seg_plan` 按 `(device, type)` 排序，按位置绑定会把张量接到
错的 segment 上），以及 CPU 专有的 `i8`（真值时 CPU 直接从 `w` 指向的 GGUF block 做整数点积）。

### 1.2 `kernel_utils.h` 共享辅助

| 辅助 | 作用 |
|---|---|
| `silu_f` / `sigmoid_f` | 激活函数 |
| `vload<V>` / `vstore<V>` | `__builtin_assume_aligned` 对齐向量访问 |
| `kv_ld` / `kv_st` / `kv_ld4` | 按 KV 存储类型读/写元素（`kv_ld4` 读 float4） |
| `i8_quant` | round + clamp 到 ±127 |
| `kv_row_data` / `kv_row_scales` | `[block][kv head][token][head_dim]` 数据/scale 行指针 |
| `fast_h2f` | 快速 fp16→fp32（次正规/特殊值回退） |
| `w8_sw_mw` / `w8_group_expand` / `w8_xword` | SIn 权重读取/展开 |
| `dequant_sb_lane_typed` 等 | 256 元素 super-block 的按 lane 反量化 |
| `superblock_bytes` | ggml 类型 → super-block 字节数 |
| `sg_sum` / `sg_sum_i` / `sg_max` | 编译期宽度 32 的子组归约（运行时 `get_local_range()` 曾使 GDN 慢 2×） |
| `dot4` / `mul4` / `fma4` | float4 运算 |
| `row_nr(info, r)` | 模式 2 的真实 token 数（见 §1.1） |
| `gemm_ws(queue&, size_t)` | 进程级 split-K workspace（定义在 `dp4a_common.cpp`） |

### 1.3 设备 profile：launcher 的形状从哪里来

**规则：在一张卡上实测出来的常量不进使用点，进那张卡的 profile；使用点在 launcher 里按
它即将提交的队列问 `si::dev::for_queue(q)`（进程级诊断/启动路径才用 `si::dev::active()`）。**
`profile` 结构在 `src/device/device_profile.h`，一张卡一个文件（`src/device/profiles/<card>.cpp`）
加注册表一行（`src/device/device_registry.cpp` 的 `kDevices[]`）——注册、选择与 fallback 机制见
[architecture.md](../architecture.md)，这里只讲 kernel 这一侧怎么取值。

| 组 | 字段 | 读点 | 作用 |
|---|---|---|---|
| `shape.*` | `rmsnorm_wg` | `rmsnorm_launch`（`gpu/kernels/rmsnorm.cpp`） | 每行一个工作组；选 1024/512/256/128 哪个实例化 |
| | `gemv_rows_per_wg` | `gpu/kernels/gemv.cpp`（向量化 decode GEMV） | 向量化 decode GEMV 每组的行数 |
| | `w4_rows_per_wg` | `w4_gemv.cpp` 的 `w4_rb_for(q)` | u4 / i8-grouped / cb4 decode GEMV 的 `RB`（每工作组行数）；只有 8/16/32 实例化，其他值夹到最近的一档 |
| | `q8_rows` / `f32_rows` | `gemv.cpp` 的 Q8_0 / F32 窄形状 split 判据 | 输出行数低于该值才 K-split；高于它通用（不切）kernel 更快 |
| | `gdn_cols` / `gdn_warps_per_wg` / `gdn_vec_max_rows` | `gdn_launch` 里读 `gdn_cols`/`gdn_warps_per_wg`/`gdn_vec_max_rows` 处（`gpu/kernels/gdn.cpp`） | GDN 每 warp 的状态行数、每组 warp 数、float4 变体的 `n_real` 门槛 |
| `occ.*` | `warps_per_eu_x2` | `engine.cpp`（decode split 推导处） | decode attention 的 K-split：`dec_splits = (wpe/2)*EUs/n_head`，向下取 8 的倍数、下限 8、上限 `kMaxDecSplits` |
| `split.*` | `gemv_rows` / `max` | `dp4a_gemv_launch` 读 `split.gemv_rows`/`split.max` 处 | decode GEMV：`N <= 2*gemv_rows` 时切 K，`S = ceil(gemv_rows/N)`，上限 `max`；`max` 同时是 Q8_0/F32 窄形状 split 的 WPR |
| | `gemm_rows` / `max` | `dp4a_gemm_launch` 读 `split.gemm_rows`/`split.max` 处 | 同上，prefill row GEMM（仅 `TB==32 && N<=8192`） |
| `slm.*` | `budget_bytes` | `w4_gemv.cpp` 的 `fits(RB)` 判据 | staging tile 的 `fits(RB)` 判据；48 KB 是在 64 KB 硬件上限下的**主动预留** |
| `moe.*` | `cfg_gate` / `cfg_down` / `cfg_dec` | `moe.cpp` 的 `moe_cfg_for(q, down, dec)` | 分组 expert GEMM 的 tile case（寄存器预算 sweep 的编号）；`cfg_dec = 0` 是 auto（单 token 一行、批式两行） |
| | `flat` / `flat_dec` | `moe_grp_gate_up_launch` 的 `profile_flag` | 行 tile 放进 grid（prefill / decode） |
| | `dp4a` / `dp4a_dec` | `graph.cpp` 的 `moe_call`（按本层队列解析） | 分组 dp4a expert GEMM（prefill / decode） |
| | `upload_ring` / `pf_wmin` | `src/engine/arch/qwen4exp/forward.cpp` 的 `q4_upload_init` / 两遍 prefill | qwen4exp 的 pinned expert-upload ring 槽数、两遍 prefill 的最小 workspace |
| | `row_gemv` / `tiled` | `moe.cpp` | Xe2 的 warp-per-row 单 token expert GEMV / tiled fp32-SLM prefill expert GEMM |
| | `gu_tile` / `dn_tile` | banked prefill expert GEMM | 每卡实测的 gate/up 与 down M（0 = 代价模型） |
| | `w4_qfuse` | 窄 dense GEMV | 把 M=1 的激活量化融进 u4 GEMV（Arc 140V 默认开） |
| | `sb128` | `moe.cpp` 的 `moe_grp_go`（decode） | 分组 dp4a expert GEMM 用 128-byte superblock 读取（Q4_K decode；默认关，`PF_MOE_SB128` 是 A/B） |
| | `cfg_dec_multi` | `moe.cpp` 的 `moe_grp_go`（multi-pair decode） | 多对路由的 decode tile（A770 62 = 两行 HLOAD；0/其它回落单行；`PF_MOE_CFG_DEC_MULTI`） |
| | `guq5_hload` | `moe.cpp` 的 Q5_K gate/up FUSE 分支 | raw Q5_K gate/up 将 superblock 提到寄存器（FUSE=2 HLOAD；A770 1，`PF_Q4_GUQ5_HLOAD`） |
| | `q5_dp4a` / `q5_dp4a_bm` / `q5_dp4a_bn` | `moe_q5_dp4a.cpp` | raw Q5_K gate/up+down 的 DP4A 分块 prefill（A770 1/64/128；Iris/140V 0/32/256；env `PF_MOE_Q5_DP4A[_BM|_BN]`） |
| | `q6_dp4a` | `moe_q6_dp4a.cpp` | raw Q6_K down 的 DP4A 分块 prefill（A770 1；行 BM/BN 复用 `q5_dp4a_*`；env `PF_MOE_Q6_DP4A`） |
| | `u4_fuse` | `moe_grp_u4_fused_launch` | 融合 u4/cb4 gate+up prefill（A770 1；env `PF_MOE_U4_FUSE`，逐位等同两次发射） |
| | `gu_siluq_wg` | fused u4/cb4 decode gate/up+silu+quant | 工作组宽度（A770 1024，Iris/140V 512；`PF_Q4_GUQ_WG`） |
| | `vfy_gu_ord` | `expert.cpp` 的 CSR 对序 u4 gate/up | MTP verify 按 pair-major CSR 网格发射（A770 1；`PF_Q4_VERIFY_GU_ORD`） |
| | `vfy_shared_gu_nc` / `vfy_shared_dn_nc` | `q4_verify.cpp` | verify shared gate/up 与 down 的每工作组列数（A770 8/32，其它 0 = 不启用；`PF_Q4_VFY_SHARED_GU_NC`/`_DN_NC`） |
| `decode.*` | `verify_sg` / `vfy_hc_up` | `q4_verify.cpp` / `forward.cpp` | MTP verify grouped-int8 子组宽（A770 16，Iris/140V/未知 8；SG16 与 SG8 逐位相同；`PF_Q4_VERIFY_SG`）/ verify HC up+mix+inject 融合（A770 1；`PF_Q4_VFY_HC_UP`） |
| `attn.*` | `vec` / `dec_group` | `gpu/kernels/attn.cpp` | 向量化经典 kernel / 分组 decode kernel 的默认（后者两卡都是 off，但理由相反，见 §7.4） |
| | `xmx` / `xmx_min_keys` | `attn_xmx.cpp` | oneDNN prefill attention 开关与键数门槛 |
| | `xmx_gather_red` / `xmx_gather_red_max` | `attn_xmx.cpp` | gather 一级 max 归约的工作组数与上限 |
| | `xmx_gather_q` | `attn_xmx.cpp` | gather 二级的每 key 行 lane 数（`PF_XMX_GQ` 的默认） |
| | `vit_tile` | `vit.cpp` 的 `vit_attn_launch` | 视觉塔 attention tile（70 = ILP 48/32/1024 SG16；0 = 512 线程回退） |
| | `dflash_slices` | `dflash.cpp` 的 `df_topk_launch` | DFlash2 top-k 每行 slice 数（默认 8） |
| | `split_keys` | `graph.cpp`（`PF_ATTN_SPLIT_KEYS` 的默认值来源） | prefill attention 每个 split 的键数 |
| | `qsa_dec_nsp` / `qsa_topk_single_max_pools` | `qsa.cpp` 与 `engine/arch/qwen4exp/qsa.cpp` | QSA 稀疏 decode split 数（A770 96；0 = 旧 `dec_splits` 推导；`PF_QSA_DEC_NSP`）/ 单工作组 top-k 的 pool 数上限（A770 32768 = 128k 深度；`PF_QSA_TOPK_SINGLE_MAX`） |
| `wt.*` | `w4` / `k5` / `cb4` | `engine.cpp` | 原生 u4 / 5-bit / codebook 存储的默认 |
| | `dp4a` / `gemm_dnnl` / `nat_gemm` | `engine.cpp` / `dnnl_gemm.cpp` | int8 GEMM、oneDNN prefill GEMM、批量原生 GEMM 的每卡默认 |
| | `dpas_in_gemm` | `dnnl_gemm.cpp` | 手写 ESIMD DPAS GEMM 的开关（实测 37x 慢，默认关） |
| `hw.*` | `compute_units` | `engine.cpp` | SYCL 查不到 EU 数时的兜底 |
| | `max_work_group_size` | `device_registry.cpp` 的 `max_wg` 兜底 | `wg_clamped()` 的兜底 |
| | `has_dpas` / `sub_group8` | `has_dpas_for_queue` / `nat_gemm_launch` | XMX/DPAS 能力与 8 宽子组是否存在（Xe2 只有 16/32） |

四条规矩：

1. **env 覆盖 profile，profile 值才是实测的那个**：一律写成 `e ? atoi(e) : dp.<field>`（如
   `attn.cpp`），顺序不要反——一个从未被实测过的 env 默认值就是 bug。注意 `profile_int()`
   会把 env 的 `0` 当成"未设置"；`moe.cfg_dec`（0 = auto）和 `PF_Q4_F32_SPLIT`（0 = off）
   这类字段要读原始 env 并用 `-1` 哨兵，否则显式的 0 永远无法表达。
2. **`shape.rmsnorm_wg` 是硬件差异，不是调优**。A770 接受 1024 线程的工作组，Iris Xe 只接受 512，
   无条件 1024 的 kernel 在后者上**根本 launch 不了**。`si::dev::wg_clamped()`
   （`device_registry.cpp` 的 `wg_clamped_for_queue`）把 profile 想要的宽度减去设备真实上限再取整到 32 的倍数，于是未知卡
   拿到的是更小的 kernel 而不是一次 launch 失败。
3. **work-group 宽度必须是模板参数**（`rmsnorm_impl<WG>`）：SYCL kernel 不能捕获
   运行时初始化的全局量，而宽度本来就是**每卡编译期**的量；模板化还让 strided 载入循环能被展开
   （`n_embd=5120` 时 1024 线程把串行载入从 20 次降到 5 次）。
4. **永远不要在 kernel launcher 里查设备。** `rmsnorm_launch` 每次 launch 都调 `wg_clamped()`，而
   `sycl::device::get_devices()` 要走驱动枚举每一张 GPU。缓存前实测 **3.2 ms/次**，一次 MTP verify 里的
   65 次 rmsnorm 就是 **210 ms 纯主机开销**；普通 decode 完全看不到（图把 launch 录一次再重放），
   所以它在 decode 数字里隐形、在推测 cycle 里主导。查询只做一次（函数内 static，
   `device_registry.cpp` 的 `for_queue`），修好后 verify 221 → 85 ms、cycle 255 → 107 ms。

**`moe_grp_tile_rows(q, down, dec)` 是 tile 的公共解析器。** `moe_grp_go` 的 dispatch 和
`graph.cpp` 的 `PF_MOE_HIST` 调度模型都调它，因此诊断打印的 M 与实际 kernel 用的 M 不会
分叉。它只用于诊断/代价模型，不改变 dispatch 本身。

**每张卡必须自己写全，包括 provenance。** `arc_a770.cpp` 的 `.provenance` 串与逐字段注释给出
了测量条件（1-2x A770 16 GB、512 EU、`--layer-map 0-31:gpu.0,32-63:gpu.1`、attn+combine 在 64k 深度下
nsp 64/128/144/160/168/176 → 3.05/2.18/1.75/1.70/1.74/2.68 ms 等）。`iris_xe.cpp` 里绝大多数字段标
**INHERITED**：Iris Xe 是 Xe-LP、A770 是 Xe-HPG（同属 Gen12 Xe 家族），所以 8-warp/EU 的子组格子相同，但**最优点没有重扫**——原因写在
`iris_xe.cpp`，这类集成卡与 host 共享内存，本地未跟踪的压测工具（`dev/` 在 `.gitignore` 中）
`bench_attn27 --dec-only` 在有负载的机器上同一配置三次重复给出 2.1-4.4 ms，噪声大于效应。
**`moe.*` 全组和 `shape.w4_rows_per_wg` / `q8_rows` / `f32_rows` 也是 INHERITED 且未在 Iris Xe
上测量**：expert tile 的约束（每 lane 寄存器）同属 Gen12 Xe 家族（Xe-LP/Xe-HPG），但选 M=8 的带宽/占用平衡在集显上不
一样，K-split 的行门槛还随 EU 数缩放。未测量要写出来，不要假装测过。同一个值、两份相反的证据，
正是这个拆分存在的理由（`attn.dec_group` 见 §7.4）。

### 1.4 kernel 相关环境变量（`AGENTS.md#environment-variables` 的子集）

只列与 kernel 形状/存储选择直接相关的；完整表以 `AGENTS.md` 为准。

| env | 默认 | 读点 |
|---|---|---|
| `PF_DEVICE_PROFILE` / `PF_DEVICE_INFO` | unset / off | 强制某个 profile（`PF_DEVICE_INFO` 打印全部字段与 provenance） |
| `PF_W4` / `PF_K5` / `PF_CB4` / `PF_DP4A` / `PF_GEMM_DNNL` | 来自 profile 的 `wt.*` | 存储格式选择，权重在 load 时定型 |
| `PF_W4_K5` / `PF_W4_ALL` | off | 把 Q5_K / 其它类型也放到 per-32 u4 网格上（精度决策，不是调优；见 `AGENTS.md`） |
| `GEMV_DEC_VEC` / `GEMV_VEC12` / `GEMV_VEC13` | on | fp32 GEMV 的向量化 decode 变体（§5.1） |
| `GEMV_CFG1` / `GEMV_CFG8` / `GEMV_CFG16` / `GEMV_CFG32` | unset | 实验性 `RPS*100+SGW` 配置码（§5.1） |
| `PF_GEMV_SPLIT` | on | decode DP4A GEMV 的 K-split（§5.2） |
| `PF_GEMM_ROW` / `PF_GEMM_ARCH` / `PF_GEMM_TILE` | on / 1 / 按类型 | prefill DP4A GEMM 的家族选择（§5.3） |
| `PF_GEMM_SPLIT` / `PF_GEMM_WG` / `PF_GEMM_SG` / `PF_GEMM_XSLM` | 0（自动）/ 128 / 16 / off | K-split row 路径（§5.3） |
| `PF_MT_R` / `PF_MT_R2` / `PF_MT_TB` / `PF_MT_WG` / `PF_MT_WG2` / `PF_MT_PF` / `PF_MT_SLM` | 2 / - / 16 / 128 / 128 / off / off | M-tiled 变体（§5.3） |
| `PF_DEC_R` | 1 | oneDNN int8 权重解码 GEMV 每子组行数（§5.2） |
| `PF_W4_RB` | 0（= profile 的 `shape.w4_rows_per_wg`，16） | u4 / i8-grouped / cb4 GEMV 的 `RB` 覆盖；只有 8/16/32 可用 |
| `PF_Q4_GEMV8_SPLIT_ROWS` / `PF_Q4_GEMV8_WPR` | profile `shape.q8_rows` (512) / `split.max` (8)；`-1` = profile | Q8_0 窄形状 K-split 的行门槛与 WPR |
| `PF_Q4_F32_SPLIT` | profile `split.max` (8)；`-1` = profile，`0` = off | F32 窄形状 K-split 的 WPR |
| `PF_MOE_CFG` / `PF_MOE_CFG_DOWN` / `PF_MOE_CFG_DEC` | profile `moe.cfg_gate`/`cfg_down`/`cfg_dec` (43/43/0) | 分组 expert GEMM 的 tile case；`_DEC` 的 0 = auto |
| `PF_MOE_FLAT` / `PF_MOE_FLAT_DEC` | profile `moe.flat`/`flat_dec` (1/0) | 行 tile 放进 grid（prefill / decode） |
| `PF_MOE_DP4A` / `PF_MOE_DP4A_DEC` | profile `moe.dp4a`/`dp4a_dec` (1/1) | 分组 dp4a expert GEMM（prefill / decode） |
| `PF_MOE_CFG_DEC_MULTI` / `PF_Q4_GUQ5_HLOAD` | profile `moe.cfg_dec_multi` (62) / `moe.guq5_hload` (1) | 多对 decode 的两行 HLOAD tile / Q5_K gate/up FUSE2 superblock hoist |
| `PF_MOE_Q5_DP4A` / `_BM` / `_BN` / `PF_MOE_Q6_DP4A` / `PF_MOE_U4_FUSE` | profile `moe.q5_dp4a*` / `q6_dp4a` / `u4_fuse`（A770 1/64/128、1、1） | raw Q5_K/Q6_K 分块 DP4A prefill 与融合 u4/cb4 gate+up（§5.11） |
| `PF_Q4_DPAS_OCL_Q4` / `_IQ4` / `_Q4_V` / `_IQ4_V` / `PF_Q4_DPAS_OCL_RAW4_W` / `PF_Q4_RAW_DEC` / `PF_Q4_RAW_GUQ_WG` / `PF_Q4_U4BANK` | on / on / 2 / 4 / 自动 / on / profile / A770 raw | 原生 raw GGUF Q4_K/IQ4_XS gate/up OCL DPAS prefill 与 raw 融合 decode GEMV；`PF_Q4_U4BANK=1` 强制 fused u4 bank A/B |
| `PF_Q4_VERIFY_GU_ORD` / `PF_Q4_VERIFY_RTQ` / `PF_Q4_VERIFY_FUSE` / `PF_Q4_VERIFY_SG` | profile `moe.vfy_gu_ord` (1) / 1 / 1 / `decode.verify_sg` (16) | MTP verify 的 CSR 对序、router logits 量化折叠、GDN/attention M 行融合与 SG16 几何（§5.11、§15） |
| `PF_QSA_DIRECT` / `PF_QSA_I8_DP4A` / `PF_QSA_I4_DPAS` / `PF_QSA_I4_HPT` / `PF_QSA_SCORE_P` / `PF_QSA_SEL_DEV` / `PF_QSA_PF_SEL_DEV` / `PF_QSA_TOPK_PAR` | 1 / profile 1 A770 / profile 1 A770 (0 else) / profile 2 A770 (1 else) / profile 32 A770 (64 else) / 自动（`sel_dev_depth`） / 1 / 1 | QSA 直接稀疏/i4 dense-prefix attention、i8 query-quantized dp4a K dot、i4 mixed DPAS K + f16 DPAS P×V 与 HPT 回退、score tile 宽度、设备 decode/prefill 选择器与 top-k 形式（§5.11、§7.5） |
| `PF_ATTN_I4_DPAS` / `PF_ATTN_COMBINE_VEC` | profile `attn.qsa_i4_dpas` (1 A770) / 0 opt-in | i4 hpg=8 dense-prefix DPAS kernel；opt-in float2 flat combine（1.5%，默认保持精确） |
| `PF_Q4_PF_WMIN` | profile `moe.pf_wmin` (24)；`-1` = profile | qwen4exp 两遍 prefill 的最小 workspace |
| `PF_W4_GEMM_MAXM` / `PF_W4_GEMM_U` / `PF_W4_GEMM_TN` | 1 / 1 / 0 | 旧版 `w4_gemm_launch` 的 A/B（§5.8 末尾） |
| `PF_NAT` | on | 关掉 `nat_gemm_launch`（§5.8） |
| `PF_ATTN_VEC` / `PF_ATTN_FUSE` / `PF_ATTN_FLASH` / `PF_ATTN_WAIT` | on / on / off / off | attention 变体（§7） |
| `PF_DEC_GROUP` / `PF_DEC_SPLIT` | profile 的 `attn.dec_group`（0） / `(wpe/2)*EUs/n_head` | 分组 decode kernel / decode K-split |
| `PF_ATTN_SPLIT` / `PF_ATTN_SPLIT_KEYS` / `PF_ATTN_DBG` | unset / 512 / off | prefill attention 的 split 数与每段键数 |
| `PF_ATTN_XMX` / `PF_ATTN_XMX_MIN` | profile 的 `attn.xmx`（1） / 2048 | oneDNN prefill attention 开关与门槛（§7.5） |
| `PF_XMX_GRED` / `PF_XMX_TAILBLK` / `PF_XMX_BREAKDOWN` / `PF_XMX_TIME` / `PF_XMX_DBG` | 64 / on / off / off / off | §7.5 的归约工作组数、尾块宽度与计时 |
| `PF_GDN_COLS` / `PF_GDN_COLS_MIN` / `PF_GDN_WG` / `PF_GDN_VEC` | profile（2 / 8 / 8） / 8 / 规则（见 §9） | GDN 形状 |
| `PF_CPU_ISA` / `PF_CPU_THREADS` | 自动 / 物理核 | 主机后端 ISA 变体与 worker 数（§14） |

---

## 2. `rmsnorm_launch`（`rmsnorm.cpp:68-81`，kernel 体 `rmsnorm.cpp:26-65`）

```
out_i = x_i * (1/sqrt(mean(x²)+eps)) * w_i
```

每行一个工作组，**工作组宽度 `WG` 是模板参数**，按 §1.3 取自 profile 并被设备上限夹住：
`rmsnorm_impl<128|256|512|1024>`。为什么必须是模板：宽度是每卡的量（Iris Xe 只接受 512），
而且 SYCL kernel 不能捕获运行时初始化的全局量；模板化还让 strided 载入循环能展开。

* 归约是**两级**的：先在子组内 `reduce_over_group`，每个子组写一个 SLM 槽 `red[NSG]`，barrier 之后由
  0 号子组再归约一次写回 `red[0]`，第二次 barrier 后所有线程读它——只有 2 个 barrier。旧的 256 线程
  版本是在 256 float 的 SLM 上做 256 宽树状归约（8 个 barrier）。
* 归约覆盖**整个工作组**而非单个子组，因此支持任意 `n`（不要求 `n % WG == 0`）。
* 发射量 `nd_range<1>(n_rows*WG, WG)` 里 `n_rows` 是主机知道的张量行数（每步一行），逐 token 状态
  不参与，所以这个 kernel 可以被录进命令图。

实测（`rmsnorm.cpp:12-24`）：256 线程 / `n_embd=5120` 是 20 次串行载入 + 8 级 SLM 树，测得 32 µs/call
= 27B 一次 85 ms 多设备 decode 里的 4.1 ms；1024 线程把串行载入降到 5 次、barrier 降到 2 个。

---

## 3. `embed_launch`（`embed.cpp:14-49`）

把每个 active token 的 embedding 行反量化到 fp32 输出，并做多模态替换。

* 网格固定为 `nd_range<1>(kMaxB*kMaxT*n_sb*256, 256)`，`n_sb = n_embd/256`。**故意固定**：`n_rows`/
  `n_real` 是设备侧值，主机计算 extent 会在图捕获时被冻结为 0。
* 组 `g` 分解：`t = g/n_sb`（扁平 token 槽），`sb = g%n_sb`（行内 256 元素 super-block），
  `row = t / info->tpb`；`row >= info->n_rows` 或该槽超过 `row_nr(info, row)` 就直接返回
  （模式 2 的最后一行可能不满）。
* 多模态：若 `img_embd != nullptr` 且 `img_row[t] >= 0`，直接拷贝
  `img_embd[img_row[t]*n_embd + sb*256 + tid]`，**不查 token 表**。
* 否则 `row = table + tokens[t]*row_bytes + sb*sb_bytes`，值 = `dequant_elem_sb(type, row, tid)`。
  支持 Q4_K/Q5_K/Q6_K/Q8_0/F32；未知类型返回 0。

`row_bytes` 由调用者提供，包含 padding（`sb_bytes*n_sb` 不一定等于 GGUF 行大小）。

---

## 4. `copy_row_launch`（`copy_row.cpp:11-26`）

把一个 activation 行（`n` floats）从 `src` 拷贝到 `dst`。网格是单个 256 线程组 + grid-stride 循环。
`row < 0` 时取批次最后一个真实 token：`rr = n_rows-1`、`r = row_nr(info, rr)`，行号 `rr*tpb + r - 1`
（`info->n_real_row` 存在正是为了这个——模式 2 的最后一行可能不满，用 `n_rows*n_real-1` 会越过行尾）。
唯一调用点：prefill 时把最终 post-RMSNorm hidden state 拷进连续的 `d_last_hidden`（模式 != 0）。

---

## 5. GEMV / GEMM

### 5.1 fp32 / 按需反量化 GEMV（`gemv.cpp`）

`gemv_multi_kernel<QT,TB,RPS,NSB,SGW>`（`gemv.cpp:18-148`）：

* `QT` = ggml 类型（12/13/14/8/0 为默认分派，另覆盖 11/20/21/23 = Q3_K/IQ4_NL/IQ3_S/IQ4_XS；
  0 = 原始 fp32）；`TB` = 每 segment token 数；`RPS` = 每子组行数；
  `NSB` = super-block 数（0 = `K/256`）；`SGW` = 每 work-group 子组数（默认 8）。
* `rows_per_wg = RPS*SGW`，`n_wg = ceil(total_rows/rows_per_wg)`，线程数 `SGW*32`；另有 `n_tb` 网格维
  覆盖多 token 块（模式 2 一次 dispatch 覆盖全部 chunk 行）。
* 每个 work-group 扫描 segment 列表定位自己的 `row_base`，把描述符缓存进寄存器（`gpu/kernels/gemv.cpp` 的 `row_base` 扫描：
  重新从设备内存读比从寄存器读贵）。
* lane 是 super-block 内 k 位置，`dequant_sb_lane_typed<QT>` 产出 `w[8]`（8 个子块）。
* `TB==1` 直接读 `X`；`TB>1` 先把激活行（应用 `silu(gate)*up`）staging 进 SLM `xs[256*TB]` 并 barrier
  （前后各一个 barrier，因为同一个 SLM tile 要被每个 `sb` 复用）。
* 最后 `sg_sum` 归约 `(row,t)`，lane 0 写 `alpha*v (+residual)`。

`gemv_dec_vec_kernel<QT>`（`gemv.cpp:214-312`）：仅 Q4_K/Q5_K 的单 token 向量化 decode。每工作组
256 线程、每子组一行，**行数来自 profile**（`shape.gemv_rows_per_wg`，两卡都是 8，`gpu/kernels/gemv.cpp:219`：
它是工作组大小，所以随“想让多少 warp 常驻”缩放）。lane 覆盖**一个子块内 8 个连续值**
（`s=lane/4, m=lane%4`），因此每 lane 只需一个 `(scale,min)` 和一次 `uint2` 加载；激活是两次 `float4`
加载。Q5_K 的第 5 位在这里是 8 字节 `qh` + 按 `2c+half` 取位，不需要 k5 的 SLM LUT。注释记录
约减少 1.5× 指令/值。

`gemv_group_launch`（`gemv.cpp:314-442`）：`n_tb = (TB>1 && n_tok_blocks>0) ? n_tok_blocks : 1`。
`GEMV_DEC_VEC`（默认开）、`GEMV_VEC12`、`GEMV_VEC13`（默认开）决定 `TB==1` 且类型为 12/13 时是否走向量化
kernel。`GEMV_CFG1/8/16/32` 是实验性的 `RPS*100+SGW` 配置码（104/204/208/216/404/408/416/808）。
默认由 `GEMV_DISPATCH_TB` 选择 `NSB ∈ {4,8,14,0}` 与 `TB ∈ {1,8,16,32}`。

**`gemv_mix_q8_f32_launch`（`gemv.cpp`，`PF_Q4_GEMV_SEGTYPE`，默认开）——一个 call group 里的
Q8_0 段与 F32 段合成一次 launch。** 以前 `gemv_many` 只按 segment 0 的类型选 kernel，混合类型组
会把所有行都送进第一个段的 kernel（GDN 的 Q8_0 `wqkv`/`wgate` + F32 `ssm_beta`/`alpha` 就是这种组）。
现在先按每个 segment 的实际类型连续分组；当组内恰好是 Q8_0 + F32 时走融合 kernel：Q8_0 每 warp
一行（`q8_0_dot_vec` / `q8_0_dot_scalar`），F32 每 `wpr0` 个 warp 一行、K 切成 `wpr0` 份、子组
归约后 SLM 合并。与“每段一次 launch”**逐位相同**；`PF_Q4_GEMV_SEGTYPE=0` 保留按类型的分组，但
跳过这个融合 launch。

### 5.2 DP4A GEMV（`dp4a_gemv.cpp`）

`dp4a_gemv_impl<QT,SPLIT>`（`dp4a_gemv.cpp:19-77`）：

* `WG=128` = 4 子组 × 32 行；`n_wg = ceil(N/128)`，grid = `n_wg*n_split`。
* `row = (blk/n_split)*128 + local_id`：**一 lane 一输出行**，一个子组覆盖 32 连续行。因为 32 行同属一个
  128 行块（`kRB`，`common/w8.h:47`）且连续，warp 的权重加载是 `32*GB` 连续字节。
* 读取：`w8_group_expand<QT>` 展开 GBP 字节为 dp4a word；`w8_sw_mw<QT>` 取 `(sw,mw)`；激活 scale
  `sx = xmeta[gx].x()`；`gx = g`（G=32）或 `g>>1`（G=16，两个 Q6_K 组共享一个 32 值激活组）；
  `uint4 xw` 在子组内广播；内层 4 个 dp4a word。
* 累加 `acc += sx*(sw*dot - mw*c)`，`c = sum(qx)`。
* `SPLIT` 时写 partials，否则 epilogue 应用 `alpha*acc (+residual)`。
* `dp4a_gemv_launch`（`dp4a_gemv.cpp:94-132`）：`PF_GEMV_SPLIT` 默认开；`N <= 2*split.gemv_rows` 时
  `S = ceil(split.gemv_rows/N)`、上限 `split.max`（两卡 2048 / 8，即 `N<=4096` 时切 2..8 份）。
  decode 对小输出尺寸（4–8 个 workgroup）同样是延迟受限，因此像 prefill 一样切 K。

**同一文件里的另外两条解码路径**（oneDNN int8 权重，不走 SIn）：

| kernel | 几何 | 说明 |
|---|---|---|
| `i8_row_gemv_launch`（`dp4a_gemv.cpp:140-172`） | 一个输出行一个 256 线程组，lane 跨步归约 K | 行主序 `[N][K]` int8 + 每行一个 fp32 scale（`sx_dev` 在 kernel 内从 USM 读）。oneDNN primitive 在 M=1 被 per-call 开销主导，所以解码直接读它的权重缓冲 |
| `i8_row_gemv_multi_impl<R>`（`dp4a_gemv.cpp:179-247`） | `WG=256`、`LPR=32/R` lane 一行、每组 `(WG/32)*R` 行 | 每 lane 一条更深的 K 循环（10 → 40 次迭代，R=4）才是隐藏 DRAM 延迟的关键；权重 XOR 到无符号后 `128*sum(x)` 每行校正一次。`PF_DEC_R` ∈ {1,2,4,8}（默认 1） |

### 5.3 DP4A GEMM（`dp4a_gemm.cpp`）

kernel 家族（全部 int8、硬件 dp4a）：

| 家族 | 说明 |
|---|---|
| `dp4a_gemm_impl<QT,TP,RP>` | 寄存器 tiled，`WG=128`，lane 拥有 `TP×RP` 累加 tile；`PF_GEMM_TILE` 选择 (TP,RP)，Q4_K 默认 12 = (1,2)、其它 42 = (4,2) |
| `dp4a_row_gemm_impl<...>` | **一 lane 一输出行**，`TB_T` 个累加器，权重全合并、x/meta 广播；`MT` 时第二网格维切 token；主管道（`PF_GEMM_ROW` 默认开） |
| `dp4a_row2_mt_gemm_impl<...>` | 2 行/lane、`TB_T=16`，32 个累加器，两行共享 x/meta（每 cell 指令少约 25%），可选 SLM staging（`PF_MT_SLM`）与软件预取（`PF_MT_PF`） |
| `dp4a_gs_mt_gemm_impl<...>` | “gemmstone 风格” 4×4 tile（`PF_GEMM_ARCH=2`），约 3.1 MAC/instr（对 R2 的 ~2.5） |
| `dp4a_row2_gemm_impl<...>` | 子组仍覆盖 32 行 × 32 token，但一 lane 拥有两个相邻行和一个 16-token 半块；把这些 x/meta 载入提出去实测快 45% |
| `dp4a_row_gemm_slm_impl<...>` | SLM staging 版本（`PF_GEMM_XSLM`，默认较慢：staging + 占用代价 > 省下的 L1 延迟） |

**split-K workspace**：`gemm_ws(q, need)` 是进程级单例设备缓冲，按需增长（`dp4a_common.cpp:10-25`）。
注释解释布局原因：chunk-batched prefill 中多个行的 GEMM 同时在飞，command graph 不对 USM 访问排序，
因此每个 row/split 必须有独立槽位。partial 布局 `ws[((s*TB_T + t)*N) + row]`，reduce 内核求和后应用
alpha/residual，写 `out[t*out_stride + row]`。注意 partials 用张量自己的 `N` 而非 `out_stride`——
后者可以更大（`ffn_gate`/`ffn_up` 共用 `2*n_ff` 缓冲），而 workspace 按 `S*TB*w.N` 定量。`n_rows`
（张量行数）与 `out_stride` 不同这一点在 §5.3 与 `dp4a_gemm_launch` 里处理 `out_stride` 处 都要注意。

**TB 语义**：`TB` 是一次 call 的 token 数（模式 1 = 32，decode = 批大小，模式 2 = 整个扁平 token 数）。
`TB_T` 是编译期 tile，`tstride` 是激活 token 步长；dispatcher 只在 `TB == TB_T`（或 MT 时
`TB == tstride`）时选择对应变体，使 token 循环无 guard。

**调度与调优**（`dp4a_gemm_launch`，`dp4a_gemm.cpp:834-1309`），从上到下第一个命中的生效：

1. **M-tiled 路径**：`TB > 32 && TB % 32 == 0 && TB <= kMaxB*kMaxT` 时启用（chunk-batched prefill）。
   `PF_GEMM_ARCH=2` 走 gemmstone 变体；否则 `PF_MT_R`（默认 2，`PF_MT_R2=0` 才回到 1）选
   `row_gemm_impl`（R=1，配 `PF_MT_TB` 的 8/16/32 宽 tile）或 `row2_mt_gemm_impl`
   （R=2/4，`PF_MT_TB`、`PF_MT_WG2=64`、`PF_MT_PF`、`PF_MT_SLM`）。
2. **K-split row 路径**：`TB == 32 && N <= 8192` 时启用。`S` 由 `PF_GEMM_SPLIT` 给定，否则
   `ceil(split.gemm_rows/N)`，上限 `split.max`（两卡 16384 / 8）；`PF_GEMM_WG` 选 128/64/32，
   `PF_GEMM_SG=32` 恢复旧的 SIMD32 码（默认 SIMD16，实测更快且块读需要），`PF_GEMM_XSLM` 才走 SLM
   staging 且只对 `type != 14 && N >= 2048`。
3. **无 split row 路径**：`N >= 2048 && TB ∈ {32,16,8}`。
4. **tiled 回退**：由 `PF_GEMM_TILE` 选择（12/14/24/42/44，默认按类型 12 或 42）。

注释中的实测：row 映射在同一数据上约 12 GB/s，tiled 约 4 GB/s；row kernel 需要约 16k 输出行才能填满
机器，因此小张量切 K；更小的 WG 提升常驻 warp 数。

**编译期开关（不是环境变量）**：`PF_MT_DEBUG` 是 `#ifdef` 宏（`dp4a_gemm.cpp:191`）。定义后给 MT 路径
加一段"在当前 group 的 32-token 主体运行时预取下一个 group 的打包权重字节"的实验块（载入有约 2400
个周期可以到达），并打印一行一次性的 `[mtk] K=… N=… TB=… tstride=… n_tt=… grid=…`。这个预取没有独立开关
（注释里曾提到的 `PF_ROW_PF` 在代码里没有任何读取处，已删除；要给它定价就删掉那个循环）。
MT 路径真正的环境变量开关是上表列出的 `PF_MT_R`/`_R2`/`_TB`/`_WG`/`_WG2`/`_PF`/`_SLM`。

### 5.4 分组 scale 解码 GEMV（`w4_gemv.cpp`）

multi-device 的单 token 解码走这两个 kernel（`dnnl_gemm::gemm_w4` / `gemm` 在 `M==1` 时调用；只
有它们才知道每个权重张量的 oneDNN 分组 scale）：

| kernel | 权重布局 | 公式 |
|---|---|---|
| `w4_gemv_launch` | u4 nibble 平面（K 内层、低 nibble 在前）+ `[g][n]` f16 step/off 平面 | `y[n]=Σ_g asa[g]·(step[g][n]·QDOT_g[n] + off[g][n]·XS[g])` |
| `i8_grp_gemv_launch` | int8 行（K 内层）+ `[g][n]` f16 scale 平面 | `y[n]=Σ_g asa[g]·step[g][n]·QDOT_g[n]` |

- 一个子组（32 lane）= 一个输出行 `n`；lane `l` 处理组 `g=l, l+32, …`。u4 的一个组恰好 16 连续
  字节（一次 `uint4` 载入），int8 是 32 字节（两次 `uint4`）；激活侧 int8 用
  `dp4a_s8u8(x, w^0x80808080, acc)`（XOR 把有符号权重变无符号，再用 `128·Σx` 校正，`Σx` 即
  `XS`，由同一次 `act_quant_grp_launch` 在 lane 0 上算出、同一 call 的所有张量共享）。
- **scale staging 是这里的关键**：oneDNN 要求 scale 平面按 `[g][n]`（组在外），对逐行 GEMV 就是
  跨 `N` 的步长访问——每个 scale 一条 cache line。因此每个 workgroup 先把 `RB` 行的 scale
  stage 进 SLM，索引取 **g 外 / 行内**（`g=i/RB, r=i%RB`），让相邻 lane 读相邻 `n`（一次
  64 B line 覆盖 32 个 f16），SLM 存 f16（u4 两个平面也能用 `RB=16`）。实测 **10-25 %**
  （A770，`w4_gemv.cpp:18-25`），输出与改前逐位一致（本地未跟踪的压测工具，
  `dev/bench_decgemv_eq.cpp`，`dev/` 在 `.gitignore` 中）。`RB` 依 `K` 在 16/8 间回退，
  判据是 `2*RB*ng*2 B` 是否装得进 `slm.budget_bytes`（`w4_gemv.cpp:153`）。整机 tg128
  的结果见 `AGENTS.md`。

**`i8_grp_gemv_rows_multi_launch`（`w4_gemv.cpp:312-433`）——把一个 call group 的窄 int8 段合成一次
launch。** GDN 的 `ssm_alpha` / `ssm_beta` 是两个同 K、同量化激活的 48 行 int8 段；每段一次 launch 的
代价是暴露的延迟而不是带宽（M=5 下 K=5120×32 行 40.1 µs、×96 行 40.9 µs，而 launch 地板本身是 5.8 µs），
27B 一次权重 pass 里 48 层 × 2 次 launch 就是 ~4 ms。融合后 68.3 → 66.5 ms（M=5）、
53.9 → 53.4 ms（M=1）。内核形状：

* `i8_grp_gemv_rows_multi_impl<M,NS>`（`w4_gemv.cpp:313-393`）：**一个输出行一个工作组、32 线程**
  （一个子组），`NS ≤ 4`；行 → `(segment, row)` 的映射是对捕获到的 NS 个描述符做一次扫描，
  所以没有跨工作组归约，子组树是唯一的归约。每行 stage 自己的 `ng` 个 f16 scale（该段的
  `[K/32][n_rows]` 平面）进同一个 SLM 槽，然后跑与 M=1 GEMV 相同的 group 循环——**每行与
  `i8_grp_gemv_launch` 逐位一致**（同样的 lane→group 映射与归约）。算术相同，只是 `M` 个累加器。
* 12 个参数 / 一个 local accessor（对比 `nat_gemm` 的 25 个 / 6 个）；`M = 2..13` 与
  `n_segs = 1..4` 都是模板化分派（`i8_grp_gemv_rows_launch` 就是 `n_segs=1` 的包装，
  `w4_gemv.cpp:435-440`）。端到端：verify **94.0 → 91.7 ms**（各三次重复，-2.4 ms，确定性）。
* **必须记录的坑**：`i8_grp_seg` 描述符要**按值**拷进 lambda 闭包（`w4_gemv.cpp:316-324`）。调用方把它
  们放在主机栈上，设备侧解引用读到的是零——一个看起来完全正常、**静默为空**的 GEMV，实测还"快"了
  1.9 ms。按值拷贝才会进 kernel 参数 blob。
* 默认开（`graph.cpp:708` 的 `PF_NOFUSE` 关掉、`PF_FUSEDBG=1` 打 trace）。它用的是 M=1 GEMV 的
  累加顺序而非 `nat_gemm` 的，所以会重排 emit 流的接受率：一个 prompt 上 1.64 → 1.53，另两个不变；
  端到端吞吐影响很小。

**`i8_grp_quant_gemv_launch`（`w4_gemv.cpp`）—— M=1 decode 的“量化 + 整组 GEMV”一次 launch。**
Qwen2-VL 这类窄 decoder 的每 call 成本主要是 kernel **数量**而不是字节：`n_embd=896` 时多数投影
只有 0.1-9 MB，5 µs 的 launch 地板占比很大。这个 kernel 把一次 call 的
`act_quant_grp_launch`（阶段 1，32 值组、子组 max、round/clamp、整数组和，逐位相同）和该 call
最多 4 个普通 int8 段的 `i8_grp_gemv_impl`（阶段 3，同样的 lane→group 映射与子组归约）合成一次
launch；阶段 2 把每行自己的 `[ng][N_seg]` f16 scale 从所属段的平面 stage 进 SLM。段可以有不同的
N 与输出 stride（q 896、k/v 128），`RB=16` 行/工作组与逐段 GEMV 的形状一致。它只用于
`mode == 0 && tb == 1` 且所有段都是普通 int8 的 call；调用方在段不可转换、K 不是 32 的倍数或
SLM 装不下时返回 false，回落到原来的路径。输出与“量化 + 每段一次 launch”逐位相同，变的只是
launch 数。

### 5.5 codebook 4-bit（IQ4_XS / IQ4_NL，`cb4_*`，`w4_gemv.cpp`）

值不是网格而是 `scale[g][n] * kvalues_iq4nl[q]`（16 项 int8 码本 × 每 (行,组) f16 scale），
所以权重存 4-bit 索引 + scale（0.5625 B/w vs int8 1.0625），**native 值精确**。

* `cb4_gemv_launch`（decode，M=1）：结构与 §5.4 的 int8 GEMV 相同（g 外/行内 SLM staging、
  `asa`/`XS`/XOR 偏差校正），差别只在权重字由 16 字节 nibble 经 **256 项 SLM LUT** 展开：
  `w[2j]` 取字节 `j`/`j+1` 的低 nibble（一次 256 项查表同时拿回两个字节，拼成一个 16 位的两个
  dp4a 半字节），`w[2j+1]` 取同样这两个字节的高 nibble。LUT 就是承重的部分：两个索引字节 → 4 个码本值
  （一个 dp4a 操作数）只需 2 次查表 + 1 移位 + 1 或；上一版形式每个操作数要 4 次字节查表 + 3 移位 +
  3 或（每 32 值 32 次 LUT 载入 + 24 条 ALU），实测只有卡读上限的 **49-67 %**，即**指令受限**而不是
  带宽受限。
* `cb4_expand_launch`（prefill 用）：把索引展开成 int8 到 `dnnl_gemm` 的复用 scratch，再跑
  已有的 int8 primitive（oneDNN 每次 execute 重读权重 memory，已验证）。一个 work-item 处理一组
  （16 字节载入 + 两个 16 字节写出）；标量逐字节的写法让 prefill 慢约 1.5×，而 k5 展开的
  “8 次 32-bit 分散写”形式只到上限的一半。
* 元素序（§10.2 of 02-quantization.md）：每组 16 字节**交错序**（byte k = 元素 2k 低 nibble /
  2k+1 高 nibble）——`cb4_pack`、GEMV、展开三处必须一致；native 序在 pack 里转成交错序。
  GEMV/展开都用 **256 项 `lut16`**（`value(b&0xF) | value(b>>4)<<8`，GEMV 里在 SLM、
  展开里用设备副本）：一个索引字节 → 半个 dp4a 操作数。
* 逐位对拍：本地未跟踪的压测工具 `dev/bench_cb4.cpp`（`dev/` 在 `.gitignore` 中）同时算 host 公式、
  kernel 逻辑的 CPU 仿真、GPU 三者（随机 nibble，max rel 0.000000）。

### 5.6 原生 5-bit（Q5_K，`k5_*`，`w4_gemv.cpp`）

* `k5_gemv_launch`（decode，M=1）：与 `w4_gemv_launch` 同构（同 `RB=16`、同 g 外/行内 f16
  SLM scale staging、同 `asa`/`XS`/修正公式），权重侧多一个平面：`vals` 的 uint4
  给出 32 个 nibble，`hi`（每 32 组 4 字节）按 split 序取第 5 位，`lt[16]` 把 4 bit 展开成
  4 字节 0/1，`l0 |= lt[…] << 4` 后与 §5.4 一样 8 次 `dp4a_s8u8`。4 条独立累加链
  （单链慢 ~3 %）。整个额外开销是每 32 值 8 次 SLM LUT 载入 + 16 条 ALU，换来 0.75 B/weight
  而不是 int8 转换的 1.125——它**完全藏在带宽里**：实测就贴着卡读上限 ~405 GB/s，而 int8 GEMV 只达到
  其中 92 %（`w4_gemv.cpp:990-991`）。作为速率参照，`AGENTS.md` 记录该形状（M=7、K=5120、N=17408）
  下 M=1 GEMV 的 u4/k5/cb4/int8 = 294/249/261/364 GB/s，对比同一次测量里 §5.8 的
  `nat_gemm` 223/188/173/323 GB/s。
* `k5_expand_launch`（prefill）：元素序 int8 = `lo4 | (bit << 4)`。偶/奇两半各自用
  `bit_lut` 展开成字节后按 4 字节字内交错（`p = (ev & 0x00FF00FF) | ((od & 0x00FF00FF) << 8)`，
  `t` 同理），每 8 值 2 个 `uint4` 存储。`bit_lut` 由 `dnnl_gemm` 持有（16×uint32，设备内存）。
  写必须是 `uint4`：64-bit 的 byte-spread 每 8 值约 40 条指令，把内核压到 **200 GB/s**
  （读上限的 49 %，指令受限）；32-bit 形式约 12 条。
* 元素序不变量（`k5_pack`、GEMV、展开三处）：`vals` 交错（byte k = 2k/2k+1），`hi` split
  （bit i = 偶元素 2i，bit 16+i = 奇元素 2i+1）。逐位校验：`test_k5_gemv`
  用真实模型的 Q5_K 张量，与 `dequantize_block_q5_K` 的 native q5 对拍，
  实测 max rel 5.7e-08（float32 舍入）。

### 5.7 2-bit draft 存储（`w2_gemv_launch`，`w4_gemv.cpp:276-305`）

给 MTP draft 的 LM head 用：0.375 B/weight（u4 的 0.625）。形状、循环顺序与 epilogue 都照抄 u4 GEMV，
三个差别：权重平面每权重 2 bit、**按元素序**存放，所以一个字节正好展开成一个 dp4a word，不需要
even/odd 激活拆分，`xq` 就是 int8 路径已有的连续 per-32 激活；level 是 0..3，本身就是合法**无符号**
dp4a 操作数，所以既没有 `0x80` 偏置也没有 `128*sum(a)` 校正；一组只有 8 字节，所以一 lane 一次
8 字节载入读 16 个权重（u4 是 16 字节读 8 个）。

实测（`w4_gemv.cpp:283-287`，head 形状 K=5120 N=65536）：每 4 个权重约 9 条 ALU 展开，在由此得到的
字节率上远低于发射预算，所以 kernel 仍和 u4 一样带宽受限。**两个组合的一组：**扩大成
`PAIR=1`（一次 `uint4` 取两组）实测**更差**——0.517 ms / 243 GB/s 对 0.467 ms / 270 GB/s，
两者字节数相同，窄形式只是活着的字更少、发出更多更小的载入，所以默认窄形式，`PF_W2_PAIR=1` 是 A/B。
实测结论是 draft 便宜 6 % 而接受率掉 2 %（`AGENTS.md`）。

### 5.8 `nat_gemm_launch`：M = 2..32 的批量原生精度 GEMM（`w4_gemv.cpp:2409-2492`）

MTP 推测 verify 的形状是 `M = k+1` 行、`K`/`N` 与解码同阶。§5.4 的 M=1 GEMV 每列都要重读一整遍激活行
（激活流量 ~`N*K*M` 字节，是权重流的 `N/RB` 倍），所以按行展开的 `w4_gemm_batched` 以 `1/M` 衰减
（M=5 时 43 GB/s）。`nat_gemm_launch` 保持同样的 `lane = 组 / 子组 = 输出列` 映射，但**把整个调用的
K-tile 激活一次 stage 进 SLM**，于是权重流对全部 M 行只读一遍、激活重读留在 SLM 里；scale/offset/
residual 的 epilogue 在同一个 kernel 内完成，`M <= 13` 时取代 `gemm_w4`/`gemm`；`M` 为 14/16/20/24/28/32 时走 `nat_gemm_big`（C=1、APAD=32）：默认 `PF_NAT_BIG_ALL=1` 时 u4、k5、codebook、grouped-int8 四种存储都实例化，`PF_NAT_BIG_ALL=0` 时只有 u4/int8（旧路径）。
它返回 `false` 表示调用方要回落：`M < 2 || M > 32 || K % 32 != 0`；`=0` 时 `M > 13` 只对 u4/int8 成立，k5/cb4 回落 oneDNN 的 expand + int8 primitive（这正是 27B N=8→16 cliff 的根因，默认路径已消除）；`PF_NAT=0` 则整条路径关闭、回落 oneDNN 分组-scale matmul + epilogue。另一条正确性约束：dense `N` 为奇数且 `>= 9`、K-scale 多于一行时，`nat_gemm_impl` 在 `w4_gemv.cpp:2127` 的 16 字节向量加载会读错 scale；现在奇数 `s` 回落标量路径，偶数 `N` 的输出逐位不变。

> **为什么通用边界是 13，而不是把每个格式都扩到 32。** `M` 是模板参数，所以每个行数都是一份独立的实例化，而
> `nat_gemm_impl` 的累加器是 `acc[M*C]` 个寄存器、激活 tile 是 `M*KT*APAD` 字节的 SLM——**M 大了
> 两个资源一起涨**。实测（`dev/bench_natgemm`，27B 形状 K=5120 N=17408，A770，每行数一次运行，
> GB/s）：
>
> | M | u4 | k5 | cb4 | int8 |
> |---|---:|---:|---:|---:|
> | 7 | 91.8 | 75.9 | 75.2 | 157.0 |
> | 8 | 60.0 | 56.8 | 56.2 | 120.7 |
> | 13 | 51.6 | 59.6 | 61.5 | 122.3 |
> | 16 | **36.0** | 33.2 | 31.7 | **68.3** |
> | 32 | **7.0** | 10.3 | 12.6 | 26.4 |
>
> 原生路径的率**随 M 单调下降**，而 oneDNN 的 int8 matmul 在 LM head 的形状（M=16，508 MB）
> 上稳在 ~110 GB/s——**两者正好在 M=13 附近交叉**。这条交叉线是**通用** dense 路径的边界：把每个
> 格式都扩到 32 被实现过、逐位精确（每个 M、每个格式都 `ok=1 maxdiff=0.0000`），但**每字节慢
> 2-6 倍**，N=32 批量 decode 的吞吐从 **166.7 降到 152.1 tok/s**，所以那个通用扩展被撤回。
>
> **现在的例外是窄的、有明确形状的**：`nat_gemm_big` 覆盖 14/16/20/24/28/32，`C=1`、`APAD=32`，默认（`PF_NAT_BIG_ALL=1`）u4/k5/cb4/grouped int8 四种存储都实例化；`=0` 时只有 u4/int8（旧路径），k5/cb4 在 `M>13` 回落 oneDNN 的 expand + int8 primitive。它服务 banked 路由专家的 32-row prefill tile（`graph.cpp:2874-2884` 的 `gemm_w4` M=32）与当前默认的密集 batched decode 大 M 段，不是“所有格式都能扩到 32”的通用开关。逐位精确但更慢的通用开关仍然是不该存在的开关。

**SLM 预算与模板参数**（`nat_gemm_impl<FMT,M,C,KT,SG,ORDER,TX,OPQ,TREE,ABL,VECST,VECA,NOX,DIRECT>`，
`w4_gemv.cpp:1840-2275`）：

* `NSG = TX/SG`，`RB = NSG*C`（一个工作组覆盖 `RB` 个输出列）。发射
  `nd_range<1>(ceil(N/RB)*TX, TX)`，每子组 `C` 列、lane = `g += SG`。
* 每 K-tile（`KT` 个权重组）stage：`act_s[M*KT*APAD]` int8、`asa_s[M*KT]` f16、`xs_s[M*KT]` f32、
  `sc_s[KT*RB]` 与 `of_s[KT*RB]` f16（cb4/int8 不用 off）、以及 256 项 `lut16`（cb4）或 16 项
  `bit_lut`（k5）。`FMT`：0 = u4（Q4_K）、1 = k5（Q5_K）、2 = cb4（IQ4_XS/NL）、3 = 分组 int8；
  u4/k5 读 even/odd 拆分（`axe/axo`），cb4/int8 读连续分组激活（`axg`）。
* **赢的形状**（`nat_gemm_pick`，`w4_gemv.cpp:2321-2336`，调在 27B verify 形状
  M=7 K=5120 N=17408 / A770 上）：`C=2, KT=32, SG=8, ORDER=1, TX=128, TREE=1, VECST=1, VECA=1,
  NOX=0`，即 `NSG=16`、`RB=32`；每个输出 `(m,n)` 都按组升序累加、子组归约也相同，所以**与 M=1 的
  GEMV 逐位一致**。

**循环顺序是承重的。** `ORDER=1`（m-outer / c-inner：先载入一行的激活组，再对该组跑每列的 8 个 dp4a）
是这整个设计里最要紧的一条：它让 IGC 为 u4 的 nibble 解码形成**硬件 dp4a**。反过来
`ORDER=0`（c-outer / m-inner，每列重载一次激活）会让 IGC 标量化整个内层循环——生成的 asm 里
**零个 dp4a**，kernel 跑在 106 GB/s。ORDER=1 下同一个形状的实测：

| 格式 | c-outer / m-inner | m-outer / c-inner | |
|---|---:|---:|---|
| u4 | 0.421 ms | **0.200 ms** | 2.08× |
| k5 | 0.342 | **0.237** | |
| cb4 | 0.380 | **0.258** | |
| int8 | 0.370 | **0.276** | |

其它承重项：

* **SIMD8 子组**（`SG=8`）。SIMD16/SIMD32 的一个 float 占 2/4 个 GRF，而 `M*C` 个累加器必须全部常驻；
  SIMD32 会把整套累加器溢出 18-23 KB/thread 到 scratch 并慢 4-5×（`w4_gemv.cpp:1799-1801`）。
* **16 字节拷贝** stage 激活（`VECA`）与 scale/offset tile（`VECST`），不是逐字节循环。
* **SLM 激活 stride `APAD`**：48 字节让 `M >= 8` 越过寄存器悬崖，基准值来自 device profile 的
  `shape.nat_gemm_apad`（32），只有 u4 在 `M=12/13` 时例外取 48（`w4_gemv.cpp:2037`）。实测（48 → 32）：M=8 u4 0.360 → 0.240、
  M=12 k5 0.685 → 0.497、cb4 0.639 → 0.426、int8 0.583 → 0.398；M=7 上 32 赢 u4 ~1 %、
   k5/cb4 ~4-7 %，而 u4 M=12/13 反向——那里 48 更好（0.572 → 0.549 ms），这就是唯一的例外。
* 每格式的组循环展开不同（`w4_gemv.cpp:2137-2147`）：u4 用 `#pragma unroll 2` 让第二组的权重载入
  与第一组的 dp4a 链重叠（u4 的解码只有掩码，有富余寄存器）；k5/cb4/int8 保持 unroll 1，
  因为它们活着的解码字更多，展开反而更快（M=7：k5 0.248 → 0.237、cb4 0.276 → 0.259 ms）。
* `TREE=1` 是每列一条 dp4a 累加链（`TREE=0` 则拆成 4 条链再 `((q0+q1)+(q2+q3))` 合并）；选中的是前者。
* 输掉的形状：`C=4/8`、更大的 `TX`（更大的工作组更慢，多出的寄存器占用也没帮助——stage 过的激活本来
  就住在 L2）、以及 `ORDER=0`。

**M = 14..32 的 `nat_gemm_big` 服务的是 banked 路由专家的 32-row prefill tile，不是 dense prefill。**
`nat_gemm_impl` 把整个调用的 32 组激活 tile stage 进 SLM（`M*KT*APAD` 字节，`KT=32`，即
`M × 1024` 字节），`APAD=32` 时约 `M <= 56`、`APAD=48` 时约 `M <= 37`，对照 DG2 每工作组 64 KB SLM
（profile 预算 48 KB）。一个大 token batch 里每个专家平均只有约 25 个 `(token, expert)` pair，
`M = 32` 正是要服务的形状，所以 `nat_gemm_big` 用 `C=1`（`P = 32` 个累加器）、`APAD=32`，行数只覆盖
14/16/20/24/28/32；默认（`PF_NAT_BIG_ALL=1`）四种存储都实例化，`=0` 时只实例化 u4 与 grouped-int8
（路由 bank 的 gate/up 与 down 就是这两种），k5/cb4 在 `M > 13` 回落 oneDNN 的 expand+int8 路径。
**dense prefill 仍不走它**：`record_forward` 的 prefill 是模式 2、`v.split == false`，
nat 的入口都要求 even/odd 拆分；dense prefill 的大 M 需要的是被阻塞的大 M oneDNN GEMM。

**旧版 `w4_gemm_launch`**（`w4_gemv.cpp:1264-1774`，`dnnl_gemm.cpp:2518-2527` 门控）只服务 `2 <= M <= 8`
的小批量，且默认**不启用**（`PF_W4_GEMM_MAXM` 默认 1，所以默认仍走 oneDNN matmul；把它设成 2..8 才会把
u4 张量路由过来）。它是同一问题的行展开答案：`w4_gemm_batched<M,U,RB>`（运行时行索引会把累加器打到
local memory，20 GB/s；编译期 M 但经数组索引仍溢出，M=2 时 38.8 GB/s）、`w4_gemm_tn<M,TN>`（每子组
`TN` 列）与 `w4_gemm_c2<M,RB>`（每子组两列但不缩小网格）。`PF_W4_GEMM_U` ∈ {1,2,4}（独立累加器组数，
默认 1）、`PF_W4_GEMM_TN`（0 = 行展开，2/4 = `w4_gemm_tn`，3 = `w4_gemm_c2`；两个列分块变体实测慢
4-10×，“每子组覆盖 TN 列”的映射在这里并不合适）。它已被 §5.8 的 `nat_gemm_launch` 取代，保留只为 A/B。

### 5.9 `xq_launch`：DP4A 路径的激活量化（`xq.cpp:22-80`）

§5.2/§5.3 的权重是 SIn int8，激活必须在设备上量化：**每 32 值一个对称 int8 scale**（scale 是 **fp32**，
激活可以小到 ~1e-5，fp16 会掉进次正规区毁掉重建；权重 scale 保持 fp16），外加**每 16 值一半的
`sum(q)`**，这样整数点积能补上权重的 min/zero-point：

```
sum_k w_k x_k = sx * (sw * sum_k qw_k qx_k - mw * sum_k qx_k)
布局：x8[(g32*TB + t)*32 + i]  xmeta[(g32*TB + t)]  xsumq[(g16*TB + t)]（int2 = 两个半和）
```

* 网格 `nd_range<1>(TB*(K/32)*32, 32)`（每 32 值组一个子组），lane 取 `v/sg_max|v|` 求 scale、
  `round(v/sx)` 再 clamp 到 ±127，半和用 `permute_group_by_xor`（1,2,4,8 累加再 xor 16 一次）。
  **超预算的行写 0**，所以量化量不受 `n_real` 门控（门控会让模式 2 第一个 chunk 之后的所有 chunk
  保持未量化）。
* `up` 非空时按 `silu(x)*up` 量化，与 fp32 kernel 同序。
* `permute_group_by_xor` 是**子组集合操作**，必须所有 lane 都执行（发散的调用返回垃圾）。

### 5.10 路由专家的 grouped dp4a GEMM（`moe.cpp` 的 `moe_grp_*`）

专家的 GEMM 有两套实现，算的是同一个乘积、读的是同一批 GGUF block：

| | 激活 | 乘法 | 谁在用 |
|---|---|---|---|
| `moe_gate_up_launch` / `moe_down_launch` | fp32 | 反量化后 FMA | fallback，也是 dp4a 路径的参考实现 |
| `moe_grp_gate_up_launch` / `moe_grp_down_launch` | int8 + 每 32 组 f16 scale | dp4a | **prefill 的默认**（`PF_MOE_DP4A=1`），**decode 的默认**（`PF_MOE_DP4A_DEC=1`） |

dp4a 路径把激活量化成 int8 + 每 32 组 f16 scale，直接对**原始 GGUF block** 做 dp4a——Q4_K 的
32 值组就是 32 字节的 nibble，正好两个 dp4a 操作数，所以没有展开 pass、也没有额外的权重存储。

**tile 是形状，而 prefill 与 decode 的形状不同。** `M` 是一个 work-group 处理多少个
(token, expert) pair，**权重重读因子是 `ceil(p_e/M)`**：prefill 是每专家约 54 对 → M=8；
**decode 每个被选中的专家只贡献一行**，所以 M=8 的 tile 有 7/8 是空的。decode 因此有自己的
tile：单 token 用 M=1、批量用 M=2（`PF_MOE_CFG_DEC`，0 = auto）。

> **"decode" 必须是模式，不能是 token 数。** 选路曾经是 `dec_step = (n_tok <= 1)`，而**批量 decode
> 的 `n_tok = rows = N > 1`**——于是每一个批量 decode 步都被当成 prefill，跑的是 prefill 的 M=8
> tile。现在是 `mode == 0`。35B A3B / 2×A770 实测：decode 步 N=6/7/8/9 分别
> -24.6% / -27.5% / -10.4% / -30%。

设计讨论、其余 MoE kernel（router / CSR / reduce）、ncmoe 切分与三级专家缓存见
[design/15-moe-ncmoe.md §3.4](15-moe-ncmoe.md)。

### 5.11 qwen4exp：HC / PLE / 路由专家 / QSA / MTP kernel

qwen4exp 的 GDN、attention 与原生权重 GEMV 复用上面的共享 launcher；模型自有 kernel 分布在
`q4exp.cpp` / `q4_mixer.cpp` / `q4_verify.cpp`（HC、PLE、decode/verify 混合与 M 行核）、
`moe.cpp` / `moe_grp_u4.cpp` / `moe_q5_dp4a.cpp` / `moe_q6_dp4a.cpp`（路由专家与共享专家）、
`qsa.cpp`（索引器、selector、直接稀疏 attention）以及主机侧 `cpu/kernels/q4exp.cpp`。

**Hyper-connections（`q4exp.cpp`）**

* `q4_hc_norm_launch`：一个 work-group 处理一个 `(token, stream)`，模板 WG = 256 或 512
  （按设备 profile 的 `wg_clamped_for_queue`），先做 stream 内 RMSNorm，再乘该 stream 的 gate。
* `q4_hc_mix_launch`：`range<2>(token, n_embd)`，输出
  `mixed[c] = mean_s(sigmoid(gate[s][c]) * xn[s][c])`。
* `q4_hc_combine_launch`：对每个 `(token, stream)` 做
  `residual += block_out * 2*sigmoid(inject[stream]/hc)`。
* `q4_silu_scale_launch` / `q4_repeat_launch` 是 PLE/HC 的逐元素辅助。
* `q4_up_gemv_launch` 处理 **K 不是 256 倍数**的 up 投影（HC up 的 K = `hc_low_rank` = 320），
  按 32 值组直接反量化；`q4_inject_launch` 的 F32 分支是 HC scatter 投影（K = `hc_dim` = 10240，
  N = `hc` = 4，通用 GEMV 的 tiling 不接受 N=4）。它是**一个 256 线程 work-group 处理一个
  `(token, stream)`**：每 lane 拥有 strided float4 块、四个独立累加器，先发四对 float4 再 FMA，
  最后 warp `reduce_over_group` + 每子组一个 SLM 槽。实测单次 decode 的 96 次调用共 **1.93 ms**，
  取代了原来的单 work-item 串行点积；**求和顺序会变**（L0/L1 相对差 ≤4.4e-6，后面逐层到 ulp），
  所以它用 token 流和 27B decode-vs-prefill 判据验证，而不是假设位相等。`PF_Q4_INJECT=0` 回退旧
  kernel。
* `q4_hc_inject_mix_launch`（`PF_Q4_HCFUSE`，默认开）把 inject 与 `hc_mix` 合成一次
  `nd_range`：前 `n_tok*N` 个工作组跑 inject（与 `inject_f32_impl` 相同的 256-lane float4
  块、四个累加器、warp 归约 + SLM 折叠），其余跑 mixer 的 per-`(token, channel)` s-loop。
  两者都只读 `xn`，inject 的输出由后面的 `hc_combine` 消费，所以与两次 launch **逐位相同**
  （`PF_Q4_HCFUSE=0` 是 A/B）。要求 F32 workgroup inject 且 `n_embd % 256 == 0`，否则
  launcher 回落到原路径。

**PLE（主机，`cpu/kernels/q4exp.cpp`）**

`cpu_q4_ple_gate` 做 key/query 的 RMSNorm 与门控，`cpu_q4_ple_apply` 做 depthwise 卷积并写回 HC
残差。`ple_conv1d` 的布局是 **`[kernel][channel]`，`nb0 = kernel`**，所以 tap `k` of channel `c`
是 `w[k + kern*c]`，不是 `w[k*hc_dim + c]`。PLE 表行的 dequantize 走主机；已解量化的行由
engine 的 engram 缓存（直接映射、`row & (cap-1)`）缓存，见
[design/18-qwen4exp.md §5](18-qwen4exp.md)。

`cpu_gemv_group(..., chunk)` 的 `chunk` 是每个 pool job 处理的连续行数。默认是每个 job 一行，
而 PLE 的 key/value 投影一次 12 800 行，28 线程池共享的 `next_` 原子成了主成本。chunked 版本
每个 job 处理一段连续 flat `(token,row)` 索引，每行仍调用同一个 `gemv_row`、参数不变，所以
**逐位相同**；PLE 的 key+value 还合成一次两 segment 调用。`cpu_q4_ple_apply` 的两个
per-element `% n_embd` / `/ hc_dim` 改成嵌套 `(i,s)`/`(i,c)` 循环，算术和 4-tap 卷积顺序不变。
`PF_Q4_PLE_CHUNK` / `PF_Q4_PLE_APPLY_IDIV` 是 A/B；host PLE 的历史实测见
[PERFORMANCE.md](../PERFORMANCE.md)。

**Q5_1 down（`moe_down_q5_1_launch`，`moe.cpp`）**

32 值一组、`NPB=8` 的 dp4a down，直接读原始 Q5_1 block。两个 load-bearing 细节：

* 32 值块的 nibble 是**交错的两半**：元素 0..15 取 `qs[0..15]` 的低 nibble，16..31 取高 nibble，
  第 5 位是 `qh` 的第 *i* 位，即 `lo = qs[i%16] >> 4*(i/16)`；按 `qs[i/2] >> 4*(i%2)` 读统计量
  对、答案错（routed 输出 cos 0.7）。
* `m·xs` 项是**每 32 值组**的，不是每 lane 的：只加在 `lane%8 == 0` 上。第一版每个 lane 都加，
  零点被算了 8 遍（cos 0.08、rms 16x）。

hermetic 测试对 K=32/64/160/640、N=64/2560 与主机参考完全一致（cos 1.0）。

`q5_1_sb_pack` + `moe_down_q5_1_sb_launch`（`PF_Q4_Q5SB=1`，默认关）是 128 值 panel 重排的 A/B：
每行 20 个 24 B Q5_1 block 变成 5 个 96 B panel（`qs[64]` 用 Q4_K 的 split-half nibble 序、
`qh[16]`、`meta[16]`），layout 仍是一个 lane 一个 32 值组、4 B `qs`，FMA 顺序不变，所以
**逐位相同**；启动时 43 层重排 25.2 GiB 约 3.4-4.1 s。但它 **更慢**：down 0.1797 -> 0.2073
ms/layer（~70 -> ~61 GB/s），因为 bit-identity 固定了 `qs` 的 4 B/lane 加载形状，panel 只让
`qh`/`meta` 变得更宽、更频繁地被读。16 B/lane 的 `moe_row_gemv_impl` 能到 ~100 GB/s，但会改变
归约/分解，不是逐位相同。

**Q8_0 down（`moe_down_q8_0_launch`，`moe.cpp`）**

同样的契约和 warp 分解，但 Q8_0 block 是 34 字节（f16 d + 32 个 int8），没有 min；lane 的
4 个值是**有符号** int8。dp4a 只有 signed×unsigned，所以权重按 `q ^ 0x80` 偏置成 unsigned，
再减去 `-128·sum(xq)`；这个组和修正只加在 `lane%8 == 0` 上（每 lane 都加会重复 8 次）。
`qs` 从 block 偏移 2 开始，四个字节用两个 uint16 load，不能用未对齐的 uint32（AOT 加宽）。
它是四个 Q4_K/Q8_0-down 层（4、30、46、47）能 bank 的原因；layer 4 的 `PF_Q4_FFCMP`
预填 cosine **0.999999**。

**通用 expert down 的 K%256 规则（`moe_down_impl`）**

行 stride 必须是 `ceil(K/256)` 个 superblock 的**真实** `quant_row_bytes`，不是 `n_ff_exp/256`。
qwen4exp 的 K=640 时后者是 2（384 字节），而一行实际是 480 字节：第 1 行起全部读进下一行，
最后一个 partial superblock 也越界。修复是 `ceil(K/256)` + 把 K 之后的 block 清零 + down bank
末尾 256 字节 guard。GPU-vs-host cosine 从 0.00 到 **0.99995**。

**Q8_0 GEMV（`gemv_dec_q8_kernel` / `gemv_dec_q8_split_kernel<WPR=8>`，`gemv.cpp`）**

通用 lane=k 映射每个 8 值要做 8 次 scale、8 次 byte load 和 8 次标量 x load。该 kernel 每 lane
一次处理 4 个 int8：**两个 uint16 load**（payload 的 2-mod-8 对齐）+ 两个 float4 激活 load；
窄形状（rows ≤ 512，例如 320 行的 HC down）用 `WPR=8` 的 K-split + SLM reduce。
**不要改成 8 字节 uint2 load**：JIT 下对齐没问题，但 AOT `acm-g10` 会把访问加宽，prefill logits
去相关（max|diff| 15.4 / 18.6）；四个 uint16 才是正确形式。`PF_Q4_GEMV8=0` 回退通用路径。

**路由专家 prefill / decode（`moe.cpp`、`moe_grp_u4.cpp`、`moe_q5_dp4a.cpp`、`moe_q6_dp4a.cpp`）**

* **分组 DP4A** 仍是 prefill / decode 的主路径（`PF_MOE_DP4A`/`_DEC`，来自 profile）。decode
  的 `dec` 判定是 `mode == 0`（不是 `n_tok <= 1`）；M=1 单行、M=2 批式由 `moe.cfg_dec` 选择。
  多对路由的 decode（verify 的 ~40 pair 映射到 ~20 个唯一专家）使用两行 HLOAD tile
  `moe.cfg_dec_multi`（A770 62）：一个工作组一次读一对权重行，仍有精确的 active-row 分支，
  尾部单 pair 走 M=1 body，不补零做 dp4a；`PF_MOE_CFG_DEC_MULTI` 覆盖。raw Q5_K gate/up 的
  FUSE=2 分支把 superblock 的 words/scales 提到寄存器（`moe.guq5_hload`，A770 1，
  `PF_Q4_GUQ5_HLOAD`），与通用路径逐位一致。
* **raw Q5_K / Q6_K prefill DP4A**（`moe_q5_dp4a.cpp` / `moe_q6_dp4a.cpp`，profile
  `moe.q5_dp4a` / `q6_dp4a`，A770 1；BM/BN 为 `q5_dp4a_bm=64` / `q5_dp4a_bn=128`，其它卡
  0/32/256，`PF_MOE_Q5_DP4A[_BM|_BN]` / `PF_MOE_Q6_DP4A[_BM|_BN]` 覆盖）：Q5_K 把 5-bit 值展开成
  无符号 int8 做 `dp4a_s8u8`，再按每个 32 值组施加 u4-bank 的仿射项
  `sa*(step*dot+off*xs)`；Q6_K down 的块内值是 `v-32` 的有符号 8-bit，每 **16 值**一个 fp16
  scale（先 `dp4a_s8s8` 再按 16 值子块缩放）。**Q6_K 的行跨距是 210 字节，行起始只有 2 字节
  对齐**：禁止对该行直接用 assume-aligned `vload<uint4>`，`q6_load16` 必须用 2 字节 load 拼装；
  否则整行静默读错。这两条路径把 fp32-SLM 的逐元素 FMA 改成逐组整数点积，累加顺序变化，
  属于 near-tie 契约（top-1/输出流以 `test_moe_tiled` / `test_kernel_units_moe2` 和 margin
  oracle 判定，不要求逐位相同）。
* **native raw Q4_K / IQ4_XS gate/up prefill（`moe_dpas_raw4_ocl.cl`，A770 默认）**：直接从原始
  GGUF 144-byte Q4_K / 136-byte IQ4_XS superblock 读权重，不做 fused-u4 展开拷贝。SG8 int8
  DPAS K32 与 `moe_dpas_ocl` 的 AP/asa/axT 激活布局一致，gate/up 融合并写 `silu(gate)*up` 到
  pair 行（与 fused u4/Q5 路径同一输出契约）。Q4_K 用共用 32-byte qs chunk 的低/高 nibble 组
  （mask `0x0F0F0F0F`）和 fp32 epilogue `asa*d*sc*dot - (asa*sumx)*dmin*mi`；IQ4_XS 的 split-half
  nibble 经 packed 双值 constant LUT 展开，epilogue `asa*d*(ls-32)*dot`。默认 Q4_K MT2/NT4
  256-GRF（0 spill），IQ4_XS MT4/NT2 128-GRF（1504 B spill 换 2× occupancy，比 256-GRF 0-spill
  快约 3%）；`PF_Q4_DPAS_OCL_Q4_V`/`_IQ4_V` 选 0..5 变体，`PF_Q4_DPAS_OCL_Q4=0`/`_IQ4=0` 关。
  孤立实测（K=2048,N=512,E=256,top-8,np=8192）Q4_K 2.090 ms / 8.22 T-MAC/s（≈303 GB/s 权重读，
  接近 A770 ~310 GB/s 读上限），IQ4_XS 2.928 ms / 5.87 T-MAC/s；旧 grouped DP4A 为 12.23 ms /
  1.41 T-MAC/s（IQ4_XS 13.61 / 1.26），u4 bank OCL 为 2.33 / 2.99 ms（7.38 / 5.75 T-MAC/s）。内存由 exact raw bank
  (`bank->g/u`) 承载，不复制 offset/scale plane。
* **native raw Q4_K / IQ4_XS decode fused gate/up+silu+quant（`moe_raw_gemv.cpp`）**：
  `moe_raw_gateup_siluq_launch` 每 work-group 处理一个 (pair, 32-channel block)，1024 threads
  下每 warp 一条通道；SLM 以转置 `[8][ng]` dp4a-word 布局缓存激活行，Q4_K 用 mask 提取 nibble，
  IQ4_XS 用 codebook pack 展开；输出与 `moe_u4_gateup_siluq_launch` 相同的 pair-row CSR
  量化隐藏契约（可选 `pair` 有序网格用于 verify），1024 threads 下 0 spill。A770 默认开启
  (`PF_Q4_RAW_DEC=1`，`PF_Q4_RAW_GUQ_WG` 覆盖宽度)。孤立 M=1 top-8 实测 Q4_K 0.032 ms/layer
  (≈295 GB/s 权重读) / IQ4_XS 0.0495 ms，略快于 u4/cb4 decode（0.0355 / 0.0525 ms），旧 raw
  grouped+actq 为 0.0579 / 0.0626 ms。
* **融合 u4/cb4 gate+up prefill**（`moe_grp_u4_fused_launch`，`moe.u4_fuse`，A770 1，
  `PF_MOE_U4_FUSE`）：仅窄形状 BM32/BN64/TC2；一次 launch 把激活与两个权重平面各 staged 一次，
  先算 gate 再算 up，沿用两次调用的相同逐组算术，直接写 `silu(gate)*up`，与两次发射**逐位相同**。
* **decode fused gate/up+silu+quant**（`moe_u4_gateup_siluq_launch` / cb4 变体，以及 verify 用的
  pair 序 `moe_u4_gateup_siluq_ord_launch`，`moe.vfy_gu_ord` A770 1，`PF_Q4_VERIFY_GU_ORD`）：
  u4/cb4 decode 在一个 kernel 里完成 gate/up、silu 与按 32 组量化；工作组宽度取
  `moe.gu_siluq_wg`（A770 1024 = 每 warp 一个通道，其它卡 512 = 每 warp 两通道，`PF_Q4_GUQ_WG`）。
  verify 的有序版按 router 的 CSR pair 序发射（每 pair 的权重块仍连续流，重复专家 pair 在网格中
  相邻共享 L2 读），逐 pair 与原来的 token-major 路径逐位一致。
* **router CSR / reduce**：`moe_csr_build_launch` 在 `n_expert <= 256` 时用 warp/SLM 前缀和 +
  active 压缩做并行 CSR 构建（更大的专家表回落串行路径），输出的 `off`/`active`/pair 逐位相同。
  `moe_reduce_launch` 的 `top_k == 8` 路径预先装载 8 个 rank 行，保持原累加顺序。verify 的
  `PF_Q4_VERIFY_RTQ`（默认 1）把全部 token 行的激活量化折进 `moe_router_logits`，且多 token
  logits 网格采用 expert-major `e*n_tok+t`（逐位相同，少一次独立量化 launch）。

**fused router（`moe_router_softmax_topk`，`moe.cpp`）**

原来四趟：logits、softmax（512 个 `sycl::exp()` 在**单 work-item** 上串行）、top-k ids、wts。
现在一个 work-group 处理一个 token（256 或 512 lane），softmax 的和仍在 lane 0 上按索引顺序串行，
top-k 的 rank/tie 规则不变，因此与四趟**逐位相同**（`PF_MOE_RT_CHK`；qwen4exp 与 35B A3B 的
ids/wts/logits 都是 `bad=0`）。实测 router **0.43 → 0.07 ms/layer**；`PF_MOE_RT_OLD=1` 回退四趟。

**MTP verify / draft 的模型自有 kernel（`q4_verify.cpp`、`q4exp.cpp`、`q4_mixer.cpp`、`mtp.cpp`）**

qwen4exp 的 `spec.mtp_owned` 路径使用一套 M 行 verify 与 draft 核，而不是上面的通用
`mtp_concat`/verify plan。核心入口（细节与不变量见 §15.4 与
[04-engine.md §12.10](04-engine.md)）：

* `q4_verify_i8_gemv_launch`（M=2..9 或 M=16，1..4 段共享 K；SG=16 由 `decode.verify_sg` 选择，
  A770 16，与 SG=8 **逐位相同**）、`q4_gdn_verify_pre_launch` / `gdn_verify_recur_launch` /
  `q4_gdn_norm_quant_gemv_rows_launch`（`PF_Q4_VERIFY_FUSE` 融合 GDN pre/recur/gn+out）与
  attention 的 `partials_dec` 深度调度 split（`PF_Q4_MTP_ATTN_NSP`）。
* verify shared/HC：`q4_shared_gateup_verify_launch` / `q4_shared_down_verify_launch`
  （`shape.vfy_shared_gu_nc=8` / `shape.vfy_shared_dn_nc=32` A770）、
  `q4_hc_combine_norm_quant_launch`、`q4_hc_down_quant_rows_launch`、
  `q4_hc_up_mix_verify_launch`（`decode.vfy_hc_up` A770 1）；激活量化与
  `act_quant_grp_launch` 逐位相同，signed dp4a 精确，只有 float group 项累加顺序变化（near-tie
  契约）；M 行核越界几何返回 `false` 交给旧 `gemv_many`/`nat_gemm` 路径。
* verify 状态快照/回滚（`step_info::pc_active/mtp_dt`、每 token GDN/conv 快照、`qsave`、conv 窗口
  与 PLE history；`conv_state_update_launch` 修正两 token 的最旧 tap）与 draft
  （`q4_mtp_cat_launch`、`q4_mtp_eh_quant_launch` / `q4_mtp_eh_batch_launch` 精确 compact eh_proj、
  draft command graph、split head）在 §15.4 列出。

**QSA 主机 kernel（`cpu/kernels/qsa.cpp`）**

`cpu_qsa_bf16_gemv`（indexer 的 q/k 投影，BF16 权重）、`cpu_qsa_score_pools`（4-key pool 打分）和
`cpu_qsa_attn_head`（单 query head 的 q·K + softmax + V 累加 + gate）由 `PF_CPU_ISA`/`PF_QSA_ISA`
选择标量/AVX2/AVX-512。attention 的 AVX-512 形式针对 head_dim=256：16 个 zmm 常驻 q、16 个累加器
做 V；softmax 的 exp 是 6 次多项式 + `scalef`（|r|≤0.347，相对误差 ~1e-7），V 归约与 gate 同样
向量化。selector 的 512 个 pool 仍串行（~2.7 us/层，低于一次线程池唤醒）。BF16 GEMV 每 job 处理
8 行（一行一个 job 是 dispatch-bound：640 行/层 × 12 层）。实测 2 055 token：sparse attention
按单 token 折算 **25.4 → 52.1（AVX2）→ 62.5 tok/s**（AVX-512），选区 512/512 相同、score cosine 1.000000、
layer-0 `mixed` 逐位相同；96-token decode 的三档 ISA 端到端相同（`[q4]` 和 97.3-97.5，
真机 wall 约 101 ms，±0.2 的跑间差异），因为主机工作被 LM head 盖住。详见 [18-qwen4exp.md §4](18-qwen4exp.md) 与
[PERFORMANCE.md §4.4](../PERFORMANCE.md)。

**QSA 设备 kernel（`gpu/kernels/qsa.cpp` 与 `engine/arch/qwen4exp/qsa.cpp`）**

* **直接稀疏 attention（`PF_QSA_DIRECT`，默认开）**：`qsa_attn_direct_launch` 让 attention warp
  通过 `src_table` + `sel` 直接按页读 `kpool`/`vpool` 的选中行，不再先把它们 gather 到 compact
  pool。支持 KV dtype 相同且为 **f16、i8 或 i4**、`head_dim == 256`；混合 K:V / 其它几何返回
  `false` 并回落到 gather+经典 `attn`。i4 行按每字节两个有符号 nibble 读取，K 和 V 都适用每 32 维
  f16 scale 平面；i4 的 A770 默认走混合 s8×i4 DPAS K tile（32 维 int8 query 量化，partial 相对
  gather+经典 `attn` rel≈3.8e-4，near-exact），`PF_QSA_I4_DPAS=0` 回落到 scalar HPT2
  unpack+simd（`PF_QSA_I4_HPT=2`，max|diff|≈1e-5）。f16/i8 的逐 key dot、online softmax 与 split
  累加顺序与 `qsa_gather_rows_launch + attn_launch` 相同，partials **逐位相同**，因此 prefill、
  decode、MTP verify 的稀疏 attention 都默认走它；`PF_QSA_DIRECT=0` 恢复 gather。它同时服务三种 key 计数来源：
  host decode（`fixed_count`）、设备 selector / 稀疏命令图（`dyn->n_sel`）和 prefill 波次
  （`counts`）；`info != nullptr` 时由 warp 0 顺带写 scratch `step_info`（替代 gather 的 fused
  `sinfo` 写入）。
  **i8 K dot 默认 DP4A（A770 `attn.qsa_i8_dp4a=1`，`PF_QSA_I8_DP4A`）**：每个 warp 预先把
  query 每 32 维一组按 absmax/127 量化成 int8，每个 key 的 K 点积用两条 `dp4a_s8s8` 直接读
  int8 K（乘 `q_group_scale * k_scale`），V 仍以 f32×scale 累加；f16 KV 不受影响。
  16k 稀疏 attention 22.6→17.0 ms/layer，128k i8 cold pp 2803→3166 tok/s（+12.9%），
  vs 精确 f32-scaled i8 路径 0 confident flips（PPL +0.0008）；`=0` 回精确路径。
  **i4 混合 DPAS（A770 `attn.qsa_i4_dpas=1`，`PF_QSA_I4_DPAS`）**：内嵌 `qsa_i4_dpas.cl`
  （128-GRF，默认 8 warps/EU；256-GRF 实测慢 1.74×）每个 32 线程工作组处理 32 个 key：
  4 个 subgroup 各用 `intel_sub_group_i8_i4_matrix_mad_k32`（SG8，M=8 query head × N=8 key ×
  K=32 每 scale 组）算 8-key K score tile；softmax 按 subgroup 四路并行；V 累加用 f16 DPAS
  `intel_sub_group_f16_f16_matrix_mad_k16`（M=8 输出维 × N=8 head × K=16 key，概率逐 key/组
  转 f16，V i4 nibble 为精确小整数）。该栈 mixed builtin 消费有符号 i4 nibble（0xF 乘出 -1，
  不是 u4），打包二补码 KV 行直接送入；仅 K 点积使用与 i8 DP4A 同类的 32 维 query int8 量化。
  远端 A770（320 rows, nsel=2051, 16 heads/2 KV）：prefill **3.163→1.511 ms（2.09×）**，
  +combine **3.374→1.704 ms（1.98×）**；decode nsp96 **46.3→35.9 µs**，+combine
  **72.1→61.1 µs**；rel 5.20255e-4（baseline 5.20193e-4）。≈425 MB/call → ≈281 GB/s，接近
  ≈310 GB/s 向量化读上限。`PF_QSA_I4_DPAS=0` 回 scalar HPT2。纯 `i4_i4_matrix_mad_k64` 在
  DG2 被 IGC 丢弃（0 DPAS），query i4 量化 rel 7.7e-3 无收益；默认保持 mixed s8×i4。
  **dense 前缀**（`qsa_i4_dense_dpas`，`PF_ATTN_I4_DPAS`）按 `step_info` 处理 hpg=8
  dense/short full attention：1024-token chunk 4.263→0.945 ms（maxkv1024 4.5×）、
  12.861→2.427 ms（maxkv2048 5.3×）；全模型 4k prompt @512k/3072 cap 2572.6 tok/s，
  已追平 4k f16 reference 2546.3 tok/s。两个 kernel 128-GRF 均 0 B spill。
  `PF_ATTN_COMBINE_VEC=1` 为 opt-in float2 flat combine（0.139→0.137 ms，默认关）。
* **gather / compact 回退**：`qsa_sinfo_launch` / `qsa_gather_launch`（单行）与
  `qsa_sinfo_multi_launch` / `qsa_gather_rows_launch`（prefill 波次）把选中行按 paged 布局复制进
  compact pool；后者 dtype-agnostic（按 `krow_bytes`/`vrow_bytes` 字节搬，附带 i8/i4 的每 32
  值 fp16 scale 平面复制），由 `qsa_compact_ensure` 在需要回退时才分配。host selector 的
  `qsa_apply_update` 仍在主机侧维护 cache。
* **indexer（`PF_QSA_IDX_DEV`，默认开）**：`qsa_indexer_launch` 对 live `mixed` 做两个 BF16
  indexer 投影（每 32-lane 子组一行、四个累加器），随后对每个 indexer 头做 RMSNorm + RoPE：
  **每个头一个工作组、一线程一维**，RMS 的求和仍在 lane 0 上按 host 的 `j` 顺序串行
  （逐位相同），RoPE 的每一对独立并行计算。`qsa_indexer_batch_launch` 是 prefill chunk 的
  批量形式（逐 token 顺序一致）。`qsa_idx_update_launch` 写 raw-key ring，并在
  `pos % kp == kp-1` 时完成 pool 平均、norm+RoPE 与 f16 舍入；`PF_QSA_UPD_PAR`（默认开）把
  pool 边界更新并行化（每 `(pool, dim)` 一项按原 `kp` 顺序求和、norm/RoPE 逐维独立），
  `PF_QSA_UPD_PAR=0` 回到 lane-0 串行；`qsa_idx_update_batch_launch` 是 prefill 批量的等价形式
  （每个完整 pool 的成员按位置顺序平均，然后 norm/RoPE；replay host 的逐 token 顺序）。
* **score / top-k**：A770 selector score tile 默认 `attn.qsa_score_p=32`（`PF_QSA_SCORE_P=16/32/64`，
  R=8 行不变）：32 KiB→16 KiB SLM，16k score 0.94→0.73 ms/layer、64k cold/warm pp +1.4%/+1.8%，
  每对 pool 的算术与 P=64 相同。`qsa_score_launch` 对每个 pool 的 f16 行只读一次、四头共用
  （half8 load，`k` 升序的逐头 fp 累加顺序不变，逐位相同）；`qsa_score_rows_launch` 是
  prefill 的行版本。`qsa_topk_launch` 用单工作组（取卡上最大 WG，上限 1024；`PF_QSA_TOPK_WG`
  覆盖）跑 8 字节 rank-key 的 256-bin 基数选择：直方图**按 warp 私有**（WG1024 时
  `nwarp*256*4 <= 32 KiB` SLM，避免单直方图的同地址原子串行），当 cutoff bucket 的累计数
  正好等于剩余 rank（`acc == rem`，含单 key bucket）时提前结束（cutoff 低位为 0，选出的
  `key >= cutoff` 精确为 `n_top` 个）；选中的 pool id 在同一 kernel 内做 512-bitonic 排序并
  展开为 `sel` 顺序（`nt >= np` 时直接 identity 填充）。`qsa_topk_par_launch` 是精确的
  多工作组并行基数选择（相同 cutoff / pool / `sel` 输出，`byte-identical`），通过
  `qsa_state::dev_buf` 的两个 256-bin 直方图、prefix/rem/counter scratch 运行，供 pool 数超过
  `attn.qsa_topk_single_max_pools`（A770 32768 = 128k 深度；`PF_QSA_TOPK_SINGLE_MAX=0` 强制并行）
  时使用；`PF_QSA_TOPK_PAR=0` 强制单工作组形式。
* **设备 selector**：`PF_QSA_SEL_DEV` 未设时按 profile 的 `policy.qsa_sel_dev_depth` 自动切换
  （qwen4exp 2048 = 所有稀疏 decode 位置都走设备链 + 稀疏 decode 图；host selector 仅由
  `PF_QSA_SEL_DEV=0` 或 `PF_QSA_SEL_DEV_DEPTH=N` 显式回退；`=1`/`=0` 强制），设备 ring/pool 按 `(attention layer, slot)` 惰性分配并首次握手
  （`qsa_idx_handoff`，staged prefill 的 `pool_synced` 可跳过整池传输）。稀疏 decode 图用
  `qsa_dyn_info`（pos/n_vis/n_pool/n_top/n_sel/kp）经 H2D copy node 驱动固定网格，见
  [04-engine.md §6.5](04-engine.md)。MTP verify 在 selector 预算以下（`need=false`）仍走
  update-only 路径保持 indexer 状态；部分接受时由 `qsa_mtp_snap_ensure` /
  `qsa_mtp_verify_rollback` 保存和恢复每层 pre-ring 与 verify 行 raw keys，再按 accepted 行
  重放 `qsa_idx_update_batch_launch`。
* **prefill 设备 selector（`PF_QSA_PF_SEL_DEV`，默认开）**：chunk 的多 token selector 整套在设备
  上运行（`qsa_indexer_batch_launch` → `qsa_idx_update_batch_launch` → `qsa_score_rows_launch` →
  `qsa_topk_rows_launch`），host 不再在每层 rope 与 wo 之间 drain 队列；长上下文（pool 装不下每层
  设备池）走 `pf_staged`（每卡一个复用 staged pool，host pool 权威），否则走每层设备池。
  选择结果写入与普通 gather/直接 attention 相同的 `dsel`/`dcounts`；MTP verify 的 `mtp_v`
  同时保留 raw keys 快照。`PF_QSA_PF_SEL_DEV=0` 回退 host selector。
* **稀疏命令图**：`qsa_dyn_fill` 把单 token 的 pos/n_vis/n_pool/n_top/n_sel/kp 写进 host 的
  `qsa_dyn_info`，作为录制图里的 H2D copy node 送到每张卡；kernel 网格固定到容量（pool cap
  带余量），实际计数由设备 `dyn` 读取。细节与重录条件见 [04-engine.md §6.5](04-engine.md)。

**LRU / 两遍 prefill（engine 侧，不新增 kernel）**

qwen4exp 的每专家 LRU、pinned expert source（`PF_Q4_PIN_SRC`）、staging ring 回退和两遍
prefill 调度都在 `src/engine/arch/qwen4exp/forward.cpp` 与 `expert.cpp`，不在 kernel 里：
slot map 是纯主机侧决定，kernel 仍然只判断 `slot < 0` 就返回。bank 容量由 `--moe-vram-mb`
（ceiling，不是保证）或 profile 的 auto capacity 按每张卡实际空闲内存 clamp；`PF_Q4_BANK_Q5K`
（默认开）让 Q5_K gate/up 层也进入 bank，`PF_Q4_DN_I8` / `PF_Q4_U4BANK` 等按卡决定是否打包
（104 GiB 模型在 2x16GB 上装不下 u4 bank，保持 raw 专家，见 [18-qwen4exp.md §6.3](18-qwen4exp.md)）。
两遍 prefill 的每一批都以 `<= R` 个专家为界并重新量化 token 行激活
（`moe_actq_launch(A.h, ...)` 会覆盖 `A.xq/asa/xs`），所以 gate/up 读到的是本批的激活。
设计、容量策略与历史实测见 [design/18-qwen4exp.md §6.3](18-qwen4exp.md) 与
[design/15-moe-ncmoe.md §10](15-moe-ncmoe.md)。

**专家 down / router 的实测补给（2026-11-01）**

* `moe_down_q5_1_impl` 的 **61-84 GB/s 是 24 字节 block 的加载形状**，不是访存流。冷流实测
  （`dev/bench_q5cold.cpp`，256 slot / 300 MB bank、25 个不相交的 10-slot 子集，barrier-pair
  取设备时间）：纯 `uint4` 读 **363.5 GB/s**（天花板），Q4_K gate/up grouped **171**，
  Q4_K down **178**，Q5_1 一 lane 一 block **98-101**，Q5_1 SG8 **NPB=1 81-85 / NPB=8 73.8**，
  整行进 SLM 的 SG8 只有 **52**（每行一道 barrier 比省下的合并更贵）。原因：Q4_K 的 144 字节
  superblock 一次给一个 warp **128 字节连续的 `qs`**；Q5_1 每个 block 只有 16 字节 `qs`，
  SG=8 时 8 个 lane 有一半在读重复的 4 字节字。slot 是否相邻对 Q5_1 **完全无影响**
  （73.8 adjacent = spread）。**NPB=1 是逐位一致的**，0.1875 → 0.1674 ms/layer；
  `PF_Q4_Q5_LANE=1` 再快 15-25% 但**不是逐位一致**，保持 opt-in。
* **router 的两个核不是一个问题**。`moe_router_logits` 每个 `(token, expert)` 一个 32-lane
  sub-group，一个 decode 就是 512 个 work-group = **1 warp/EU（4096 warp 容量的 12.5%）**，
  但读 `ffn_gate_inp`（5.24 MB/层）已经到 **286 GB/s** = 流式天花板的 75%。真正贵的是后面的
  fused softmax+top-k：**每个 token 一个 work-group**，32 个 Xe-core 里只用 1 个（0.39%），
  **39 µs/层**（GEMV 的 2.2 倍）。它的相位拆分是 top-k 选择 28 µs / 归一化和 8 / exp 4 /
  扫描 6.5 / 归约树 6。把依赖 SLM 的加载批量提到寄存器（默认开，`PF_MOE_RT_FAST=0` 关）
  得到 **0.0422 → 0.0377 ms/层（-10.7%）**，端到端有小幅吞吐收益，ids/weights/logits **逐位一致**。
  三个重构都更慢：SLM max 合并 +65%、64-bit retire mask +29%、全 lane rank scan +12%；
  N 已经切满、K-split 会翻 near-tie，所以"再切一刀"没有空间。

---

### 5.12 原生宽度 dense block GEMM（`dense_ocl.cl`，2026-12-30）

A770 上 M>=2 的原生宽度 dense 量化块 GEMM 在 `src/backend/gpu/kernels/dense_ocl.cl`
中由按类型特化的 SG8 DPAS kernel 实现；launcher 是 `dense_ocl.cpp` 的
`dense_ocl_{u4,k5,cb4,q6,q3,iq3s,q2,...}_gemm_launch`，由 `dnnl_gemm.cpp` 的
native-width 分发调用。权重始终直接读原生平面，不做 dense int8 展开副本；激活由
`dense_pack_ap_i8` 一次性 repack 成 DPAS A 布局 `AP[k4][Mpad][4]`（4 K 字节/行/块）
和 `ASAT[ng][Mpad]`/`AXT[ng][Mpad]` f32 scale 平面（尾部 M 行写零，因此无 M 检查的安全
计算只在输出的 store 侧丢弃）。

**双模块与 tile。** `CMakeLists.txt` 从同一份 `dense_ocl.cl` 生成三个嵌入模块：

| 模块 | 编译选项 | kernel | 用途 |
|---|---|---|---|
| wide | `-cl-intel-256-GRF-per-thread` | `dense_*_gemm_ap` (17 个) | A770 默认；每类型 8×8 DPAS tile 形状 = MT/NT：u4 8/2、Q5 8/2、cb4 8/2、Q6 8/2、Q3 8/2、IQ3_S 8/2、Q2 8/2、s8 4/4；`dense_corr_f16_gemm` 8/2；O(64–128) 累加器寄存器 |
| wide-tail | 同 wide + `-DDENSE_TAIL_GUARD` | 同 wide，但 `i` 循环带 `if (m0 + i*8 >= M) continue` | 仅在 `M % tileM != 0` 的 partial-M 调用（M=1/7/17/32/65…）由 launcher 自动选择；full tile 走无分支 wide，避免 M=7/32 计算 7/8 填充行，也保住 M=512/1024 的 hot loop |
| compact | 128-GRF | `dense_k5_gemm_sb` | Q5/Q5_K M>=128 的 workgroup-shared decoded-B kernel：NSUB=8（wg64，M>=256）或 4（wg32，M=128）个 subgroup 处理同 N tile 的不同 M tile，workgroup 全部线程合作把 B 列 decode 到 SLM（每列 32B，stride 12 dword 无 bank conflict，双缓冲按 group 推进），每个 subgroup MT4×NT2；解码 ALU/权重读在 4–8 个 M tile 间共享；A 仍按 subgroup 从 global 读（MT4 向量/group） |

`PF_DENSE_OCL_WG` 仍可调 wide 模块 workgroup（默认 32）；compact 的 k5sb 由
launcher 固定 wg=64（`my>=8`）或 wg=32（`my>=4`）。

**实测（A770，K=2048/N=16384，M=512，单类型独立进程；one process per cell，
prefix cache/模型无关）**：Q5/Q5_K 9.0→13.4 T-MAC/s，cb4 9.3→12.1/11.7，Q3 6.5→7.8，
Q6 6.8→7.7，IQ3_S 9.0→9.5，Q2 11.0→11.7；M=128 同比例（Q5 7.5→10.9，cb4 8.3→10.2）；
M=1024 最高到 14.0（Q5_K）。oneDNN 原生 grouped 路径保持 Q8 28–33 / BF16 26–30 /
Q4 17–19 T-MAC/s。完整表、spill 审计和瓶颈分析在
[`docs/PERFORMANCE.md` §5.6](../PERFORMANCE.md)
与 [`docs/hardware/arc-a770.md` §4.10/§4.11](../hardware/arc-a770.md)。

**Spill 硬门。** 用 `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=... ocloc compile` 在
实际构建 GRF 设置下检查 `.asm` 的 `//.spill size` 与 `spilled -> Scratch`：
wide 与 wide-tail 的 17 个 kernel 全部 0 spill；compact 的 `dense_k5_gemm_sb` 在
128-GRF 有 64 B（2 个 32B 向量）spill（hot loop 内 4 条 scratch send/fill），换 256-GRF
后 spill 0 但占用率从 8→4 warps/EU，实测 Q5 M=512 从 13.4 掉到 ~9.0 T-MAC/s；因此保留
128-GRF + 64B 作为有数值依据的 tradeoff。不要在 wide 模块全局改 128-GRF：MT8×NT2 的
128 个累加器寄存器会大面积 spill（IGC 实测 u4/q6/q3/s8 等 2.3–4.3 KB）。

**限制因素（实测诊断）：** A770 纯 DPAS 循环的上限 ~47 T-MAC/s（与 oneDNN plain s8
41–44 同量级）。custom block kernel 在纯 DPAS 上加入每 group 的 A 向量 global load 后
掉到 ~15 T-MAC/s；在 shared-B Q5 里去掉 A load 可回到 ~31.8 T-MAC/s，说明 A tile 的
重复载入（NT 小，A 被每个 N tile 重读）和 load 延迟/发射是主限制，decode/scale epilogue
其次（去掉 epilogue 仅 +~12%，去掉 decode +~5%）。扩大 NT 需要更多累加器（MT4NT4=128
只在 256-GRF 可行且 4 warps/EU）；用 2-D SLM 同时共享 A/B 的试验（MG2×NG4）因每工作组
4.6–9 KB SLM 把 16 EUs/Xe-core 的驻留数压低，实测只有 6.5–8.3 T-MAC/s，不保留。Q6/Q3
每个 K=32 group 需要两次 DPAS（per-16 scale）且结果加倍 epilogue，硬件上限约为单 DPAS
类型的一半。后续若继续突破，需要在不牺牲驻留的前提下同时减少 A/B 的全局/共享载入
（例如更大的寄存器 tile + 分块 K 的 A 复用），而不是继续微调 epilogue ALU。

## 6. `qk_norm_rope_launch`（`qk_norm_rope.cpp:94-409`）

对 Q/K 做 per-head RMSNorm + RoPE，并把 K/V 写入 paged KV 池。

* Q buffer 每行 `qstride = n_head*2*head_dim`；每个 head 的第二段 `head_dim` 是 **attention gate**
  （`attn_launch` 从 `qbuf + head_dim` 读它）。
* 子组角色：`n_sg = n_head + 2*n_head_kv`；`sg < n_head` 处理 Q head `sg`；中间处理 K；其余处理 V。
* 网格 `nd_range<1>(n_rows*n_real*n_sg*32, n_sg*32)`（一个工作组 `n_sg` 个子组），`r = gid/n_real`，
  `t = gid%n_real`；`pos = pos[r]+t`，`row = r*tpb + t`，block table 行 = `slot[r]`；行不过
  `row_nr(info, r)` 或 `!active[r]` 就返回。

### 6.1 交错 M-RoPE

默认 `rpos = pos`。`mrope_on` 时，lane（= head 内维度对索引）决定 section：

```
sect_dims = s0+s1+s2+s3
sector    = lane % sect_dims
sec = 1 if sector%3==1 && sector<3*s1
      2 if sector%3==2 && sector<3*s2
      0 if sector%3==0 && sector<3*s0
      else 3
rpos = mrope[sec*(kMaxB*kMaxT) + r*kMaxT + t]
```

这是 `0,1,2,0,1,2,…` 的交错模式（section 单位是“对”，对应 `rope.dimension_sections` 如
`[11,11,10,0]`）；频率指数仍用全局对索引 `lane`。

### 6.2 per-head RMSNorm 与 RoPE

* 每 lane 跨步累加 `head_dim/32` 个元素的二次和，`inv = 1/sqrt(sg_sum(ss)/head_dim + eps)`，
  然后 `qh[lane+32*i] *= inv * q_norm[lane+32*i]`（K 用 `k_norm`）。norm 向量长度 `head_dim`，按维度
  索引而非按 head。
* 仅 `lane < n_rot/2` 参与旋转：`ang = rpos * exp2(-2*lane/n_rot * log2(rope_base))`，对
  `(x[lane], x[lane+n_rot/2])` 做半分割旋转（GPT-J 风格）。`≥ n_rot` 的维度不动。

#### YaRN（`--yarn`，默认关）

`rope_freqs` 是**每对维度的频率表**（`src/common/yarn.h`，YaRN 的 NTK-by-parts），由 engine 在
`m.load()` 之后建好并按设备上传（`act_set::rope_freqs`，单设备走 `d_rope_freqs`）；`rope_mscale`
是它的注意力温度项。两者都从 `engine::rope_freqs_for(dev)` 来：

* `rope_freqs == nullptr`（未开启）时走上面那条 `exp2` 原式，**逐位相同**——这是默认路径，
  也是 `test_gpu_stages` / `test_gpu_vs_ref` 覆盖的那条。
* 非空时 `ang = rpos * rope_freqs[lane]`，且 `cos/sin` 各乘一次 `rope_mscale`。乘法放在 `cos/sin`
  上而不是折进角度：旋转仍是旋转，只补偿幅值，这正是论文里 attention scaling 的做法。

YaRN 只改**每对维度的频率**，与 M-RoPE 正交——6.1 的 section 选择只用 `lane` 选位置，两者互不干扰，
所以多模态路径不需要额外处理。

`yarn_build` 里两处 blend 都写成差分形式（`blended + (extrap-blended)*(1-m)`）而不是凸组合，
这样 ramp 的两个锚点都精确：未触及的高频头部逐位等于原频率，完全拉伸的尾部逐位等于 `extrap/factor`。
凸组合形式在头部会带上 1 ulp 的 `m + 1 - m` 噪声，而在尾部带上 1 ulp 的 `extrap`——后者在
factor 32 下就是 ~2e-6 的相对误差。`tests/common/test_yarn.cpp` 把这两个锚点都按位钉住。

### 6.3 KV 写入

块内 token 偏移 `kb = table[pos/kBlockSize]`、`ko = pos%kBlockSize`。存储类型由**池指针类型**模板化
（`launch` 是泛型 lambda，`I8`/`I4`/`V8`/`V4` 是编译期常量）：`with_k` 按 `kv_k_dtype()` 选 K 的实例化，
K 的实例化内部再按 `kv_v_dtype()` 分派 V——所以 `--kv-type K:V` 能混合两个带 scale 的类型（i4/i8）。

* 非 int8/int4：K 写入 `pool + (((kb*n_head_kv + kh)*kBlockSize + ko)*head_dim) * elem`，布局
  `[block][kv head][token][head_dim]`；V 同理。
* int8：`unit = kb*n_head_kv + kh`；行指针 `krow = base + (unit*kBlockSize + ko)*head_dim`；scale 指针
  `ksc = base + (unit*kBlockSize+ko)*(head_dim/kI8Q)`（fp16）。每个 32 维块内 `m = sg_max(|v|)`、
  `sc = m>0 ? m/127 : 1`、存 `i8_quant(v, sc)`，lane 0 写 `ksc[i] = (half)sc`。
* int4：行指针按字节 `(unit*kBlockSize + ko)*(head_dim/2)`；每个 32 维块 `sc = m/7`、量化到 `[-7,7]`，
  偶数 lane 用 `permute_group_by_xor(sg, nib, 1)` 取相邻 lane 的高 nibble 打包成一个字节；scale 平面同 i8。

---

## 7. `attn_launch` 与 `attn_combine_launch`（`attn.cpp`）

### 7.1 调度

`HD = 256` 是寄存器数组 `acc[HD/32]` 的上限，不是要求 `head_dim == 256`：`qstride =
n_head*2*head_dim`，`pstride = 2 + head_dim`（partial 记录：`m`、`l`、`head_dim` 个累加值），
内层循环用 `head_dim / 32`，所以任何 32 的倍数只要 ≤ 256 都走同一条 classic 路径。特化 kernel 才
以 `head_dim == 256` 为条件，不满足时回落到这里（Qwen2-VL 的 64 宽头）。`fuse = (out != nullptr && n_splits == 1)`。四个候选按顺序试：`attn_xmx_launch`（§7.5，
`n_real > 1 && head_dim == 256` 时最先试）→ `attn_flash_kernel`（§7.3，`PF_ATTN_FLASH`）→ 分组 decode
kernel（§7.4）→ 经典 kernel（§7.2）。`grp` 来自参数或 `PF_DEC_GROUP`，默认取 profile 的
`attn.dec_group`（**两张卡都是 0**，理由相反；`kernels.h:263` 那句 “default on” 的注释已过时）。

分组 kernel 仅在 `grp && !kv_dtype_has_scales(kv_k_dtype()) && !kv_dtype_has_scales(kv_v_dtype())
&& !fuse && head_dim == 256 && n_head_kv > 0 && n_head % n_head_kv == 0 && n_head/n_head_kv == 4` 时
选中（`attn.cpp:359-360`；注意是 **K 和 V 都**不能带 scale 平面，i8/i4 因此没有分组路径）。
否则走经典 kernel，按 KV dtype 特化。

### 7.2 经典 kernel（`attn.cpp:379-602`，kernel 体 387-579）

* grid `nd_range<1>(n_wg*32, 32)`，`n_wg = n_rows*n_real*n_head*n_splits`：一个 warp 对应
  `(row r, token t, query head h, split s)`。
* partial 指针 `partials + ((r*tpb + t)*n_head + h)*n_splits*pstride + s*pstride`；inactive 行写
  `m=-inf, l=0`。
* **因果**：`n_kv = pos+1`；键范围切成 `n_splits` 段，`chunk = ceil(n_kv/n_splits)`，
  `t0 = s*chunk`，`t1 = min(t0+chunk, n_kv)`。
* **GQA**：`kvh = (h*n_head_kv)/n_head`（**分块**：连续 `n_head/n_head_kv` 个 query head 共享同一个 KV 头，
  对应 HF 的 `repeat_kv`/`repeat_interleave`）。注意 GDN 的 q/k↔value 配对是**取模**（见 §9）：同一个
  模型里两种约定并存，不要想当然地统一，它们只在 head 数相等时才一致。
* **向量化路径 `avec`**（默认，`attn_vec_env()` 默认值来自 profile 的 `attn.vec`，
  `PF_ATTN_VEC=0` 关闭）：每 lane 两个 4 维块 `d0=lane*4`、`d1=d0+HD/2`，Q/K/V 合并访问。
  非量化 `dot = dot4(qa,ka)+dot4(qb,kb4)`；int8/int4 时两块落在量化 block
  `lane/8` 与 `4+lane/8`，各自乘 scale（i4 用 `i4_ld4` 解包 nibble）。在线 softmax：
  `mnew=max(m,dot); e=exp(dot-mnew); corr=exp(m-mnew); l=l*corr+e`；V 用 `fma4` 累加
  （量化 V 同样按 `lane/8` 与 `4+lane/8` 取 scale）。
* **融合输出**（`fuse`）：gate 指针是 head 槽的第二半，输出 `(a/l)*sigmoid(gb)`。
* 否则写 partial（`part[0]=m`、`part[1]=l`、后续累加值）。
* 非向量的标量路径保留：`acc[HD/32]`，逐元素 `kv_ld` + 每个 32 维块一个 scale。
* 把 lane 扩到 16 维换 16 字节载入的写法**更慢**（4.45 vs 1.55 ms/层，`AGENTS.md`）：16 个累加器
  + 16 个 query + 16 个 K + 16 个 V float 会让 IGC 分配 128 个寄存器并溢出。8-warp/EU 的驻留波是
  架构性的，寄存器技巧买不到更多 warp。

### 7.3 flash 式 tiled prefill attention（`attn_flash_kernel<HPG,KV>`，`attn.cpp:146-273`）

`PF_ATTN_FLASH=1` 打开，**默认关**：它在 SLM 里 stage K/V 并做 FA-2 式子块，本意是消掉经典 kernel
每个 K/V 行按 query head（27B 上 HPG=6）和 query token 的冗余读（16k 下一个 512-token chunk 约
1.66 TB 的 K/V 读、~613 GB/s，确实带宽受限）。实测（2x A770，pp512 @16k）**96 vs 140 t/s**，因为
经典 kernel 受限的其实是每 score 的标量算术（32-lane 点积 + 子组归约 + exp 链），而不是 tiling 省掉的
那点 K/V 流量。要赢需要把点积放进 int8/dp4a 并改成每 lane 一个 key，而不是只做 tiling。
作用域：`!fuse && n_real > 1 && head_dim == 256 && HPG ∈ {4,6} && K 与 V 同型且带 scale`。

### 7.4 分组 decode kernel（`attn_group_kernel<HPG>`，`attn.cpp:37-132`）

`PF_DEC_GROUP` 可选（默认 off）。一个 warp 对应 `(r,t,kvh,s)`，`HPG=4` 个 query head 共享每次 K/V
float4 加载；每个 head 的运算序列与经典向量化 kernel 完全相同，因此 partial 逐位一致。无 gate、无
int8/int4。**两张卡都关，但理由相反**：A770 上它比经典 kernel 慢 5×（64k 深度）；Iris Xe 上是经典
kernel 更快（它有 4× 的 warp，K/V 冗余由 L2 承担）。同一个值、两份相反的证据——这正是按卡拆文件的
理由（见 §1.3）。

### 7.5 `attn_xmx_launch`：oneDNN int8 matmul 的 prefill attention（`attn_xmx.cpp`）

> **名字警告（务必保留）**：这里的 “XMX” 只是“用 oneDNN 的 int8 matmul”这个名字，**与 XMX 单元无关**。
> 早期 oneDNN 3.11.4 里 `ONEDNN_VERBOSE=2` 报的 impl 是 `jit:gemm:any` 且没有编译进任何 XMX GEMM
> kernel；不要从 `PF_ATTN_XMX` 的收益推断 XMX 单元性能。当前 oneDNN 版本/构建的算子实现以实际
> `ONEDNN_VERBOSE` 输出为准。

经典 prefill kernel 受限在每 score 的标量算术：每个 key 一次 32-lane 点积 + 一次子组归约 + 一次 exp，
而且每个 K/V 行按 query head 重读一遍。这条路径把两个 attention GEMM 写成**普通的 oneDNN int8 matmul**，
KV 先 gather 进连续 scratch（`attn_xmx.cpp:22-47`）：

```
QK^T : [M, 256] s8  x  [256, blk] s8 -> [M, blk] s32
softmax + 因果 mask + 把 P 重量化成 u8（每行一个 scale）
PV   : [M, blk] u8   x  [blk, 256] s8 -> [M, 256] s32
在线 softmax 的 rescale + 累加，最后除以 l
```

四条承重约束（每一条都改对/改错过）：

1. **普通 int8 matmul 沿 k 求和，所以 per-key scale 不能在事后施加**：K 与 V 各自必须只有**一个
   block 级 scale**，源头的 32 组 fp16 scale 在 gather 时折进值里，再由 block max 定这一个 scale。
   这就是 gather 要两遍（先 max 后量化）的原因。
2. **query tile 把共享同一 kv head 的所有 `HPG` 个 query head 堆起来**，matmul 宽度是 `HPG*rows`，
   于是每个 kv head 的 KV 只被读一遍、每个 query token 只贡献一次 score。
3. **matmul 永远以固定宽度 `kBlk = 8192` 运行**（零填充）。一次 oneDNN primitive 创建约 15 ms，
   per-chunk 的 `N` 会让 primitive 永远不可复用——单这一条就是 **12× 回归**。
4. **gather 里的 block-max 归约必须摊到很多工作组，绝不能只有一个**：单个 256 线程工作组归约整个
   8192 键块曾占一层 attention 37.8 ms 中的 **18.1 ms**（QK matmul 6.7、softmax 6.1、PV matmul 4.3）。
   现在是 `kGatherRed = 64`（来自 profile `attn.xmx_gather_red`，`PF_XMX_GRED` 覆盖，上限
   `xmx_gather_red_max = 512`）个工作组各归约一片到私有槽 `part[]`，再由一个小 kernel 折叠；`fmax`
   精确且可结合，所以 block scale 与整个输出**逐位不变**。实测 **18.1 → 9.1 ms**，64k 深度下
   512-token chunk 的边际 **975 → 833 ms（-15 %）**。

一级归约本身还有两个实现细节（`attn_xmx.cpp:425-459`）：每 32 维一组，
`max|k*scale| = |scale| * max|k|` 是**精确**的，所以 256 次乘+取绝对值+取 max 可以塌成 8 次；
四个组各放一条独立累加链（标量形式是每 lane 一条 256 长的 fmax 依赖链，正是这一阶段剩下 9 ms 的
来源），数据载入走 16 字节向量。

**三个已测的负面结论，不要重试：**

* **把 M 分块让 101 MB 的 score 矩阵塞进 16 MB L2 是 +53 %**。L2 卡的是 tile 的**面积**，所以
  oneDNN execute 次数涨约 7×，每次约 35 µs。
* **固定宽度留下的 per-block 填充是免费的**（反正要裁掉）。`xmx_tail_blk` 把尾块收缩到能覆盖余数的
  最小 2 的幂宽度，浪费最大的地方是浅深度（结束在 4096 时需 4608 键 = 1 块 = 44 % 填充，16k 是
  31 %，64k 只有 0.8 %），但实测**中性**（16k 每边际 chunk 563.7/565.3/566.7 vs 563.3/565.9/567.3 ms；
  64k 971.0/972.7/975.8 vs 971.3/972.8/978.3 ms）。保留是因为它不可能亏，`PF_XMX_TAILBLK=0` 恢复旧行为。
* **只从 scale 平面算 block max 是精确的**（每个非零 32 宽组把极值量化成 `|k| = 127`，故
  `max|k*scale| == 127*max(scale[])`），该 pass 的流量降 16× 而实测**中性**（833 → 830 ms）——
  因为 gather 受**页表查找延迟**而非带宽限制。这正是"并行化它"（-15 %）赢过"缩小它"的原因。
  没有采用还有格式上的理由：这个恒等式要求全零组存 scale 0 而不是 1（否则错到 127×），还要给
  `i8_quant` 加一个零 scale 保护（`0/0` 是 NaN）——一个 KV 格式的改动不值得 0.3 %。

**其余实现要点：**

* **per-row 索引数组 `orow`/`oh`/`olim` 由 device kernel 从 `info` 构造**，不是 host `q.memcpy`
  （`attn_xmx.cpp:875-906`）。每个 kv head 三次 host→device 拷贝会把主机钉在 GPU 上（in-order 队列
  上的 host 指针拷贝把主机与设备串行化），还会与复用的 host vector 竞争，约 2×。
* **`info` 与 `info_host` 分开**（`attn_xmx_launch(..., info, ..., info_host)`）：引擎现在可以
  把 device-USM 的 `step_info` 镜像传作 `info`（kernel 从设备读），此时主机侧判断
  `active`/`pos`/`slot`/`max_nkv`/`Mtot` 与 page-table 基址**必须读显式的 `info_host`**（未传才
  回落 `info`）。两者混用会在 i8-KV 长 prefill 里从主机解引用设备 USM 并崩溃/读错几何，这是
  一个已修复的静默/崩溃不变量；`attn` 的 backend 接口也同步带可选的 `info_host`。
* **softmax 是每个 query 行一个 256 线程工作组**（`xmx_softmax`，`attn_xmx.cpp:621-718`）：先一遍
  向量化的 block max，再一遍 `exp` + P 重量化（直接对 block max 归一化，`pmax = exp(blo-mb)`、
  `e2 = exp(score-blo)`、`p8 = round(255*e2)`、`ps = pmax/255`），于是不需要第二遍 exp 或 pmax 扫描；
  因果 mask 用每行的 `olim` 裁剪。被遮住的 key 直接写 `P = 0`。
* **scratch 按 queue 区分**：`xmx_get` 以 **queue 指针**为 key（`attn_xmx.cpp:161-168`）。函数内
  static 会被两个 `--layer-map` 设备共享，device 1 的 matmul 去读写 device 0 的 USM（跨设备页抖动，
  约 12×）。只有 query-tile 容量 `Mcap` 决定重分配——键块恒为 `kBlk` 宽、`max_nkv` 增长**不许**
  重分配（per-chunk 重分配 `[M,kBlk]` scratch 要花掉几秒）。
* **matmul 跑在主 oneDNN stream `p->st` 上**（`dnnl_gemm.cpp:549-567`），与 softmax/累加和所有稠密
  GEMM 同一个排序域，所以后续 SYCL kernel 自然排在 matmul 之后，不需要显式 wait。`PF_ATTN_STREAM=1`
  才把 QK/PV 放回独立的 `st_a` —— 那是旧路径，stream 是独立的排序域，会与下一轮 gather 竞争
  （§17）；`PF_ATTN_WAIT=1` 恢复每次 matmul 都等，仅用于诊断。
* **默认与作用域**：`PF_ATTN_XMX` 的默认来自每队列的设备 profile `attn.xmx`（A770/当前 profile 1，
  即默认开；`PF_ATTN_XMX=0` 强制经典 kernel），门槛 `attn.xmx_min_keys`（默认 2048，
  `PF_ATTN_XMX_MIN` 覆盖）。要求 i8 KV、head_dim 256、oneDNN 可用，且所有 active 行共用同一张
  page table（模式 1 / 2 都是整个 chunk 一个 slot，decode 的每行 slot 到不了这里），否则返回
  `false` 让调用方回落经典 kernel。两种输出形态都支持：融合
  （`out != nullptr && n_splits == 1`，直接写 gate 后的输出）与 partials（写 split 0，其余 split 填
  `(-inf, 0, 0)` 让 `attn_combine` 合并掉）。
* **诊断**：`PF_XMX_BREAKDOWN=1` 打印块循环内各阶段的墙钟（gather / QK / softmax / PV）——**唯一能给
  模式 2 的 512-token prefill attention 归因的办法**，因为 `PF_PROF` 需要 `PF_NOGRAPH` 而那会强制走
  模式 1 的 32-token 路径；每个阶段都带 `q.wait()`，绝对值被串行化放大了，只有份额有意义。
  `PF_XMX_TIME=1` 整个 call 的墙钟，`PF_XMX_DBG` 打印 `M`、`max_nkv` 与每块宽度。

**QSA 稀疏 attention 的对应实现**（`qsa.cpp`，详见 §5.11）：`qsa_attn_direct_launch` 是稀疏
prefill / decode / MTP verify 的默认 attention，f16/i8/i4 直接从 paged KV 的 `src_table`/`sel`
读选中行；f16/i8（以及 scalar i4 HPT2 回退）写出与 gather+经典 `attn` 相同/≈1e-5 的 partials，
A770 i4 默认走 32-key mixed s8×i4 DPAS K + f16 DPAS P×V（rel≈3.8e-4，`PF_QSA_I4_DPAS=0` 回 scalar HPT2），混合
K:V 回落 compact gather；
host selector decode 用 `fixed_count`，录制稀疏图用设备 `qsa_dyn_info` 的 `n_sel`，prefill 波次用
`counts`，并可融合写 scratch `step_info`。其上游是 `qsa_indexer_launch` / `qsa_indexer_batch_launch`
（BF16 投影 + 每头一工作组、RMS 按 host 顺序串行的 norm/RoPE）、并行的
`qsa_idx_update_launch` / `qsa_idx_update_batch_launch`、单 WG 每 warp 私有 256-bin 直方图 + 精确
早停 + 融合排序/展开的 `qsa_topk_launch`、以及多 WG 精确 `qsa_topk_par_launch`；设备 selector 在
`policy.qsa_sel_dev_depth`（qwen4exp 2048 = 所有稀疏 decode 位置）默认开启，稀疏 decode 图的 `qsa_dyn_info` 固定
网格/重录条件见 [04-engine.md §6.5](04-engine.md)。

### 7.6 `attn_combine_launch`（`gpu/kernels/attn.cpp` 的 `attn_combine_launch`）

按 `(r,t,h)` 归约 `n_splits` 个 partial：网格 `nd_range<1>(n_rows*n_real*n_head*head_dim, head_dim)`
（一个 head 一个 256 线程工作组，每线程一个 head 维）。`M = max_s m_s`；
`sum = Σ l_s*exp(m_s-M)`，`acc = Σ partial[s*2+d]*exp(m_s-M)`；乘以 `sigmoid(gate)` 后写出。
融合/非融合路径都乘 Q-gate 的 sigmoid。

---

## 8. GDN 卷积：`gdn_conv_launch` / `conv_l2_launch` / `conv_state_update_launch`（`gdn.cpp`、`conv.cpp`）

GDN 的 depthwise 因果卷积 + q/k 部分的 L2 归一化。

### 8.1 默认：`gdn_conv_launch`（warp-per-group，`PF_GDN_CONV_FAST` 默认开）

* GPU 层、`conv_k == 4`、`d_state == 128` 时走它（`graph.cpp` 的 `run_conv`）；否则回落
  `conv_l2_launch`。网格 `nd_range<1>(n_rows*n_real*n_groups*32, 32)`：一个 **warp** 负责一个
  `(row, token, group)` 的 128 个通道，lane `l` 拥有 `l`、`l+32`、`l+64`、`l+96` 四个通道。
* L2 归约因此是子组蝴蝶（无 SLM、无 barrier），与 128 线程 SLM 树的求和顺序**逐位相同**
  （128-token greedy 哈希不变）。
* `update_state=true` 时，单 token 行把 3 行滑窗的搬移折叠进同一 lane：该 lane 是它四个通道的唯一
  读者和写者，原地移位不需要跨 work-item 顺序，于是单独的 `conv_state_update_launch` 在 decode
  消失。chunk 行仍保留单独 launch（前几个 token 读旧窗口，最后一个才写新窗口）。
* tap 循环 `#pragma unroll` 固定为 4（GDN 的 4-tap 卷积）；`conv_state + slot*3*conv_dim` 是
  `kernel_size-1 = 3` 行滑窗；`cross_row=true` 时 tap 索引是批次绝对 token `gp = rr*tpb + p`，
  可读前一行的 qkv，一次调用覆盖整个 chunk-batched prefill。
* `silu_f` 后，前 `n_norm_groups = 2*n_k_heads` 组（q 和 k 段）做 L2 归一化
  （`1/max(sqrt(sum),eps)`）。
* `PF_GDN_CONV_FAST=0` 回到下面的通用 `conv_l2_launch`。

### 8.2 回退：`conv_l2_launch`（`conv.cpp`，CPU 侧是 `cpu/kernels/conv.cpp` 的 `cpu_conv_l2`）

* 组维度 `group_dim = head_k_dim`（调用方传 `hp.d_state`），`n_groups = conv_dim/group_dim`，
  tap 循环固定为 4。网格 `nd_range<1>(n_rows*n_real*n_groups*128, 128)`：每组一个 conv 输出
  通道块、128 线程，`ch = grp*head_k_dim + lane`，L2 归约用 128 宽的 SLM 树。
* 单 token 行需要单独调用 `conv_state_update_launch` 搬 conv 窗口。
* 其余语义（`cross_row`、滑窗、silu+L2）与 §8.1 相同。

### 8.3 `conv_state_update_launch`（`conv.cpp`）

网格 `nd_range<1>(n_rows*(conv_dim/256)*256, 256)`。把最后 3 个 qkv 行写回每 slot 状态，并在需要时写
检查点：`end_tok = pos[rr]+n`，`pc_active && end_tok % kBlockSize == 0` 时 `cap = pc_row_slot[end_tok/kBlockSize]`，
写 `snap.base + cap*stride + layer_off + gdn_per + {0,1,2}*conv_dim + i`。两个细节：

* 三个 tap 的来源用**绝对 token 索引** `a = rr*tpb + n-1`、`a-1`、`a-2`；落在本行内就从本次 forward 的
  `qkv_raw` 取（模式 2 的连续行），否则从保存的 state 取。这正是**部分**末行也正确的原因——短于
  `conv_k-1` 的行必须回上一行取，而不是读（尚未更新的）state。
* `last_row_only`（一次调用覆盖所有 chunk 行时）只有最后一行写常驻 state，但被标记了块边界的行始终
  写检查点池；`info->mtp_dry` 时一律不写 state（MTP 的 dry verify，见 §9）。

### 8.4 可选的全融合头 kernel（`PF_GDN_HEAD`，默认关）

`gdn_head_launch`（`gdn.cpp` 的 `gdn_head_kernel`）把 conv、L2、gated norm 与递归放进一个
work-group-per-head 的 kernel：prefill 的 scan 快约 10%，但 decode 只有 32 个 work-group（64 EU
的卡上并发不足），因此默认关、`PF_GDN_HEAD=1` 才启用；`PF_GDN_HEAD_COLS=4` 选 4 列/头，默认 8。

---

## 9. `gdn_launch`（`gdn.cpp:629-835`）

Gated DeltaNet 递归。两个数学等价的实现：`gdn_kernel<C,WPW>`（标量，`gdn.cpp:19-147`）与
`gdn_f4_kernel<C,WPW>`（float4，`gdn.cpp:152-246`）。

* `C` = 一个 warp 拥有的状态列（行）数；`col_groups = head_dim/C`；`total_warps = n_heads*col_groups`；
  网格 `nd_range<1>(ceil(total_warps*n_rows/WPW)*WPW*32, WPW*32)`（`WPW` 个 warp 一组）。
* q/k/v 在 `conv_out` 中打包（**q/k 用 key head 数，v 用 value head 数，两者一般不相等**）：
  `k_off = n_k_heads*head_dim`、`v_off = 2*n_k_heads*head_dim`。调用时 `head_dim = d_state`、
  `n_k_heads = n_group`、`n_heads = dt_rank`、`scale = 1/sqrt(d_state)`。
  `n_heads` 必须是 `n_k_heads` 的整数倍。
* **value head `h` 配对到 q/k 头 `h % n_k_heads`（取模/交错）**：
  `const int qk_head = head % n_k_heads;`。参考实现用 `ggml_repeat_4d` 展开 q/k 的 head 轴，其平铺语义
  是取模（`dst[i1*ne01 + k1] = src[k1]`），不是分块（`head*n_k_heads/n_heads`）。
  **两者的陷阱**：`n_group == dt_rank` 时（参考模型 Qwen3.5-0.8B，16 == 16）取模与分块**都是恒等映射**，
  错误实现完全不可见；Qwen3.8-27B 是 16 vs 48，分块会把 48 个 value 头与 q/k 配错，输出退化为重复
  （实测：模型只吐 1–2 个 token）。GPU 的 `gdn_kernel` 与 `gdn_f4_kernel`、CPU 的 `cpu_gdn`、
  以及 `tests/common/cpu_ref.h` 三处必须同步。
  注意这与 attention 的 GQA 展开**不同**：`attn.cpp` 用分块 `kvh = h*n_head_kv/n_head`（对应 HF 的
  `repeat_kv`/`repeat_interleave`）。两者不可互换。
* 状态布局 `state + slot*n_heads*head_dim*head_dim + (head*head_dim + col0)*head_dim`，即
  `[slot][value head][row][col]`，每 value head 一个 `head_dim×head_dim` 矩阵。warp 拥有 `C` 个连续行。
  `alpha`/`beta`/`ssm_a`/`ssm_dt` 都是**每 value head 一个标量**（共 `n_heads` 个）。
* 每 token 每 head：

```
bt   = sigmoid(beta)
sp   = softplus(alpha + dt_bias)
g    = exp(A * sp)
dots = S · k                      // warp 内归约
del  = (vval - g*dots) * bt
S    = g*S + k ⊗ del
out  = (S · q) * scale
```

* 状态在 token 循环前载入、循环后写回。`step_info` 的字段在循环外 hoist 一次：它们别名自己的写，
  在 token 循环里重读 host USM 比算术还贵。
* **检查点有两种触发**（两个 kernel 都一样）：`pc_on && (pbase+t+1) % kBlockSize == 0` 时把该 warp 的
  C 行状态写到 `snap.base + st*stride + layer_off + (head*head_dim+col0)*head_dim`；而
  `info->mtp_dt` 置位时**每个 token** 都快照一次（边界索引直接用 `t`），这是 MTP verify 把递归状态回滚
  到“已接受的 draft 长度”的基础。
* `info->mtp_dry` 置位时**跳过最后的状态写回**：verify 算完整条 forward 但不碰常驻的 GDN/conv 状态，
  于是 commit 可以精确地只前滚已接受的那几个 token（见 [04-engine.md](04-engine.md)）。
* `tpb_arg`/`nreal_arg` 允许融合调用覆盖 `info->tpb`/每行 token 数：`nreal_arg` 是完全融合的
  chunk-batched prefill（`PF_GDN_FUSE=2`）下那一行的**整个 batch** 长度，一个 warp 走完整批并带着递归
  状态。没有这个覆盖时 kernel 只处理第 0 行（`kMaxT` 个 token），后面每个 chunk 行都读到陈旧状态
  ——这正是 mode-2 prefill 那个 bug（CPU 的 `cpu_gdn` 一直是对的）。
* 配置（默认值全部来自 profile，见 §1.3）：
  * `PF_GDN_COLS` ∈ {1,2,4,8}（默认 `shape.gdn_cols` = 2）、`PF_GDN_WG` ∈ {1,2,4,8}
    （默认 `shape.gdn_warps_per_wg` = 8）。
  * 只有 `n_real >= PF_GDN_COLS_MIN`（默认 8 = prefill 的行宽）且 `head_dim % cols == 0` 才做列批处理，
    否则 `c = 1`（decode 每行只有 1 个 token，列批处理省下的共享 q/k 载入换不回减半的 warp 数）。
    MTP verify 的 `n_real = k+1 = 5` 落在门槛之下，实测每个 `PF_GDN_COLS>1` 变体在那里慢 1-1.7 ms，
    所以门槛是对的。
  * `PF_GDN_CONV_FAST`（默认 1）：warp-per-group 的 `gdn_conv_launch`（§8.1）；
    0 回到 `conv_l2_launch`。`PF_GDN_HEAD`（默认 0）/ `PF_GDN_HEAD_COLS`（4|8）：
    work-group-per-head 的全融合 kernel（§8.4），prefill 快约 10%、decode 更慢。
  * `PF_GDN_VEC`：**未设不是“默认开”**，而是“按规则”——float4 变体只在
    `n_real < shape.gdn_vec_max_rows`（两卡都是 2）时用，因为 float4 的状态切片占 4× 寄存器。
    27B / 2x A770 上每个 pass 的 ms：`n_real` 1/2/4/8/12/16/32 时 float4 是
    4.64/7.66/7.68/10.24/12.38/14.63/22.03，标量是 4.89/5.23/5.23/5.92/6.91/8.26/12.17——即 float4
    在 `n_real=1`（普通 decode）赢 0.25 ms，从 2 起就输 1.46×，到 32 输 1.81×；每增加一行 token 的
    边际耗时是 0.51 ms（标量 0.25 ms）。MTP verify 在 `n_real=5`，那里标量快 2.5 ms。`PF_GDN_VEC=0/1` 强制标量/float4。
  * 历史上曾有一个 `PF_GDN_PD`（"classic form：`at` 取更新后的状态"）的 A/B，它只剩注释、没有
    `getenv`，已删除——两种 `at` 形式不可切换，`gdn_launch` 的实际分派只看 `f4`、`c`（列数）与 `wpw`
    （每工作组 warp 数）三者。

---

## 10. `gated_norm_launch`（`gated_norm.cpp:14-46`）

每个 `(r,t,head)` 一个 warp，对 attention 输出做 gated RMSNorm：

```
inv = 1/sqrt(mean(a²)+eps)
out = a * inv * weight * silu(z)
```

`z` 是 GDN gate，`weight` 是 `ssm_norm`。调用参数 `n_heads = dt_rank`、`head_dim = d_state`。

---

## 11. KV 存储类型（`kv_type.{h,cpp}`）

```cpp
enum class kv_dtype_t : int { f32=0, bf16=1, f16=2, i8=3, i4=4 };
```

解析优先级（`kv_type.cpp`）：

1. `--kv-type T`（`kv_dtype_set_kv`，在 engine 构造前生效）；`T` 可以是单个名字（K、V 同型）
   或 `K:V`（K、V 独立，如 `i4:i8`）；
2. `PF_KV_F32 != 0` 或 `PF_KV_BF16 == 0` → f32；
3. `PF_KV_TYPE` 未设/空 → i8（默认）；
4. `PF_KV_TYPE = f32|fp32|0 / f16|fp16 / bf16 / i8|int8|q8 / i4|int4|q4`，或 `K:V`；未知 → 警告 + i8。

K 与 V 由 `kv_k_dtype()` / `kv_v_dtype()` 分别给出（`kv_dtype()` 是 K 的兼容别名），
`kv_dtype_mix_ok` 只允许混合两种带 scale 的类型（i4/i8）——它们的行字节数不同
（`head_dim` vs `head_dim/2`）但共用同一个 per-32 fp16 scale 平面。engine 的 pool 因此有
`kv_block_bytes()`/`kv_v_block_bytes()`、`kv_layer_stride`/`kv_v_layer_stride` 两套几何，
虚拟内存映射和 prefix-cache blob 也按 K/V 分别计算；`--kv-cap-mb` 的换算用两者之和。

**精度**：attention 的误差由 V 主导，不是 K。27B 对 fp32 CPU 参考的 mean|diff|：i8 0.035、
`i4:i8`（K=i4/V=i8）0.061、i4 0.183、`i8:i4` 1.49。所以 `--kv-type i4:i8` 用 i8 的 75% 字节
拿到接近 i8 的精度，并能装下 262144 上下文。

i8 几何：`[block][kv head]` 单元内是 `kBlockSize` 行 × `head_dim` int8，后接独立的
`kBlockSize × (head_dim/32)` fp16 scale 平面。成本 3 KB/token/layer（K+V）对比 bf16 的 6、f32 的 12。

i4 几何相同，但每个字节打包两个有符号 4-bit 值（低 nibble = 偶数 head dim，值域 `[-7,7]`，二补码），
一行是 `head_dim/2` 字节，scale 平面与 i8 一致；成本 1.5 KB/token/layer。`kv_dtype_bits` /
`kv_dtype_row_bytes` 给出每元素位数与行字节数，`kv_dtype_has_scales` 判断是否有独立 scale 平面。
混合时两个 kernel 都按 K 的类型实例化、在内部按 V 的类型分派（`attn.cpp`/`qk_norm_rope.cpp`
的 `with_k` lambda）。

`kv_ld_host` 是主机侧元素读取，**返回存储值本身**（i8 是原始 int8，i4 是符号扩展后的 nibble
`(v^8)-8`），不乘 scale；scale 的处理在 `engine::kv_read_vec`，那里才知道行几何。

i4 读取细节：`i4_ld4` 用**一次对齐 16-bit 加载**取 4 个 nibble（`d` 是 4 的倍数，字节偏移
`d/2` 必为偶数），再做 4 次提取——两次标量字节加载会让 16k decode 明显变慢（该 kernel 在长
上下文是**指令**而非字节受限）。性能取舍：i4 端到端 decode/prefill 与 i8 持平，收益是容量
（同预算 2x 上下文）；短上下文 prefill attention 因解包 ALU 慢约 20%，但被 GEMM 稀释。

---

## 12. 视觉编码器 kernel（`vit.cpp`）

mmproj 的线性层在文件里是 BF16（type 30）或 F32（type 0）、行主序 `[N][K]`。`qwen2vl` 与
`deepseek41v` 默认把它们注册到文本模型的 oneDNN int8 矩阵乘（`PF_VISION_DNNL`；`qwen3vl` 默认
不注册、需 `=1`，原因见 `docs/PERFORMANCE.md` §6.4），只有 norms/biases、patch embedding 和未被接受的张量仍由
`vit_*` kernel 直接读；`vit_gemm` 仍是 host 参考与回退路径。

| kernel | 说明 |
|---|---|
| `vit_gemm_launch` | `out[t][n] = alpha*Σ W[n][k]*x[t][k] (+residual)`。128 线程 WG，64 行 × 32 token tile，lane `TP=4` token × `RP=4` 行，K 按 64 宽 SLM 分块，`KU=8`；bf16/f32 均用此 tiling |
| `vit_layernorm_launch` | 每子组一行，`sg_sum` 归约；`var = E[x²]-mean²`；可选 bias；支持输入/输出 stride |
| `vit_gelu_launch` | 原地 tanh 近似 GELU，与 `ggml_gelu` 一致 |
| `vit_add_bias_launch` / `vit_add_launch` | 二维逐元素加法，独立 stride |
| `vit_rope_launch` | 2D 视觉 RoPE（作用于 fused qkv 的 Q/K）：pair → section（`sec = pair/(head_dim/4)`，每节一节），`sec==0` 用 patch 行 `py`、否则用 patch 列 `px`，频率指数每节重置；从合并 token 反推 `(px,py)` |
| `vit_attn_launch` | **双向非因果** attention，K/V 经 SLM（`HDP = HD+4`、`SDP = BK+4` 避免 bank 冲突），在线 softmax，`1/sqrt(HD)`。`head_dim` 64/72 仍是 16-32 query、64 key、128 线程；**qwen2vl 的 80 宽头默认是 ILP `vit_attn_ilp<80,48,32,1024,16,2,2>`**（`PF_VIT_ATTN=70`；BQ=48、BK=32、WG=1024、SG=16、每线程 2 个查询行的 score dot、2 个 PV 行共享一个 V `float4`），`0` 回落到 `32/32/512`（Iris Xe 的 512 线程上限会强制回退），`1/2/3/4/5/6/7/60/71/72/73/76` 是扫描变体，`51` 是 f32 oneDNN QK/PV 的 opt-in（更快但求和顺序不同，默认不用） |
| `vit_copy_launch` | `out[row][i] = x[row][i]`，独立 stride |

视觉 tower 的 RoPE 与文本模型的交错 M-RoPE 是两套不同的东西，见
[10-multimodal.md](10-multimodal.md)。

### 12.1 音频 tower 的两个 kernel（`at.cpp`）

AuT 风格的音频塔复用上面全部 `vit_*` kernel，只有两处不同，单独放在 `src/backend/gpu/kernels/at.cpp`：

| kernel | 说明 |
|---|---|
| `at_conv1d_launch` | 1D 因果卷积 stem（参考 `audio_model.cpp` 的 `conv1d_all`）：`out[t][o] = b[o] + Σ_tap Σ_i w[o][tap*x_in+i]·x[t*stride+tap-pad][i]`，零填充，按 `range<2>(y_frames, w_out)` 一线程一个输出 |
| `at_rope1d_launch` | fused qkv 的 Q/K 半部做 1D RoPE：每个 token 的每个 pair 用位置 `t` 和标准逆频率，作用在 `[n_tok][3*n_embd]` 的前两个三分段上 |

设计细节与取舍见 [13-audio-video.md](13-audio-video.md)。

---

## 13. 新增 kernel

1. 新建 `src/backend/gpu/kernels/<name>.cpp`，定义启动函数、在同一 TU 内声明 kernel lambda、包含
   `"kernels.h"` 与 `"kernel_utils.h"`。
2. 在 `kernels.h` 声明启动函数。
3. 在 `CMakeLists.txt` 加入 `.cpp`（无 globbing）。
4. **形状常量不进这个文件**：按 §1.3 把在卡上实测出来的宽度/SLM/split 判据加进那张卡的 profile，
   使用点按名字读；只有在**所有卡**都成立时才留字面量。
5. 新增 stage 测试：[12-build-and-testing.md](12-build-and-testing.md)。

---

## 14. CPU kernel 库（`src/backend/cpu/kernels/`）

CPU 后端是同一套算子的主机实现，**每个 kernel 一个 `.cpp`**，与 GPU 目录一一对应：

| 文件 | 内容 |
|---|---|
| `common.{h,cpp}` | 线程池（自旋+休眠混合、`ready` 握手）、ISA 分派表（AVX2 / AVX-VNNI / AVX-512）、融合反量化 GEMV（`gemv_row` / `qgemv_sb_*`）、RMSNorm 辅助 |
| `rmsnorm.cpp` `embed.cpp` `copy_row.cpp` `gemv.cpp` `qk_norm_rope.cpp` `attn.cpp` `conv.cpp` `gdn.cpp` `gated_norm.cpp` `xq.cpp` `dp4a.cpp` `i8.cpp` | 对应的 `cpu_*` 启动函数（声明在 `src/backend/cpu/cpu_types.h`） |

要点：

* 整个目录用 **`-fno-sycl`** 编译（CMake 的 `SI_CPU_SOURCES` 列表），因此 `<immintrin.h>` 与
  `__attribute__((target(...)))` 只在 host pass 生效，不进入 SYCL device pass。
* `cpu_types.h` 无 SYCL 依赖：`cpu_step_info` / `cpu_gemv_seg` 是 `step_info` / `gemv_seg` 的镜像；
  `src/backend/cpu/cpu_backend.cpp` 在调用边界做转换。
* 热点循环（点积、归约、整数 `maddubs`）按 `src/common/cpu_isa.h` 运行期选变体；
  `PF_CPU_ISA=scalar|avx2|avx512|avxvnni` 可强制。结构类 kernel（paged attention、conv/GDN、
  RoPE/M-RoPE）为标量/自动向量化，语义与 GPU kernel 一致。
* `gemv_seg.i8`（`cpu_gemv_seg.i8`）为 CPU 专有：为真时 `cpu_i8_gemv`/`cpu_i8_gemm` 从 `seg.w`
  指向的 GGUF block 直接做整数点积；Q8_0/未知格式与 scalar ISA 回退到融合 fp32。
* 新增 CPU kernel 的步骤见 [AGENTS.md](../../AGENTS.md) 的 “Add a CPU kernel”
  （同时加入 `CMakeLists.txt` 与 `SI_CPU_SOURCES`）。

---

## 15. MTP（NextN）相关 kernel（`mtp.cpp`、`mtp_argmax.cpp`）

MTP draft head 本身是一个普通的 full-attention Qwen3.5 block，复用 `rmsnorm` / GEMV / `qk_norm_rope` /
`attn`；只有输入准备与 verify 的 argmax 是新的。引擎侧（MTP plan / forward / verify / rollback / 接受
判定）见 [04-engine.md](04-engine.md)。

### 15.1 draft 输入：`mtp_concat_launch` / `mtp_capture_launch`（`mtp.cpp`）

`mtp_concat_launch`（`mtp.cpp:33-81`）一次 launch 产出 draft head 需要的 `2*n_embd` 宽行：

```
out[slot] = [ rmsnorm(enorm, emb(tok_slot)) ; rmsnorm(hnorm, h_{slot-1}) ]
```

* 网格固定 `nd_range<1>(kMaxB*kMaxT*256, 256)`（一个 token 一组），同样是**故意固定**——live 行数是设备
  侧状态。`h` 取本 forward 的主模型 hidden，按 `slot = r*tpb + t` 定位：`slot == 0`（批次的第一个
  token）取 `h_prev[r]`，否则取 `h[slot-1]`，即同一 flat 批次里的前一个 token（draft 链只有一个行，
  所以每个 step 的首 token 都落在 `slot == 0` 这条上）。
* 每线程持有每个 256 元素 super-block 的一个元素，所以反量化后的 embedding 与 hidden 行都留在寄存器
  里给第二遍用（不重读、不上 SLM）；两个二次和各自一次 `reduce_over_group`。
* **`tok_dev` 参数是这条链留在设备上的原因**：`tok_dev` 非空时 token 从设备内存读而不是
  `step_info::tokens`——head 的 argmax 直接写进 `d_mtp_tok[step]`，下一步的 `mtp_concat` 从这里读，
  于是一个 cycle 的 k 个 draft 背靠背下发，而不是 k 次设备 sync + k × 1 MB logits 拷贝 + k 次 host 扫描
  248320 个 float：**cycle 更短且输出逐字节相同**。它要求 MTP 层在主设备上（默认的
  `--mtp-device 0`）；跨设备仍走主机往返。prefill 与一条链的第一步传 `nullptr`。

`mtp_capture_launch`（`mtp.cpp:15-26`）把主模型 `output_norm` 之后的 hidden 行整块拷进专用缓冲，
这样 draft head 不会读共享的激活 scratch（后面会被别的 kernel 覆写）。

### 15.2 verify 的 accept argmax：`mtp_argmax_launch`（`mtp_argmax.cpp:216-230`）

对 `[M][n]` 的 logits 矩阵逐行 argmax，只把下标（可选地连值）写回——verify 每 cycle 要它做接受判定，
而把 `M*n_vocab` 个 float（M=5、n_vocab=248320 时约 7 MB）拷回主机再单核串行比较，实测占整个
MTP cycle 的 24 %。

* 现在是**每行一个 256 lane 工作组**：strided 合并访问（相邻 lane 读相邻地址），每 lane 在寄存器里
  留一对 `(value, index)`，然后 SLM 树归约。
* **平票打破到最小下标**——per-lane 扫描用严格 `>`，树归约里 `ov > sv[lid] || (ov == sv[lid] &&
  oi < si[lid])`。这与主机 `if (v[i] > best)` 的扫描**逐位一致**，所以输出的 token 不会变。
* 实测 **28×** 加速。`PF_MTP_AMCHK` 做 device/host 对拍（0 失配）。
  它是唯一的入口（GPU backend 的 `mtp_argmax.cpp`，全 `cpu` 时是 `cpu_backend.cpp` 里的主机循环），
  旧的 `PF_MTP_ARGMAX_CPU` 主机扫描已删除。
* 单行 `M == 1` 取卡上最宽的 work-group（A770 1024；profile `decode.argmax_unroll` /
  `argmax_unroll_n` 控制展开），多行 verify 保持每行 256 lane；平票规则始终是最小下标，与主机
  扫描逐位一致。调度器的纯 greedy 读回（`PF_GREEDY_DEV_ARGMAX`，默认开，`fetch_greedy_argmax`）
  复用同一 kernel 并使用独立 scratch，是否启用由 `arch_ops::device_argmax` 决定；qwen4exp
  `arch_ops` 现默认开启（`PF_Q4_ARGMAX_DEV=0` 回退 host）：split head 把两份 logits 留在
  设备端，只回传 (idx,val)，993 dense token 实测省 ~0.7–0.9 ms sample + ~0.5–0.8 ms logits
  fetch/step 且流一致（旧的 float 位型读回问题已随 split-head/设备端 logits 路径消除）；
  qwen4exp 的 MTP draft/verify 仍走自己的 `mtp_argmax_launch`（§15.4）。
  logprobs/penalties/`PF_DUMP_DEC_LOGITS` 与 CPU 始终走 host 路径。

### 15.3 候选受限的 draft head（默认关，`mtp_argmax.cpp:45-169`）

draft 每步只需要 head 的 argmax，而它的 head GEMV 要读**全部** 248320 行（794 MB 的 u4）。这条路径
改为在**候选集**上求值：候选集来自目标模型刚产生的分布（`mtp_cand_launch` 取 argmax 及其 `margin`
logits 内的 token，`ids[0]` 恒为源行的精确 argmax，所以受限 argmax 对该行逐位相同），
`mtp_gather_launch` 对每个候选行跑与解码 GEMV 相同的 int8 分组-scale 点积（一个候选行一个工作组），
`mtp_gather_argmax_launch` 取 argmax（同样平票到最小 id）。

**数值精确，实测不赚**：候选集只有 25/17/7 % 的概率包含下一步的 argmax（margin 8），即使放宽到
16384 行（词表的 7 %）也只有 81/77/83 %——分布一步之内跑得太远。净效果是一个 prompt 上
**23.04 → 23.31 tok/s**，另一个 **20.66 → 19.84 tok/s**。**默认关**（`PF_MTP_CAND` = 候选上限、
`PF_MTP_CANDM` = margin、`PF_MTP_CANDSRC` = 1 从 draft 自己的第一步取种子、0 从 verify 的 bonus 行取、
`PF_MTP_CANDDBG` 打逐步命中率、`PF_MTP_CANDV` 顺带返回所选 logit）；这机制是给更好的候选来源
（低秩预筛、或者更粗的 draft head）准备的。

### 15.4 qwen4exp 模型自有的 MTP verify / draft kernel

qwen4exp 的 `spec.mtp_owned` 路径不复用上面通用的 `mtp_concat`/通用 verify plan：kernel 在
`q4_verify.cpp` 与 `q4exp.cpp`，调度与状态在 `src/engine/arch/qwen4exp/mtp.cpp`，引擎侧流程见
[04-engine.md §12.10](04-engine.md)。当前要点：

* **M-row grouped-int8 GEMV（`q4_verify_i8_gemv_launch`）**：1..4 个共享 K 的 segment（q/k/v、
  wo、eh_proj、GDN/attention 投影）一次处理 `M = 2..9` 行，`M = 16` 只用于 16 位 prompt staging；
  M 行激活只量化一次，权重行对所有 M 行只读一次。默认 C2 形式 SG=8/C=2/TX=512（128 列/WG），
  `decode.verify_sg`（A770 16，Iris/Arc 140V/未知 8；`PF_Q4_VERIFY_SG`）可切到 SG=16：每个
  32 值组由一对 lane 各算 16 B，列块减半、驻留 warp 翻倍，但整数 group 点积、组顺序与 8-lane
  归约树不变，**SG16 与 SG8 逐位相同**（单元断言 + 模型流 hash 相同）。`PF_Q4_VERIFY_C2=0` 或
  低于 `PF_Q4_VERIFY_C2_MIN_ROWS` 时回落 SG=32 persistent warp-per-row 形式。GDN 的
  ssm_out 行 kernel 保持 SG=32（归约树不同，不要求与 SG=16 逐位相同）。
* **verify 的 shared / HC M 行核**（`q4_verify.cpp`）：
  * `q4_shared_gateup_verify_launch`（M 2..9）：一次把 mixed 激活按 32 组量化进 SLM，再用有符号
    dp4a grouped GEMM 算 gate+up，直接写紧凑 `silu(gate)*up` `[M][n_ff]`；每工作组列数取
    `shape.vfy_shared_gu_nc`（A770 8，其它 0 = 不启用；`PF_Q4_VFY_SHARED_GU_NC`）。
    `q4_shared_down_verify_launch` 融合 h 的量化与 down，列数取 `shape.vfy_shared_dn_nc`
    （A770 32，`PF_Q4_VFY_SHARED_DN_NC`）。
  * `q4_hc_combine_norm_quant_launch` 把 combine+norm+激活量化写进预量化 `hc_xq/hc_asa`；
    `q4_hc_down_quant_rows_launch` 对 M=2..9/16 用每输出列一个 256 线程工作组（一线程一个 32 值
    组），权重行跨 M 行共享、转置 f16 scale 平面 `wsc_t`、`asa` 转换提到循环外、融合 post-silu；
    `q4_hc_up_mix_verify_launch` 对 M=2..9/16 融合 `lo` 量化、4-stream up GEMV（所有 M 行只读一遍）、
    stream mix 与 F32 inject（`decode.vfy_hc_up`，A770 1，`PF_Q4_VFY_HC_UP`；预转换的 F32 Q8_0
    inject 平面 `[4][8192]`）。激活量化算术与 `act_quant_grp_launch` **逐位相同**，signed dp4a
    精确；仅 float group 项的累加顺序移动，属于 near-tie 契约（`test_q4_vfy_shared` /
    `test_q4_vfy_hc` 覆盖 M=2/5/9/16 与几何拒绝）。
* **GDN / attention verify 融合（`PF_Q4_VERIFY_FUSE`，默认 1）**：
  * `q4_gdn_verify_pre_launch`（M 2..9）把四个投影（`wqkv/wgate/beta/alpha`）与 causal-conv
    epilogue（silu、q/k-group L2、conv 窗口移位/32 边界快照、raw QKV `qsave` 写入）及
    beta/alpha 系数（`pre_bt`/`pre_g`）预计算合成一次发射；
    `gdn_verify_recur_launch` 读取预计算系数做 M 步 recurrence（无每 warp 超越函数），状态快照布局
    与普通 decode 相同，输出的 `conv_out` 已归一化时调用者必须传 `norm_pre=false`。
    `q4_gdn_norm_quant_gemv_rows_launch` 每头做 gated-norm+量化，再由 64×1024 grouped-int8
    kernel 让 ssm_out 权重行跨 M 行复用（并支持 `xq_tmp/asa_tmp` 预量化 scratch）。
  * attention 的 verify 复用 decode 的 `partials_dec` ring，split 数按深度调度（floor 4、每 32
    key 一个，`PF_Q4_MTP_ATTN_NSP` 覆盖）；它改变 fp split 累加顺序，属于 near-tie 契约，不能随便
    改 split 数（margin oracle 判定）。
  * 回滚状态：verify 期间 `step_info::pc_active/mtp_dt` 打开，`pc_row_slot[t]` 只给非末行
    `t < n-1`（末行状态不被 rollback 恢复）；GDN/conv 每 token 快照、verify 前 conv 窗口与
    PLE 主机 history 一起保存，部分接受时 `q4_mtp_rollback(j)` 恢复并以合并的连续 memcpy 重建
    conv 窗口；`conv_state_update_launch` 的两-token 最旧 tap 回退读 state 行 1（不是 2）。
    verify/rollback 缓冲由 `mtp_verify_ensure(rows)` 按请求实际的 `k+1` 行惰性分配
    （`qsave` n 行、GDN 快照 n-1 行；编译期上限 `kMaxVerifyRows = 9`，M=16 只服务 staging），
    扩行只重分配 verify 区域、保留缓存权重与 draft KV ring。
* **draft（`q4exp.cpp`、`mtp.cpp`、`moe.cpp`）**：
  * bundled `blk.<n_layer>.nextn.*` 绑到 `qwen4exp_model_extras::draft_layer`（不在 `m.layers`），
    `PF_Q4_MTP_DRAFT=1` 绑定，`PF_Q4_MTP_DRAFT_FILE` 可换更锐利的 Q8_0 sidecar。
    `q4_mtp_cat_launch` 在 draft 设备上由 pinned `enorm(emb(tok))` 与设备端 `st.res` 组装
    `[hc][2*n_embd]` cat（含 hnorm RMS）；不再每步做 residual D2H/H2D 与 host cat。
  * 固定形状 draft block 按 attention split 数 `nsp` 录成 SYCL command graph
    （`PF_Q4_MTP_CHAIN` / `PF_Q4_MTP_CHAIN_GRAPH`，默认开；捕获失败或其关闭时直接 device-input
    launch）。每个 `nsp` 一张图，回放前通过 graph copy node 读 pinned 的 pos/token/8 KiB
    enorm 行；descriptor ring 稳定。graph 随 draft state 缓存，ring 扩容时失效重录。
  * draft 的 LM head 复用 trunk 的 `policy.head_split` 两卡半 store（`i8_grp_quant_gemv_fast_launch`
    + 各卡本地 `mtp_argmax_launch`，host 合并按严格 `>`/最小下标），与完整 head 逐位相同，
    `PF_Q4_MTP_HEAD_SPLIT=0` 回落单卡。Q8_0 路由专家走量化激活 + native-block dp4a
    （`moe_actq_launch` + `moe_gate_up_q8_0_launch` + `moe_down_q8_0_launch`，`PF_Q4_MTP_Q8MOE=0`
    回退浮点路径）；稠密 draft 权重可上传为共享 grouped-int8 平面（`PF_Q4_MTP_I8GEMV`）；可选
    的 `PF_Q4_MTP_HC_FUSE` / `PF_Q4_MTP_ROUTER_FUSE` 同族融合与 routing 共存。
  * prompt draft KV staging 走 M 行 verify 核：`PF_Q4_MTP_COMMIT_BATCH` 默认 16
    （`PF_Q4_MTP_BIG_BATCH=0` 限制 8；几何不满足回退 8/2/逐 token，`0/1` 回退逐 token），
    16 位 arm 由 `q4_verify_i8_gemv_launch`、`q4_hc_down_quant_rows_launch`、
    `q4_hc_up_mix_verify_launch` 的 M=16 覆盖。`PF_Q4_MTP_EH_SHARED=1`（默认）只跨 PCIe 传紧凑
    `[T][n_embd] enorm + [T*hc][n_embd] hnorm*hprev`（40 KB/token 对 64）：
    `q4_mtp_eh_quant_launch` 用 `qv_quant_rows_sg` 的精确量化（`lmax/127`、零组 scale=1、
    `inv=1/sc`，不是 `moe_actq_launch` 的 `127/max`），`q4_mtp_eh_batch_launch` 复刻
    SG16/C=2 verify GEMV 的累加顺序（8 行/2-token 行组、512 线程 WG 64 列、四个 32-group K 分块
    进 8 KB SLM），draft KV 与旧 2-token 路径**逐位相同**。
  * draft 私有 f16 KV ring 由 `mtp_ring_ensure` 按请求长度按需增长：默认无上限
    （`PF_Q4_MTP_CAP` 可设硬上限，超限打印并回退普通 decode）；扩容保留权重，仅重分配 ring/表并
    更新显存记账，失败同样回退 plain。历史实测与完整表在
    [18-qwen4exp.md §7](18-qwen4exp.md) 与 [PERFORMANCE.md](../PERFORMANCE.md)。

---

## 16. DFlash2 块草稿器 kernel（`dflash.cpp`）

`src/backend/gpu/kernels/dflash.cpp` 的 launch API：目标 hidden 的分层捕获、动态卷积、
草稿 LM head、top-k 与 selector lattice。整体设计、几何推导与性能在
[设计 14](14-dflash2.md)，这里只列 launch 面。

| launcher | 作用 |
|---|---|
| `df_capture_launch` | 按目标层把一层的 post-norm+RoPE hidden 拷到交错特征缓冲的一个 slot |
| `df_conv_launch` | grouped dynamic depthwise conv（attn/FFN 各两处，side=0/1） |
| `df_gemm_head` | 草稿读出：共享的目标 LM head |
| `df_topk_launch` | `[M][n_vocab]` logits 的逐行 top-K，**两段式**（切片 + 合并） |
| `df_sel_launch` | selector lattice：`[M][K + K*K]` 的边权 |

### 16.1 `df_topk_launch` 的两段式切分

原始实现是一个 workgroup/行，top-16 的每 lane 私有表放在 SLM。对 `[M=6][n_vocab=248320]`
（5.96 MB）实测 **2.06 ms ≈ 2.8 GB/s**，地板约 300 GB/s——即 512 个 EU 上只起了 6 个工作组。

现在每行切成 `S` 片（`PF_DFLASH_SLICES`，默认来自 device profile 的 `attn.dflash_slices`，A770 上是 8），一次 launch 覆盖 `M*S` 个工作组、各自
归约成 `[M][S][K]` 的 partial，再由一个 workgroup/行合并。两点：

* **切片必须在一次 launch 里**，边界由 group 下标算。第一个版本每片单独 submit（好让边界是
  字面量），结果把工作串行化了（每次 submit 仍然只有 6 个工作组），实测 8.0 ms，**比原版差 4×**。
* **最优值不是占满机器的那个**：`S=1/8/32/64/128/256` → `2.09/1.39/1.52/1.69/1.70/1.67 ms`。
  超过 8 之后合并本身比多出来的并行更贵，说明 kernel 卡在每 lane SLM 插入链的**延迟**上而
  不是带宽上（1.39 ms 跑 5.96 MB 仍然只有 ~4 GB/s）。真要重写应该是每 lane 一个寄存器阈值
  + warp ballot 合并，不是更多切片。

> SLM 表从 `[tid][k]` 转置成 `[k][tid]` 可以消掉一个真实的 16 路 bank conflict
> （stride 16 个 float 让 256 个 lane 落在两个 bank 上），实测 **2.06 → 2.11 ms，毫无变化**。
> 那个转置是对的，但不是成本所在——这是"先试显然的东西"的典型。

### 16.2 `df_conv_launch` 的两个镜像轴序

base 张量是 **channel 最内**（`(c,t) = c + width*t`），dynamic 张量是 **token 最内**
（`(g,t,side) = g + n_groups*t + side*n_groups*conv_k`）。详见
[设计 14 §3](14-dflash2.md)。

---

---

## 17. 历史记录

本节保存已被替换或删除的 kernel 路径；正文只描述当前代码。

* **`st_a` 独立 oneDNN stream**：attention 的 QK/PV matmul 曾在与主 stream 不同的 `st_a` 上
  执行，注释曾声称“同一个 in-order queue 所以有序”——这是错的（stream 是独立排序域），
  下一轮的 gather 会覆盖 PV 还在读的行。现在都在 `p->st`；`PF_ATTN_STREAM=1` 只保留作 A/B。
* **`w4_gemm_launch`**（`2 <= M <= 8` 的行展开 u4 GEMM）已被 `nat_gemm_launch` 取代，默认
  `PF_W4_GEMM_MAXM=1`（仍走 oneDNN），保留作 A/B。
* **`conv_l2_launch` 不再是 decode 默认**：warp-per-group 的 `gdn_conv_launch`
  （`PF_GDN_CONV_FAST` 默认开）取代它，并把单 token 行的 conv 窗口搬移折进同一个 lane；
  `conv_l2_launch` 是回退路径。
* **`PF_GDN_PD` / `PF_ROW_PF`**：只剩注释、没有 `getenv`，已删除；`gdn_launch` 的分派只看
  `f4`、列数与每工作组 warp 数。
* **`nat_gemm` 的 M <= 13**：见 §5.8，14..32 的 `nat_gemm_big` 默认（`PF_NAT_BIG_ALL=1`）覆盖
  u4/k5/cb4/int8；只有 `PF_NAT_BIG_ALL=0` 时 k5/cb4 在 `M > 13` 返回 `false` 并回落 oneDNN。
* **DFlash2 top-k 的 6 个 work-group**：M=6 时一行一个 work-group 只有 6 个组，后来改为每行
  `S` 个 slice（默认 8）再合并；`PF_DFLASH_SLICES` 覆盖。
* **QSA 设备 selector 曾默认关闭**：早期设备工作与 routed experts 竞争，实测比 host selector
  慢，`PF_QSA_SEL_DEV` 默认关；后续 `qsa_score_launch` 池行只读一次、单 WG 每 warp 私有直方图 +
  精确早停、并行 kp 更新、直接稀疏 attention 与稀疏 decode 图使设备链在 8k 以上胜出，现由
  `policy.qsa_sel_dev_depth` 自动切换（qwen4exp 2048：所有稀疏 decode 位置；host selector 仅
  显式回退）。早期 8192 阈值只比较了设备 kernel 时间，忽略了 host 提交/选择在 CPU 争用下的
  代价：4290-token 稀疏 decode 实测 host 路径 27–28 ms/token，设备 selector 稀疏图
  18.7–19.1 ms/token。
* **qwen4exp 普通 greedy 的 in-forward 设备 argmax**（`PF_Q4_ARGMAX_DEV`）：曾因读回把
  float 位型当作 token id 而关闭；split-head 设备端 logits 路径修复后默认开启，`=0` 回退
  host 扫描；`mtp_argmax_launch` 仍服务 MTP draft/verify 与调度器 `fetch_greedy_argmax`。
* **raw Q5_K / Q6_K prefill 曾走 fp32-SLM tiled GEMM**：现 A770 默认改走
  `moe_q5_dp4a.cpp` / `moe_q6_dp4a.cpp` 的 DP4A 分块核（累加顺序变化，near-tie 契约）；
  `PF_MOE_Q5_DP4A=0` / `PF_MOE_Q6_DP4A=0` 可回退。
