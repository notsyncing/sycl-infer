# 15 — MoE 架构加载与 ncmoe 专家切分（含三级专家缓存）

本文覆盖 routed-MoE（Qwen3.5 / Qwen3.6 的 `qwen35moe`）在引擎里的三件事：

1. **加载与执行**：`qwen35moe` 架构的绑定、每层混合量化、shared expert 与
   sigmoid 门控 epilogue（§1–§3）；
2. **ncmoe 切分**：设备只保留固定的一部分专家，另一部分每步由主机计算
   （§4–§6）；
3. **三级专家缓存**：disk → RAM → VRAM，VRAM 那级是**实测**频次冻结的 bank，
   不是索引截断（§7–§9）。

§10 单独记录 `qwen4exp`（Qwen3.8-Flash-Next）：它不走这套三级缓存，而是"所有专家常驻主机 +
每专家 LRU 设备 bank"的另一条路径。

模型几何：35B A3B 为 40 层 trunk + 1 个 NextN 块，`n_expert=256`、
`n_expert_used=8`、`n_ff_exp=512`、`n_ff_shexp=512`，routed 专家占 18.22 GiB
（466.5 MiB/层）。

---

## 1. 架构注册与绑定

`src/model/arch/qwen35moe/load.cpp` 定义 `arch::load_qwen35moe(model &)`（由同目录
`load.h` 声明），在内部 hub `src/model/arch/registry.cpp` 的 `kLoaders[]` 注册。除
`qwen35` 已有的 GDN / 全注意力层绑定外，它额外绑定：

| 张量 | 含义 |
|---|---|
| `blk.N.ffn_gate_exps` | routed 专家的 gate，`[E, n_ff_exp, n_embd]` |
| `blk.N.ffn_up_exps` | routed 专家的 up |
| `blk.N.ffn_down_exps` | routed 专家的 down |
| `blk.N.exp_probs_b` | router 的 logits，fp32，`n_expert` 宽 |
| `blk.N.ffn_gate_inp` | shared expert 的门，`n_ff_shexp` 宽 |
| `blk.N.ffn_gate_shexp` / `up_shexp` / `down_shexp` | shared expert 本体 |

NextN 块（`m.mtp`）自己也有一套 `moe`（`blk.<n_layer>.nextn.*`），
`moe_t` 挂在 `mtp_layer_t` 上，因此 slot 表的最后一行就是 NextN 层
（见 `setup_moe_slots()`）。

`validate_hparams` 会拒绝几何不支持的模型。注意 `n_expert`、`n_expert_used`
不参与通用检查，它们是 MoE loader 自己的责任。

---

## 2. 每层混合量化：slot 步长必须逐层

35B A3B 的 gate/up 是 Q4_K，**down 有 37 层 Q5_K、3 层 Q6_K（34/38/39）**。
所以 `moe_slot_gb[] / moe_slot_ub[] / moe_slot_db[]` 是**逐层**的
（`src/engine/engine.cpp` 的 `setup_moe_slots()`），且另存一个 `_max` 供需要
"一个 bank"的场合取最大值。

这是本次踩过的最深的一个坑：早期实现把 stride 当成**每张量一个值**，
Q6_K 层读到 Q5_K 层的权重，症状是"模型能加载、48 层里 46 层对、
第 34/38/39 层错"——而且这三层的量化类型**只在这一个模型上**就这么排布。

自检方法：`setup_moe_slots()` 在启动时打印三种张量各自的层数与不同值的数量；
一个"静悄悄"的启动日志意味着混合量化没被检测到。

---

## 3. MoE 的 plan：四个 call

`record_forward` 的 MoE 分支（`graph.cpp`）把一层 MoE 编成：

```
call 0  moe_routed     router + CSR + gate/up + down + reduce（无 gemv 段）
call 1  ffn_gate_shexp, ffn_up_shexp      （shared expert 的 dense FFN）
call 2  ffn_down_shexp                    （无 residual）
call 3  moe_epilogue     sigmoid(gate_inp @ x) * shared，并加上 routed 半
```

顺序是必需的：routed 半先落进 `d_x`，shared 的 down 再读 `d_moe_shout`，
否则 residual 会被读到一半。

### 3.1 f32 门不能污染整类 call（oneDNN 门槛是全 call）

GDN 的 `ssm_beta`/`ssm_alpha` 是 f32。它们原先和 `wqkv`/`wgate` 共用一个 plan
call，而 **oneDNN 资格判定是 per-call 且全有全无**：一个不可转换的 f32 张量
就让整个 call 退回 fp32 反量化 GEMV，把 `wqkv`/`wgate` 一起拖下水。
拆成独立 call 后恢复 `gemv()` 分派。

### 3.2 `moe_gate_add` 的子组约简

`moe_gate_add_impl` 用 256-thread work-group、256-stride 的点积，但只在
**一个 32-lane 子组**里做约简——算出来的是部分和，shared expert 的门和
sigmoid 因此偏大约 20 倍。现在是**每个 token 一个 32-lane 子组**、
stride 32（`src/backend/gpu/kernels/moe.cpp`）。

### 3.3 slot 表

`slot_map[layer][expert]` 给出该专家在设备 bank 里的槽位，`-1` 表示不驻留；
所有 MoE kernel（gate/up、down）第一件事就是 `if (slot < 0) return;`。
所以"哪些专家在设备上"是一个**纯主机侧**的决定，内核不需要改。

### 3.4 路由专家的 GEMM：两条实现，和 decode 自己的 tile

专家的 GEMM 有两套实现，算的是同一个乘积、读的是同一批 GGUF block：

| | 激活 | 乘法 | 谁在用 |
|---|---|---|---|
| `moe_gate_up_launch` / `moe_down_launch` | fp32 | 反量化后 FMA | fallback，也是 dp4a 路径的参考实现 |
| `moe_grp_gate_up_launch` / `moe_grp_down_launch` | int8 + 每 32 组 f16 scale | dp4a | **prefill 的默认**（`PF_MOE_DP4A=1`），**decode 的默认**（`PF_MOE_DP4A_DEC=1`） |

**tile 就是形状，而 prefill 与 decode 的形状不同。** `M` 是一个 work-group 处理多少个
(token, expert) pair，**权重重读因子是 `ceil(p_e/M)`**：

* **prefill**：512 token × top-8 = 4096 pair 摊到 256 个专家（每专家约 54 对）。M=8 的 tile
  （`PF_MOE_CFG`，默认 case 43 = M=8 / C=2 / NSG=16）把权重重读约 7 遍，但这个 kernel 的
  **唯一权重只有 50-68 GB/s**（对 376 GB/s 的卡），所以**带宽不是稀缺资源，占用率才是**；真正绑住
  的是寄存器预算 `P = M*FUSE*C`（每个 P=32 的配置都落在 6.0-6.1 ms，P=64 是 7.0-7.3，P=128 是
  20-51）。
* **decode**：每个被选中的专家只贡献**一行**，所以 M=8 的 tile **有 7/8 是空的**——权重读一样多，
  dp4a 的活干了八倍。

**decode 的 tile 按 pair 数选**：单 token decode 用 M=1（每个专家恰好一对，更宽的 tile 是纯浪费），
批量 decode 用 M=2（有的专家拿两到三对，一行的 tile 会为每多出来的一对把它的权重重读一遍）。
`PF_MOE_CFG_DEC`（默认 0 = auto）选它，非 0 强制某个 tile。

> **"decode" 必须是模式，不能是 token 数。** 选路曾经是 `dec_step = (n_tok <= 1)`，而**批量 decode
> 的 `n_tok = rows = N > 1`**——于是每一个批量 decode 步都被当成 prefill，跑的是 prefill 的 M=8
> tile。现在是 `mode == 0`（`graph.cpp`）。这条曾被记成"decode 的形状不对 grouped dp4a，
> 所以 decode 走 fp32"，那是**形状诊断对、结论错**：tile 是编译期模板参数，"M=8 在 decode 上
> 7/8 空"从来不是放弃这条路的理由，而是给 decode 一份自己的 tile 的理由。
>
> 35B A3B / 2×A770 的 decode 步实测（`dev/bench_conc`）：fp32 路径 38.98 / 60.29 / 80.21 /
> 87.62 / 135.84 / 191.96 ms（N=1/2/4/8/16/32），而 shipped 的 dp4a + decode tile 是
> **37.93 / 56.06 / 66.19 / 78.54 / 129.63 / 191.37**——N=6 是 -24.6%、N=7 -27.5%、
> N=8 -10.4%、N=9 -30%。M=1 只对单 token decode 是对的（N=1 时 37.69 vs M=2 的 41.50；
> N=32 时反过来，212.77 vs 191.64）。

**decode 现在也和 prefill 一样量化激活**（int8 + 每 32 组 scale），所以 `test_decode_vs_prefill`
——decode 自己的判据——比较的是两个**在激活量化上一致**的路径，27B 分卡下仍然 3/3 通过；
prefill 的 oracle 不变（pp512 11171 / pp16384 1204 / pp65536 4779），MoE 精确性 oracle
对新旧 tile 都是 0/8192。代价是 **decode 的 token 流会变**（logits 动了，近似平局可能翻转），
这与文件里早已记录的"批处理会翻转近似平局"是同一类变化。MTP / DFlash 的 verify 是 **mode 2**
（k+1 行的批），所以仍用 prefill 的 tile，不受影响。

#### 3.4.1 SB128：把 32 B/组的权重读取换成 128 B/superblock（`PF_MOE_SB128`）

**问题**。`moe_dp4a_w` 让一个 8-lane slice 拥有一个 32 值组：lane `l` 读 `qs` 的 4 字节
（值 `4l..4l+3`），8 lane 拼成 32 字节。但 Q4_K 的 `qs[128]` 是四块 32 B，**块 j 的低 nibble 是
组 2j、高 nibble 是组 2j+1**，两者共享同一个 `(scale,min)`——于是每处理一对相邻组，同一个 32 B
块被读了两遍。四块 = 一次 warp 的 4 条 32 B 事务。

**改法**。一个 lane 取 `qs + 32*(l>>1) + 16*(l&1)` 的一个 `uint4`（16 B = 16 个低 nibble + 16 个高
nibble），8 lane 拼成整个 `qs[128]` 的连续 128 B，读一次；dp4a 数量不变，只是每组 4 个 dp4a/半。
探针 `dev/probe_moe_sb` 在真实 decode pair 数上（A770，M=1/C=2/NSG=16，与 case 58 同形）：
gate/up **1.25–1.78x**（n_pairs 16/32），down 1.08–1.35x；`max|A−B|/max|A|` 5e-7（只是 fp32 重排）。

**门控与边界**。SB128 只给 **Q4_K + KC==0 + decode**（`dec && QT==12`），因为 M=8 的 prefill
tile 和 down 投影在它下面**回归**（探针 down prefill 0.84x）；Q5_K/Q6_K 的块头布局不同，不接。
A770 上默认**开**（`moe.sb128 = 1`，实测 banked 配置中性、all-raw +3%），其他卡默认关；`PF_MOE_SB128` 是 A/B；`test_moe_grp_sb128`
是 oracle（对 `quant.h` 的反量化，rel 2e-8..2e-6，A770）。

**为什么这是内存优化而不是速度优化**。35B A3B 在 A770 默认 decode 里，两张卡的 bank 决策
都是 **"keep gate/up u4, down raw"**（默认配置不为 down 建 bank，理由见下）。两个 bank 各自的
账（实测日志，两卡都一样，卡1 的 down 略小）：

| 投影 | bank 占用 | raw 占用 | bank 相对 raw |
|---|---:|---:|---:|
| gate/up u4 | 6400 MB | 5760 MB | **+640 MB/卡** |
| down int8 | 5760/4896 MB | 3520/2992 MB | **+2240/+1904 MB**（更大） |

**gate/up 的 u4 bank 比它替代的 raw Q4_K 多占 640 MB/卡**（u4 store 0.625 B/w 对 Q4_K 的
0.5625），所以撤掉它、换回 raw gate/up 只省 **640 MB/卡**——不是 2 GiB。**down 的 int8 bank
比 raw 还大**得多（int8 1.06 B/w 对 raw Q4_K/Q5_K 的 0.56–0.75），它是"多花内存换 prefill 速度"
的选项，默认根本不建；只有强行 `PF_MOE_DOWN_I8` 把 down 也 bank 起来时才会多占 2 GB 级内存，
那不是可以"省"的部分。SB128 让 raw 的 gate/up 追到接近 bank 的吞吐（全 raw 只慢 ~2.4%），
于是可以选择撤掉 u4 bank：**每卡省 640 MB**，启动少一次 ~13 s 的 pack，代价 ~2.4% decode。
它是可选的取舍，不是免费收益。`PF_MOE_TIME` 在 command graph 下**不归因**（它只看到 capture，
`calls` = capture 次数），做 decode 归因必须加 `PF_NOGRAPH=1`。

---

## 4. ncmoe 切分：固定部分在 GPU，可变部分在 CPU

参照 llama.cpp 的 ncmoe：每个 token 只激活 `n_expert_used` 个专家，
所以**驻留集小于 `n_expert`** 时，缺的专家由主机补算。CLI：

```
--moe-resident N     每层驻留 N 个专家（0 = 全驻留，默认）
--moe-vram-mb MB     设备专家 bank 的字节预算（与上一者取更小者）
--moe-ram-mb  MB     主机 RAM 层的预算（0 = 关闭）
```

`moe_host_split()` = `moe_cache_.active() && !moe_cache_.all_resident()`。

### 4.1 主机半必须在 reduce **之前**换填，不能在之后加

这是本次真正的 bug，也是它为什么长成那样的原因：

设备 `moe_down_launch` 对 `slot < 0` 的 pair 直接 `return`，
所以 `d_moe_acc` 里这些行还留着**上一层**的值。而 `moe_reduce_launch`
会对**所有行**加权求和。

* 主机 pass 放在 reduce **之后**再加（第一版）：stale 行被当成当前层输出
  加权计入，正确值又加了一遍。
* 症状极其有辨识度：**layer 0 精确**（缓冲区初始为零）、**layer 1 起
  routed 能量虚高 2–4 倍**。逐层 routed 指纹从 300% 相对差降到 1%，
  剩下的 1% 是 fp32 设备 / fp64 主机的累加舍入。
* 正确顺序：主机先读 `d_moe_acc`、只覆盖非驻留行、写回，**然后** reduce
  一次性加权求和。`moe_acc_add_launch`（一个"事后追加"的入口）随之删除——
  有了正确顺序它就是死代码。

### 4.2 主机半读的是 MoE 自己的输入缓冲

主机 half 原先硬编码 `d_xnorm`。MTP 的 draft 层跑在 `d_mtp_xnorm` 上
（见 `spec/mtp.cpp` 里 `mtp_moe` 的注释），读 `d_xnorm` 等于拿**另一层**的
激活去算专家。现在输入缓冲作为参数传入。

### 4.3 主机 pass 不能进 command graph

它是带阻塞 `memcpy`/`wait` 的主机 pass，所以**每一处**图复录都要让路：

| 位置 | 处理 |
|---|---|
| 普通 decode | `moe_host_split()` → `nog` |
| 多设备 decode | `md_dec_ok && !moe_host_split()` 才复录图 |
| MTP verify | `v_pad == 0 && !moe_host_split() && vf_graph_usable()` |

任何一处漏掉，recording 会"看起来正常"，只是每一步静默丢掉所有无槽专家。

### 4.4 边界（实测，未解决）

* verify 的 **anchor 行**是对的（`PF_MTP_NOACCEPT=1` 组合并输出正确的流）。
* verify 的**第 2 行及之后**（决定是否接受草稿的那些行）不对：
  `--mtp >= 2` + 切分会输出错误 token。
* `--mtp 1` + 切分实测正确。

引擎没有假装它没坏，也没有留一条静默输出错字的路径：切分 armed 时把 MTP 钳到
k=1 并打印一行说明和绕法。这是**容量限制**，不是调优——要 k>1 就先别切分。

---

## 5. 主机半的算子

`moe_cpu_experts()`（`src/engine/moe_cache.cpp`）：

1. 读回该 layer 的 `d_moe_ids` / `d_moe_wts`；
2. `row[e] < 0` 的行进 CPU 列表（与设备的 `slot_map[e] < 0` 判据一致）；
3. 从 RAM 层或 mmap 取这三个 expert 的 GGUF 块；
4. 逐 pair 反量化 + **fp64 累加**（与 CPU 后端一致），
   `h = silu(gate) * up`，再乘 down；
5. memcpy 回 `d_moe_acc` 的对应行。

Expert 平面寻址：GGUF 里 gate/up/down 是**三个独立张量**，各自的基址不同；
只有 RAM 层把三个平面**打包**在一个 entry 里。曾把"打包式"指针算到 mmap 上
（`up = gp + ng`），读到的其实是 expert e+1 的 gate 平面——RAM 层一开
输出就变成乱码，而 `--moe-resident`（不开 RAM 层）完全正常。

---

## 6. 诊断

| 变量 | 作用 |
|---|---|
| `PF_MOE_RESIDENT` / `PF_MOE_VRAM_MB` / `PF_MOE_RAM_MB` | CLI 三个开关的 env 形式 |
| `PF_MOE_CPUDBG` | 每个 MoE 层一行：`il / n_tok / spilled of n_pairs` |
| `PF_MOE_REFDUMP` | 逐层 routed 指纹（sum/sumsq/max） |
| `PF_MOE_REFDUMP_ALL=1` | 打开**每一层**（默认只 layer 0） |
| `PF_MOE_REFDUMP_LAYER=L` | 只看第 L 层 |

**逐层指纹是本次唯一有效的定位手段。** `routed_exact` 是"前减后"的元素级差
（d_x 在 reduce 前后之和不可加，只有差分是诚实的 per-token 量）。
一个只 dump layer 0 的开关会发现不了 layer 34/38/39 的混合量化问题——
因为它第一次跑的时候 layer 0 恰好是对的。

`test_moe_ref`（`tests/model/test_moe_ref.cpp`）是主机侧 oracle：
`TEST_TOKENS` / `TEST_SNAPS` / `TEST_ROWS` / `TEST_TOKROW` 决定快照哪些
中间量。它的 MoE 参考实现与 llama.cpp 在 40 层上一致到 0.4%。

---

## 7. 三级专家缓存

```
disk   GGUF mmap           无预算，ground truth。命中失败 = 一次缺页，不是一次读
RAM    (layer, expert) 的   主机侧字节缓存，LRU + 字节预算
       GGUF 块             —— 让主机半不再去碰被 MADV_DONTNEED 掉的页
VRAM   设备 bank           每层 resident_ 个槽；内容是**实测冻结**的热集
```

`src/engine/moe_cache.{h,cpp}` 只有 slot 表 / 频次表 / RAM LRU，不含设备内存。

### 7.1 VRAM：实测频次，不是索引截断

`--moe-vram-mb MB` 是**预算**：`per_expert = gate+up+down 的 plane_bytes`，
`resident_ = min(resident_mb / per_expert, n_expert)`。
启动打印 `55 of 256 experts resident per layer`（实测 `--moe-vram-mb 100`
在 35B A3B 上）。

冻结发生在 `moe_calibrate()`：用一个 prefill 期间 `moe_calib_ids_` 收集的
**真实路由**填充频次表，再按频次降序取前 `resident_` 个（tie 取低索引，
保证确定性——slot 表会被录进 command graph）。
调用点在 `decode_batch` 的开头（一次性）：此时每层的路由都已收齐，
且产生它的 forward 已经结束。

**为什么不在 prefill 的尾部做**：多设备 prefill 是流水的
（`prefill_batch` 提前 return），它的尾部跑不到。

### 7.2 RAM：为什么缓存"块"而不是"解量化后的行"

一个专家 512+512+2048 行 fp32 权重是 ~25 MB，而它的 GGUF 块是 ~0.6 MB。
主机半本来就是逐 pair 反量化的，缓存行没有意义；缓存块才能拿到真正的收益——
**不再去缺页**。

LRU 的淘汰单位是**一整个专家**（三个平面一起）。
`ram()` 是 `const` 且返回指向 entry 的指针；它的两个计数器是 `mutable`
（查询不该改策略）。命中率在 `--moe-ram-mb 150` 下实测 48–66%。

### 7.3 `release_host_weight_pages()` 必须延后

这个 sweep 在 `alloc_buffers()` 里就跑，而 `setup_moe_slots()` 也在
`alloc_buffers()` 里、且**位置更后**——它要读 `moe_resident` 才能决定 keep-set。
第一版在这里问 `moe_host_split()`，永远得到 false（cache 还没 init），
专家页被 MADV_DONTNEED 掉，主机半每行都缺一次页：不慢就算了，还不可观察。

现在 sweep 延后到 `setup_moe_slots()` 之后（`moe_host_weights_deferred_`），
实测 `--moe-resident 64` 时释放量从 21603 MB 降到 2396 MB——差额就是保住的主机侧
专家页。

### 7.4 共享显存上的自适应 bank（`PF_MOE_BANK_AUTO`，默认开）

在共享 LPDDR 的设备上（Arc 140V，`global_mem_size` 28.12 GiB 与 30 GB 主机共用），
两个专家 bank 合计 23.4 GiB，只剩 ~1.1 GiB 给同一块内存上的主机——一个额外分配
就会 `UR_RESULT_ERROR_DEVICE_LOST`（L0 不强制 `global_mem_size`，见
[05-kv-cache.md](05-kv-cache.md) §8.1）。

`finalize_moe_banks()` 在 `alloc_buffers()` 末尾（KV 池与激活/状态缓冲已分配之后）
用 `global_mem_size - PF_MOE_BANK_RESERVE_MB(2048) - dev_used_bytes_` 算余量，按
价值/字节保留：先保 gate/up u4（1.3 GiB 换 ~25% prefill），不够再连它一起砍；
被砍的平面改为 raw 上传（`upload_raw_tensor`，在主机页释放之前）。

down int8 bank **先砍**：净占 4.1 GiB（int8 10.4 vs raw 6.5），只换 ~12-14%
prefill，而 decode 反而慢 5%（raw Q5_K 0.6875 B/w 对 int8 1.125）。`=0` 恢复旧的
eager 双 bank；`PF_MOE_DOWN_I8`/`PF_MOE_U4BANK` 仍可单独强制关；`PF_MOE_BANK_RESERVE_MB=0`
在物理放得下时保双 bank。

实测：普通 ctx 下自身占用 27 235 -> 23 091 MiB，prefill +13.7%、decode -5%；
最大安全上下文从"无"（基线 1.1 GiB 余量）变为 **448k (i8) / 896k (i4)**。

`PF_MOE_GRP_U4_PF` 默认开启：prefill 的 gate/up 走一次 `moe_grp_u4_launch` 覆盖所有活跃专家（=0 恢复逐专家 oneDNN，decode 不变）；A770 实测 35B prefill 1.44x@365 / 1.92x@3.4k / 2.18x@16k，输出 byte-identical。
down-int8 bank 存活时的 `csr=true` scatter 分支也已实测：`PF_MOE_BANK_RESERVE_MB=0 --max-slots 1`（小 ctx，否则 dev0 差 123 MiB）可让两卡的 down bank 都保住，`moe_scatter_launch` 命中 37 次（=0 时 0 次），prefill 1.48x@384 / 1.39x@3381，argmax 与 32-token 贪心流一致；logit 差异与 down bank 被 shed 时同量级，来自 grouped 内核的求和顺序而非 scatter。默认 `PF_MOE_BANK_RESERVE_MB=2048` 会 shed down bank，因此该分支只在这类非默认配置下触发，无需修复。

---

## 8. 多设备与 CPU 分区

slot 表按 `n_layer + 1` 行构建（最后一行是 NextN），并 memcpy 到**每个**设备的
`moe_as_[d].slotmap`。`bind_moe_acts(dev)` 负责在换设备时换这套指针；
`record_forward` 的 MoE 分支用的 `dev` 来自该层所属分区。

主机半按"算它的那个设备"入队（`dev` 参数穿到 `moe_cpu_experts`），
因此双 GPU 的切分两侧各自在自己队列上做主机 pass。

---

## 9. 环境变量速查

| 变量 | 默认 | 说明 |
|---|---|---|
| `PF_MOE_RESIDENT=N` | 0 | 每层驻留 N 个专家；0 = 全驻留 |
| `PF_MOE_VRAM_MB=MB` | 0 | 设备 bank 预算；0 = 由 N 定 |
| `PF_MOE_RAM_MB=MB` | 0 | 主机 RAM 层预算；0 = 关闭该层 |
| `PF_MOE_CPUDBG=1` | off | 每层 spilled/总数 |
| `PF_MOE_REFDUMP_ALL=1` | off | 逐层 routed 指纹 |
| `PF_MOE_DP4A` | 1 | prefill 走 grouped dp4a 专家 GEMM；0 = fp32 反量化路径 |
| `PF_MOE_DP4A_DEC` | **1** | **decode 也走 grouped dp4a**（配 decode 自己的 tile，§3.4）；0 = fp32 反量化路径 |
| `PF_MOE_CFG` | 43 | prefill 的 tile（case 43 = M=8 / C=2 / NSG=16） |
| `PF_MOE_CFG_DOWN` | 43 | prefill 的 down tile（与 gate/up 同 case） |
| `PF_MOE_CFG_DEC` | 0 | **decode 的 tile**：0 = auto（单 token 用 M=1、批量用 M=2），非 0 强制该 case（§3.4） |
| `PF_MOE_GRP_U4_PF=0` | 1 | =0 恢复逐专家 oneDNN（默认走 grouped u4 单 kernel，decode 不变） |

测试侧：`TEST_MOE_RESIDENT`（`stage_env::make`）让 stage 测试也走切分路径；
`test_decode_vs_prefill`/`test_gpu_vs_ref`/`test_multimodal` 都认这个变量。

---

## 10. qwen4exp：主机常驻专家 + 每专家 LRU

Qwen3.8-Flash-Next（`qwen4exp`，104 GiB，512 专家/top-10）走的是**另一条**专家路径，
和上面的 `moe_cache` 三级缓存不共用：

* **所有 routed 专家始终在主机 mmap 里**（71.7 GiB），没有"哪部分留在设备"的通用切分。
  `engine.cpp` 对 model profile 的 `moe != engine_cache` 直接设 `moe_host_only_ = true` 与
  `moe_cfg_.host_only = true`，
  `moe_cache` 因此算出 `total = 0`、启动打印 `bank 0/512 resident per layer`；它的设备路径在
  `record_forward` 的 `seg_plan` 分支，而 q4exp 在 `q4_forward` 里自己走层。**两条路径不会相遇。**
* q4 的 GPU bank 是 `src/engine/arch/qwen4exp/forward.cpp` 自己分配的**每专家 LRU**：`--moe-vram-mb 16000` 给出
  每层 124 个槽、43 层（15.3 GiB），其余 5 层（down 为 Q8_0 的 2/4/30/46/47）全部留在主机。
  slot map 是纯主机侧决定，kernel 仍然 `slot < 0` 就返回。
* 预填充超过 bank 容量时走**两遍**：512 token 的一层最多选中 328 个不同专家，而 R=124，所以
  按 `<= R` 分批，每批有自己的 slot map 和上传；每个 `(token, expert)` 只算一次。每批开始时
  **重新量化 token 行激活**，因为 `moe_actq_launch(A.h, ...)` 会覆盖 gate/up 要读的
  `A.xq/asa/xs`。
* 专家上传走**每设备 32 槽 pinned staging ring**（异步 device copy、按事件节流），不走
  pageable `q.memcpy`；后者会阻塞主机直到 in-order 队列排空，实测只有 ~2 GB/s。
* 主机常驻页由 `release_host_weight_pages()` 的 keep-set 保住（`moe_resident == 0` 时所有专家
  张量都进 keep），`q4_prefault` 再逐页 touch 一次，避免每 token 冷缺页。PLE 表同样保留并被
  engram 缓存覆盖。

实测、死胡同与完整开关见 [design/18-qwen4exp.md](18-qwen4exp.md)；GPU 侧 kernel 细节见
[design/03-kernels.md §5.11](03-kernels.md)。

---

## 11. 历史记录

* **“grouped dp4a 在 decode 慢 1.38x”是在错误的 tile 上测的**：当时 `dec_step` 的判据是
  `n_tok <= 1`，一个**批式** decode（`n_tok = N > 1`）被当成 prefill，跑的是 M=8 的 tile，
  7/8 是空行。现在 `dec_step` 看 `mode == 0`，decode 用自己的 M=1（单 token）/ M=2（批式）tile，
  N=6/7/8/9 的步进是平坦的 75.5/78.7/78.7/87.9 ms。
* **`PF_MOE_PERSIST`（work-stealing expert GEMM）** 在每种配置下都精确、但慢 3%：`PF_MOE_FLAT=1`
  已经把行 tile 放进 grid，硬件会平衡上万个工作组，没有可去掉的串行化。保留为 A/B。
* **experts 的 u4 store 与 K-quant 的 `kMoEPB` sweep**：见 `AGENTS.md` 的“routed experts: the
  dead ends”，不在本文重复。
