# Owlet NPU — 64-Lane MAC 行引擎与数据通路详解

本文档描述 **当前可综合 RTL（`rtl/src/`）实际如何从 512-bit 物理双端口 SRAM 取数、如何在 64-lane 行引擎中完成稠密卷积 / 深度卷积 / 反卷积乘加、以及如何经影子累加器与 16-lane PPU 后台异步写回片上存储**。

对应源文件：

| 模块 | 文件 | 职责 |
|---|---|---|
| 顶层与双通道 DMA 互联 | `rtl/src/npu_top.v` | 例化 `npu_cmdq`、4-Outstanding 读写双通道 DMA、`npu_act_pool` 与 `PARAM SRAM`，管理双缓冲与跨层 bank 互换 |
| 统一三分区弹性池 | `rtl/src/npu_act_pool.v` | `5 x 32 KiB` 物理 `npu_sram_wide` 统一池，A 口只写 + `bank[4]` 纯 1W1R SDP，运行时按层动态划分 `IFM / OFM / WGT` 三区并支持跨 Bank 512-bit 单周期拼接 |
| 计算微定序器与行引擎 | `rtl/src/npu_compute.v` | 激活 gather、`192` 个独立 1D 单写口分库缓冲、64-lane MAC 行、DW 折叠复用与 3x3 列滑窗缓存、Deconv / Pool / Add / Mul / Resize / Concat |
| 后处理单元组 | `rtl/src/npu_ppu_bank.v` + `npu_ppu.v` | 16 条并行 4 级后处理流水线（`PPU_LANES = 16`），4 拍即可排空 64 路影子累加结果 |
| `4 x 128-bit` 双端口 SRAM | `rtl/src/npu_sram_wide.v` / `npu_sram.v` | `SYNTHESIS` 下自动拆分为 `4 x 128-bit` 标准双端口物理 subbank 宏（全片共 `24` 宏），Port A `32/64/128-bit` DMA 写，Port B 512-bit 计算读写（非 16B 对齐自动 2 拍拆分） |

---

## 1. 计算核在整颗 NPU 中的位置

```
                    Wishbone 32-bit
         CPU ──slave──▶ npu_csr ◀── npu_cmdq (自治命令流)
                          │
                          ▼
                       npu_ctrl ──start/cfg──▶ npu_compute
         npu_dma x2 ──4-Outstanding master──▶ DDR (32/64/128b WB-B4 / AXI4)
          │
          │ Port A (32/64/128-bit)
          ▼
    ┌────────────────────────────────────────┬──────────┐
    │   npu_act_pool (5 x 32 KiB = 160 KiB) │ PRM SRAM │
    │   动态三分区 IFM / OFM / WGT (默认32/48/80) │  12 KiB  │
    └────┬────────────┬────────────┬─────────┴────┬─────┘
         │ Port B     │ Port B     │ Port B       │ Port B
         │ 512-bit    │ 512-bit    │ 512-bit      │ 512-bit
         └────────────┴──────┬─────┴──────────────┘
                             ▼
                       npu_compute
      ┌──────────────────────┼──────────────────────┐
      ▼                      ▼                      ▼
  abuf / avec            wrow_mem             g_sh_mul17 复用
 (64 独立 1D bank)     (64 独立 1D bank)    (Pool/Add/Mul/Resize)
      │                      │
      └──────────┬───────────┘
                 ▼
     64-Lane MAC Row Engine
   (16x16 有符号乘法 x 64 路)
                 │
                 ▼
       racc[0..63] (44-bit)
                 │  K 循环末拍原子快照
                 ▼
      racc_sh[0..63] (影子累加器)
                 │  后台每拍推 16 路 (4 拍排空)
                 ▼
      npu_ppu_bank (16 Lanes)
                 │
                 ▼
      OFM 分区 (512-bit 字节掩码宽写)
```

核心架构特征：
- **无二维脉动阵列与斜切延迟**：早期 2D 脉动阵列（`npu_systolic.v` / `npu_pe.v`）及独立深度卷积阵列（`npu_dw_conv.v` / `npu_dw_bank.v`）均已退役，全部乘加算子统一收敛到单拍无气泡的 **64-lane 一维行引擎**。
- **峰值算力**：每拍完成 `64` 次 `16x16 -> 32` 有符号乘加并累加进 44-bit 寄存器 `racc[0..63]`（INT8 操作数符号扩展至 16-bit 共用同一乘法器，全芯片仅 `124` 个 `$mul` 原语）。

---

## 2. 172 KiB 16-Subbank 物理双端口 SRAM 与独立 1D 分库缓冲

### 2.1 片上 Scratchpad（`SPAD_KB = 172`）

| 逻辑区 / 模块 | 物理实现 | 默认容量（可调范围） | A 口（DMA） | B 口（Compute） |
|---|---|---|---|---|
| `IFM`（`npu_act_pool` 分区 0） | `5 x 32 KiB` 弹性池前半段 | `32 KiB`（`32..96 KiB`） | `32/64/128-bit` 写 | 512-bit 读（每拍 64 字节） |
| `OFM`（`npu_act_pool` 分区 1） | `5 x 32 KiB` 弹性池中段 | `64 KiB`（`32..96 KiB`） | 无（DMA Store 走 B 口 512-bit 读） | 512-bit 读 + 64-byte 掩码写 |
| `WGT`（`npu_act_pool` 分区 2） | `5 x 32 KiB` 弹性池后段（`bank[4]` 纯 1W1R SDP） | `64 KiB`（`32..96 KiB`） | `32/64/128-bit` 写 | 512-bit 读（每拍 64 INT8 / 32 INT16） |
| `PARAM`（`u_sram_param`） | 独立 `npu_sram`（`3,072 x 32b` 纯 1W1R SDP） | `12 KiB` | `32/64/128-bit` 写 | 512-bit 读（支持 ping/pong 与 `>768ch` 半区预取） |

- **`4 x 128-bit` 物理宏可综合结构**：`npu_sram_wide.v` 与 `npu_sram.v` 在 `-DSYNTHESIS` 下不再使用混合位宽单数组，而是自动展平为 **4 个独立的标准双端口 128-bit 物理 subbank 宏**（每 Bank `512 x 128-bit` / PARAM `192 x 128-bit`，全片共 `24` 个物理宏，严格 1W/1R + 1R/1W，零多写口）。对于非 16B 对齐的 Port-B 512-bit 读写，`npu_act_pool` 自动拆分为 2 拍并拉高 `compute_stall` 同步冻结计算流水线，完整保留 4B 通道对齐且 `<=52B` 写（如 16B/32B PPU 写）保持单拍零停顿。在 Xilinx 7-Series FPGA 综合下 100% 自动映射为硬核 `RAMB36E1`，在 ASIC 流程下可直接替换为标准 `512x128` / `192x128` SRAM Compiler 宏。
- SRAM 为同步读（发出读地址后下一拍锁存输出，计算侧按标准两拍流水消费）。

### 2.2 独立 1D 单写口分库暂存阵列：`wrow_mem / abuf_mem / avec_mem`

在 `npu_compute.v` 的 `generate for (gb = 0; gb < 64; gb = gb + 1) begin : g_row_lanes` 中，三组核心暂存区分别例化为 **64 个独立的 1D 单写口存储阵列**（共 `192` 个独立 `$mem_v2`）：

1. `g_row_lanes[gb].wrow_mem[0:63]`（`64 x 16-bit`，1W + 1R/2R）：缓存 K-major 权重步或 Depthwise 卷积核权重；FPGA 综合 100% 映射为原生 `RAM64M` / `RAM64X1D` 分布式 LUTRAM。
2. `g_row_lanes[gb].avec_mem[0:15]`（`16 x 16-bit`，1W + 1R）：缓存 Depthwise 16 槽环形激活与 3x3 四列滑窗缓存；FPGA 综合 100% 映射为原生 `RAM32M` / `RAM32X1D` 分布式 LUTRAM。
3. `g_row_lanes[gb].abuf_mem[0:31]`（`32 x 16-bit`，1W + 8R）：缓存当前像素块从 IFM 预取的 im2col 激活窗口；FPGA 综合 100% 映射为原生 `RAM32M` 多读口分布式 LUTRAM，彻底避免 2D 数组展平导致的 FF+MUX 树爆炸。

---

## 3. 稠密卷积、全连接与反卷积（Conv2D / FC / Deconv2D）数据流

### 3.1 K-Major 广播乘加

设展平归约维度 `K = kernel_h * kernel_w * in_c`：
- **满宽输出通道（`G = 64`）**：
  - 对于每一个 `k in [0, K - 1]`，WGT 分区的一个 512-bit beat 恰好提供当前 OC 组 64 个输出通道在下标 `k` 处的 INT8 权重 `W[k][0..63]`（INT16 模式下分两拍读入 64 个 16-bit 权重）。
  - 同一拍取当前输出像素在下标 `k` 处的激活标量 `a[k]`，向全部 64 条 lane 广播：
    `racc[c] <= racc[c] + a[k] * W[k][c]`（`c = 0..63`）。
- **窄输出通道多像素打包（`G < 64`）**：
  - 当层输出通道较少（例如 `G = 16` 或 `G = 32`）时，行引擎自动开启像素打包（`P = 64 / G`）：同一拍将 `P` 个相邻输出像素各自的 `a_p[k]` 分别广播到对应的 `G` 条通道子组中，与同一组 `G` 个通道权重并行相乘，使窄通道层同样打满 `64 MACs/cycle`。
- **原生 K-major 转置卷积（`OP_DECONV`）**：
  - 由 `DECONV_CFG` 配置输入像素间插零步幅 `insert_h / insert_w`，激活 gather 自动对插零位置填 `0`（不填 `in_zp`）并跳过无效输入坐标，直接复用 64-lane K-major 行引擎与影子累加器写回通路，无需独立反卷积阵列。

### 3.2 循环层次

```
tile_y -> tile_x -> oc_group (每组最多 64 通道) -> 像素微块 -> k = 0 .. K-1 -> 快照至 racc_sh[0..63] 后台经 16-lane PPU 异步排空写回
```

当 `out_c` 对应的总权重超出当前 `WGT` 分区容量时，`npu_ctrl` 利用 `oc_group_done` / `wgt_reload_done` 握手按 `cfg_wgt_per_oc` 自动从主存重载下一组输出通道权重（支持半区 Ping-Pong 重载）；当权重常驻且 `out_c > 768` 时，自动启用参数半区双缓冲预取（`>768ch` 零停顿）。

---

## 4. Depthwise Conv2D 的 64-Lane 折叠复用与滑窗路径

Depthwise 卷积每个通道独立在 `kernel_h * kernel_w` 窗口上乘加，不再设置专用 `npu_dw_conv` 乘法器或触发器权重阵列，而是完全折叠到 64-lane 行引擎既有资源上：

1. **权重 1-beat/cycle 流水加载入 `wrow_mem`**：当前最多 64 通道组的卷积核权重经 `wst_f_*` 两级流水以每拍 1 拍 512-bit 速度载入 `wrow_mem`。
2. **64-Lane 乘加与多像素打包（`racc[0..63]`）**：当通道组 `<= 32` 时自动开启 2/4/8 像素空间打包（支持任意 `stride_w` 如 `stride=2`）；当 `3x3, stride=1, dilation=1` 单像素 64 通道时开启 `avec_mem[0:15]` 四列环形滑窗缓存，横向每移一列复用前两列 6 个 tap、仅读新右列 3 个 tap（减少 `66.7%` IFM 读请求），其余核尺寸走跨像素不断流连续 Gather 预取。
3. **影子累加器 + 16-Lane PPU 后台写回**：窗口末拍将 `racc[0..63]` 原子快照至 `racc_sh[0..63]`，后台 4 拍送入 16-lane PPU 并在 OFM 512-bit 端口单拍（INT8）或双拍（INT16 128B）宽写，前台零气泡进入下一像素窗口。
4. **全局 DW 流式切片与乘法器复用**：当 `kernel_h == in_h` 且 `kernel_w == in_w`（输出 `1x1xC`）且整张输入特征图大于 IFM 分区时，`npu_ctrl` 自动按 16 通道切片流式加载激活与权重，并复用 `g_sh_mul17` 共享 `17x17` 向量乘法器阵列执行乘加，零额外乘法器面积开销。

---

## 5. 16-Lane 分时复用 PPU、影子累加器与宽向量算子协同

### 5.1 为什么采用 16-Lane PPU + `racc_sh[0..63]` 影子累加器

64-lane 行引擎在浅层 `1x1` 卷积（如 `IC=16` 或 `IC=24`）或 64-lane `3x3` DW（仅 3~9 拍）中每隔几拍就会产出一组 64 个输出累加值：
- 例化 16 条 4 级流水 `npu_ppu`（`PPU_LANES = 16`）并增设一组 `64 x 44-bit` 影子累加寄存器 `racc_sh[0..63]`，K 循环末拍原子快照后，后台仅需 **4 拍推数 + 4 拍管线 + 1 拍 512-bit 宽写（共 9 拍）** 即可完成排空，前台 `S_ROW_MAC` 立即进入下一像素计算，彻底隐藏后处理延迟；
- 相比盲目铺满 64 路 PPU，省去 `48` 条 60-bit 乘法-移位-钳位流水线，单路 `npu_ppu` 仅约 `948` LUTs（Xilinx 7-Series）。

### 5.2 512-bit 宽向量 Add / Mul / Concat / Nearest-Resize 与 Pooling 通路

- **16-Lane 流水 Add / Mul / Concat / Nearest-Resize**：双分支残差 Add、逐元素乘法 Mul（支持同形状与 `1x1xC` 通道广播 `MUL_BCAST_C`）、4B 对齐多分支 Concat 以及最近邻上采样 Nearest-Resize 均按 64B 块从 512-bit SRAM 宽读，复用 `g_sh_mul17` 共享 `17x17` 向量乘法器并每拍并行喂入 16 个通道至 PPU，最终以 512-bit 字节掩码单拍宽写回 OFM。
- **Pooling + 离线倒数折叠**：常规无 Padding / Global `AvgPool` 由工具链直接将 `1 / pool_area` 折叠入 PPU `(M, S)` 重量化参数（`SumPool` 模式，零除法周期）；独立 `AvgPool` 使用离线 Q32 倒数 `POOL_RECIP` 复用共享 `g_sh_mul17` 乘法器，全芯片零组合/串行除法器。

---

## 6. 利用率与性能观测口径

`npu_csr.v` 内置细粒度硬件周期直方图（`0x01C-0x03C` 与 `0x1A0-0x1D0`），并配合 `profiler/owlet_profiler.py` 提供逐周期 NVVP 风格时间线分析：

- `0x01C PERF_CNT`：总墙钟周期（含主存 DMA 与计算）
- `0x020 MAC_CNT`：有效 MAC 次数
- `0x034 / 0x038 / 0x03C`：DMA 周期 / Compute 周期 / DMA-Compute 重叠周期
- `0x1A0-0x1D0`：计算微状态机在 `MAC 发射 / 等待激活 / 等待权重 / 等待双缓冲 / PPU 写回 / Pool / Add / Resize` 各阶段的精确拍数统计

计算阶段阵列利用率实测入口见 `rtl/tb/integration/test_array_util.py`（公开基准模型 `model_c / model_e / model_s`），整网逐周期可视化入口见 `profiler/README.md`。
