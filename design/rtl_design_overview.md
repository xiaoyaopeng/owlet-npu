# Owlet NPU RTL 设计总览（信号与模块级）

本文档描述 **当前 `rtl/src/` 可综合硬件的实际模块结构、接口信号、状态机握手、硬件守卫与综合/FPGA 实测指标**。进行 RTL 修改、编写底层固件驱动或评估 PPA 时，以本文档与 `npu-register-spec.md` 为准。

代码基线：`MAC_LANES = 64`，`PPU_LANES = 16`（配 `racc_sh[0:63]` 影子累加器后台排空），`SPAD_KB = 172`（`160 KB` 统一 `5x32 KB` `IFM/OFM/WGT` 三分区弹性共享池 + `12 KB PARAM`），`SRAM_B_WIDTH = 512`，`ACC_WIDTH = 44`，外部 DMA 主口编译期可配置 `DMA_BUS_WIDTH = 32 / 64 / 128` 与 `DMA_BUS_PROTO = 0 (Wishbone-B4) / 1 (AXI4)`（默认 `32-bit Wishbone-B4`）。

---

## 1. 模块清单与层次结构

`rtl/src/` 共包含 15 个 Verilog-2005 源文件，全芯片单时钟域、异步低有效复位，**零黑盒**通过 Yosys 综合：

| 模块文件 | 行数 | 职责 |
|---|---|---|
| `npu_top.v` | `~1,715` | 顶层封装；例化读写双通道 DMA、硬件自治命令队列（`npu_cmdq`）、`5x32 KB` 统一弹性池、独立 1W1R SDP 参数 SRAM 与可选 AXI4 桥，管理端口仲裁、双缓冲与跨层互换 |
| `npu_cmdq.v` | `~550` | 硬件自治命令队列引擎：从主存突发预取变长差分 CSR 命令流，1 拍/字直写 `npu_csr`，支持整网零 CPU 干预自治执行与 `CMDQ_STEP_EN` 逻辑层步进 |
| `npu_act_pool.v` | `~1,370` | `5 x 32 KB` 统一三分区弹性共享池（`IFM / OFM / WGT`）；A 口只写、顶层 `bank[4]` 纯 1W1R SDP、B 口 3/4 选 1 读多路器，支持运行时按层重配三区容量、非 16B 对齐 2 拍拆分（`CH_ALIGN_16B=1` 时裁撤）与跨 Bank 边界 512-bit 宽读写拼接 |
| `npu_csr.v` | `~1,340` | Wishbone-B4 从接口寄存器堆、可选 4 槽 Super-Block 描述符窗（`HAS_SUPER_BLOCK`）、CMDQ 控制寄存器与可选性能直方图读回（`HAS_PERF_HIST`） |
| `npu_ctrl.v` | `~3,520` | 层级主控制器：DMA 读写解耦调度、可选硬件空间 tile 循环（`HAS_HW_TILING`）、WGT/PARAM（含常驻权重 `>768ch` 参数半区）乒乓预取与 E1-E9 硬件守卫 |
| `npu_dma.v` | `~830` | 参数化 `32/64/128-bit` 4-Outstanding 前瞻突发主控 DMA，支持 1D 连续与 2D strided 搬运（S4 `DMA_ALIGN_16B=1` 下精简跨拍移位） |
| `npu_wb_to_axi4.v` | `~340` | 可选可综合 4-Outstanding AXI4 `INCR` 突发桥（16-beat 读写突发、4KB 边界裁剪、写响应 `BVALID` 严格保序） |
| `npu_compute.v` | `~6,900` | 核心计算微定序器：64-lane K-major 行引擎（统一承载 Conv2D / FC / DWConv 含全局 `dw_stream` / 可选 Deconv，旧 8-lane `S_DW_*` 已彻底移除）、影子累加器后台排空、512b 宽向量 Pool / Add / Mul / Resize / Concat |
| `npu_vec_alu.v` | `~305` | 4-lane 共享向量算术单元，承载 AvgPool 倒数乘法、可选 Bilinear Resize 插值与可选 Eltwise Mul |
| `npu_param_cache.v` | `~220` | 16-lane PPU 逐通道参数本地缓存（`16 x 4` 深度，FPGA 映射为分布式 LUTRAM / MLAB） |
| `npu_ppu_bank.v` | `~130` | 16-lane 后处理阵列封装（`PPU_LANES = 16`） |
| `npu_ppu.v` | `~580` | 单通道 4 级后处理流水线（INT64 bias 对齐累加、15-bit 乘数 + 6-bit 算术右移舍入、零点与钳位） |
| `npu_sram_wide.v` | `~315` | 混合位宽双端口同步 SRAM（`SYNTHESIS` 下自动展平为 `4 x 128-bit` 标准物理 subbank 宏，Port A `32/64/128-bit` 字掩码 DMA 写，Port B 512-bit 计算读写） |
| `npu_sram.v` | `~280` | 参数化 Port A `32/64/128-bit` 字掩码写 + Port B 32/512-bit 读双端口同步 SRAM |
| `npu_sram_dp_bank.v` | `~210` | `128-bit` 物理双端口/单写单读 SRAM 原子子库（FPGA 映射为 BRAM，ASIC 单点替换 Foundry SRAM 宏） |

> 已退役模块：历史版本的 `npu_systolic.v`、`npu_pe.v`、`npu_dw_conv.v`、`npu_dw_bank.v` 均已彻底移除；稠密卷积、全连接与深度可分离卷积统一由 `npu_compute.v` 的 64-lane 行引擎承载。

模块实例层次：

```
npu_top
├── npu_csr                  (Wishbone Slave <- CPU / CMDQ)
├── npu_cmdq                 (硬件自治命令队列引擎 -> DDR Read)
├── npu_dma x 2              (4-Outstanding Read/Write Decoupled DMA -> DDR)
├── npu_act_pool             (5 x 32KB = 160KB Unified IFM/OFM/WGT Pool)
├── npu_sram                 (PARAM 12KB)
├── npu_ctrl                 (层级 DMA 与 Tiling 调度器)
└── npu_compute              (统一算子计算引擎)
    └── npu_ppu_bank
        └── npu_ppu x 16     (16-lane 分时复用后处理流水线)
```

---

## 2. 顶层参数与对外接口（`npu_top.v`）

```verilog
module npu_top #(
    parameter ARRAY_SIZE  = `ARRAY_SIZE,     // 8 (DW 通道组宽度兼容参数)
    parameter IFM_KB      = `IFM_KB,         // 32
    parameter OFM_KB      = `OFM_KB,         // 64
    parameter WGT_KB      = `WGT_KB,         // 64
    parameter PARAM_KB    = `PARAM_KB,       // 12
    parameter SRAM_B_W    = `SRAM_B_WIDTH,   // 512
    parameter MAC_LANES_P = `MAC_LANES,      // 64
    parameter PPU_LANES_P = `PPU_LANES,      // 16
    parameter DMA_DATA_W  = `DMA_BUS_WIDTH   // 32 (默认) / 64 / 128
)
```

| 信号组 | 方向 | 说明 |
|---|---|---|
| `clk`, `rst_n` | in | 单时钟域，异步低有效复位 |
| `wb_slv_cyc_i, wb_slv_stb_i, wb_slv_we_i, wb_slv_adr_i[11:0], wb_slv_dat_i[31:0], wb_slv_sel_i[3:0]` | in | Wishbone-B4 CSR 从端口（4 KB 地址空间） |
| `wb_slv_dat_o[31:0], wb_slv_ack_o` | out | Wishbone-B4 CSR 读数据与单拍应答 |
| `wb_mst_*`（默认未定义 `DMA_AXI4`） | in/out | 参数化 `32/64/128-bit` Wishbone-B4 DMA 突发主端口 |
| `m_axi_aw* / w* / b* / ar* / r*`（定义 `DMA_AXI4` 时） | in/out | 参数化 `32/64/128-bit` 标准 AXI4 `INCR` 突发主端口 |
| `irq_o` | out | 电平中断输出：`|(IRQ_STATUS & IRQ_EN)` |

---

## 3. 控制与计算握手协议（`npu_ctrl` <-> `npu_compute`）

CPU 只配置 CSR 并写 `CTRL_START`，层内所有分块与重载均由硬件握手完成：

| 信号 | 方向（Compute 视角） | 语义 |
|---|---|---|
| `start` | in | 启动当前层的计算状态机 |
| `done` | out | 整层（全部空间 tile 与全部 `oc_group`）执行完毕 |
| `tile_done` | out | 单拍脉冲：当前非末尾空间 tile 计算完成，通知控制器写出或切换双缓冲 |
| `db_prefetch_done` | in | 控制器通知：下一空间 tile 的输入已预取至另一半 IFM bank |
| `oc_group_done` | out | 单拍脉冲：当前 `oc_group` 计算完毕，请求控制器 DMA 重载下一组权重 |
| `oc_group_out[15:0]` | out | 当前请求重载的 `oc_group` 索引 |
| `wgt_reload_done` | in | 控制器通知：下一组权重已写入 WGT SRAM |
| `tile_out_h_actual / _w_actual` | out | 当前 tile 裁剪边界后的实际输出高宽，供控制器计算 2D per-tile store 主存偏移 |

### 硬件合法性守卫（`ERROR_CODE`）

`npu_ctrl.v` 在接收 `START` 时对层配置做静态守卫检查，违规时拒绝启动、置 `STATUS.ERROR = 1` 并写入错误码：

| 错误码 | 触发条件 |
|---|---|
| `E1` | 保留编码（流式切片模式已支持逐片参数重载） |
| `E2` | 窄通道多像素打包模式与逐 OC 参数重载冲突 |
| `E3` | 全局 DW 流式输出区越界 `DW_STREAM_OUT_BASE` |
| `E4` | 输入激活单次加载字节数超出当前 `IFM` 分区容量（`DB_EN` 下超出半库容量） |
| `E5` | 输出激活写入范围超出当前 `OFM` 分区容量（`DB_EN` 下超出半库容量） |
| `E6` | `Conv2D / FC / Deconv` 归约深度 `k_depth > 65535` 或不支持的保留算子编码（`op_type > 8`） |
| `E7` | `AvgPool` 窗口面积为 0 |
| `E8 / E9` | 初始权重或参数 DMA 长度超出当前 `WGT` 分区（`16..128 KB`）或 `PARAM`（`12 KB`）容量 |

---

## 4. 数据通路关键设计要点

1. **统一 `5 x 32 KB` 三分区弹性共享池（`npu_act_pool.v`）+ 独立参数 SRAM（`npu_sram.v`）**：
   - `160 KB` 数据与权重空间划分为 `5 x 32 KB` 物理 Bank（`PORT_A_WR_ONLY=1` 去掉 A 口读通路，顶层 `bank[4]` 与 `12 KB PARAM` 均为纯 1W1R SDP），可通过 `DMA_CTRL[15:8]` 按层动态切分为 `[0 .. p0-1]`（`IFM`）、`[p0 .. 5-wgt-1]`（`OFM`）与 `[5-wgt .. 4]`（`WGT`，`32..96 KB`）三个物理互斥连续分区（默认 `32:64:64 KB`），计算侧每拍可同时从 `IFM`（512-bit，3:1 mux）、`WGT`（512-bit，3:1 mux）与 `PARAM`（32-bit）读数，并向 `OFM`（512-bit 字节使能）写回，零仲裁冲突且支持跨 `32 KB` Bank 边界单周期移位拼接。
   - 跨层 SRAM 融合时，通过翻转 `act_role_swap` 直接将上一层的 `OFM` 切换为下一层的输入读取库（零拷贝）。
2. **192 个独立 1D 单写口暂存阵列**：
   - `wrow_mem`、`abuf_mem`、`avec_mem` 在 `g_row_lanes[0..63]` 内作为 192 个独立的 1D 单写口存储数组例化，使 Yosys / Vivado / ASIC RAM 编译器能稳定推断为原生分布式 LUTRAM（`1,728 RAM32M + 576 RAM64M`）或紧凑 RF，避免生成十万级触发器与多路选择器。
3. **16-Lane PPU（`npu_ppu_bank.v`）与影子累加器排空**：
   - 累加器与偏置均为有符号对齐（44-bit 有效累加），乘法后加 `1 << (S - 1)` 再做算术右移 `>>> S`（round-half-up），与 `csim/src/postproc.c` 及 `tools/model_packer.py` 逐比特完全一致。
4. **全芯片零除法器（组合与串行除法器 100% 清零）与乘法器合入复用**：
   - Tile 几何、尾块裁剪、2D DMA 光栅步长、Resize Q40 比例因子及 AvgPool 窗口倒数全部离线预计算并通过 CSR 下发（无 Padding `AvgPool` 直接折叠为 `SumPool + PPU`），`npu_ctrl` 乘法器清零（`0 $mul`），DW 卷积复用行引擎 `g_sh_mul17` 乘法器（再省 8 个 `$mul`），全芯片 `$div = 0`、`$mod = 0`、`$dlatch = 0`，全芯片 `$mul` 收敛至 `124` 个核心数据通路乘法器。

---

## 5. Yosys 通用综合与 Xilinx 7-Series FPGA 实测（`npu_top`）

### 5.1 通用 RTL 综合（`make -C rtl syn`）

配置：`ARRAY_SIZE=8, SPAD_KB=172, ACC_WIDTH=44`（含 `npu_cmdq`、4-Outstanding DMA、16-lane PPU、192 独立 1D 行缓冲与 16-Subbank 物理 SRAM 封装）：

| 指标 | 重构前基线 | 当前 `32b WB` 实测 | 当前 `128b AXI4` 实测 | 说明 |
|---|---|---|---|---|
| **`npu_top` 总单元数（Cells）** | `70,735` | **`47,632`** | **`48,945`** (`+2.76%`) | 较重构前降 `-32.7%` |
| **硬件乘法器原语（`$mul`）** | `718` | **`124`** | **`124`** | 降 `-82.7%`（跨引擎复用） |
| **组合除法 / 取模（`$div` / `$mod`）** | `18` | **`0` / `0`** | **`0` / `0`** | 100% 消除 |
| **锁存器（`$dlatch`）** | — | **`0`** | **`0`** | 零 Latch |
| **行引擎分库存储（`$mem_v2`）** | — | **`192`** | **`192`** | `64 wrow + 64 avec + 64 abuf` 独立 1D 库 |
| **物理 SRAM 宏结构** | — | `5` 个 `npu_sram_wide` + `1` 个 `npu_sram` | 同左 | `-DSYNTHESIS` 下各展平为 `4 x 128-bit` 标准物理 subbank 宏（全片仅 `24` 宏） |

### 5.2 Xilinx 7-Series (`xc7`) 零黑盒 FPGA 综合（`make -C soc/fpga_zc706 synth-xc7`）

Yosys 0.65 全芯片零黑盒映射至 Xilinx 7-Series 器件原语（`32b WB`，`check -noinit` 报告 **`0 problems`**）：

| FPGA 资源 | 全芯片 `npu_top` 实测 | 映射说明 |
|---|---:|---|
| **`RAMB36E1`（Block RAM）** | **`176`** | `10 x 16 = 160`（`160 KiB` 统一弹性池）+ `16`（`12 KiB PARAM`），100% 物理 SRAM 硬核映射 |
| **`RAM32M / RAM64M`（LUTRAM）** | **`1,728` / `576`** | 全部 `192` 个行引擎分库 100% 映射为分布式 LUTRAM（`= 9,216` LUT6），零 FF 回退 |
| **`DSP48E1`** | **`159`** | `111`（`npu_compute`）+ `48`（`16 x npu_ppu`） |
| **Flip-Flops（`FDCE/FDRE/FDPE`）** | **`39,737`** | 占 `XC7Z045` 仅 `9.1%` |
| **`CARRY4` / `MUXF7` / `MUXF8`** | `9,024` / `35,140` / `5,789` | — |
| **Logic LUTs（`LUT1..6` / Yosys Est. LCs）** | `368,574` / `313,080` | 逐模块分解与中端器件 LUT 优化路径见 [`soc/fpga_zc706/README_zc706_bringup.md`](../soc/fpga_zc706/README_zc706_bringup.md) |

### 5.3 Vivado 2025.2 XC7Z045（80 MHz）全芯片 `synth_design + opt_design` 实测

目标板卡：ZC706（`xc7z045ffg900-2`，`218,600` LUT / `545` BRAM / `900` DSP），`128-bit AXI4` + LiteX VexRiscv SoC，启用永久架构对齐规范 **S1 + S2 + S4**（`WGT_ALIGN_64B=1 CH_ALIGN_4B=1 DMA_ALIGN_16B=1`）：

| 配置 | 全芯片 Slice LUTs | `npu_top` LUTs | `u_act_pool` | `u_compute` | `u_dma_rd/wr` | `MUXF8` | BRAM / DSP | 80 MHz WNS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 基线（`PPU_LANES=16`，未启 S1/S2/S4） | `108,232` (`49.51%`) | `98,825` | `17,286` | `51,444` | `3,682 / 1,669` | `1,311` | `235 / 148` | `+1.425 ns` |
| **`zc706_perf`（`PPU_LANES=16`，S1+S2+S4）** | **`96,893` (`44.32%`)** | **`87,418` (`-11.5%`)** | **`10,450` (`-39.5%`)** | **`48,898`** | **`1,383 / 1,377`** | **`187` (`-85.7%`)** | `235 / 148` | **`+1.425 ns`** |
| **`zc706_compact`（`PPU_LANES=8`，S1+S2+S4）** | **`91,046` (`41.65%`)** | **`81,364` (`-17.7%`)** | **`10,419`** | **`46,988`** | **`1,382 / 1,363`** | **`188`** | `235 / 116` | **`+1.425 ns`** |

### 5.4 Vivado 2025.2 Ultra96-V2 (`xczu3eg`) OOC 综合与编译期开关消融实测

目标器件：`xczu3eg-sbva484-1-e`（`70,560` LUT / `141,120` FF / `216` BRAM36 / `360` DSP48E2），`TARGET_FPGA_XILINX`，`HAS_INT16=1`，`PPU_LANES=16`，`128-bit AXI4`，`80 MHz` OOC 综合（`HAS_PERF_HIST=0`）：

| 配置档位 | 关键开关 | `npu_top` LUTs（占比） | FFs | BRAM36（含 4×RAMB18） | DSP48E2 | 80 MHz WNS |
|---|---|---:|---:|---:|---:|---:|
| **`full`（默认 4B 全功能）** | 默认全开，`CH_ALIGN_16B=0` | **`51,607`** (`73.1%`) | `29,325` | `154` | `178` | `+6.225 ns` |
| **`trim`（4B 裁未用算子）** | `BILINEAR/DECONV/MUL=0` | **`48,262`** (`68.4%`) | `27,106` | `154` | `176` | `+6.136 ns` |
| **`nosb`（4B 关硬件 SB）** | `trim` + `HAS_SUPER_BLOCK=0` | **`47,177`** (`66.9%`) | `25,328` | `152` | `175` | `+6.164 ns` |
| **`notile`（4B 离线控制面）** | `nosb` + `HAS_HW_TILING=0` | **`44,021`** (`62.4%`) | `23,305` | `148` | `173` | `+6.136 ns` |
| **`a16`（可选 16B 对齐）** | `trim` + `CH_ALIGN_16B=1` | **`44,971`** (`63.7%`) | `26,977` | `154` | `176` | `+6.164 ns` |
| **`min_i16`（离线 + 16B）** | `notile` + `CH_ALIGN_16B=1` | **`39,621`** (`56.2%`) | `22,528` | `148` | `173` | `+6.136 ns` |

---

## 6. 编译期参数化配置与长期对齐规范（S1 / S2 / S4）

修改硬件片上存储预算、外部主存接口、可选算子或离线控制面开关只需通过 `configs/default.mk`（单一配置源）或编译参数统一配置：
1. **片上 SRAM 容量**：修改 `rtl/include/npu_defines.vh`（或编译参数 `-DIFM_KB=... -DOFM_KB=... -DWGT_KB=... -DPARAM_KB=...`）与 `tools/hw_config.py` 中的对应容量；
2. **外部 DMA 总线位宽与协议**：
   - `DMA_BUS_WIDTH`：`32`（默认）、`64` 或 `128`（控制 DMA 数据位宽与片上 SRAM Port A 写入位宽）；
   - `DMA_BUS_PROTO`：`0` = Wishbone-B4 Master（默认），`1` / `-DDMA_AXI4` = AXI4 `INCR` 突发主接口（经 `npu_wb_to_axi4` 输出标准 `m_axi_*` 端口）；
   - LiteX SoC 仿真与 ZC706 / Ultra96-V2 FPGA 目标均可通过 `DMA_BUS_WIDTH=32|64|128` 一键切换“32-bit CPU 控制总线 + 宽口主存数据总线”双层架构。
3. **可选算子、控制面与调试门控开关（`configs/default.mk`）**：
   - `HAS_BILINEAR_RESIZE` / `HAS_DECONV` / `HAS_MUL`（默认 `1`）：按模型需求裁剪双线性 Resize、Deconv2D、Eltwise Mul 数据通路；
   - `HAS_SUPER_BLOCK` / `HAS_HW_TILING`（默认 `1`）：置 `0` 将 Super-Block 融合与 2D 空间切块控制面迁至离线/固件 `npu_cmdq` 展开（配合 `OFFLINE_TILE=1`），在保持 4B 通道对齐与推理性能的前提下净省 `~4.2k–7.6k LUT`；
   - `HAS_PERF_HIST`（仿真/ASIC 默认 `1`，`TARGET_FPGA_XILINX` 默认 `0`）：门控 `0x1A0–0x1D0` 的 13 个 FSM 周期直方图调试计数器（省 13 颗 DSP48E2）；
   - `CH_ALIGN_16B`（默认 `0`）：可选面积优先开关；保持 `0` 即默认 S2 4B 通道对齐主线，置 `1` 时收紧至 16B 通道/Port-B 对齐，消除 `npu_act_pool` 2 拍拆分 FSM 与一半 512-bit 旋转器。
4. **长期架构对齐规范（默认全部开启，可按宏关闭回退兼容旧测试）**：
   - **S1（`WGT_ALIGN_64B = 1`）**：K-major 权重每组起始地址按 `64B` 对齐，每 K 步槽宽取 2 的幂次（`8 / 16 / 32 / 64B`，INT16 且 `nch > 32` 时拆 2 拍 `64B`）；消除 `npu_act_pool` 权重分区跨 Bank 拼接与 512-bit 读旋转器，并将 `npu_compute` 权重 6 级字节桶形移位器替换为分级切片 mux。
   - **S2（`CH_ALIGN_4B = 1`）**：所有层激活与输出通道步长满足 `C * elem_bytes % 4 == 0`（不满足对齐的通道由工具链自动补零）；消除 `npu_compute` 激活读、输出回写与 pack 路径的全部字节级旋转/移位器，降级为 32-bit 字级对齐。
   - **S4（`DMA_ALIGN_16B = 1`）**：`128-bit` 模式下外部 DMA 起始地址、SRAM 读写地址、行长及 2D 行距均满足 `16B` 对齐（`tiles_w == 1` 单列条带自动走 1D 连续突发写回，全宽 2D NHWC 条带采用 `strip_x_abs` 省去 `pad_left` 列写入）；消除 `npu_dma` 的 `PRE_ROT_A` / 224-bit 4:1 写拼接器及 `npu_act_pool` / `npu_sram_wide` 的 Port-A 跨 Bank 与子字旋转器。

---

## 7. FPGA 与 ASIC 目标平台切换及 ASIC 后端移植清单

### 7.1 编译期目标平台宏（`rtl/include/npu_defines.vh`）

RTL 已内置三档综合目标切换宏，未指定时**默认启用 `TARGET_ASIC`**（厂商无关单副本存储）：

| 宏定义 | 目标平台 | 已接入模块与行为差异 |
|---|---|---|
| `-DTARGET_ASIC`（默认） | ASIC / 通用综合 | 屏蔽所有 Xilinx/Altera 专属综合属性（`ram_style`、`use_dsp`、`max_fanout`、`keep`、`dont_touch`、`fsm_encoding`）；`npu_csr.v` 中 `r_super_mem_b0..b3` 切换为紧凑 `44x32` 深度（零空位 FF）；`npu_sram_dp_bank.v` 保留单点 Foundry DP-SRAM 替换口。 |
| `-DTARGET_FPGA_XILINX` | Xilinx 7-Series / UltraScale | 为 `npu_sram_dp_bank` 添加 `ram_style = "block"`，为 `npu_param_cache` / `npu_csr` 超级块表添加 `ram_style = "distributed"`（64 深度对齐 `RAM64M`），并在 `npu_compute` / `npu_csr` 启用 Vivado 专属时序/扇出/DSP 属性。 |
| `-DTARGET_FPGA_ALTERA` | Intel / Altera FPGA | 为 SRAM 启用 `ramstyle = "no_rw_check"`，为参数缓存与超级块表启用 `ramstyle = "MLAB, no_rw_check"`（64 深度对齐 MLAB）。 |

### 7.2 ASIC 后端移植重点关注清单（对 ASIC 相对不友好项）

以下 5 项在 FPGA 上利用了 LUTRAM / BRAM 硬核特性，进 ASIC 物理实现前需按表逐项替换为工艺厂宏单元或做轻量结构适配：

| # | 位置与对象 | FPGA 实现方式 | ASIC 直接标准单元综合的痛点 | ASIC 后端处理建议 |
|---|---|---|---|---|
| 1 | `rtl/src/npu_compute.v`：`abuf_mem[0:31]`（64 路 × `32x16-bit`，**1W+8R**） | Xilinx 自动复制 3 份 `RAM32M`（1W+3R）凑齐 8 读口，成本极低。 | 标准 SRAM/RF Compiler 通常仅支持 1R1W/2R1W；用标准单元 FF 综合会生成 64×8 = 512 组 32:1×16-bit 读出 mux，面积与布线拥塞偏高。 | 在 `TARGET_ASIC` 下替换为定制 Latch-based Multi-Read RF，或按 8 个像素槽拆分为 8 组独立 1W+1R 小库以彻底消除 8 读口复制。 |
| 2 | `rtl/src/npu_compute.v`：`wrow_mem[0:63]`（64×`64x16`）与 `avec_mem[0:15]`（64×`16x16`）（均为 **1W+1R**） | 映射为 `RAM64M` / `RAM32M` 分布式 LUTRAM。 | 合计 80 KiB 暂存（约 655 Kbit），若不换宏直接综合为标准单元 FF，会消耗过多触发器面积与时钟树功耗。 | 因 128 个数组均为严格单写单读（1W+1R），在 `TARGET_ASIC` 下统一封装为 `npu_rf_1r1w` 并替换为 Foundry Register File / Latch Array 宏。 |
| 3 | `rtl/src/npu_sram_dp_bank.v`：**已升级为 `4 x 128-bit` 物理拆库（全片仅 24 个宏：`20 x 512x128b` + `4 x 192x128b`）** | 100% 映射为 `96` 个 `RAMB36E1`（`0` 个 `RAMB18E1`），零浪费。 | 已解决早期 `16 x 32-bit` 微型宏过多（96~176 个）导致的 ASIC 外围电路占比过高问题；且通过 `npu_act_pool` 2 拍拆分 + `compute_stall` 完整保留 4B 通道对齐。 | ASIC 后端直接将 `npu_sram_dp_bank` 替换为标准 Foundry `512x128`（TDP / 1W1R SDP，16-bit BWEB）与 `192x128`（1W1R SDP）SRAM Compiler 宏即可。 |
| 4 | `rtl/src/npu_csr.v`：`r_super_mem_b0..b3`（4 × `44x32-bit`，**1W+2R** 读） | `TARGET_FPGA_*` 下用 64 深度映射到 `RAM64M` / `MLAB`。 | **`TARGET_ASIC` 已切换为精确 44 深度（零空位，比 64 深度省 2,560 FF）**；总容量 5,632 bit，若追求更小面积仍可换宏。 | 可直接留标准单元 FF + ICG（容量不大且省去宏间距），或替换为 4 个 `44x32` 1R1W RF 宏（读端口 WB 调试回读与硬件加载互斥，可复用单读口）。 |
| 5 | `rtl/src/npu_param_cache.v`：`mem_rest[0:3]`（16×`4x65`）与 `mem_zp[0:3]`（16×`4x16`） | 映射为 1,088 个分布式 LUTRAM。 | 总量仅 5,184 bit（4 深度小阵列），无需也不适合换 SRAM 宏。 | ASIC 下直接保留标准单元 FF + ICG 综合即可，4:1 读出 mux 面积与时序均很轻。 |

> 注：后续若推进 Vector Pool 44-bit 比较器与 `racc` 解耦，应坚持使用标准可综合 Verilog（不直接例化 `DSP48E1` 原语），让 FPGA 自动吸收进 DSP48E1、ASIC 自动综合为更短的关键 MAC 环路。
