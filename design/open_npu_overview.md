# Owlet NPU 整机说明

这份文档是整颗 Owlet NPU 的全栈地图：先说明系统定位与一次推理经过的软硬件模块，再给出当前冻结的 64-lane Row 硬件通路、硬件自治命令队列、16-Subbank 物理双端口 SRAM、量化/切块/跨层融合机制、工具链与公开基准模型验收口径。

读完后应能回答：一个 ONNX 浮点模型从量化转换到 RISC-V SoC RTL 逐层逐 word 比对，中间每一步由哪个模块负责、数据存放在哪里、满足什么门禁才算通过。

---

## 0. 一句话定位

Owlet NPU 是一颗挂载在 RISC-V SoC 总线上的 **有符号 INT8 / INT16 定点神经网络加速器**。CPU 不参与乘加运算，借助内置硬件自治命令队列 `npu_cmdq`，仅需配置命令流基址并写一次 `CMDQ_START` 即可整网零干预运行至 `IRQ_CMDQ_DONE`（亦支持传统逐层 CSR 或 `CMDQ_STEP_EN` 逻辑层步进调试）。

当前冻结硬件配置：

| 项目 | 规格 |
|---|---|
| 主力计算核 | **64-lane K-major MAC 行引擎**（峰值 `64 MACs/cycle`，`12.8 GMAC/s` = `25.6 GOPS` @ `200 MHz`），统一承载 Conv2D、FC、64-lane Depthwise Conv2D 与原生 K-major Deconv2D |
| 后处理单元 | **16-lane 分时复用 PPU**（`PPU_LANES = 16`，4 级流水 + `racc_sh[0:63]` 影子累加器后台排空）+ **16-lane 512-bit 宽向量 Add / Mul / Concat / Nearest-Resize** |
| 硬件自治引擎 | **`npu_cmdq` 命令队列**：从主存突发预取差分 CSR 命令包，单次 `CMDQ_START` 驱动整网零 CPU 干预执行 |
| 外部总线接口 | 32-bit Wishbone-B4 CSR 从口 + 编译期可选 **`32 / 64 / 128-bit` 4-Outstanding 解耦双通道 DMA 主口**（`Wishbone-B4` 或 `AXI4 INCR` 突发） |
| 片上 Scratchpad | **172 KiB 16-Subbank 物理双端口架构**（`160 KiB` 统一 `5x32 KiB` `IFM/OFM/WGT` 弹性共享池，默认 `32:64:64 KiB`，`WGT` 动态 `32..96 KiB`，A 口只写 + 顶层 `bank[4]` 纯 1W1R SDP + `12 KiB PARAM` 纯 1W1R SDP 含 `>768ch` 参数半区双缓冲） |
| 累加与偏置位宽 | 44-bit 有符号累加器 + 64-bit 有符号逐通道偏置 |
| 数据类型 | 有符号 INT8、有符号 INT16（零点对称默认 `zp = 0`，同时支持非零 `in_zp / out_zp`） |
| 模型描述符 | `NPU1` 离线格式（每层固定头 62 字节 + 逐通道 14 字节参数包） |
| 全芯片综合基线 | Yosys 通用综合 `47,632` cells（`32b WB`）/ `48,945` cells（`128b AXI4`），`$mul = 124`，`$div = 0`，`$mod = 0`，`$dlatch = 0`；Xilinx 7-Series 零黑盒映射报告见 `soc/fpga_zc706/README_zc706_bringup.md` |

公开基准整网验收矩阵覆盖 **3 个公开基准模型 — MobileNetV2 (`model_s`)、YOLO-Tiny (`model_c`)、ResNet-18 (`model_e`) x 2 种位宽（INT8 / INT16）= 6 格**，每格必须同时通过两道门禁：

1. **门 1（精度门）**：CSIM 反量化输出 vs ONNX Runtime FP32 余弦相似度达标（INT8 >= `0.95`，INT16 >= `0.99`）
2. **门 2（硬件一致性门）**：SoC Verilator 链式推理输出（开启 `+define+SYNTHESIS` 16-Subbank 物理 SRAM + `CMDQ_START` + 128-bit 4-Outstanding DDR4）vs `csim` 逐层 golden **逐 32-bit word 100% 一致（bit-exact）**

---

## 1. 仓库分层与职责

从上到下分为四层：

```
ONNX 浮点模型
    │  tools/onnx_converter.py（PTQ 量化、切块、K-major 重排、融合、打包）
    ▼
NPU1 二进制 (*.npu1.bin)  ──────────►  csim/npu_sim + tools/bin2golden.py（生成逐层 golden）
    │
    │  soc/firmware/gen_soc_test.py（打包 NPU2 测试镜像 + 硬件 CMDQ 差分命令流）
    ▼
NPU2 固件测试镜像 + RISC-V 验证程序
    │
    ▼
soc/sim Verilator 整机仿真：VexRiscv 触发 CMDQ_START -> NPU RTL 链式推理 -> UART 逐层比对 + Visual Profiler 轨迹
```

| 目录 | 角色 |
|---|---|
| `tools/` | ONNX 转换器、训练后量化（PTQ）、空间/通道切块、层间/Super-Block 融合、K-major 权重打包与 `bin2golden.py` 桥接工具链 |
| `examples/` | 开箱即用的端到端 Demo（纯离线 Quickstart Tiny CNN + 预训练 ImageNet-1K MobileNetV2 / ResNet-18，支持一键 SoC + Profiler） |
| `profiler/` | **Owlet Visual Profiler**：NVVP 风格交互式多轨硬件时间线、Verilator 逐周期采集器与 Perfetto 导出 |
| `design/` | 架构、数据通路、离线二进制接口与 CSR 寄存器规格文档 |
| `csim/` | 逐比特精确 C 参考模拟器 `npu_sim`（累加位宽、舍入与截断行为与 RTL 严格一致） |
| `rtl/` | 12 个可综合 Verilog-2005 实现（CMDQ、控制器、4-Outstanding DMA、64-lane Row 计算核、16-lane PPU、16-Subbank 物理 SRAM）及 cocotb 测试 |
| `soc/` | LiteX + VexRiscv SoC 集成、DDR4 多 Bank 时序桥、裸机验证固件、Verilator 全网仿真与 ZC706 FPGA 综合/Bring-up 工程 |
| `driver/` | 面向 MCU / RTOS 集成的独立 HAL 与 `NPU1` / `CMDQ` 运行时驱动库 |

---

## 2. 一次推理中的协作关系

```
CPU 固件 (soc/firmware/main.c 或 driver/)
    配置 CMDQ_ADDR -> 写 CMDQ_START -> 等待 IRQ_CMDQ_DONE（或逐层配置 CSR -> CTRL_START）-> 校验 DDR 输出与 golden 逐 word 一致

硬件自治命令队列 (rtl/src/npu_cmdq.v)
    突发预取主存差分 CSR 命令包 -> 1 拍/字直写 npu_csr -> 自动跟踪参数半区乒乓并触发 npu_ctrl 启动

NPU 控制器 (rtl/src/npu_ctrl.v)
    调度读写解耦 4-Outstanding DMA -> 控制 OC 分组权重重载、>768ch 参数半区双缓冲、空间 tile 循环、Super-Block 融合与跨层 bank 互换

NPU 计算核 (rtl/src/npu_compute.v)
    面向片上 512-bit 宽口 SRAM 工作
    统一在 64-lane K-major Row 与 16-lane PPU 上完成 Conv2D / DWConv / FC / Deconv / Pool / Add / Mul / Resize / Concat
```

核心概念：
- **DDR / 主存**：SoC 仿真中为 LiteX `main_ram`（起始地址 `0x40000000`），通过 `wb_ddr_timing_bridge.v` 精确建模 8-Bank DDR4/LPDDR4 行命中/冲突/刷新时序。
- **Scratchpad SRAM**：NPU 内部紧耦合便签存储器，所有算子只读写片上 SRAM，不直接访问主存。
- **CSR**：基地址 `0x80000000` 的 Wishbone 从设备寄存器空间（4 KiB）。
- **DMA**：读写解耦双通道 4-Outstanding 突发主设备，负责主存与片上 SRAM 之间的 1D 连续搬运或 2D 带行距（strided）搬运。
- **链式推理**：第 N 层写回主存（或驻留片上交换 bank）的输出直接作为第 N+1 层的真实输入，不逐层注入独立 golden 输入。

---

## 3. 硬件微架构概览

顶层为 `rtl/src/npu_top.v`，对外仅暴露一个 32-bit Wishbone Slave（CSR）、一个参数化 `32/64/128-bit` DMA Master（Wishbone-B4 或 AXI4）与一根电平中断线 `irq`：

```
                    Wishbone Slave            32/64/128-bit 4-Outstanding Master
     CPU ─────────────────────────────────► npu_csr ◀─── npu_cmdq          ▲
                                               │             │             │
                                               ▼             └─────►       │
                                            npu_ctrl ───────────► npu_dma x2 (+ optional AXI4 bridge)
                                               │                           │
                         ┌─────────────────────┴───────────────────────────┤
                         ▼                                                 ▼
           npu_act_pool (5 x 32 KiB = 160 KiB)                      PARAM SRAM
        动态三分区 IFM / OFM / WGT (默认 32:48:80 KiB)                (12 KiB)
                 512-bit 三口并行零冲突                                512-bit 读口
                         │                                                 │
                         └─────────────────────┬───────────────────────────┘
                                               ▼
                                          npu_compute
                         ┌─────────────────────┴─────────────────────┐
                         ▼                                           ▼
              64-Lane K-Major Row Engine                   npu_ppu_bank (16 Lanes)
       (Conv2D / FC / DW / Deconv + 192 独立 1D bank)    (racc_sh 影子累加器 + 宽向量 Add/Mul)
```

### 3.1 172 KiB 16-Subbank 物理双端口 SRAM

`npu_top.v` 例化 `npu_act_pool`（内含 `10` 个 `16 KiB` `npu_sram_wide`）与 `1` 个 `12 KiB` `npu_sram`（`PARAM`）：

| 逻辑分区 | 默认容量（可动态调整范围） | 端口配置与职责 |
|---|---|---|
| `IFM` | `32 KiB`（`1..8` Bank） | A 口 `32/64/128-bit` DMA 写，B 口 512-bit 计算读；双缓冲时分为两个半区 |
| `OFM` | `48 KiB`（`1..8` Bank） | A 口 `32/64/128-bit` DMA 读，B 口 512-bit RMW 读 / 按字节掩码写；跨层融合时通过 `act_role_swap` 与 IFM 角色互换 |
| `WGT` | `80 KiB`（`1..8` Bank，`16..128 KiB`） | A 口 `32/64/128-bit` DMA 写，B 口 512-bit 计算读；存放 K-major 打包权重或 DW/Deconv 权重 |
| `PARAM` | `12 KiB`（独立 `npu_sram`） | A 口 `32/64/128-bit` DMA 写，B 口 512-bit 读；支持层间与 `>768ch` 层内前后半区 ping/pong 预取 |

在 `-DSYNTHESIS` 下，每块 SRAM 内部自动展平为 **4 个标准双端口 128-bit 物理 subbank 宏**（全片总计 `24` 个物理宏：`5 x 4 = 20` 个 32 KiB 池子宏 + `4` 个 PARAM 宏），非 16B 对齐的 512-bit B 口访存由 `npu_act_pool` 自动 2 拍拆分并通过 `compute_stall` 无缝保序（4B 通道对齐零精度/容量损失）；在 Xilinx 7-Series FPGA 上 100% 推断为硬核 `RAMB36E1`。

### 3.2 统一 64-Lane K-Major 行引擎与乘法器复用

- **192 个独立 1D 单写口分库缓冲**：`wrow_mem[0:63]`、`abuf_mem[0:31]`、`avec_mem[0:15]` 在 `g_row_lanes[0..63]` 中作为独立 1D 存储数组例化（共 `192` 个 `$mem_v2`），FPGA 综合 100% 映射为原生分布式 LUTRAM（`RAM64M / RAM32M`），零 FF 回退。
- **Conv2D / FC / Deconv2D 执行**：每拍从 512-bit 权重口读入当前 K 下标的 64 路权重，与广播激活相乘并累加至 64 个 44-bit 寄存器 `racc[0..63]`（峰值 `64 MACs/cycle`）。当单组输出通道数 `G < 64` 时，自动将 `P = 64 / G` 个相邻输出像素拼入同一拍并行乘加；`OP_DECONV` 通过输入坐标插零逻辑直接复用同一行引擎。
- **64-Lane Depthwise Conv2D**：支持最多 64 通道并行乘加、窄通道多像素打包（支持任意步长）以及 `3x3, stride=1` 四列环形滑窗缓存（减少 `66.7%` IFM 读请求）；全局 DW 流式切片复用共享 `g_sh_mul17` 乘法器，不增加任何独立乘法器。
- **全芯片零除法器**：Resize Q40 比例因子与 AvgPool 倒数均由工具链/驱动离线预计算（常规 `AvgPool` 直接折叠为 `SumPool + PPU`），全芯片 `$div = 0`、`$mod = 0`、`$dlatch = 0`，总 `$mul = 124`。

### 3.3 16-Lane 分时复用后处理单元（`npu_ppu_bank.v` + `npu_ppu.v`）

64 个累加器结果在 K 循环末拍快照至影子累加器 `racc_sh[0..63]`，后台按每拍 16 个通道送入 16 条 4 级流水 `npu_ppu` 排空并 512-bit 宽写回 OFM，前台零气泡进入下一像素计算。单条 PPU 流水执行：

```
acc (44-bit) -> + bias_q (截断对齐) -> * M[ch] + round -> >>> S[ch] -> + zp[ch] -> clamp -> ReLU / ReLU6 -> INT8/INT16
```

Elementwise Add / Mul / Concat / Nearest-Resize 均采用 **16 路 512-bit 宽向量流水** 与 PPU 协同执行。

---

## 4. 内存布局与切块 / 双缓冲 / 跨层融合 / Super-Block

- **激活张量布局**：CSIM、DMA 与片上 SRAM 统一采用 **NHWC** 连续排布；ONNX 端的 NCHW 输入在转换与校准阶段完成转换。
- **权重布局**：`REG_WGT_LAYOUT = 1` 时采用 **K-major** 排布（每个 K 步连续存放当前 OC 组的 64 个通道权重，自然对齐 512-bit 宽读口）。
- **空间切块（Spatial Tiling）**：当整层激活超出 IFM/OFM 预算时，离线编译器 `tools/tiling.py` 计算 `tile_h / tile_w / tile_num_h / tile_num_w`；写回主存时开启 `PER_TILE_STORE`（PTS），由 2D DMA 按整图行距拼接回主存 NHWC 张量。
- **双缓冲（`DB_EN`）**：IFM/OFM 对半切分为双缓冲半区，计算块 N 的同时经读写解耦 DMA 预取块 N+1 并异步写出块 N-1。
- **跨层融合（`FUSE_START / MID / END`）与 4 槽 Super-Block 融合**：不切块且满足片上驻留条件的相邻层，通过 `IFM` 与 `OFM` 物理分区角色互换（`act_role_swap`）直接在片上传递中间特征图；针对 MobileNet 倒残差结构（`Conv1x1 -> DW3x3 -> Conv1x1 (+ Add)`），通过 `SUPER_CTRL` 与 4 槽描述符窗（`0x400-0x4AF`）按空间 Tile 在片上连跑 3~4 层，省去中间扩张特征图的全部 DDR 往返流量。

---

## 5. 支持的算子编码

编码位于 `LAYER_MODE[3:0]`，与离线 `NPU1` 描述符及 CSIM 一致：

| 编码 | 算子 | 硬件执行路径 | 说明 |
|---|---|---|---|
| `0` | `CONV2D` | 64-lane Row + 影子累加器 + 16-lane PPU | 支持任意卷积核、步长、空洞率（dilation）与四边非对称 padding |
| `1` | `DW_CONV` | `wrow_mem` + `racc[0..63]` + 16-lane PPU | 支持 64 通道/多像素打包、3x3 横向列滑窗复用、`>768ch` 参数双缓冲与 `1x1` 全局 DW 流式切片 |
| `2` | `FC` | 64-lane Row + 影子累加器 + 16-lane PPU | 等价于 `1x1` 卷积路径 |
| `3` | `POOLING` | Pooling FSM | MaxPool / AvgPool / SumPool（离线倒数折叠入 PPU，零硬件除法器） |
| `4` | `ELTWISE_ADD` | 16-lane 流水双路缩放 + PPU | 残差双分支 512-bit 宽读与重叠预取，独立 `(M_A, S_A)` / `(M_B, S_B)` 对齐相加 |
| `5` | `RESIZE` | 512-bit 向量最近邻 / 双线性 FSM | 最近邻按 64B 通道组走 16-lane PPU 宽读写，双线性带全局坐标原点 |
| `6` | `DECONV2D` | 64-lane K-major 行引擎插零展开 | 原生转置卷积，`DECONV_CFG` 控制 `insert_h / insert_w` |
| `7` | `CONCAT` | 512-bit 宽向量通道拼接 + PPU 重缩放 | 4B 对齐多分支走 512-bit 宽读 + 16-lane PPU + 掩码宽写 |
| `8` | `ELTWISE_MUL` | 16-lane 流水乘法 + PPU | 支持同形状逐元素乘与 `1x1xC` 通道广播乘法（`DMA_CTRL[16] MUL_BCAST_C`） |

---

## 6. 公开基准模型矩阵（128-bit DDR4 Verilator SoC 实测）

全部公开基准模型（**MobileNetV2**、**YOLO-Tiny**、**ResNet-18** 的 INT8 与 INT16，共 6 格）均在开启 `+define+SYNTHESIS`（16-Subbank 物理双端口 SRAM）、`CMDQ_START` 硬件自治执行与 4-Outstanding 128-bit DDR4 下完成整网链式回归：

| 模型（测试集代号） | 输入尺寸 | 层数 | 精度 | 整网墙钟周期 (`CMDQ_START`, 128-bit DDR4) | @ 200 MHz 估算耗时 | SoC RTL 一致性状态 |
|---|---|---:|:---:|---:|---:|:---:|
| **MobileNetV2** (`model_s`) | `3x224x224` | 64 | INT8 | `6,705,375` | `33.5 ms` (`29.8 FPS`) | 逐层逐 word bit-exact **PASS** |
| **MobileNetV2** (`model_s`) | `3x224x224` | 64 | INT16 | `8,369,863` | `41.8 ms` (`23.9 FPS`) | 逐层逐 word bit-exact **PASS** |
| **YOLO-Tiny** (`model_c`) | `3x416x416` | 17 | INT8 | `15,082,275` | `75.4 ms` (`13.3 FPS`) | 逐层逐 word bit-exact **PASS** |
| **YOLO-Tiny** (`model_c`) | `3x416x416` | 17 | INT16 | `37,521,111` | `187.6 ms` (`5.3 FPS`) | 逐层逐 word bit-exact **PASS** |
| **ResNet-18** (`model_e`) | `3x224x224` | 31 | INT8 | `29,997,777` | `150.0 ms` (`6.7 FPS`) | 逐层逐 word bit-exact **PASS** |
| **ResNet-18** (`model_e`) | `3x224x224` | 31 | INT16 | `42,343,565` | `211.7 ms` (`4.7 FPS`) | 逐层逐 word bit-exact **PASS** |

常用回归入口：

```bash
# 打包器与 C 参考模拟器自检
python3 tools/model_packer.py test

# RTL 6 种外部总线配置矩阵自检 (32/64/128-bit x WB/AXI4)
make -C rtl test-bus-cfg

# 跑单个公开基准模型的 SoC Verilator 整网链式推理（可加 OWLET_TRACE=1 输出逐周期 Visual Profiler）
DMA_BUS_WIDTH=128 soc/run_model_e2e.sh model_s_int8
DMA_BUS_WIDTH=128 soc/run_model_e2e.sh model_c_int8
DMA_BUS_WIDTH=128 soc/run_model_e2e.sh model_e_int8
```

---

## 7. 关键文件索引

**硬件（`rtl/`）**：
- `rtl/include/npu_defines.vh` — 通道宽度（`MAC_LANES=64`、`PPU_LANES=16`）、片上 SRAM 容量（`172 KB`）、外部 DMA 总线参数（`DMA_BUS_WIDTH=32/64/128`、`DMA_BUS_PROTO=0/1`）与寄存器基址
- `rtl/src/npu_top.v` — 顶层互连、读写双通道 DMA、`npu_cmdq`、统一弹性池与可选 AXI4 桥
- `rtl/src/npu_cmdq.v` — 硬件自治命令队列引擎（主存差分 CSR 预取与零 CPU 整网调度）
- `rtl/src/npu_act_pool.v` — `5 x 32 KiB` 统一三分区弹性共享池（`IFM / OFM / WGT`）
- `rtl/src/npu_csr.v` — Wishbone CSR 寄存器堆、性能直方图、CMDQ 寄存器与 Super-Block 4 槽描述符窗
- `rtl/src/npu_ctrl.v` — 层级 DMA / 计算主状态机、WGT/PARAM 乒乓预取、双缓冲与硬件合法性守卫
- `rtl/src/npu_compute.v` — 64-lane Row 乘加、192 独立 1D 分库缓冲、DW 滑窗复用、影子累加器排空、Deconv / Pool / Add / Mul / Resize / Concat 微定序器
- `rtl/src/npu_ppu_bank.v` / `rtl/src/npu_ppu.v` — 16-lane 4 级后处理流水线
- `rtl/src/npu_dma.v` / `rtl/src/npu_wb_to_axi4.v` — 参数化 `32/64/128-bit` 4-Outstanding 突发主控 DMA 与 AXI4 `INCR` 桥
- `rtl/src/npu_sram_wide.v` / `rtl/src/npu_sram.v` — 16-Subbank 物理双端口同步 SRAM

**工具链、示例、分析器与仿真（`tools/`、`examples/`、`profiler/`、`csim/`、`soc/`）**：
- `tools/onnx_converter.py` / `tools/model_packer.py` / `tools/bin2golden.py` — ONNX 量化转换、K-major 打包与 SoC Golden 桥接
- `tools/tiling.py` / `tools/layer_fusion.py` / `tools/super_tile.py` / `tools/hw_config.py` — 硬件约束感知切块与跨层 / Super-Block 融合分析
- `examples/quickstart_tiny_cnn/` & `examples/imagenet_classification/` — 开箱即跑的端到端示例
- `profiler/owlet_profiler.py` — 逐周期硬件时间线 Visual Profiler 与 Perfetto 导出器
- `csim/src/` — C 参考模拟器实现
- `soc/firmware/main.c` / `soc/firmware/gen_soc_test.py` / `soc/run_model_e2e.sh` — RISC-V SoC 链式验证固件与一键运行脚本
- `soc/fpga_zc706/synth_fpga.ys` / `soc/fpga_zc706/zc706_npu.py` / `soc/fpga_zc706/README_zc706_bringup.md` — Xilinx 7-Series FPGA 综合脚本与 ZC706 目标工程
