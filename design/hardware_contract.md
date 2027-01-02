# Owlet NPU 硬件契约与最大支持尺寸规格

本文档定义 **Owlet NPU** RTL（`rtl/src/npu_csr.v`、`rtl/include/npu_defines.vh`）与离线编译器（`tools/`）、驱动（`driver/`）之间的**硬性软硬件契约**。

软件 ABI（32-bit CSR 地址布局与读写回读语义）保持兼容，但超出下述位宽或对齐约束的高位会被硬件恒 `0` 屏蔽或产生未定义结果；所有约束均由 `tools/` 离线转换/切块/打包工具在编译期保证满足。

---

## 1. 最大支持尺寸速查表

| 维度 / 指标 | 最大支持值 | 硬件位宽 / 依据 | 备注 |
| :--- | :--- | :--- | :--- |
| 输入 / 输出特征图高宽（`in_h`, `in_w`, `out_h`, `out_w`） | **`4,095 x 4,095`** | 12-bit (`0..4095`) | 单维上限 4,095 |
| 输入 / 输出通道数（`in_c`, `out_c`） | **`4,095`** | 12-bit (`0..4095`) | 实际受 S2 对齐约束：INT8 最大 `4,092`，INT16 最大 `4,094` |
| 拼接通道偏移与总通道（`concat_offset`, `concat_total_c`） | **`4,095`** | 12-bit (`0..4095`) | 受 S2 4 字节对齐约束 |
| 后处理逐通道参数条数（`post_param_count`） | **`4,095`** | 12-bit (`0..4095`) | 超过片上 12 KiB 容量时由编译器分批/双缓冲重载 |
| 卷积 / 池化核尺寸（`kernel_h`, `kernel_w`） | **`31 x 31`** | 5-bit (`0..31`) | 乘积 `ntap = kh * kw <= 1,023` |
| 空洞率（`dilation_h`, `dilation_w`） | **`15`** | 4-bit (`0..15`) | 有效核 `kernel_eff_h/w <= 63`（6-bit） |
| 步长（`stride_h`, `stride_w`） | **`15`** | 4-bit (`0..15`) | 含 Deconv 上采样步长 |
| 填充（`pad_top`, `pad_bot`, `pad_left`, `pad_right`） | **`15`** | 4-bit (`0..15`) | 四边独立配置 |
| 单 Tile 空间高宽（`tile_h/w`, `tile_in_h/w`, `tile_tail_h/w`） | **`1,023 x 1,023`** | 10-bit (`0..1023`) | 同时需满足片上 SRAM 预算 |
| 单维 Tile 切分数（`tile_num_h`, `tile_num_w`） | **`255 x 255`** | 8-bit (`0..255`) | 支持最多 `65,025` 个空间切片 |
| 单输出像素归约深度（`k_depth = kh * kw * in_c`） | **`1,048,575`** | 20-bit (`~1M`) | 覆盖如 `3x3x4092`、`7x7x4092` 等大卷积 |
| 特征图空间像素 / 字数 / Tile 体积 | **`4,194,303`** | 22-bit (`~4M`) | `in_hw_elems`, `in_total_words`, `tile_vol_00..11` |
| 单次片上 SRAM 物理容量 | **`172 KiB`** | 160 KiB 弹性池 + 12 KiB PARAM | 见第 4 节 |

---

## 2. CSR 维度与控制字段位宽契约（`rtl/src/npu_csr.v`）

RTL 在 `npu_csr` 输出端对寄存器有效位宽做了显式零掩码（综合时自动裁剪高位触发器与下游数据通路位宽；仿真模式下 CSR 寄存器回读仍保持完整 32-bit）：

### 2.1 有效维度与配置字段

| CSR 偏移 | 寄存器名 | 有效位段 | 位宽 | 允许范围 | 说明 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `0x040` | `LAYER_MODE` | `[3:0]` `op_type`, `[23:8]` `in_zp` | 4b / 16b | `op_type: 0..8` | 其余位恒 `0` |
| `0x044` | `IN_DIM_HW` | `[11:0]` `in_h`, `[27:16]` `in_w` | 12b + 12b | `<= 4,095` | 输入特征图高/宽 |
| `0x048` | `IN_DIM_C` | `[11:0]` `in_c` | 12b | `<= 4,095` | 输入通道数 |
| `0x04C` | `OUT_DIM_HW` | `[11:0]` `out_h`, `[27:16]` `out_w` | 12b + 12b | `<= 4,095` | 输出特征图高/宽 |
| `0x050` | `OUT_DIM_C` | `[11:0]` `out_c` | 12b | `<= 4,095` | 输出通道数 |
| `0x054` | `KERNEL_SIZE` | `[4:0]` `kh`, `[12:8]` `kw`, `[19:16]` `dil_h`, `[27:24]` `dil_w` | 5b/5b/4b/4b | `K <= 31`, `dil <= 15` | 卷积/池化核与空洞率 |
| `0x058` | `STRIDE` | `[3:0]` `stride_h`, `[11:8]` `stride_w` | 4b + 4b | `<= 15` | 空间步长 |
| `0x05C` | `PADDING` | `[3:0]` top, `[11:8]` bot, `[19:16]` left, `[27:24]` right | 4b x 4 | `<= 15` | 四向填充 |
| `0x060` | `POOL_CFG` | `[20:0]` | 21b | — | 池化类型、填充模式等 |
| `0x064` | `RESIZE_CFG` | `[23:0]` | 24b | — | 最近邻/双线性缩放配置 |
| `0x068` | `DECONV_CFG` | `[15:0]` | 16b | — | 反卷积插零/输出填充配置 |
| `0x06C` | `CONCAT_CFG` | `[11:0]` `concat_offset`, `[27:16]` `concat_total_c` | 12b + 12b | `<= 4,095` | 通道拼接偏移与总通道 |
| `0x070` | `TILE_CFG` | `[9:0]` `tile_h`, `[25:16]` `tile_w` | 10b + 10b | `<= 1,023` | 输出 Tile 高/宽 |
| `0x074` | `TILE_COUNT` | `[7:0]` `tile_num_h`, `[23:16]` `tile_num_w` | 8b + 8b | `<= 255` | H/W 方向 Tile 个数 |
| `0x07C` | `KERNEL_EFF` | `[5:0]` `kh_eff`, `[21:16]` `kw_eff` | 6b + 6b | `<= 63` | 离线预计算有效核尺寸 |
| `0x080` | `KERNEL_VOL` | `[9:0]` `ntap`, `[31:16]` `pad_left_words` | 10b + 16b | `ntap <= 1,023` | `kh * kw` 与左填充字数 |
| `0x084` | `K_DEPTH` | `[19:0]` `k_depth` | 20b | `<= 1,048,575` | `kh * kw * in_c` |
| `0x088` | `IN_HW_ELEMS` | `[21:0]` | 22b | `<= 4,194,303` | `in_h * in_w` |
| `0x08C` | `IN_TOTAL_WORDS` | `[21:0]` | 22b | `<= 4,194,303` | `(in_h * in_w * in_c * eb) >> 2` |
| `0x090` | `TILE_TAIL_HW` | `[9:0]` `last_tile_h`, `[25:16]` `last_tile_w` | 10b + 10b | `<= 1,023` | 边界尾 Tile 高/宽 |
| `0x094..0x0A0` | `TILE_VOL_00..11` | `[21:0]` | 22b | `<= 4,194,303` | 4 类象限 Tile 体积 |
| `0x13C` | `TILE_IN_HW` | `[9:0]` `tile_in_h`, `[25:16]` `tile_in_w` | 10b + 10b | `<= 1,023` | 输入 Tile 感受野高/宽 |
| `0x140` | `DMA_STORE_MODE` | `[1:0]` | 2b | `0..3` | 逐 Tile 写回等模式控制 |
| `0x180` | `POST_CTRL` | `[7:0]` | 8b | — | 含 `int16` 精度位与激活/重缩放标志 |
| `0x188` | `POST_PARAM_COUNT` | `[11:0]` | 12b | `<= 4,095` | 逐通道参数条数 |
| `0x18C` | `POST_CLAMP` | `[15:0]` | 16b | — | 输出上下限钳位配置 |
| `0x4A8 / 0x4AC` | `WGT_SRAM_BASE` / `PARAM_SRAM_BASE` | `[15:0]` | 16b | `<= 65,535` | Super-Block 窗口片上基址（32-bit 字偏移） |

### 2.2 已固定 / 废弃的兼容寄存器（不可切回旧路径）

为消除冗余控制与数据通路，以下寄存器在硬件侧已绑定为常量：

| CSR 偏移 | 寄存器名 | 硬件固定值 | 含义 |
| :--- | :--- | :---: | :--- |
| `0x14C` | `WGT_LAYOUT` | `32'd1` | 仅支持 **K-major** 权重排布（已移除旧 OC-major 与旧 8-lane `S_DW_*` 通路；全局 DW 已统一并入 64-lane K-major 行引擎） |
| `0x190` | `POST_ACT_CFG` | `32'd0` | 废弃，恒为 0 |
| `0x19C` | `POST_ADD_STRIDE` | `32'd0` | 废弃，恒为 0 |
| `0x0DC` | `CTRL_LAST_WGT_W` | `32'd0` | 废弃，恒为 0 |
| `0x0E0` | `CTRL_GM_XFER` | `32'd0` | 废弃，恒为 0 |

---

## 3. 内存对齐与数据排布契约（S1 / S2 / S4）

以下三项契约在 `rtl/include/npu_defines.vh` 中默认全部开启，软硬件必须保持一致：

1. **S1 — 权重 64 字节对齐与 2 的幂槽宽（`WGT_ALIGN_64B = 1`）**
   - 权重按 **K-major** 排布打包，每个输出通道分组（OC-group）起始地址必须 **64 字节对齐**。
   - 每个 K-step 的权重槽宽强制向上对齐到 **2 的幂（8 / 16 / 32 / 64 字节）**，使控制器地址计算完全使用移位实现（无需硬件乘法器）。
2. **S2 — 张量通道 4 字节对齐（`CH_ALIGN_4B = 1`，默认主线）**
   - 所有 NHWC 特征图张量的通道字节跨度 `C * elem_bytes` 必须是 **4 字节的整数倍**：
     - **INT8 模式**：`in_c % 4 == 0` 且 `out_c % 4 == 0`
     - **INT16 模式**：`in_c % 2 == 0` 且 `out_c % 2 == 0`
   - 对于原始 ONNX 中通道不满足对齐的层（如 3 通道 RGB 首层或任意中间/输出层），`tools/onnx_converter.py` 与 `soc/firmware/gen_soc_test.py` 自动补零扩展到对齐通道数（硬件已删除旧标量 Pool/Add 尾部状态机）。
   - **可选面积优先模式（`CH_ALIGN_16B = 1`，默认 `0` 关闭）**：开启后将通道对齐收紧至 **16 字节**（INT8 `C % 16 == 0`、INT16 `C % 8 == 0`），消除 `npu_act_pool` 的非 16B 对齐 2 拍拆分 FSM 与 `r_comp_p1_buf`，并将 Port-B 512-bit 桶形移位器从 4 级砍半为 2 级（以通道补齐换取额外面积缩减）。
3. **S4 — 128-bit DMA 16 字节对齐（`DMA_ALIGN_16B = 1`）**
   - 在 `DMA_BUS_WIDTH = 128`（128-bit AXI4 / Wishbone-B4）配置下，外部存储器的传输起始地址、2D 行字节跨度与单次传输字节数须满足 **16 字节对齐**（32-bit/64-bit 总线配置对应 4/8 字节对齐）。
   - 对于全宽 2D NHWC 条带切分（`tile_num_w == 1`、`tile_h != 0`，Conv/DW/Pool），固件启用 `strip_x_abs` 契约（`pad_left_words = 0`，`tile_in_w = in_w`），由 `npu_compute` 使用绝对 X 坐标寻址，确保片上与 DMA 行起点严格 16B 对齐；Add/Concat 的片上 `out_base` 同样向上 16B（4-word）对齐。

---

## 4. 片上 SRAM 与容量预算契约

| 缓冲分区 | 物理容量 | 组织方式 | 硬件契约与使用限制 |
| :--- | :---: | :--- | :--- |
| **统一弹性池（IFM / OFM / WGT）** | **`160 KiB`** | `5 x 32 KiB` 物理分库（A 口 DMA 只写，计算侧 B 口 512-bit / 64B 宽口，顶层 `bank[4]` 为纯 1W1R SDP） | 默认划分 `IFM 32 KiB : OFM 64 KiB : WGT 64 KiB`；支持按层动态重配（`WGT` 可在 `32..96 KiB` 间调整，共 6 种 3 分区组合）。单 Tile 激活切片与驻留权重块必须落入该预算内 |
| **参数缓冲（PARAM SRAM）** | **`12 KiB`** | `3,072 x 32-bit` 纯 1W1R SDP 分库（A 口 DMA 只写、B 口 PPU 只读，支持半区 `6 KiB + 6 KiB` 双缓冲） | 逐通道参数固定 `14 bytes/ch`；单次不重载最多可装 **`877` 通道**（`12,288 / 14`）；通道数 `> 768` 时启用参数半区 ping-pong 预取 |
| **总计片上 Scratchpad** | **`172 KiB`** | 每 Bank `4 x 128-bit` 物理双端口 SRAM（全片 24 个宏） | 离线 Tiling（`tools/tiling.py`）与层融合（`tools/layer_fusion.py`）以该物理上限作为硬约束 |

---

## 5. 数据格式、算子与编译器责任契约

- **支持精度**：有符号 **INT8**（1 byte/elem）与 **INT16**（2 bytes/elem）；MAC 数据口宽 16-bit（INT8 自动符号扩展），累加器固定 **44-bit**（`ACC_WIDTH = 44`）。
- **逐通道后处理参数**：固定 `14 bytes/ch`（`M`: 15-bit、`shift`: 6-bit、`zp`: 16-bit、`bias`: 64-bit）。
- **离线预计算字段**：硬件不含除法器（`$div = 0, $mod = 0`）。AvgPool 倒数（`POOL_RECIP`, Q32）、Resize 缩放步长（`RSZ_SCALE_*`）、空间 Tile 体积与 2D DMA 步长等均须由编译器/驱动在离线打包或下发描述符时填好。
- **支持算子（`op_type = 0..8`）**：`0` Conv2D、`1` DWConv、`2` FC、`3` Pooling（Max / Avg / Sum）、`4` Eltwise Add、`5` Resize（Nearest / Bilinear）、`6` Deconv2D、`7` Concat、`8` Eltwise Mul（含 `1x1xC` 通道广播）。
- **全局 Depthwise 特例**：核覆盖整张特征图的全局 DWConv（输出 `1x1xC`）已统一并入 64-lane K-major 行引擎（`dw_stream` 模式采用 64-tap 环形权重流式加载，直接复用标准 K-major 权重排布）。

---

## 6. 编译期功能与控制面开关契约（`configs/default.mk` / `rtl/include/npu_defines.vh`）

所有编译期开关均以 `configs/default.mk` 为单一配置源，经由 `configs/load.mk` 透传至 RTL、仿真与板级工程：

| 开关 | 默认值 | 置 `0` / 切换后的硬件与软件契约 |
| :--- | :---: | :--- |
| `HAS_BILINEAR_RESIZE` | `1` | 置 `0` 裁剪双线性插值通路（保留 Nearest Resize）并门控 PPU lane-0 标量旁路 |
| `HAS_DECONV` | `1` | 置 `0` 裁剪 `op_type = 6` Deconv2D 通路及译码 |
| `HAS_MUL` | `1` | 置 `0` 裁剪 `op_type = 8` Eltwise Mul 通路及 `vec_acc_r` |
| `HAS_SUPER_BLOCK` | `1` | 置 `0` 移除 `npu_csr` 4 槽 Super-Block 描述符表与 `npu_ctrl` 硬件融合状态机（Super-Block CSR 窗口读回恒为 0） |
| `HAS_HW_TILING` | `1` | 置 `0` 移除硬件 2D 空间切块循环（并自动关闭硬件 Super-Block）；由软件/固件开启 `OFFLINE_TILE=1` 将多 Tile 离线展开为单 Tile `npu_cmdq` 命令流 |
| `HAS_PERF_HIST` | 仿真/ASIC `1`；Xilinx `0` | 置 `0` 移除 `0x1A0–0x1D0` 的 13 个 FSM 周期直方图调试计数器及其读回（省 13 颗 DSP48E2） |
| `CH_ALIGN_16B` | `0` | 默认 `0` 维持 S2 4B 通道对齐；置 `1` 启用 16B 通道/Port-B 对齐面积优化模式（需软件保证 INT8 `C%16==0`、INT16 `C%8==0`） |
