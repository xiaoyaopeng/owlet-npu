# Owlet Visual Profiler

[English](README.md)

**Owlet Visual Profiler** 是面向 Owlet NPU 打造的周期精确硬件时间线分析器（对标 **NVIDIA Visual Profiler / Nsight Systems**）。它直接从 Verilator SoC 仿真中无侵入采集逐周期硬件信号，以多轨时间线直观呈现**芯片每个时刻是在计算、外部 DDR 访存、片上 4 库 SRAM 访问、计算访存并行重叠，还是处于某类停顿（Stall）**。

---

## 核心能力

- **多轨可折叠硬件泳道（4 大分组、14 条轨道）**：
  - **Execution & Control（执行与控制）**：`Layers / Operators`（层/算子/张量维度）、`CMDQ / Host CSR`（硬件自治命令队列与 CSR 访问）
  - **Compute Engines（计算引擎）**：`MAC Row / DW Array`（64 路 MAC 发射 vs 饥饿空闲）、`PPU / Aux Engines`（PPU 重量化排空 / Pooling / Add/Mul / Resize / Setup）、`Compute Stall`（精确区分 Wait Act / Weight / Tile DB / Store WB）、`MAC Utilization (%)` 连续算力波形轨
  - **External Memory / DMA（外部 DDR 访存）**：`DMA Read`（按 Weight / IFM / Param / OFM / CMDQ 分色）、`DMA Write`（OFM 写回 DDR）、`DDR Bus Beats`（读拍 / 写拍 / DDR 等待延迟）、`DDR Bandwidth (GB/s)` 读写堆叠带宽波形轨
  - **On-Chip SRAM（片上 172 KB 4 库 SRAM）**：`IFM SRAM`、`OFM SRAM`、`WGT SRAM`、`PARAM SRAM` — 明确区分 Port A（DMA）、Port B（计算/PPU 读写）以及 **Dual-Port / Ping-Pong 真并发时段**
- **类 NVIDIA Visual Profiler 交互体验**：
  - 鼠标滚轮以光标位置为锚点无级缩放，可从整网数千万周期一路丝滑放大到**单个时钟周期**；
  - 自动多分辨率 LOD 渲染（宏观视图下按 CounterBin 密度热力条流畅渲染，放大后无缝切换为逐周期精确 RLE 色块）；
  - 顶部全局 **Minimap 缩略图**（实时显示整网 MAC / DMA 活跃轮廓与视窗滑块）；
  - `Shift + 拖拽`（或切换 **Measure** 模式）框选任意时间区间，底部面板实时聚合该区间的 MAC 利用率、计算访存重叠率、DDR 带宽、Stall 归因与 4 库 SRAM 占空比；
  - 可排序、可搜索的 **Layers Table**（点击任意一层直接缩放聚焦到该层）；
  - 一键打包为**零外部依赖的离线单文件 HTML**（双击浏览器即看），并支持导出 **Perfetto / Chrome Trace JSON**（兼容 `https://ui.perfetto.dev`）。
- **零侵入可综合 RTL**：
  - 仅在 `soc/sim/Makefile` 传入 `PROFILE=1` 时通过 Verilator 配置文件 `capture/owlet_trace.vlt` 只读挂载探针，`rtl/src/` 下可综合代码零修改。

---

## 快速开始

### 1. 零仿真快速体验（内置 6 层示范轨迹）

```bash
python3 profiler/owlet_profiler.py demo --html owlet_demo_profile.html
# 直接用浏览器打开 owlet_demo_profile.html
```

### 2. 从 Verilator SoC 采集真实硬件逐周期轨迹

```bash
# 开启 PROFILE=1 编译并运行 SoC 仿真，自动生成 soc/sim/owlet_trace.owtr
make -C soc/sim run DMA_BUS_WIDTH=128 PROFILE=1

# 可选：自定义输出路径或精细周期采集区间
OWLET_TRACE_OUT=my_run.owtr OWLET_TRACE_DETAIL_START=0 OWLET_TRACE_DETAIL_END=500000 \
    make -C soc/sim run DMA_BUS_WIDTH=128 PROFILE=1

# 生成离线单文件可视化报告 + Perfetto JSON
python3 profiler/owlet_profiler.py build \
    --trace soc/sim/owlet_trace.owtr \
    --meta path/to/metadata.json \
    --title "MobileNetV2 INT8 (128-bit DDR4)" \
    --html mobilenetv2_profile.html \
    --perfetto mobilenetv2.perfetto.json
```

### 3. 运行单元测试

```bash
python3 -m unittest discover -s profiler/tests -v
```

---

## 交互快捷键

| 操作 | 方式 |
|------|------|
| 横轴无级缩放（以鼠标为中心，可至单周期） | 鼠标滚轮（或 `W` / `S`、`+` / `-`） |
| 左右平移时间轴 | 左键拖拽（Pan 模式）、`A` / `D`、方向键、拖动顶部 Minimap |
| 框选区间测距与局部统计 | `Shift + 拖拽`（或点击顶部 **Measure** 按钮） |
| 聚焦某一层或事件 | 双击层/事件色块，或在下方 **Layers Table** 点击对应行 |
| 纵向滚动泳道 | 鼠标移到左侧轨道名区域滚轮（或 `Alt + 滚轮`） |
| 折叠 / 展开分组 | 点击分组标题栏（如 `Compute Engines`、`On-Chip SRAM`） |
| 全览 / 清除选区 | `F` 或 `0` / `Esc` |

---

## 许可证

Apache-2.0
