# Owlet Visual Profiler

[中文版](README_CN.md)

**Owlet Visual Profiler** is a cycle-accurate hardware timeline profiler inspired by **NVIDIA Visual Profiler (nvvp) / Nsight Systems** for the Owlet NPU. It captures real per-cycle activity directly from Verilator SoC simulations (without modifying synthesizable RTL) and renders an interactive multi-track timeline showing exactly **when the chip is computing, accessing external DDR via DMA, accessing each of the 4 on-chip SRAM banks, overlapping Compute + DMA, or stalling**.

---

## Features

- **Multi-Track Hardware Timeline (14 Swimlanes in 4 Collapsible Groups)**:
  - **Execution & Control**: `Layers / Operators` (annotated with shape/op/dtype), `CMDQ / Host CSR`
  - **Compute Engines**: `MAC Row / DW Array` (active vs starved), `PPU / Aux Engines` (PPU drain, Pool, Add/Mul, Resize, Setup), `Compute Stall` (Wait Act / Weight / Tile DB / Store WB), `MAC Utilization (%)` waveform
  - **External Memory / DMA**: `DMA Read (DDR -> SRAM)` (color-coded by Weight / IFM / Param / OFM / CMDQ), `DMA Write (SRAM -> DDR)`, `DDR Bus Beats` (Read / Write / Bus Wait), `DDR Bandwidth (GB/s)` stacked waveform
  - **On-Chip SRAM (172 KB)**: `IFM SRAM`, `OFM SRAM`, `WGT SRAM`, `PARAM SRAM` — distinguishing Port A (DMA), Port B (Compute/PPU Read/Write), and **simultaneous Dual-Port / Ping-Pong concurrency**
- **NVVP-Style Interactive Navigation**:
  - Cursor-anchored mouse-wheel zoom from full network (`10^7+` cycles) smoothly down to **individual clock cycles**
  - Automatic LOD rendering (macro CounterBin density bars zoomed out -> exact RLE cycle intervals zoomed in)
  - Global Minimap strip with MAC/DMA overview and draggable viewport
  - `Shift + Drag` (or **Measure** mode) range selection with live KPI / Stall / Overlap / SRAM breakdown over the selected window
  - Sortable **Layers Table** (click any layer row to zoom directly to it)
  - Zero-dependency **standalone offline HTML** output + **Perfetto / Chrome Trace JSON** export (`https://ui.perfetto.dev`)
- **Zero-Invasion RTL Capture**:
  - Uses Verilator `.vlt` configuration (`capture/owlet_trace.vlt`) only when `PROFILE=1` is passed to `soc/sim/Makefile` — synthesizable Verilog in `rtl/src/` is untouched.

---

## Directory Layout

```
profiler/
├── owlet_profiler.py            # CLI entrypoint (build / demo / serve)
├── capture/
│   ├── owlet_trace.vlt          # Non-invasive Verilator read-only signal probe config
│   └── soc_trace_collector.h    # C++ cycle-accurate RLE + CounterBin trace collector (.owtr)
├── core/
│   ├── trace_schema.py          # Track groups, state definitions, color palette
│   ├── trace_parser.py          # Binary .owtr parser, metadata enrichment & RLE compaction
│   ├── perfetto_export.py       # Chrome Trace Event / Perfetto JSON exporter
│   └── demo_synth.py            # Synthetic 6-layer demo trace generator
├── viewer/
│   ├── index.html               # Interactive viewer shell (bundled into single HTML by CLI)
│   ├── styles.css               # Dark NVVP-style engineering theme
│   ├── timeline_canvas.js       # 60fps Canvas 2D multi-track timeline renderer & navigation
│   └── stats_panel.js           # Linked KPI cards, stall/SRAM bars, sortable layer table
└── tests/
    └── test_profiler.py         # Unit test suite
```

---

## Quick Start

### 1. Try Immediately (No RTL Simulation Required)

```bash
python3 profiler/owlet_profiler.py demo --html owlet_demo_profile.html
# Open owlet_demo_profile.html in any browser
```

### 2. Capture a Real Cycle-Accurate Hardware Trace from Verilator SoC

```bash
# Build & run SoC simulation with hardware trace collector enabled
make -C soc/sim run DMA_BUS_WIDTH=128 PROFILE=1

# Optional: restrict fine single-cycle RLE capture to a specific cycle window
OWLET_TRACE_OUT=my_run.owtr OWLET_TRACE_DETAIL_START=0 OWLET_TRACE_DETAIL_END=500000 \
    make -C soc/sim run DMA_BUS_WIDTH=128 PROFILE=1

# Build standalone offline HTML viewer + Perfetto JSON
python3 profiler/owlet_profiler.py build \
    --trace soc/sim/owlet_trace.owtr \
    --meta path/to/metadata.json \
    --title "MobileNetV2 INT8 (128-bit DDR4)" \
    --html mobilenetv2_profile.html \
    --perfetto mobilenetv2.perfetto.json
```

### 3. Run Unit Tests

```bash
python3 -m unittest discover -s profiler/tests -v
```

---

## Viewer Controls & Shortcuts

| Action | Control |
|--------|---------|
| Zoom X-axis around cursor (down to 1 cycle) | Mouse Wheel (or `W` / `S`, `+` / `-`) |
| Pan left / right | Left-Drag (Pan mode) or `A` / `D`, Arrow keys, or drag top Minimap |
| Measure time range & aggregate stats | `Shift + Drag` (or toggle **Measure** button) |
| Zoom to layer / event | Double-click a layer/event block, or click a row in **Layers Table** |
| Vertical track scroll | Mouse wheel over left track labels (or `Alt + Wheel`) |
| Collapse / expand track group | Click any group header (`Execution & Control`, `Compute Engines`, etc.) |
| Fit entire trace / Clear selection | `F` or `0` / `Esc` |

---

## License

Apache-2.0
