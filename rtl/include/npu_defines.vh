// Open-NPU RTL — Global Defines
// SPDX-License-Identifier: Apache-2.0
//
// Hardware parameters (configurable via -D flags or override here)

`ifndef NPU_DEFINES_VH
`define NPU_DEFINES_VH

// ─── Target synthesis platform selection ───
// Select at most one via -D flags:
//   -DTARGET_FPGA_XILINX : Xilinx FPGA (1W+3R RAM32M LUTRAM + Block RAM)
//   -DTARGET_FPGA_ALTERA : Altera/Intel FPGA (1W+1R MLAB + Block RAM)
//   -DTARGET_ASIC        : ASIC / generic RTL (single-copy RF + foundry DP-SRAM hook)
// Defaults to TARGET_ASIC (vendor-neutral single-copy storage) when unspecified.
`ifndef TARGET_FPGA_XILINX
`ifndef TARGET_FPGA_ALTERA
`ifndef TARGET_ASIC
`define TARGET_ASIC
`endif
`endif
`endif

// ─── Compute-lane configuration ───
// ARRAY_SIZE is retained as a build-option compatibility alias. It now sets
// only the depthwise bank width; dense operators always use MAC_LANES.
`ifndef ARRAY_SIZE
`define ARRAY_SIZE     8
`endif

// Physical scratchpad is IFM+OFM+WGT+PARAM = 172KB, not one scaled SPAD_KB.
// Unified 160KB elastic pool is organized as 5 x 32KB physical wide banks
// (default 32KB IFM + 64KB OFM + 64KB WGT), halving SRAM macro count and
// crossbar fan-in compared to 10 x 16KB while preserving full 3-way dynamic
// per-layer partitioning (WGT 32..96KB). Param stays 12KB so a 576-channel
// table that is not reloaded still fits.
`ifndef IFM_KB
`define IFM_KB         32
`endif
`ifndef OFM_KB
`define OFM_KB         64
`endif
`ifndef WGT_KB
`define WGT_KB         64
`endif
`ifndef POOL_BANK_KB
`define POOL_BANK_KB   32
`endif
`ifndef PARAM_KB
`define PARAM_KB       12
`endif
`ifndef SPAD_KB
`define SPAD_KB        (`IFM_KB + `OFM_KB + `WGT_KB + `PARAM_KB)
`endif

// ─── Derived parameters ───
`define DW_CHANNELS    `ARRAY_SIZE

// Depths are 32-bit words. 1KB = 256 words.
`define IFM_DEPTH        (`IFM_KB * 256)
`define OFM_DEPTH        (`OFM_KB * 256)
`define WGT_DEPTH_W      (`WGT_KB * 256)
`define POOL_BANK_DEPTH  (`POOL_BANK_KB * 256)
`define PARAM_DEPTH_W    (`PARAM_KB * 256)

`define ACT_BANK_SIZE   (`IFM_KB * 1024)       // IFM bytes (OFM is OFM_KB)
`define WEIGHT_BUF_SIZE (`WGT_KB * 1024)
`define PARAM_BUF_SIZE  (`PARAM_KB * 1024)

// ─── Precision configuration ───
// HAS_INT16 = 1 (default): dual INT8 + INT16 datapath (16-bit lane storage, 44-bit acc)
// HAS_INT16 = 0          : pure INT8 datapath (8-bit lane storage, 32-bit acc, 512b obuf,
//                          narrower PPU/VecALU/ParamCache/Pool for minimal LUT/FF area)
`ifndef HAS_INT16
`define HAS_INT16      1
`endif

// ─── Data widths ───
`define DATA_WIDTH     (`HAS_INT16 ? 16 : 8)
`ifndef ACC_WIDTH
`define ACC_WIDTH      (`HAS_INT16 ? 44 : 32)
`endif
`define MULT_WIDTH     16     // Multiplier operand width (for M parameter)
`define BIAS_WIDTH     64     // Per-channel bias width
`define SHIFT_WIDTH    6      // Shift parameter width

// ─── Element packing ───
`define ELEM_BYTES_INT8   1   // Bytes per element in INT8 mode
`define ELEM_BYTES_INT16  2   // Bytes per element in INT16 mode

// ─── DW global-pool streaming ───
// Non-tiled DW Conv whose kernel covers the whole input (global-pool style,
// e.g. 14x14x512 -> 1x1x512) is streamed in 16-channel groups:
// per group the controller DMA-loads a [pos][ch_local] act slice plus a
// 16-channel weight block; the 1x1xC output accumulates in a fixed high
// region of act SRAM (top 1024 words), decoupled from the slice at SRAM[0].
`define DW_STREAM_OUT_BASE (`OFM_DEPTH - 1024)

// ─── Bus configuration ───
// CSR slave bus stays 32-bit (CPU register access).
`define WB_DATA_WIDTH  32     // Wishbone CSR slave data bus width
`define WB_ADDR_WIDTH  32     // Wishbone address bus width
`define WB_SEL_WIDTH   4      // Wishbone CSR slave byte select width

// External DMA master bus configuration (configurable via -D flags):
//   DMA_BUS_WIDTH : 32 (default), 64, or 128 bits
//   DMA_BUS_PROTO : 0 = Wishbone-B4 Master (default), 1 = AXI4 Burst Master
`ifdef DMA_AXI4
`undef  DMA_BUS_PROTO
`define DMA_BUS_PROTO  1
`endif
`ifndef DMA_BUS_WIDTH
`define DMA_BUS_WIDTH  32
`endif
`ifndef DMA_BUS_PROTO
`define DMA_BUS_PROTO  0
`endif
`define DMA_SEL_WIDTH  (`DMA_BUS_WIDTH / 8)
`define DMA_BUS_WORDS  (`DMA_BUS_WIDTH / 32)
`ifndef SRAM_B_WIDTH
`define SRAM_B_WIDTH   512    // Compute port: 64 bytes, one INT8 lane-group
`endif
`define SRAM_B_WORDS   (`SRAM_B_WIDTH / 32)
`define MAC_LANES      64
`ifndef PPU_LANES
`define PPU_LANES      16
`endif

// ─── Software/Hardware Alignment Contracts (S1 / S2 / S4) ───
//   WGT_ALIGN_64B=1 : S1 — 64B-aligned weight groups, pow2 K-step slot (8/16/32/64B)
//   CH_ALIGN_4B=1   : S2 — 4-byte aligned tensor channels (INT8 C%4==0, INT16 C%2==0)
//   DMA_ALIGN_16B=1 : S4 — 16-byte aligned DMA transfers when DMA_BUS_WIDTH==128
`ifndef WGT_ALIGN_64B
`define WGT_ALIGN_64B  1
`endif
`ifndef CH_ALIGN_4B
`define CH_ALIGN_4B    1
`endif
`ifndef DMA_ALIGN_16B
`define DMA_ALIGN_16B  1
`endif

// Optional non-zero MAC sparsity performance counter (mac1d_lanes / PERF_MAC_NZ).
// Costs ~550 LUTs (64x 16-bit !=0 comparators + 64-bit popcount); disabled by
// default on compact Xilinx FPGA builds (0 functional impact; override with -DHAS_PERF_NZ=1).
`ifndef HAS_PERF_NZ
`ifdef TARGET_FPGA_XILINX
`define HAS_PERF_NZ    0
`else
`define HAS_PERF_NZ    1
`endif
`endif

// Optional 13-bucket compute FSM cycle-histogram counters (0x1A0-0x1D0).
// Costs 13 DSP48E2s + CSR readback mux LUTs; disabled by default on compact
// Xilinx FPGA builds (override with -DHAS_PERF_HIST=1 for profiling).
`ifndef HAS_PERF_HIST
`ifdef TARGET_FPGA_XILINX
`define HAS_PERF_HIST  0
`else
`define HAS_PERF_HIST  1
`endif
`endif

// Optional operator feature switches (default 1 for full ISA & unit/E2E coverage;
// set to 0 to trim unused operator datapaths on area-constrained FPGA/ASIC builds).
`ifndef HAS_BILINEAR_RESIZE
`define HAS_BILINEAR_RESIZE 1
`endif
`ifndef HAS_DECONV
`define HAS_DECONV          1
`endif
`ifndef HAS_MUL
`define HAS_MUL             1
`endif

// Optional control-plane hardware scheduler switches (default 1; set to 0 when
// offline software / CMDQ schedules layers and unrolls tiles directly):
//   - HAS_HW_TILING   : 1 = hardware 2D tiling / DB_EN / group-major / per-tile store
//                       0 = offline tile unrolling via CMDQ (single-tile 1D/2D DMA)
//   - HAS_SUPER_BLOCK : 1 = hardware 3/4-slot Super-Block engine (r_super_mem + r_eff_desc)
//                       0 = offline CMDQ scheduling (drops 2 BRAM + duplicate CSR shadow)
`ifndef HAS_HW_TILING
`define HAS_HW_TILING       1
`endif
`ifndef HAS_SUPER_BLOCK
`define HAS_SUPER_BLOCK     1
`endif

// Optional 16B channel alignment contract (default 0 = standard S2 4B alignment).
// When 1 (INT8 C%16==0, INT16 C%8==0), Port-B activation/output accesses are
// 16B (4-word) aligned, removing the 2-cycle unaligned split FSM and halving
// 512-bit Port-B read/write barrel rotators in npu_act_pool & npu_compute.
`ifndef CH_ALIGN_16B
`define CH_ALIGN_16B        0
`endif

// ─── Register map base addresses ───
`define CSR_BASE       12'h000  // Control & Status (Group 0)
`define LAYER_BASE     12'h040  // Layer parameters (Group 1)
`define DMA_BASE       12'h100  // DMA config (Group 2)
`define PPU_BASE       12'h180  // Post-processing (Group 3)
`define LUT_BASE       12'h200  // LUT data (Group 4)

// ─── Key CSR offsets ───
`define CSR_CTRL       12'h000
`define CSR_STATUS     12'h004
`define CSR_IRQ_EN     12'h008
`define CSR_IRQ_STATUS 12'h00C
`define CSR_ERROR      12'h010
`define CSR_VERSION    12'h014
`define CSR_HW_CONFIG  12'h018
`define CSR_PERF_CNT   12'h01C

// ─── Control bits ───
`define CTRL_START     0
`define CTRL_ABORT     1
`define CTRL_SOFT_RST  2
`define CTRL_AUTO_NEXT 3

// ─── Status bits ───
`define STAT_BUSY      0
`define STAT_DMA_BUSY  1
`define STAT_ERROR     2
`define STAT_DONE      3

// ─── Per-channel parameter layout (14 bytes/channel) ───
`define PARAM_BYTES_PER_CH  14
`define PARAM_M_BITS        15
`define PARAM_S_BITS        6
`define PARAM_ZP_BITS       (`HAS_INT16 ? 16 : 8)
`define PARAM_BIAS_BITS     64

`endif // NPU_DEFINES_VH
