// Open-NPU RTL — CSR Register File (Wishbone Slave)
// SPDX-License-Identifier: Apache-2.0
//
// Wishbone B4 single-cycle slave implementing the full register map:
//   Group 0 (0x000-0x03F): Control & Status
//   Group 1 (0x040-0x0FF): Layer parameters
//   Group 2 (0x100-0x17F): DMA configuration
//   Group 3 (0x180-0x1FF): Post-processing configuration
//   Group 4 (0x200-0x3FF): LUT data (256 entries)
//
// Access types: RW, RO, W1C, self-clearing

`include "npu_defines.vh"

module npu_csr #(
    parameter ADDR_W    = 12,   // Internal address width (4KB space)
    parameter DATA_W    = 32,   // Data bus width
    parameter ARRAY_SZ  = `ARRAY_SIZE,
    parameter SPAD_KB_P = `SPAD_KB,
    parameter PARAM_DEPTH_P = `PARAM_DEPTH_W,
    // Version info (V1.0.0)
    parameter VERSION_MAJOR = 8'd1,
    parameter VERSION_MINOR = 8'd0,
    parameter VERSION_PATCH = 8'd0,
    // Hardware config
    parameter HAS_INT16           = `HAS_INT16,
    parameter HAS_PERF_HIST       = `HAS_PERF_HIST,
    parameter HAS_BILINEAR_RESIZE = `HAS_BILINEAR_RESIZE,
    parameter HAS_DECONV          = `HAS_DECONV,
    parameter HAS_SUPER_BLOCK     = `HAS_SUPER_BLOCK,
    parameter HAS_HW_TILING       = `HAS_HW_TILING,
    parameter HAS_LUT             = 0,
    parameter HAS_IPU             = 0,
    parameter DMA_BUS_W_P   = `DMA_BUS_WIDTH,
    parameter DMA_PROTO_P   = `DMA_BUS_PROTO,
    parameter IFM_DEPTH_P   = `IFM_DEPTH,
    parameter OFM_DEPTH_P   = `OFM_DEPTH,
    parameter WGT_DEPTH_P   = `WGT_DEPTH_W
)(
    input  wire                 clk,
    input  wire                 rst_n,

    // ─── Wishbone Slave Interface ───
    input  wire                 wb_cyc_i,
    input  wire                 wb_stb_i,
    input  wire                 wb_we_i,
    input  wire [ADDR_W-1:0]   wb_adr_i,
    input  wire [DATA_W-1:0]   wb_dat_i,
    input  wire [3:0]          wb_sel_i,
    output reg  [DATA_W-1:0]   wb_dat_o,
    output reg                  wb_ack_o,

    // ─── Hardware Status Inputs (from other modules) ───
    input  wire                 hw_busy,        // NPU compute busy
    input  wire                 hw_dma_busy,    // DMA busy
    input  wire                 hw_done,        // Layer done pulse (1 clk)
    input  wire                 hw_error,       // Error pulse (1 clk)
    input  wire                 hw_dma_done,    // DMA done pulse (1 clk)
    input  wire [3:0]          hw_error_code,  // Error code from hardware
    input  wire [7:0]          hw_curr_layer,  // Current layer number
    input  wire [31:0]         hw_perf_cnt,    // Cycle counter
    input  wire [31:0]         hw_mac_cnt,     // MAC counter
    input  wire [31:0]         hw_perf_dma_cnt,
    input  wire [31:0]         hw_perf_compute_cnt,
    input  wire [31:0]         hw_perf_overlap_cnt,
    input  wire [31:0]         hw_perf_st_mac_cnt,     // 0x1A0: row/dw MAC issue
    input  wire [31:0]         hw_perf_st_wait_cnt,    // 0x1A4: waiting on gather / weights / DB
    input  wire [31:0]         hw_perf_st_wb_cnt,      // 0x1A8: PPU + writeback
    input  wire [31:0]         hw_perf_st_pool_cnt,    // 0x1AC: pooling datapath
    input  wire [31:0]         hw_perf_st_add_cnt,     // 0x1B0: elementwise add
    input  wire [31:0]         hw_perf_st_rsz_cnt,     // 0x1B4: resize
    input  wire [31:0]         hw_perf_st_cfg_cnt,     // 0x1B8: setup / layer and tile boundaries
    input  wire [31:0]         hw_perf_st_oth_cnt,     // 0x1BC: everything else
    input  wire [31:0]         hw_perf_wait_act_cnt,   // 0x1C0: waiting on activation data
    input  wire [31:0]         hw_perf_wait_wgt_cnt,   // 0x1C4: waiting on weights
    input  wire [31:0]         hw_perf_wait_db_cnt,    // 0x1C8: waiting on tile handshake
    input  wire [31:0]         hw_perf_mac_idle_cnt,   // 0x1CC: MAC state, no MAC issued
    input  wire [31:0]         hw_perf_wait_store_cnt, // 0x1D0: ... of which DDR writeback
    input  wire                hw_next_param_ready,
    input  wire                hw_super_slot_en,
    input  wire [1:0]          hw_super_slot,

    // ─── Control Outputs (to other modules) ───
    output wire                 ctrl_start,     // START pulse
    output wire                 ctrl_abort,     // ABORT pulse
    output wire                 ctrl_soft_rst,  // Soft reset pulse
    output wire                 ctrl_auto_next, // AUTO_NEXT mode
    output wire                 ctrl_super_req, // Super-block request
    output wire                 ctrl_super_has_add, // 4-slot super-block includes trailing Eltwise Add
    output wire                 ctrl_super_stream_param, // Stream per-stage params into PARAM[0]
    output wire [1:0]           ctrl_super_slot,
    output wire                 ctrl_super_slot_valid,
    output wire                 ctrl_super_busy,

    // ─── Layer Count Output ───
    output wire [7:0]           reg_layer_count, // Total layer count for auto-next

    // ─── Interrupt Output ───
    output wire                 irq_o,

    // ─── Layer Parameter Outputs ───
    output wire [DATA_W-1:0]   reg_layer_mode,
    output wire [DATA_W-1:0]   reg_in_dim_hw,
    output wire [DATA_W-1:0]   reg_in_dim_c,
    output wire [DATA_W-1:0]   reg_out_dim_hw,
    output wire [DATA_W-1:0]   reg_out_dim_c,
    output wire [DATA_W-1:0]   reg_kernel_size,
    output wire [DATA_W-1:0]   reg_stride,
    output wire [DATA_W-1:0]   reg_padding,
    output wire [DATA_W-1:0]   reg_pool_cfg,
    output wire [DATA_W-1:0]   reg_resize_cfg,
    output wire [DATA_W-1:0]   reg_deconv_cfg,
    output wire [DATA_W-1:0]   reg_concat_cfg,
    output wire [DATA_W-1:0]   reg_tile_cfg,
    output wire [DATA_W-1:0]   reg_tile_count,
    output wire [DATA_W-1:0]   reg_sram_base,

    // ─── DMA Config Outputs ───
    output wire [DATA_W-1:0]   reg_dma_in_addr,
    output wire [DATA_W-1:0]   reg_dma_out_addr,
    output wire [DATA_W-1:0]   reg_dma_wgt_addr,
    output wire [DATA_W-1:0]   reg_dma_param_addr,
    output wire [DATA_W-1:0]   reg_dma_in_stride,
    output wire [DATA_W-1:0]   reg_dma_out_stride,
    output wire [DATA_W-1:0]   reg_dma_ctrl,
    output wire [DATA_W-1:0]   reg_dma_add_b_addr,
    output wire [DATA_W-1:0]   reg_dma_add_param_addr,
    output wire [DATA_W-1:0]   reg_dma_in_size,
    output wire [DATA_W-1:0]   reg_dma_wgt_size,
    output wire [DATA_W-1:0]   reg_dma_out_size,
    output wire [DATA_W-1:0]   reg_dma_tile_in_size,
    output wire [DATA_W-1:0]   reg_dma_tile_out_size,
    output wire [DATA_W-1:0]   reg_dma_store_mode,
    output wire [DATA_W-1:0]   reg_dma_row_cfg,
    output wire [DATA_W-1:0]   reg_dma_wgt_per_oc,
    output wire [DATA_W-1:0]   reg_wgt_layout,
    output wire [DATA_W-1:0]   reg_tile_in_hw,
    output wire [DATA_W-1:0]   reg_next_param_addr,
    output wire [DATA_W-1:0]   reg_next_param_cfg,
    output wire [DATA_W-1:0]   reg_param_bank_ctrl,
    output wire [DATA_W-1:0]   reg_wgt_sram_base,
    output wire [DATA_W-1:0]   reg_param_sram_base,

    // ─── Post-Processing Config Outputs ───
    output wire [DATA_W-1:0]   reg_post_ctrl,
    output wire [DATA_W-1:0]   reg_post_param_addr,
    output wire [DATA_W-1:0]   reg_post_param_count,
    output wire [DATA_W-1:0]   reg_post_clamp,
    output wire [DATA_W-1:0]   reg_post_act_cfg,
    output wire [DATA_W-1:0]   reg_post_add_param_addr,
    output wire [DATA_W-1:0]   reg_post_add_input_addr,
    output wire [DATA_W-1:0]   reg_post_add_stride,

    // ─── Offline Precomputed Geometry / Stride / Scale Outputs ───
    output wire [DATA_W-1:0]   reg_kernel_eff,
    output wire [DATA_W-1:0]   reg_kernel_vol,
    output wire [DATA_W-1:0]   reg_k_depth,
    output wire [DATA_W-1:0]   reg_in_hw_elems,
    output wire [DATA_W-1:0]   reg_in_total_words,
    output wire [DATA_W-1:0]   reg_tile_tail_hw,
    output wire [DATA_W-1:0]   reg_tile_vol_00,
    output wire [DATA_W-1:0]   reg_tile_vol_01,
    output wire [DATA_W-1:0]   reg_tile_vol_10,
    output wire [DATA_W-1:0]   reg_tile_vol_11,
    output wire [DATA_W-1:0]   reg_ctrl_load_cfg,
    output wire [DATA_W-1:0]   reg_ctrl_2d_xfer_0,
    output wire [DATA_W-1:0]   reg_ctrl_2d_xfer_1,
    output wire [DATA_W-1:0]   reg_ctrl_in_stride_b,
    output wire [DATA_W-1:0]   reg_ctrl_out_stride_b,
    output wire [DATA_W-1:0]   reg_ctrl_in_first_y,
    output wire [DATA_W-1:0]   reg_ctrl_in_step_y,
    output wire [DATA_W-1:0]   reg_ctrl_in_first_x,
    output wire [DATA_W-1:0]   reg_ctrl_in_step_x,
    output wire [DATA_W-1:0]   reg_ctrl_out_step_y,
    output wire [DATA_W-1:0]   reg_ctrl_out_step_x,
    output wire [DATA_W-1:0]   reg_ctrl_out_row_w,
    output wire [DATA_W-1:0]   reg_ctrl_out_xfer_0,
    output wire [DATA_W-1:0]   reg_ctrl_out_xfer_1,
    output wire [DATA_W-1:0]   reg_ctrl_last_wgt_w,
    output wire [DATA_W-1:0]   reg_ctrl_gm_xfer,
    output wire [DATA_W-1:0]   reg_pool_recip,
    output wire [DATA_W-1:0]   reg_rsz_scale_h_lo,
    output wire [DATA_W-1:0]   reg_rsz_scale_h_hi,
    output wire [DATA_W-1:0]   reg_rsz_scale_w_lo,
    output wire [DATA_W-1:0]   reg_rsz_scale_w_hi,
    output wire [DATA_W-1:0]   reg_rsz_tstep_h_lo,
    output wire [DATA_W-1:0]   reg_rsz_tstep_h_hi,
    output wire [DATA_W-1:0]   reg_rsz_tstep_w_lo,
    output wire [DATA_W-1:0]   reg_rsz_tstep_w_hi,
    output wire [DATA_W-1:0]   reg_rsz_cstep_h_lo,
    output wire [DATA_W-1:0]   reg_rsz_cstep_h_hi,
    output wire [DATA_W-1:0]   reg_rsz_cstep_w_lo,
    output wire [DATA_W-1:0]   reg_rsz_cstep_w_hi,
    output wire [DATA_W-1:0]   reg_super_in_xfer_0,
    output wire [DATA_W-1:0]   reg_super_in_xfer_1,
    output wire [DATA_W-1:0]   reg_super_in_row_w,
    output wire [DATA_W-1:0]   reg_super_in_col_w,

    // ─── Hardware Command Queue Interface ───
    input  wire                cmdq_csr_we,
    input  wire [ADDR_W-1:0]   cmdq_csr_addr,
    input  wire [DATA_W-1:0]   cmdq_csr_wdata,
    input  wire                cmdq_busy,
    input  wire                cmdq_done,
    input  wire                cmdq_error,
    input  wire                cmdq_done_pulse,
    input  wire [15:0]         cmdq_steps_done,
    input  wire                cmdq_addr_upd_en,
    input  wire [DATA_W-1:0]   cmdq_addr_upd,
    output wire                cmdq_start,
    output wire                cmdq_step_en,
    output wire                cmdq_state_rst,
    output wire [DATA_W-1:0]   reg_cmdq_addr,

    // ─── Pre-decoded Elastic SRAM Pool Split (registered with r_eff_desc) ───
    output wire [3:0]          reg_req_p0_banks,
    output wire [3:0]          reg_req_wgt_banks,
    output wire                reg_req_keeps_sram
);

    // ─── Internal address decoding & 1-stage registered Wishbone write buffer ───
    // Decouples external Wishbone crossbar timing from the wide CSR/super_desc
    // write fanout while keeping Wishbone B4 handshaking exact.
    reg                wb_wr_pend;
    reg [ADDR_W-1:0]   wb_wr_addr_r;
    reg [DATA_W-1:0]   wb_wr_data_r;

    wire valid_access = wb_cyc_i & wb_stb_i;
    wire [ADDR_W-1:0] addr = wb_adr_i;
    wire wb_rd_ready  = valid_access && !wb_we_i && !wb_ack_o && !wb_wr_pend;
    wire wb_wr_cap    = valid_access &&  wb_we_i && !wb_ack_o && !wb_wr_pend;
    wire wb_wr_commit = wb_wr_pend && !cmdq_csr_we;
    wire wr_fire      = cmdq_csr_we || wb_wr_commit;
    wire [ADDR_W-1:0] wr_addr = cmdq_csr_we ? cmdq_csr_addr  : wb_wr_addr_r;
    wire [DATA_W-1:0] wr_data = cmdq_csr_we ? cmdq_csr_wdata : wb_wr_data_r;

    // ─── Group 0: Control & Status Registers ───
    reg [DATA_W-1:0] r_ctrl;           // 0x000 — self-clearing bits
    reg [DATA_W-1:0] r_layer_count;   // 0x030 — total layer count for auto-next
    reg [DATA_W-1:0] r_irq_en;        // 0x008
    reg [DATA_W-1:0] r_irq_status;    // 0x00C — W1C

    // ─── Group 1: Layer Parameters ───
    reg [DATA_W-1:0] r_layer_mode;    // 0x040
    reg [DATA_W-1:0] r_in_dim_hw;     // 0x044
    reg [DATA_W-1:0] r_in_dim_c;      // 0x048
    reg [DATA_W-1:0] r_out_dim_hw;    // 0x04C
    reg [DATA_W-1:0] r_out_dim_c;     // 0x050
    reg [DATA_W-1:0] r_kernel_size;   // 0x054
    reg [DATA_W-1:0] r_stride;        // 0x058
    reg [DATA_W-1:0] r_padding;       // 0x05C
    reg [DATA_W-1:0] r_pool_cfg;      // 0x060
    reg [DATA_W-1:0] r_resize_cfg;    // 0x064
    reg [DATA_W-1:0] r_deconv_cfg;    // 0x068
    reg [DATA_W-1:0] r_concat_cfg;    // 0x06C
    reg [DATA_W-1:0] r_tile_cfg;      // 0x070
    reg [DATA_W-1:0] r_tile_count;    // 0x074
    reg [DATA_W-1:0] r_sram_base;    // 0x078 — act_base[12:0], out_base[28:16]

    // ─── Group 2: DMA Configuration ───
    reg [DATA_W-1:0] r_dma_in_addr;   // 0x100
    reg [DATA_W-1:0] r_dma_out_addr;  // 0x104
    reg [DATA_W-1:0] r_dma_wgt_addr;  // 0x108
    reg [DATA_W-1:0] r_dma_param_addr;// 0x10C (dual-mapped w/ 0x184)
    reg [DATA_W-1:0] r_dma_in_stride; // 0x110
    reg [DATA_W-1:0] r_dma_out_stride;// 0x114
    reg [DATA_W-1:0] r_tile_in_hw;    // 0x13C: [31:16]=tile_in_h, [15:0]=tile_in_w
    reg [DATA_W-1:0] r_dma_ctrl;      // 0x118
    reg [DATA_W-1:0] r_dma_add_b_addr;// 0x120 (dual-mapped w/ 0x198)
    reg [DATA_W-1:0] r_dma_add_param; // 0x124 (dual-mapped w/ 0x194)
    reg [DATA_W-1:0] r_dma_in_size;   // 0x128
    reg [DATA_W-1:0] r_dma_wgt_size;  // 0x12C
    reg [DATA_W-1:0] r_dma_out_size;  // 0x130
    reg [DATA_W-1:0] r_dma_tile_in_size; // 0x134 — per-tile input size (bytes), for DB_EN tiled layers
    reg [DATA_W-1:0] r_dma_tile_out_size; // 0x138 — per-tile output size (bytes), for per-tile store
    reg [DATA_W-1:0] r_dma_store_mode;  // 0x140 — bit[0]=PER_TILE_STORE_EN
    reg [DATA_W-1:0] r_dma_row_cfg;     // 0x144 — [31:16]=row_count, [15:0]=row_len (2D DMA)
    reg [DATA_W-1:0] r_dma_wgt_per_oc; // 0x148 — per-oc_group weight words (for large models)
    reg [DATA_W-1:0] r_wgt_layout;     // 0x14C — bit[0]: 0=OC-major, 1=K-major (64-lane row)
    reg [DATA_W-1:0] r_next_param_addr;// 0x150 — next layer param DDR address
    reg [DATA_W-1:0] r_next_param_cfg;// 0x154 — bit31 enable, [15:0] words
    reg [DATA_W-1:0] r_param_bank_ctrl;// 0x158 — current bank/preloaded/next bank
    // 0x160 SUPER_CTRL: bit0=request, [2:1]=START slot, [9:8]=window slot.
    // The request is deliberately rejected by npu_ctrl until the controller-
    // owned three-layer FSM exists.  Keeping the storage and mux isolated
    // behind bit0 lets firmware and verification land without changing any
    // legacy descriptor path.
    reg [DATA_W-1:0] r_super_ctrl;
    reg [1:0]        r_super_active_slot;
    reg              r_super_frozen;
    reg [DATA_W-1:0] r_cmdq_addr;     // 0x1E4
    reg [DATA_W-1:0] r_cmdq_ctrl;     // 0x1E8 ([0]=start pulse, [1]=step_en, [2]=state_rst pulse)
    localparam integer EFF_SUPER_BLOCK = (HAS_SUPER_BLOCK != 0) && (HAS_HW_TILING != 0);
    // Freeze on the bus acceptance edge, not one cycle later when r_ctrl[0]
    // becomes visible as ctrl_start. This closes the first legal Wishbone
    // write slot after START against descriptor/window selection mutation.
    wire super_start_accept = (EFF_SUPER_BLOCK != 0) && wr_fire
                            && (wr_addr == 12'h000) && wr_data[0]
                            && r_super_ctrl[0];

    // ─── Group 3: Post-Processing Configuration ───
    reg [DATA_W-1:0] r_post_ctrl;     // 0x180
    // r_dma_param_addr serves as POST_PARAM_ADDR (0x184) — dual-mapped
    reg [DATA_W-1:0] r_post_param_count; // 0x188
    reg [DATA_W-1:0] r_post_clamp;    // 0x18C
    reg [DATA_W-1:0] r_post_act_cfg;  // 0x190
    // r_dma_add_param serves as POST_ADD_PARAM_ADDR (0x194) — dual-mapped
    // r_dma_add_b_addr serves as POST_ADD_INPUT_ADDR (0x198) — dual-mapped
    reg [DATA_W-1:0] r_post_add_stride; // 0x19C

    // ─── Offline Precomputed Geometry / Stride / Scale Registers ───
    reg [DATA_W-1:0] r_kernel_eff;      // 0x07C: [31:16]=kw_eff, [15:0]=kh_eff
    reg [DATA_W-1:0] r_kernel_vol;      // 0x080: [31:16]=pad_left_words, [15:0]=ntap
    reg [DATA_W-1:0] r_k_depth;         // 0x084: kh * kw * in_c
    reg [DATA_W-1:0] r_in_hw_elems;     // 0x088: in_h * in_w
    reg [DATA_W-1:0] r_in_total_words;  // 0x08C: (in_h * in_w * in_c * eb) >> 2
    reg [DATA_W-1:0] r_tile_tail_hw;    // 0x090: [31:16]=last_tile_w, [15:0]=last_tile_h
    reg [DATA_W-1:0] r_tile_vol_00;     // 0x094: interior tile pixels / elements
    reg [DATA_W-1:0] r_tile_vol_01;     // 0x098: right-edge tile pixels / elements
    reg [DATA_W-1:0] r_tile_vol_10;     // 0x09C: bottom-edge tile pixels / elements
    reg [DATA_W-1:0] r_tile_vol_11;     // 0x0A0: bottom-right tile pixels / elements
    reg [DATA_W-1:0] r_ctrl_load_cfg;   // 0x0A4: [31:16]=pad_top_sram_words, [15:0]=load_row_words
    reg [DATA_W-1:0] r_ctrl_2d_xfer_0;  // 0x0A8: [31:16]=xfer_top_mid, [15:0]=xfer_top_left
    reg [DATA_W-1:0] r_ctrl_2d_xfer_1;  // 0x0AC: [31:16]=xfer_mid_mid, [15:0]=xfer_mid_left
    reg [DATA_W-1:0] r_ctrl_in_stride_b;// 0x0B0: in_w * in_c * eb
    reg [DATA_W-1:0] r_ctrl_out_stride_b;// 0x0B4: out_w * out_c * eb
    reg [DATA_W-1:0] r_ctrl_in_first_y; // 0x0B8: byte offset for ty==1 in 2D load
    reg [DATA_W-1:0] r_ctrl_in_step_y;  // 0x0BC: byte step for ty->ty+1 (ty>=1)
    reg [DATA_W-1:0] r_ctrl_in_first_x; // 0x0C0: byte offset for tx==1 in 2D load
    reg [DATA_W-1:0] r_ctrl_in_step_x;  // 0x0C4: byte step for tx->tx+1 (tx>=1)
    reg [DATA_W-1:0] r_ctrl_out_step_y; // 0x0C8: tile_h * nhwc_out_row_bytes
    reg [DATA_W-1:0] r_ctrl_out_step_x; // 0x0CC: tile_w * out_c * eb
    reg [DATA_W-1:0] r_ctrl_out_row_w;  // 0x0D0: [31:16]=last_out_row_words, [15:0]=pad_out_row_words
    reg [DATA_W-1:0] r_ctrl_out_xfer_0; // 0x0D4: [31:16]=out_words_01, [15:0]=out_words_00
    reg [DATA_W-1:0] r_ctrl_out_xfer_1; // 0x0D8: [31:16]=out_words_11, [15:0]=out_words_10
    reg [DATA_W-1:0] r_ctrl_last_wgt_w; // 0x0DC: final OC-group dense weight words
    reg [DATA_W-1:0] r_ctrl_gm_xfer;    // 0x0E0: [31:16]=gm_last_xfer_1, [15:0]=gm_last_xfer_0
    reg [DATA_W-1:0] r_pool_recip;      // 0x0E4: Q32 reciprocal for AvgPool window
    reg [DATA_W-1:0] r_rsz_scale_h_lo;  // 0x0E8
    reg [DATA_W-1:0] r_rsz_scale_h_hi;  // 0x0EC
    reg [DATA_W-1:0] r_rsz_scale_w_lo;  // 0x0F0
    reg [DATA_W-1:0] r_rsz_scale_w_hi;  // 0x0F4
    reg [DATA_W-1:0] r_rsz_tstep_h_lo;  // 0x0F8
    reg [DATA_W-1:0] r_rsz_tstep_h_hi;  // 0x0FC
    reg [DATA_W-1:0] r_rsz_tstep_w_lo;  // 0x168
    reg [DATA_W-1:0] r_rsz_tstep_w_hi;  // 0x16C
    reg [DATA_W-1:0] r_rsz_cstep_h_lo;  // 0x170
    reg [DATA_W-1:0] r_rsz_cstep_h_hi;  // 0x174
    reg [DATA_W-1:0] r_rsz_cstep_w_lo;  // 0x178
    reg [DATA_W-1:0] r_rsz_cstep_w_hi;  // 0x17C
    reg [DATA_W-1:0] r_super_in_xfer_0; // 0x1D4
    reg [DATA_W-1:0] r_super_in_xfer_1; // 0x1D8
    reg [DATA_W-1:0] r_super_in_row_w;  // 0x1DC
    reg [DATA_W-1:0] r_super_in_col_w;  // 0x1E0

    // ─── Read-Only Hardware Config ───
    wire [DATA_W-1:0] hw_version = {8'd0, VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH};

    // Compute log2 of DW_CHANNELS
    // DW_CHANNELS = ARRAY_SZ, so log2 depends on ARRAY_SZ
    function [3:0] clog2_val;
        input [7:0] v;
        integer i;
        begin
            clog2_val = 0;
            for (i = 0; i < 8; i = i + 1)
                if (v > (1 << i))
                    clog2_val = i[3:0] + 1;
        end
    endfunction

    wire [3:0] dw_ch_log2 = clog2_val(ARRAY_SZ[7:0]);
    wire [1:0] dma_bw_enc = (DMA_BUS_W_P == 128) ? 2'd2 :
                            (DMA_BUS_W_P == 64)  ? 2'd1 : 2'd0;
    wire [DATA_W-1:0] hw_config = {
        2'd0,                            // [31:30] reserved
        DMA_PROTO_P[0],                  // [29]    0=Wishbone-B4, 1=AXI4
        dma_bw_enc,                      // [28:27] 0=32b, 1=64b, 2=128b
        HAS_IPU[0],                      // [26]
        HAS_LUT[0],                      // [25]
        HAS_INT16[0],                    // [24]
        SPAD_KB_P[7:0],                  // [23:16] SPAD_SIZE_KB
        dw_ch_log2,                      // [15:12]
        4'd1,                            // [11:8] one 64-lane MAC row
        8'd64                            // [7:0] dense MAC lanes (legacy ARRAY_SIZE field)
    };

    // Serial and vendor (hardcoded for open-source)
    wire [DATA_W-1:0] hw_serial_lo = 32'h0000_0001;
    wire [DATA_W-1:0] hw_serial_hi = 32'h0000_0000;
    wire [DATA_W-1:0] hw_vendor_id = {16'h0001, 16'h4F4E}; // Product=0x0001, Vendor="ON"

    // ─── DMA Status (directly from hw inputs) ───
    wire [DATA_W-1:0] dma_status = {16'd0, 8'd0, 5'd0, hw_dma_busy, hw_dma_busy, hw_dma_busy};
    localparam [15:0] PARAM_HALF_WORDS = PARAM_DEPTH_P / 2;

    // ─── IRQ generation ───
    // Set on pulse, clear on W1C write. During autonomous CMDQ execution,
    // suppress intermediate per-layer IRQ_DONE pulses and raise IRQ_DONE +
    // IRQ_CMDQ_DONE together when the command stream finishes (or yields).
    wire irq_done_set  = (hw_done && !cmdq_busy) || cmdq_done_pulse;
    wire irq_error_set = hw_error;
    wire irq_dma_set   = hw_dma_done;
    wire irq_cmdq_set  = cmdq_done_pulse;

    // IRQ output = any enabled & pending
    assign irq_o = |(r_irq_status & r_irq_en);

    // ─── Control outputs ───
    // Self-clearing: read as 0, pulse for 1 cycle on write
    assign ctrl_start     = r_ctrl[0];
    assign ctrl_abort     = r_ctrl[1];
    assign ctrl_soft_rst  = r_ctrl[2];
    assign ctrl_auto_next = r_ctrl[3];
    assign cmdq_start     = r_cmdq_ctrl[0];
    assign cmdq_step_en   = r_cmdq_ctrl[1];
    assign cmdq_state_rst = r_cmdq_ctrl[2];
    assign reg_cmdq_addr  = r_cmdq_addr;
    assign ctrl_super_req          = (EFF_SUPER_BLOCK != 0) ? r_super_ctrl[0] : 1'b0;
    assign ctrl_super_has_add      = (EFF_SUPER_BLOCK != 0) ? r_super_ctrl[3] : 1'b0;
    assign ctrl_super_stream_param = (EFF_SUPER_BLOCK != 0) ? r_super_ctrl[4] : 1'b0;
    assign ctrl_super_slot         = (EFF_SUPER_BLOCK != 0)
                                   ? ((r_super_frozen && hw_super_slot_en)
                                      ? hw_super_slot
                                      : (r_super_frozen ? r_super_active_slot
                                                        : r_super_ctrl[2:1]))
                                   : 2'd0;
    assign ctrl_super_slot_valid   = (EFF_SUPER_BLOCK != 0)
                                   ? (r_super_ctrl[3] ? 1'b1 : (ctrl_super_slot < 2'd3))
                                   : 1'b0;
    assign reg_layer_count = r_layer_count[7:0];

    // ─── Register outputs (registered super-slot loader / direct normal mode) ───
    wire super_mux = ctrl_super_req && ctrl_super_slot_valid;
    wire [DATA_W-1:0] norm_desc [0:43];
    assign norm_desc[0]  = r_layer_mode;
    assign norm_desc[1]  = r_in_dim_hw;
    assign norm_desc[2]  = r_in_dim_c;
    assign norm_desc[3]  = r_out_dim_hw;
    assign norm_desc[4]  = r_out_dim_c;
    assign norm_desc[5]  = r_kernel_size;
    assign norm_desc[6]  = r_stride;
    assign norm_desc[7]  = r_padding;
    assign norm_desc[8]  = r_pool_cfg;
    assign norm_desc[9]  = r_resize_cfg;
    assign norm_desc[10] = r_deconv_cfg;
    assign norm_desc[11] = r_concat_cfg;
    assign norm_desc[12] = r_tile_cfg;
    assign norm_desc[13] = r_tile_count;
    assign norm_desc[14] = r_sram_base;
    assign norm_desc[15] = r_dma_in_addr;
    assign norm_desc[16] = r_dma_out_addr;
    assign norm_desc[17] = r_dma_wgt_addr;
    assign norm_desc[18] = r_dma_param_addr;
    assign norm_desc[19] = r_dma_in_stride;
    assign norm_desc[20] = r_dma_out_stride;
    assign norm_desc[21] = r_dma_ctrl;
    assign norm_desc[22] = r_dma_add_b_addr;
    assign norm_desc[23] = r_dma_add_param;
    assign norm_desc[24] = r_dma_in_size;
    assign norm_desc[25] = r_dma_wgt_size;
    assign norm_desc[26] = r_dma_out_size;
    assign norm_desc[27] = r_dma_tile_in_size;
    assign norm_desc[28] = r_dma_tile_out_size;
    assign norm_desc[29] = r_dma_store_mode;
    assign norm_desc[30] = r_dma_row_cfg;
    assign norm_desc[31] = r_dma_wgt_per_oc;
    assign norm_desc[32] = r_wgt_layout;
    assign norm_desc[33] = r_tile_in_hw;
    assign norm_desc[34] = r_next_param_addr;
    assign norm_desc[35] = r_next_param_cfg;
    assign norm_desc[36] = r_param_bank_ctrl;
    assign norm_desc[37] = r_post_ctrl;
    assign norm_desc[38] = r_post_param_count;
    assign norm_desc[39] = r_post_clamp;
    assign norm_desc[40] = r_post_act_cfg;
    assign norm_desc[41] = r_post_add_stride;
    assign norm_desc[42] = 32'd0;
    assign norm_desc[43] = 32'd0;

    // Pre-decode elastic SRAM pool partition split.
    localparam CSR_ACT_BANK_DEPTH = (((IFM_DEPTH_P % `POOL_BANK_DEPTH) == 0)
                                  && ((OFM_DEPTH_P % `POOL_BANK_DEPTH) == 0)
                                  && ((WGT_DEPTH_P % `POOL_BANK_DEPTH) == 0))
                                  ? `POOL_BANK_DEPTH
                                  : ((((IFM_DEPTH_P % 4096) == 0)
                                   && ((OFM_DEPTH_P % 4096) == 0)
                                   && ((WGT_DEPTH_P % 4096) == 0))
                                   ? 4096
                                   : ((IFM_DEPTH_P < OFM_DEPTH_P) ? IFM_DEPTH_P : OFM_DEPTH_P));
    localparam CSR_NUM_POOL_BANKS = (IFM_DEPTH_P + OFM_DEPTH_P + WGT_DEPTH_P) / CSR_ACT_BANK_DEPTH;
    localparam CSR_DEF_P0_BANKS   = IFM_DEPTH_P / CSR_ACT_BANK_DEPTH;
    localparam CSR_DEF_WGT_BANKS  = WGT_DEPTH_P / CSR_ACT_BANK_DEPTH;

    wire [15:0] comb_tile_h_eff = (HAS_HW_TILING != 0) ? norm_desc[12][15:0] : 16'd0;
    wire        comb_dw_stream_cfg = !super_mux
                                  && (norm_desc[0][3:0] == 4'd1)
                                  && (comb_tile_h_eff == 16'd0)
                                  && ({8'd0, norm_desc[5][7:0]} == norm_desc[1][31:16])
                                  && ({8'd0, norm_desc[5][15:8]} == norm_desc[1][15:0])
                                  && (norm_desc[3] == 32'h0001_0001)
                                  && ((norm_desc[24] >> 2) > IFM_DEPTH_P);
    wire        comb_pool_stream_cfg = !super_mux
                                    && (norm_desc[0][3:0] == 4'd3)
                                    && norm_desc[8][20]
                                    && (comb_tile_h_eff == 16'd0)
                                    && ((norm_desc[24] >> 2) > IFM_DEPTH_P);
    wire        comb_slice_stream_cfg = comb_dw_stream_cfg || comb_pool_stream_cfg;
    wire [31:0] super_slot0_dma_ctrl_w;
    wire [31:0] comb_dma_ctrl_eff  = super_mux ? super_slot0_dma_ctrl_w : norm_desc[21];
    wire [3:0]  comb_raw_ifm_banks = comb_dma_ctrl_eff[11:8];
    wire [3:0]  comb_raw_wgt_banks = comb_dma_ctrl_eff[15:12];
    wire [3:0]  comb_req_wgt_banks = (comb_slice_stream_cfg
                                      || (comb_raw_wgt_banks == 4'd0)
                                      || ({1'b0, comb_raw_wgt_banks} + 5'd2 > CSR_NUM_POOL_BANKS[4:0]))
                                   ? CSR_DEF_WGT_BANKS[3:0]
                                   : comb_raw_wgt_banks;
    wire [3:0]  comb_req_act_banks = CSR_NUM_POOL_BANKS[3:0] - comb_req_wgt_banks;
    wire [3:0]  comb_def_p0_clip   = (CSR_DEF_P0_BANKS[3:0] < comb_req_act_banks)
                                   ? CSR_DEF_P0_BANKS[3:0]
                                   : {1'b0, comb_req_act_banks[3:1]};
    wire [3:0]  comb_req_p0_banks  = (comb_slice_stream_cfg
                                      || (comb_raw_ifm_banks == 4'd0)
                                      || (comb_raw_ifm_banks >= comb_req_act_banks))
                                   ? comb_def_p0_clip
                                   : comb_raw_ifm_banks;
    wire        comb_req_keeps_sram = !super_mux
                                   && (norm_desc[21][2] || norm_desc[21][3])
                                   && (comb_tile_h_eff == 16'd0);

    reg [3:0]        r_req_p0_banks;
    reg [3:0]        r_req_wgt_banks;
    reg              r_req_keeps_sram;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_req_p0_banks   <= CSR_DEF_P0_BANKS[3:0];
            r_req_wgt_banks  <= CSR_DEF_WGT_BANKS[3:0];
            r_req_keeps_sram <= 1'b0;
        end else begin
            r_req_p0_banks   <= comb_req_p0_banks;
            r_req_wgt_banks  <= comb_req_wgt_banks;
            r_req_keeps_sram <= comb_req_keeps_sram;
        end
    end

    wire [DATA_W-1:0] eff_desc [0:43];
    wire              eff_int16;
    wire [3:0]        eff_op_mode;
    wire [DATA_W-1:0] eff_kernel_eff;
    wire [DATA_W-1:0] eff_kernel_vol;
    wire [DATA_W-1:0] eff_k_depth;
    wire [DATA_W-1:0] eff_in_total_words;
    wire [DATA_W-1:0] eff_tile_vol_00;
    wire [DATA_W-1:0] eff_tile_vol_01;
    wire [DATA_W-1:0] eff_tile_vol_10;
    wire [DATA_W-1:0] eff_tile_vol_11;

    genvar g_ed;
    generate
        if (EFF_SUPER_BLOCK != 0) begin : g_super_desc
`ifdef TARGET_FPGA_XILINX
            localparam SUPER_MEM_DEPTH = 64;
            (* ram_style = "block" *) reg [63:0] r_super_mem_01 [0:63];
            (* ram_style = "block" *) reg [63:0] r_super_mem_23 [0:63];
            reg [63:0] super_ld_q01;
            reg [63:0] super_ld_q23;
`elsif TARGET_FPGA_ALTERA
            localparam SUPER_MEM_DEPTH = 64;
            (* ramstyle = "MLAB, no_rw_check" *) reg [DATA_W-1:0] r_super_mem_b0 [0:63];
            (* ramstyle = "MLAB, no_rw_check" *) reg [DATA_W-1:0] r_super_mem_b1 [0:63];
            (* ramstyle = "MLAB, no_rw_check" *) reg [DATA_W-1:0] r_super_mem_b2 [0:63];
            (* ramstyle = "MLAB, no_rw_check" *) reg [DATA_W-1:0] r_super_mem_b3 [0:63];
`else
            localparam SUPER_MEM_DEPTH = 44;
            reg [DATA_W-1:0] r_super_mem_b0 [0:43];
            reg [DATA_W-1:0] r_super_mem_b1 [0:43];
            reg [DATA_W-1:0] r_super_mem_b2 [0:43];
            reg [DATA_W-1:0] r_super_mem_b3 [0:43];
`endif
            // synopsys translate_off
            integer sm_init_i;
            initial begin
`ifdef TARGET_FPGA_XILINX
                super_ld_q01 = 64'd0;
                super_ld_q23 = 64'd0;
                for (sm_init_i = 0; sm_init_i < SUPER_MEM_DEPTH; sm_init_i = sm_init_i + 1) begin
                    r_super_mem_01[sm_init_i] = 64'd0;
                    r_super_mem_23[sm_init_i] = 64'd0;
                end
`else
                for (sm_init_i = 0; sm_init_i < SUPER_MEM_DEPTH; sm_init_i = sm_init_i + 1) begin
                    r_super_mem_b0[sm_init_i] = 32'd0;
                    r_super_mem_b1[sm_init_i] = 32'd0;
                    r_super_mem_b2[sm_init_i] = 32'd0;
                    r_super_mem_b3[sm_init_i] = 32'd0;
                end
`endif
            end
            // synopsys translate_on
            reg [DATA_W-1:0] r_super_slot0_dma_ctrl;
            reg              r_eff_is_super;
            reg [1:0]        r_eff_super_slot;
            reg              r_super_dirty;
            reg              super_ld_active;
            reg [3:0]        super_ld_step;
            assign super_slot0_dma_ctrl_w = r_super_slot0_dma_ctrl;

            reg [DATA_W-1:0] r_eff_desc [0:43];
`ifdef TARGET_FPGA_XILINX
            (* max_fanout = 64 *) reg        r_eff_int16;
            (* max_fanout = 64 *) reg [3:0]  r_eff_op_mode;
`else
            reg              r_eff_int16;
            reg [3:0]        r_eff_op_mode;
`endif
            reg [DATA_W-1:0] r_eff_kernel_eff;
            reg [DATA_W-1:0] r_eff_kernel_vol;
            reg [DATA_W-1:0] r_eff_k_depth;
            reg [DATA_W-1:0] r_eff_in_total_words;
            reg [DATA_W-1:0] r_eff_tile_vol_00;
            reg [DATA_W-1:0] r_eff_tile_vol_01;
            reg [DATA_W-1:0] r_eff_tile_vol_10;
            reg [DATA_W-1:0] r_eff_tile_vol_11;

            wire [31:0] super_dw_k_depth = (r_eff_desc[2] << 3) + r_eff_desc[2];
            wire [31:0] super_kernel_eff = (r_eff_super_slot == 2'd1) ? {16'd3, 16'd3}
                                         : (r_eff_super_slot == 2'd3) ? 32'd0 : {16'd1, 16'd1};
            wire [31:0] super_kernel_vol = (r_eff_super_slot == 2'd1) ? {16'd0, 16'd9}
                                         : (r_eff_super_slot == 2'd3) ? 32'd0 : {16'd0, 16'd1};
            wire [31:0] super_k_depth    = (r_eff_super_slot == 2'd1) ? super_dw_k_depth
                                         : (r_eff_super_slot == 2'd3) ? 32'd0 : r_eff_desc[2];
            wire [31:0] super_in_total_words = r_eff_desc[24] >> 2;
            wire [31:0] sp_th_w  = {16'd0, r_eff_desc[12][15:0]};
            wire [31:0] sp_tw_w  = {16'd0, r_eff_desc[12][31:16]};
            wire [31:0] sp_lth_w = {16'd0, r_tile_tail_hw[15:0]};
            wire [31:0] sp_ltw_w = {16'd0, r_tile_tail_hw[31:16]};
            wire [31:0] super_tile_vol_00 = (r_eff_super_slot == 2'd3)
                                          ? {14'd0, r_ctrl_out_xfer_0[15:0], 2'b00}
                                          : (r_eff_super_slot == 2'd0)
                                          ? (r_tile_vol_00 + ((sp_th_w + sp_tw_w) << 1) + 32'd4)
                                          : r_tile_vol_00;
            wire [31:0] super_tile_vol_01 = (r_eff_super_slot == 2'd3)
                                          ? {14'd0, r_ctrl_out_xfer_0[31:16], 2'b00}
                                          : (r_eff_super_slot == 2'd0)
                                          ? (r_tile_vol_01 + ((sp_th_w + sp_ltw_w) << 1) + 32'd4)
                                          : r_tile_vol_01;
            wire [31:0] super_tile_vol_10 = (r_eff_super_slot == 2'd3)
                                          ? {14'd0, r_ctrl_out_xfer_1[15:0], 2'b00}
                                          : (r_eff_super_slot == 2'd0)
                                          ? (r_tile_vol_10 + ((sp_lth_w + sp_tw_w) << 1) + 32'd4)
                                          : r_tile_vol_10;
            wire [31:0] super_tile_vol_11 = (r_eff_super_slot == 2'd3)
                                          ? {14'd0, r_ctrl_out_xfer_1[31:16], 2'b00}
                                          : (r_eff_super_slot == 2'd0)
                                          ? (r_tile_vol_11 + ((sp_lth_w + sp_ltw_w) << 1) + 32'd4)
                                          : r_tile_vol_11;

            wire super_win_we = wr_fire
                             && (wr_addr[11:8] == 4'h4)
                             && !r_super_frozen
                             && (r_super_ctrl[3] || r_super_ctrl[9:8] < 2'd3)
                             && (wr_addr[7:2] < 6'd44);
`ifdef TARGET_FPGA_XILINX
            wire [5:0]  super_wr_raddr     = {r_super_ctrl[9:8], wr_addr[7:4]};
            wire [3:0]  super_ld_step_nxt  = (!super_ld_active || (r_eff_super_slot != ctrl_super_slot))
                                           ? 4'd0 : (super_ld_step + 4'd1);
            wire [5:0]  super_ld_raddr_nxt = {ctrl_super_slot, super_ld_step_nxt};

            always @(posedge clk) begin
                if (super_win_we) begin
                    if (wr_addr[3:2] == 2'd0) r_super_mem_01[super_wr_raddr][31: 0] <= wr_data;
                    if (wr_addr[3:2] == 2'd1) r_super_mem_01[super_wr_raddr][63:32] <= wr_data;
                    if (wr_addr[3:2] == 2'd2) r_super_mem_23[super_wr_raddr][31: 0] <= wr_data;
                    if (wr_addr[3:2] == 2'd3) r_super_mem_23[super_wr_raddr][63:32] <= wr_data;
                end
                super_ld_q01 <= r_super_mem_01[super_ld_raddr_nxt];
                super_ld_q23 <= r_super_mem_23[super_ld_raddr_nxt];
            end

            wire [DATA_W-1:0] super_ld_d0 = super_ld_q01[31: 0];
            wire [DATA_W-1:0] super_ld_d1 = super_ld_q01[63:32];
            wire [DATA_W-1:0] super_ld_d2 = super_ld_q23[31: 0];
            wire [DATA_W-1:0] super_ld_d3 = super_ld_q23[63:32];
`else
`ifdef TARGET_ASIC
            function [5:0] super_compact_addr;
                input [1:0] sl;
                input [3:0] st;
                reg [3:0] st_c;
                begin
                    st_c = (st < 4'd11) ? st : 4'd0;
                    super_compact_addr = {1'b0, sl, 3'd0} + {3'd0, sl, 1'b0} + {4'd0, sl} + {2'd0, st_c};
                end
            endfunction
            wire [5:0]  super_wr_raddr = super_compact_addr(r_super_ctrl[9:8], wr_addr[7:4]);
            wire [5:0]  super_ld_raddr = super_compact_addr(ctrl_super_slot, super_ld_step);
`else
            wire [5:0]  super_wr_raddr = {r_super_ctrl[9:8], wr_addr[7:4]};
            wire [5:0]  super_ld_raddr = {ctrl_super_slot, super_ld_step};
`endif

            always @(posedge clk) begin
                if (super_win_we) begin
                    case (wr_addr[3:2])
                        2'd0: r_super_mem_b0[super_wr_raddr] <= wr_data;
                        2'd1: r_super_mem_b1[super_wr_raddr] <= wr_data;
                        2'd2: r_super_mem_b2[super_wr_raddr] <= wr_data;
                        2'd3: r_super_mem_b3[super_wr_raddr] <= wr_data;
                    endcase
                end
            end

            wire [DATA_W-1:0] super_ld_d0 = r_super_mem_b0[super_ld_raddr];
            wire [DATA_W-1:0] super_ld_d1 = r_super_mem_b1[super_ld_raddr];
            wire [DATA_W-1:0] super_ld_d2 = r_super_mem_b2[super_ld_raddr];
            wire [DATA_W-1:0] super_ld_d3 = r_super_mem_b3[super_ld_raddr];
`endif

            wire super_slot_mismatch = !r_eff_is_super || (r_eff_super_slot != ctrl_super_slot);
            wire super_need_ld       = super_mux && (super_slot_mismatch || r_super_dirty);
            assign ctrl_super_busy   = super_mux && (super_slot_mismatch || r_super_dirty || super_ld_active);

            integer eff_k, eff_g;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    for (eff_k = 0; eff_k < 44; eff_k = eff_k + 1)
                        r_eff_desc[eff_k] <= 32'd0;
                    r_eff_int16            <= 1'b0;
                    r_eff_op_mode          <= 4'd0;
                    r_eff_kernel_eff       <= 32'd0;
                    r_eff_kernel_vol       <= 32'd0;
                    r_eff_k_depth          <= 32'd0;
                    r_eff_in_total_words   <= 32'd0;
                    r_eff_tile_vol_00      <= 32'd0;
                    r_eff_tile_vol_01      <= 32'd0;
                    r_eff_tile_vol_10      <= 32'd0;
                    r_eff_tile_vol_11      <= 32'd0;
                    r_super_slot0_dma_ctrl <= 32'd0;
                    r_eff_is_super         <= 1'b0;
                    r_eff_super_slot       <= 2'd0;
                    r_super_dirty          <= 1'b0;
                    super_ld_active        <= 1'b0;
                    super_ld_step          <= 4'd0;
                end else begin
                    if (super_win_we && (r_super_ctrl[9:8] == 2'd0) && (wr_addr[7:2] == 6'd21))
                        r_super_slot0_dma_ctrl <= wr_data;

                    if (!super_mux) begin
                        for (eff_k = 0; eff_k < 44; eff_k = eff_k + 1)
                            r_eff_desc[eff_k] <= norm_desc[eff_k];
                        r_eff_int16          <= norm_desc[37][7];
                        r_eff_op_mode        <= norm_desc[0][3:0];
                        r_eff_kernel_eff     <= r_kernel_eff;
                        r_eff_kernel_vol     <= r_kernel_vol;
                        r_eff_k_depth        <= r_k_depth;
                        r_eff_in_total_words <= r_in_total_words;
                        r_eff_tile_vol_00    <= r_tile_vol_00;
                        r_eff_tile_vol_01    <= r_tile_vol_01;
                        r_eff_tile_vol_10    <= r_tile_vol_10;
                        r_eff_tile_vol_11    <= r_tile_vol_11;
                        r_eff_is_super       <= 1'b0;
                        r_super_dirty        <= 1'b0;
                        super_ld_active      <= 1'b0;
                        super_ld_step        <= 4'd0;
                    end else if (super_win_we && (r_super_ctrl[9:8] == ctrl_super_slot)) begin
                        r_super_dirty   <= 1'b1;
                        super_ld_active <= 1'b0;
                        super_ld_step   <= 4'd0;
                    end else if (super_ld_active) begin
                        if (r_eff_super_slot != ctrl_super_slot) begin
                            r_eff_super_slot <= ctrl_super_slot;
                            r_eff_is_super   <= 1'b0;
                            super_ld_step    <= 4'd0;
                        end else if (super_ld_step < 4'd11) begin
                            for (eff_g = 0; eff_g < 11; eff_g = eff_g + 1) begin
                                if (super_ld_step == eff_g[3:0]) begin
                                    r_eff_desc[4*eff_g + 0] <= super_ld_d0;
                                    r_eff_desc[4*eff_g + 1] <= super_ld_d1;
                                    r_eff_desc[4*eff_g + 2] <= super_ld_d2;
                                    r_eff_desc[4*eff_g + 3] <= super_ld_d3;
                                end
                            end
                            super_ld_step <= super_ld_step + 4'd1;
                        end else begin
                            r_eff_int16          <= r_eff_desc[37][7];
                            r_eff_op_mode        <= r_eff_desc[0][3:0];
                            r_eff_kernel_eff     <= super_kernel_eff;
                            r_eff_kernel_vol     <= super_kernel_vol;
                            r_eff_k_depth        <= super_k_depth;
                            r_eff_in_total_words <= super_in_total_words;
                            r_eff_tile_vol_00    <= super_tile_vol_00;
                            r_eff_tile_vol_01    <= super_tile_vol_01;
                            r_eff_tile_vol_10    <= super_tile_vol_10;
                            r_eff_tile_vol_11    <= super_tile_vol_11;
                            r_eff_is_super       <= 1'b1;
                            r_super_dirty        <= 1'b0;
                            super_ld_active      <= 1'b0;
                            super_ld_step        <= 4'd0;
                        end
                    end else if (super_need_ld) begin
`ifdef TARGET_FPGA_XILINX
                        r_eff_super_slot <= ctrl_super_slot;
                        r_eff_is_super   <= 1'b0;
                        r_super_dirty    <= 1'b0;
                        super_ld_active  <= 1'b1;
                        super_ld_step    <= 4'd0;
`else
                        r_eff_desc[0]    <= super_ld_d0;
                        r_eff_desc[1]    <= super_ld_d1;
                        r_eff_desc[2]    <= super_ld_d2;
                        r_eff_desc[3]    <= super_ld_d3;
                        r_eff_super_slot <= ctrl_super_slot;
                        r_eff_is_super   <= 1'b0;
                        r_super_dirty    <= 1'b0;
                        super_ld_active  <= 1'b1;
                        super_ld_step    <= 4'd1;
`endif
                    end
                end
            end

            for (g_ed = 0; g_ed < 44; g_ed = g_ed + 1) begin : g_ed_out
                assign eff_desc[g_ed] = r_eff_desc[g_ed];
            end
            assign eff_int16          = r_eff_int16;
            assign eff_op_mode        = r_eff_op_mode;
            assign eff_kernel_eff     = r_eff_kernel_eff;
            assign eff_kernel_vol     = r_eff_kernel_vol;
            assign eff_k_depth        = r_eff_k_depth;
            assign eff_in_total_words = r_eff_in_total_words;
            assign eff_tile_vol_00    = r_eff_tile_vol_00;
            assign eff_tile_vol_01    = r_eff_tile_vol_01;
            assign eff_tile_vol_10    = r_eff_tile_vol_10;
            assign eff_tile_vol_11    = r_eff_tile_vol_11;
        end else begin : g_no_super_desc
            // Direct normal descriptor path: drops 2 BRAM36 super-block tables and
            // 44x32-bit duplicate shadow registers (~1,408 FFs + muxes).
            wire _unused_super_in = &{1'b0, hw_super_slot_en, hw_super_slot,
                                      r_super_ctrl, r_super_active_slot, r_super_frozen,
                                      r_super_in_xfer_0, r_super_in_xfer_1,
                                      r_super_in_row_w, r_super_in_col_w};
            assign super_slot0_dma_ctrl_w = 32'd0;
            assign ctrl_super_busy        = 1'b0;
            for (g_ed = 0; g_ed < 44; g_ed = g_ed + 1) begin : g_ed_direct
                assign eff_desc[g_ed] = norm_desc[g_ed];
            end
            assign eff_int16          = norm_desc[37][7];
            assign eff_op_mode        = norm_desc[0][3:0];
            assign eff_kernel_eff     = r_kernel_eff;
            assign eff_kernel_vol     = r_kernel_vol;
            assign eff_k_depth        = r_k_depth;
            assign eff_in_total_words = r_in_total_words;
            assign eff_tile_vol_00    = r_tile_vol_00;
            assign eff_tile_vol_01    = r_tile_vol_01;
            assign eff_tile_vol_10    = r_tile_vol_10;
            assign eff_tile_vol_11    = r_tile_vol_11;
        end
    endgenerate

    assign reg_req_p0_banks     = r_req_p0_banks;
    assign reg_req_wgt_banks    = r_req_wgt_banks;
    assign reg_req_keeps_sram   = r_req_keeps_sram;

    // ─── Hardware Max-Dimension Contract (zero ABI change, constant-0 upper bits) ───
    // Supported hardware envelopes (with >=2x-10x headroom over target CNNs):
    //   H, W <= 4095 (12b)  |  C <= 4095 (12b)  |  K <= 31 (5b), dil <= 15 (4b)
    //   stride, pad <= 15 (4b)  |  tile_h/w <= 1023 (10b), tile_cnt <= 255 (8b)
    //   k_depth <= 1M (20b)  |  hw_elems / tile_vol <= 4M (22b)
    // Unobserved upper FFs in r_* / r_eff_desc are pruned in FPGA/ASIC synthesis
    // while sim RW readback remains 100% intact.
    assign reg_layer_mode       = {8'd0, eff_desc[0][23:8], 4'd0, eff_op_mode};
    assign reg_in_dim_hw        = {4'd0, eff_desc[1][27:16], 4'd0, eff_desc[1][11:0]};
    assign reg_in_dim_c         = {20'd0, eff_desc[2][11:0]};
    assign reg_out_dim_hw       = {4'd0, eff_desc[3][27:16], 4'd0, eff_desc[3][11:0]};
    assign reg_out_dim_c        = {20'd0, eff_desc[4][11:0]};
    assign reg_kernel_size      = {4'd0, eff_desc[5][27:24], 4'd0, eff_desc[5][19:16],
                                   3'd0, eff_desc[5][12:8],  3'd0, eff_desc[5][4:0]};
    assign reg_stride           = {20'd0, eff_desc[6][11:8], 4'd0, eff_desc[6][3:0]};
    assign reg_padding          = {4'd0, eff_desc[7][27:24], 4'd0, eff_desc[7][19:16],
                                   4'd0, eff_desc[7][11:8],  4'd0, eff_desc[7][3:0]};
    assign reg_pool_cfg         = {11'd0, eff_desc[8][20:0]};
    assign reg_resize_cfg       = {8'd0, eff_desc[9][23:1],
                                   ((HAS_BILINEAR_RESIZE != 0) ? eff_desc[9][0] : 1'b0)};
    assign reg_deconv_cfg       = (HAS_DECONV != 0) ? {16'd0, eff_desc[10][15:0]} : 32'd0;
    assign reg_concat_cfg       = {4'd0, eff_desc[11][27:16], 4'd0, eff_desc[11][11:0]};
    assign reg_tile_cfg         = (HAS_HW_TILING != 0) ? {6'd0, eff_desc[12][25:16], 6'd0, eff_desc[12][9:0]} : 32'd0;
    assign reg_tile_count       = (HAS_HW_TILING != 0) ? {8'd0, eff_desc[13][23:16], 8'd0, eff_desc[13][7:0]} : 32'd0;
    assign reg_sram_base        = eff_desc[14];
    assign reg_dma_in_addr      = eff_desc[15];
    assign reg_dma_out_addr     = eff_desc[16];
    assign reg_dma_wgt_addr     = eff_desc[17];
    assign reg_dma_param_addr   = eff_desc[18];
    assign reg_dma_in_stride    = eff_desc[19];
    assign reg_dma_out_stride   = eff_desc[20];
    assign reg_dma_ctrl         = eff_desc[21];
    assign reg_dma_add_b_addr   = eff_desc[22];
    assign reg_dma_add_param_addr = eff_desc[23];
    assign reg_dma_in_size      = eff_desc[24];
    assign reg_dma_wgt_size     = eff_desc[25];
    assign reg_dma_out_size     = eff_desc[26];
    assign reg_dma_tile_in_size = (HAS_HW_TILING != 0) ? eff_desc[27] : 32'd0;
    assign reg_dma_tile_out_size = (HAS_HW_TILING != 0) ? eff_desc[28] : 32'd0;
    assign reg_dma_store_mode   = (HAS_HW_TILING != 0) ? {30'd0, eff_desc[29][1:0]} : 32'd0;
    assign reg_dma_row_cfg      = eff_desc[30];
    assign reg_dma_wgt_per_oc   = eff_desc[31];
    assign reg_wgt_layout       = 32'd1;
    assign reg_tile_in_hw       = (HAS_HW_TILING != 0) ? {6'd0, eff_desc[33][25:16], 6'd0, eff_desc[33][9:0]} : 32'd0;
    assign reg_next_param_addr  = eff_desc[34];
    assign reg_next_param_cfg   = eff_desc[35];
    assign reg_param_bank_ctrl  = eff_desc[36];
    assign reg_post_ctrl        = {24'd0, ((HAS_INT16 != 0) ? eff_int16 : 1'b0), eff_desc[37][6:0]};
    assign reg_post_param_addr  = eff_desc[18]; // dual-mapped
    assign reg_post_param_count = {20'd0, eff_desc[38][11:0]};
    assign reg_post_clamp       = {16'd0, eff_desc[39][15:0]};
    assign reg_post_act_cfg     = 32'd0;
    assign reg_post_add_param_addr = eff_desc[23]; // dual-mapped
    assign reg_post_add_input_addr = eff_desc[22]; // dual-mapped
    assign reg_post_add_stride  = 32'd0;
    assign reg_wgt_sram_base    = (EFF_SUPER_BLOCK != 0) ? {16'd0, eff_desc[42][15:0]} : 32'd0;
    assign reg_param_sram_base  = (EFF_SUPER_BLOCK != 0) ? {16'd0, eff_desc[43][15:0]} : 32'd0;

    assign reg_kernel_eff     = {10'd0, eff_kernel_eff[21:16], 10'd0, eff_kernel_eff[5:0]};
    assign reg_kernel_vol     = {eff_kernel_vol[31:16], 6'd0, eff_kernel_vol[9:0]};
    assign reg_k_depth        = {12'd0, eff_k_depth[19:0]};
    assign reg_in_hw_elems    = {10'd0, r_in_hw_elems[21:0]};
    assign reg_in_total_words = {10'd0, eff_in_total_words[21:0]};
    assign reg_tile_tail_hw   = (HAS_HW_TILING != 0) ? {6'd0, r_tile_tail_hw[25:16], 6'd0, r_tile_tail_hw[9:0]} : 32'd0;
    assign reg_tile_vol_00    = {10'd0, eff_tile_vol_00[21:0]};
    assign reg_tile_vol_01    = (HAS_HW_TILING != 0) ? {10'd0, eff_tile_vol_01[21:0]} : 32'd0;
    assign reg_tile_vol_10    = (HAS_HW_TILING != 0) ? {10'd0, eff_tile_vol_10[21:0]} : 32'd0;
    assign reg_tile_vol_11    = (HAS_HW_TILING != 0) ? {10'd0, eff_tile_vol_11[21:0]} : 32'd0;
    assign reg_ctrl_load_cfg     = (HAS_HW_TILING != 0) ? r_ctrl_load_cfg     : 32'd0;
    assign reg_ctrl_2d_xfer_0    = (HAS_HW_TILING != 0) ? r_ctrl_2d_xfer_0    : 32'd0;
    assign reg_ctrl_2d_xfer_1    = (HAS_HW_TILING != 0) ? r_ctrl_2d_xfer_1    : 32'd0;
    assign reg_ctrl_in_stride_b  = r_ctrl_in_stride_b;
    assign reg_ctrl_out_stride_b = r_ctrl_out_stride_b;
    assign reg_ctrl_in_first_y   = (HAS_HW_TILING != 0) ? r_ctrl_in_first_y   : 32'd0;
    assign reg_ctrl_in_step_y    = (HAS_HW_TILING != 0) ? r_ctrl_in_step_y    : 32'd0;
    assign reg_ctrl_in_first_x   = (HAS_HW_TILING != 0) ? r_ctrl_in_first_x   : 32'd0;
    assign reg_ctrl_in_step_x    = (HAS_HW_TILING != 0) ? r_ctrl_in_step_x    : 32'd0;
    assign reg_ctrl_out_step_y   = (HAS_HW_TILING != 0) ? r_ctrl_out_step_y   : 32'd0;
    assign reg_ctrl_out_step_x   = (HAS_HW_TILING != 0) ? r_ctrl_out_step_x   : 32'd0;
    assign reg_ctrl_out_row_w    = (HAS_HW_TILING != 0) ? r_ctrl_out_row_w    : 32'd0;
    assign reg_ctrl_out_xfer_0   = (HAS_HW_TILING != 0) ? r_ctrl_out_xfer_0   : 32'd0;
    assign reg_ctrl_out_xfer_1   = (HAS_HW_TILING != 0) ? r_ctrl_out_xfer_1   : 32'd0;
    assign reg_ctrl_last_wgt_w   = 32'd0;
    assign reg_ctrl_gm_xfer      = 32'd0;
    assign reg_pool_recip        = r_pool_recip;
    assign reg_rsz_scale_h_lo    = r_rsz_scale_h_lo;
    assign reg_rsz_scale_h_hi    = r_rsz_scale_h_hi;
    assign reg_rsz_scale_w_lo    = r_rsz_scale_w_lo;
    assign reg_rsz_scale_w_hi    = r_rsz_scale_w_hi;
    assign reg_rsz_tstep_h_lo    = (HAS_HW_TILING != 0) ? r_rsz_tstep_h_lo    : 32'd0;
    assign reg_rsz_tstep_h_hi    = (HAS_HW_TILING != 0) ? r_rsz_tstep_h_hi    : 32'd0;
    assign reg_rsz_tstep_w_lo    = (HAS_HW_TILING != 0) ? r_rsz_tstep_w_lo    : 32'd0;
    assign reg_rsz_tstep_w_hi    = (HAS_HW_TILING != 0) ? r_rsz_tstep_w_hi    : 32'd0;
    assign reg_rsz_cstep_h_lo    = (HAS_HW_TILING != 0) ? r_rsz_cstep_h_lo    : 32'd0;
    assign reg_rsz_cstep_h_hi    = (HAS_HW_TILING != 0) ? r_rsz_cstep_h_hi    : 32'd0;
    assign reg_rsz_cstep_w_lo    = (HAS_HW_TILING != 0) ? r_rsz_cstep_w_lo    : 32'd0;
    assign reg_rsz_cstep_w_hi    = (HAS_HW_TILING != 0) ? r_rsz_cstep_w_hi    : 32'd0;
    assign reg_super_in_xfer_0   = (EFF_SUPER_BLOCK != 0) ? r_super_in_xfer_0 : 32'd0;
    assign reg_super_in_xfer_1   = (EFF_SUPER_BLOCK != 0) ? r_super_in_xfer_1 : 32'd0;
    assign reg_super_in_row_w    = (EFF_SUPER_BLOCK != 0) ? r_super_in_row_w  : 32'd0;
    assign reg_super_in_col_w    = (EFF_SUPER_BLOCK != 0) ? r_super_in_col_w  : 32'd0;

    // ─── Status register (assembled from hw inputs) ───
    wire [DATA_W-1:0] status_reg = {16'd0, hw_curr_layer, 3'd0, cmdq_busy,
                                     (hw_done && !cmdq_busy) || cmdq_done,
                                     hw_error || cmdq_error,
                                     hw_dma_busy,
                                     hw_busy || cmdq_busy};
    wire [DATA_W-1:0] cmdq_status_reg = {cmdq_steps_done, 13'd0,
                                          cmdq_error, cmdq_done, cmdq_busy};

    // ─── Main register write/read logic ───
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_ack_o     <= 1'b0;
            wb_dat_o     <= 32'd0;
            r_ctrl       <= 32'd0;
            r_layer_count<= 32'd0;
            r_irq_en     <= 32'd0;
            r_irq_status <= 32'd0;
            r_layer_mode <= 32'd0;
            r_in_dim_hw  <= 32'd0;
            r_in_dim_c   <= 32'd0;
            r_out_dim_hw <= 32'd0;
            r_out_dim_c  <= 32'd0;
            r_kernel_size<= 32'd0;
            r_stride     <= 32'd0;
            r_padding    <= 32'd0;
            r_pool_cfg   <= 32'd0;
            r_resize_cfg <= 32'd0;
            r_deconv_cfg <= 32'd0;
            r_concat_cfg <= 32'd0;
            r_tile_cfg   <= 32'd0;
            r_tile_count <= 32'd0;
            r_sram_base  <= 32'd0;
            r_dma_in_addr   <= 32'd0;
            r_dma_out_addr  <= 32'd0;
            r_dma_wgt_addr  <= 32'd0;
            r_dma_param_addr<= 32'd0;
            r_dma_in_stride <= 32'd0;
            r_dma_out_stride<= 32'd0;
            r_dma_ctrl      <= 32'd0;
            r_dma_add_b_addr<= 32'd0;
            r_dma_add_param <= 32'd0;
            r_dma_in_size   <= 32'd0;
            r_dma_wgt_size  <= 32'd0;
            r_dma_out_size  <= 32'd0;
            r_dma_tile_in_size <= 32'd0;
            r_dma_tile_out_size<= 32'd0;
            r_dma_store_mode   <= 32'd0;
            r_dma_row_cfg      <= 32'd0;
            r_dma_wgt_per_oc   <= 32'd0;
            r_wgt_layout       <= 32'd0;
            r_next_param_addr  <= 32'd0;
            r_next_param_cfg   <= 32'd0;
            r_param_bank_ctrl  <= 32'd0;
            r_super_ctrl       <= 32'd0;
            r_super_active_slot<= 2'd0;
            r_super_frozen     <= 1'b0;
            r_tile_in_hw       <= 32'd0;
            r_post_ctrl     <= 32'd0;
            r_post_param_count <= 32'd0;
            r_post_clamp    <= 32'd0;
            r_post_act_cfg  <= 32'd0;
            r_post_add_stride <= 32'd0;
            r_kernel_eff       <= 32'd0;
            r_kernel_vol       <= 32'd0;
            r_k_depth          <= 32'd0;
            r_in_hw_elems      <= 32'd0;
            r_in_total_words   <= 32'd0;
            r_tile_tail_hw     <= 32'd0;
            r_tile_vol_00      <= 32'd0;
            r_tile_vol_01      <= 32'd0;
            r_tile_vol_10      <= 32'd0;
            r_tile_vol_11      <= 32'd0;
            r_ctrl_load_cfg    <= 32'd0;
            r_ctrl_2d_xfer_0   <= 32'd0;
            r_ctrl_2d_xfer_1   <= 32'd0;
            r_ctrl_in_stride_b <= 32'd0;
            r_ctrl_out_stride_b<= 32'd0;
            r_ctrl_in_first_y  <= 32'd0;
            r_ctrl_in_step_y   <= 32'd0;
            r_ctrl_in_first_x  <= 32'd0;
            r_ctrl_in_step_x   <= 32'd0;
            r_ctrl_out_step_y  <= 32'd0;
            r_ctrl_out_step_x  <= 32'd0;
            r_ctrl_out_row_w   <= 32'd0;
            r_ctrl_out_xfer_0  <= 32'd0;
            r_ctrl_out_xfer_1  <= 32'd0;
            r_ctrl_last_wgt_w  <= 32'd0;
            r_ctrl_gm_xfer     <= 32'd0;
            r_pool_recip       <= 32'd0;
            r_rsz_scale_h_lo   <= 32'd0;
            r_rsz_scale_h_hi   <= 32'd0;
            r_rsz_scale_w_lo   <= 32'd0;
            r_rsz_scale_w_hi   <= 32'd0;
            r_rsz_tstep_h_lo   <= 32'd0;
            r_rsz_tstep_h_hi   <= 32'd0;
            r_rsz_tstep_w_lo   <= 32'd0;
            r_rsz_tstep_w_hi   <= 32'd0;
            r_rsz_cstep_h_lo   <= 32'd0;
            r_rsz_cstep_h_hi   <= 32'd0;
            r_rsz_cstep_w_lo   <= 32'd0;
            r_rsz_cstep_w_hi   <= 32'd0;
            r_super_in_xfer_0  <= 32'd0;
            r_super_in_xfer_1  <= 32'd0;
            r_super_in_row_w   <= 32'd0;
            r_super_in_col_w   <= 32'd0;
            r_cmdq_addr        <= 32'd0;
            r_cmdq_ctrl        <= 32'd0;
            wb_wr_pend         <= 1'b0;
            wb_wr_addr_r       <= {ADDR_W{1'b0}};
            wb_wr_data_r       <= {DATA_W{1'b0}};
        end else begin
            // ─── Self-clearing control bits (pulse for 1 cycle) ───
            r_ctrl[0]      <= 1'b0;  // START auto-clear
            r_ctrl[1]      <= 1'b0;  // ABORT auto-clear
            r_ctrl[2]      <= 1'b0;  // SOFT_RST auto-clear
            r_cmdq_ctrl[0] <= 1'b0;  // CMDQ_START auto-clear
            r_cmdq_ctrl[2] <= 1'b0;  // CMDQ_STATE_RST auto-clear
            if (cmdq_addr_upd_en)
                r_cmdq_addr <= cmdq_addr_upd;
            // DONE/ERROR/SOFT_RST releases a completed transaction. A newly
            // accepted START has higher priority if both occur on one edge.
            if (hw_done || hw_error || ctrl_soft_rst)
                r_super_frozen <= 1'b0;
            if (super_start_accept) begin
                r_super_active_slot <= r_super_ctrl[2:1];
                r_super_frozen <= 1'b1;
            end

            // ─── IRQ status set from hardware pulses ───
            if (irq_done_set)  r_irq_status[0] <= 1'b1;
            if (irq_error_set) r_irq_status[1] <= 1'b1;
            if (irq_dma_set)   r_irq_status[2] <= 1'b1;
            if (irq_cmdq_set)  r_irq_status[3] <= 1'b1;

            // ─── CSR Write Path (1-cycle internal CMDQ OR Wishbone slave) ───
            if (wr_fire) begin
                    casez (wr_addr)
                        // Group 0: Control & Status
                        12'h000: r_ctrl    <= wr_data;  // bits [0:2] self-clear next cycle
                        12'h008: r_irq_en  <= wr_data;
                        12'h030: r_layer_count <= wr_data;
                        12'h00C: r_irq_status <= r_irq_status & ~wr_data; // W1C

                        // Group 1: Layer Parameters
                        12'h040: r_layer_mode <= wr_data;
                        12'h044: r_in_dim_hw  <= wr_data;
                        12'h048: begin
                            r_in_dim_c   <= wr_data;
                            `ifdef NPU_SIM_DEBUG
                            $display("[CSR_IN_C] write 0x%08x", wr_data);
                            `endif
                        end
                        12'h04C: r_out_dim_hw <= wr_data;
                        12'h050: r_out_dim_c  <= wr_data;
                        12'h054: r_kernel_size<= wr_data;
                        12'h058: r_stride     <= wr_data;
                        12'h05C: r_padding    <= wr_data;
                        12'h060: r_pool_cfg   <= wr_data;
                        12'h064: r_resize_cfg <= wr_data;
                        12'h068: r_deconv_cfg <= wr_data;
                        12'h06C: r_concat_cfg <= wr_data;
                        12'h070: r_tile_cfg   <= wr_data;
                        12'h074: r_tile_count <= wr_data;
                        12'h078: r_sram_base  <= wr_data;
                        12'h07C: r_kernel_eff       <= wr_data;
                        12'h080: r_kernel_vol       <= wr_data;
                        12'h084: r_k_depth          <= wr_data;
                        12'h088: r_in_hw_elems      <= wr_data;
                        12'h08C: r_in_total_words   <= wr_data;
                        12'h090: r_tile_tail_hw     <= wr_data;
                        12'h094: r_tile_vol_00      <= wr_data;
                        12'h098: r_tile_vol_01      <= wr_data;
                        12'h09C: r_tile_vol_10      <= wr_data;
                        12'h0A0: r_tile_vol_11      <= wr_data;
                        12'h0A4: r_ctrl_load_cfg    <= wr_data;
                        12'h0A8: r_ctrl_2d_xfer_0   <= wr_data;
                        12'h0AC: r_ctrl_2d_xfer_1   <= wr_data;
                        12'h0B0: r_ctrl_in_stride_b <= wr_data;
                        12'h0B4: r_ctrl_out_stride_b<= wr_data;
                        12'h0B8: r_ctrl_in_first_y  <= wr_data;
                        12'h0BC: r_ctrl_in_step_y   <= wr_data;
                        12'h0C0: r_ctrl_in_first_x  <= wr_data;
                        12'h0C4: r_ctrl_in_step_x   <= wr_data;
                        12'h0C8: r_ctrl_out_step_y  <= wr_data;
                        12'h0CC: r_ctrl_out_step_x  <= wr_data;
                        12'h0D0: r_ctrl_out_row_w   <= wr_data;
                        12'h0D4: r_ctrl_out_xfer_0  <= wr_data;
                        12'h0D8: r_ctrl_out_xfer_1  <= wr_data;
                        12'h0DC: r_ctrl_last_wgt_w  <= wr_data;
                        12'h0E0: r_ctrl_gm_xfer     <= wr_data;
                        12'h0E4: r_pool_recip       <= wr_data;
                        12'h0E8: r_rsz_scale_h_lo   <= wr_data;
                        12'h0EC: r_rsz_scale_h_hi   <= wr_data;
                        12'h0F0: r_rsz_scale_w_lo   <= wr_data;
                        12'h0F4: r_rsz_scale_w_hi   <= wr_data;
                        12'h0F8: r_rsz_tstep_h_lo   <= wr_data;
                        12'h0FC: r_rsz_tstep_h_hi   <= wr_data;

                        // Group 2: DMA Configuration
                        12'h100: r_dma_in_addr   <= wr_data;
                        12'h104: r_dma_out_addr  <= wr_data;
                        12'h108: r_dma_wgt_addr  <= wr_data;
                        12'h10C: r_dma_param_addr<= wr_data; // dual-map w/ 0x184
                        12'h110: begin
                            r_dma_in_stride <= wr_data;
                            `ifdef NPU_SIM_DEBUG
                            $display("[CSR_IN_STRIDE] write 0x%08x", wr_data);
                            `endif
                        end
                        12'h114: r_dma_out_stride<= wr_data;
                        12'h118: r_dma_ctrl      <= wr_data;
                        12'h120: r_dma_add_b_addr<= wr_data; // dual-map w/ 0x198
                        12'h124: r_dma_add_param <= wr_data; // dual-map w/ 0x194
                        12'h128: r_dma_in_size   <= wr_data;
                        12'h12C: r_dma_wgt_size  <= wr_data;
                        12'h130: r_dma_out_size  <= wr_data;
                        12'h134: r_dma_tile_in_size <= wr_data;
                        12'h138: r_dma_tile_out_size<= wr_data;
                        12'h140: r_dma_store_mode   <= wr_data;
                        12'h144: r_dma_row_cfg      <= wr_data;
                        12'h148: r_dma_wgt_per_oc   <= wr_data;
                        12'h14C: r_wgt_layout       <= wr_data;
                        12'h150: r_next_param_addr  <= wr_data;
                        12'h154: r_next_param_cfg   <= wr_data;
                        12'h158: r_param_bank_ctrl  <= wr_data;
                        12'h160: if (!r_super_frozen) r_super_ctrl <= wr_data;
                        12'h13C: r_tile_in_hw       <= wr_data;
                        12'h168: r_rsz_tstep_w_lo   <= wr_data;
                        12'h16C: r_rsz_tstep_w_hi   <= wr_data;
                        12'h170: r_rsz_cstep_h_lo   <= wr_data;
                        12'h174: r_rsz_cstep_h_hi   <= wr_data;
                        12'h178: r_rsz_cstep_w_lo   <= wr_data;
                        12'h17C: r_rsz_cstep_w_hi   <= wr_data;
                        12'h1D4: r_super_in_xfer_0  <= wr_data;
                        12'h1D8: r_super_in_xfer_1  <= wr_data;
                        12'h1DC: r_super_in_row_w   <= wr_data;
                        12'h1E0: r_super_in_col_w   <= wr_data;
                        12'h1E4: if (!cmdq_csr_we) r_cmdq_addr <= wr_data;
                        12'h1E8: if (!cmdq_csr_we) r_cmdq_ctrl <= wr_data;

                        // Group 3: Post-Processing Configuration
                        12'h180: r_post_ctrl        <= wr_data;
                        12'h184: r_dma_param_addr   <= wr_data; // dual-map
                        12'h188: r_post_param_count <= wr_data;
                        12'h18C: r_post_clamp       <= wr_data;
                        12'h190: r_post_act_cfg     <= wr_data;
                        12'h194: r_dma_add_param    <= wr_data; // dual-map
                        12'h198: r_dma_add_b_addr   <= wr_data; // dual-map
                        12'h19C: r_post_add_stride  <= wr_data;

                        // Super descriptor window (0x400..0x4AF) is written by dedicated
                        // r_super_mem_b0..b3 distributed RAM block above.
                        12'b0100_????_????: ;

                        default: ; // ignore writes to RO/reserved
                    endcase
            end

            // ─── Wishbone write capture & bus ACK / READ handling ───
            if (wb_wr_cap) begin
                wb_wr_pend   <= 1'b1;
                wb_wr_addr_r <= addr;
                wb_wr_data_r <= wb_dat_i;
            end else if (wb_wr_commit) begin
                wb_wr_pend   <= 1'b0;
            end

            if (wb_rd_ready) begin
                wb_ack_o <= 1'b1;

                begin
                    // ════════════ READ ════════════
                    casez (addr)
                        // Group 0: Control & Status
                        12'h000: wb_dat_o <= {28'd0, r_ctrl[3], 3'd0}; // START/ABORT/RST read as 0
                        12'h004: wb_dat_o <= status_reg;
                        12'h008: wb_dat_o <= r_irq_en;
                        12'h00C: wb_dat_o <= r_irq_status;
                        12'h010: wb_dat_o <= {28'd0, hw_error_code};
                        12'h014: wb_dat_o <= hw_version;
                        12'h018: wb_dat_o <= hw_config;
                        12'h01C: wb_dat_o <= hw_perf_cnt;
                        12'h020: wb_dat_o <= hw_mac_cnt;
                        12'h024: wb_dat_o <= hw_serial_lo;
                        12'h028: wb_dat_o <= hw_serial_hi;
                        12'h02C: wb_dat_o <= hw_vendor_id;
                        12'h034: wb_dat_o <= hw_perf_dma_cnt;
                        12'h038: wb_dat_o <= hw_perf_compute_cnt;
                        12'h03C: wb_dat_o <= hw_perf_overlap_cnt;
                        // 0x1A0-0x1D0: compute FSM cycle histogram (gated by HAS_PERF_HIST).
                        12'h1A0: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_mac_cnt     : 32'd0;
                        12'h1A4: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_wait_cnt    : 32'd0;
                        12'h1A8: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_wb_cnt      : 32'd0;
                        12'h1AC: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_pool_cnt    : 32'd0;
                        12'h1B0: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_add_cnt     : 32'd0;
                        12'h1B4: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_rsz_cnt     : 32'd0;
                        12'h1B8: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_cfg_cnt     : 32'd0;
                        12'h1BC: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_st_oth_cnt     : 32'd0;
                        12'h1C0: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_wait_act_cnt   : 32'd0;
                        12'h1C4: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_wait_wgt_cnt   : 32'd0;
                        12'h1C8: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_wait_db_cnt    : 32'd0;
                        12'h1CC: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_mac_idle_cnt   : 32'd0;
                        12'h1D0: wb_dat_o <= (HAS_PERF_HIST != 0) ? hw_perf_wait_store_cnt : 32'd0;

                        // Status & live-pointer registers (always readable)
                        12'h11C: wb_dat_o <= dma_status;
                        12'h15C: wb_dat_o <= {PARAM_HALF_WORDS, 15'd0,
                                              hw_next_param_ready};
                        // bit0=implemented capability (0 for this isolated
                        // foundation), bit1=frozen, [3:2]=active slot.
                        12'h164: wb_dat_o <= {28'd0, ctrl_super_slot,
                                              ((EFF_SUPER_BLOCK != 0) ? r_super_frozen : 1'b0), 1'b0};
                        12'h1E4: wb_dat_o <= r_cmdq_addr;    // live CMDQ cursor read by firmware
                        12'h1EC: wb_dat_o <= cmdq_status_reg;

`ifndef TARGET_FPGA_XILINX
                        // Write-only in FPGA builds to trim unused config readback mux;
                        // retained in sim for CSR RW / soft_rst retention unit tests.
                        12'h030: wb_dat_o <= r_layer_count;
                        12'h108: wb_dat_o <= r_dma_wgt_addr; // retained for soft_rst retention check
                        // Group 1: Layer Parameters
                        12'h040: wb_dat_o <= r_layer_mode;
                        12'h044: wb_dat_o <= r_in_dim_hw;
                        12'h048: wb_dat_o <= r_in_dim_c;
                        12'h04C: wb_dat_o <= r_out_dim_hw;
                        12'h050: wb_dat_o <= r_out_dim_c;
                        12'h054: wb_dat_o <= r_kernel_size;
                        12'h058: wb_dat_o <= r_stride;
                        12'h05C: wb_dat_o <= r_padding;
                        12'h060: wb_dat_o <= r_pool_cfg;
                        12'h064: wb_dat_o <= r_resize_cfg;
                        12'h068: wb_dat_o <= r_deconv_cfg;
                        12'h06C: wb_dat_o <= r_concat_cfg;
                        12'h070: wb_dat_o <= r_tile_cfg;
                        12'h074: wb_dat_o <= r_tile_count;
                        12'h078: wb_dat_o <= r_sram_base;

                        // Group 2: DMA Configuration
                        12'h100: wb_dat_o <= r_dma_in_addr;
                        12'h104: wb_dat_o <= r_dma_out_addr;
                        12'h10C: wb_dat_o <= r_dma_param_addr;
                        12'h110: wb_dat_o <= r_dma_in_stride;
                        12'h114: wb_dat_o <= r_dma_out_stride;
                        12'h118: wb_dat_o <= r_dma_ctrl;
                        12'h120: wb_dat_o <= r_dma_add_b_addr;
                        12'h124: wb_dat_o <= r_dma_add_param;
                        12'h128: wb_dat_o <= r_dma_in_size;
                        12'h12C: wb_dat_o <= r_dma_wgt_size;
                        12'h130: wb_dat_o <= r_dma_out_size;
                        12'h1E8: wb_dat_o <= {30'd0, r_cmdq_ctrl[1], 1'b0};

                        // Group 3: Post-Processing Configuration
                        12'h180: wb_dat_o <= r_post_ctrl;
                        12'h184: wb_dat_o <= r_dma_param_addr; // dual-map
                        12'h188: wb_dat_o <= r_post_param_count;
                        12'h18C: wb_dat_o <= r_post_clamp;
                        12'h190: wb_dat_o <= r_post_act_cfg;
                        12'h194: wb_dat_o <= r_dma_add_param;  // dual-map
                        12'h198: wb_dat_o <= r_dma_add_b_addr; // dual-map
                        12'h19C: wb_dat_o <= r_post_add_stride;
`endif

                        default: wb_dat_o <= 32'd0;
                    endcase
                end
            end else if (wb_wr_commit) begin
                wb_ack_o <= 1'b1;
            end else begin
                wb_ack_o <= 1'b0;
            end
        end
    end

endmodule
