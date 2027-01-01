// Open-NPU RTL — Compute Micro-Sequencer
// SPDX-License-Identifier: Apache-2.0
//
// Orchestrates the 64-lane MAC row (Conv2D/FC), DW engine, and vector operators:
//   1. Reads grouped K-major weights from Weight SRAM
//   2. Reads activations from Act SRAM and feeds the MAC row
//   3. Accumulates one partial sum per active row lane
//   4. Reads per-channel params from Param SRAM, feeds PPU
//   5. Packs PPU INT8 outputs, writes back to Act SRAM
//   6. Loops over OC groups and spatial tiles
//
// Tiling loops (outer → inner):
//   default:     tile_y → tile_x → oc_group
//   group-major: oc_group → tile_y → tile_x
//
// Key simplification for V2 first-pass:
//   - k_depth > ARRAY_SIZE supported via multi-pass partial sum accumulation
//   - Spatial output count is handled by repeated compute passes
//   - Weights reused across a 16-pixel block; activation vectors are packed
//     from the 256-bit compute SRAM beat (up to 32 INT8 / 16 INT16 lanes)
//     and up to ARRAY_SIZE vectors may be in flight (array latency = ROWS).
//
// Op types: 0=Conv2D, 1=DWConv, 2=FC, 3=Pooling, 4=Add, 5=Resize, 6=Deconv, 7=Concat

`include "npu_defines.vh"

`ifdef NPU_COMPUTE_BLACKBOX
(* blackbox *)
`endif
module npu_compute #(
    parameter ARRAY_SIZE   = `ARRAY_SIZE,
    parameter ACT_ADDR_W   = 13,  // $clog2(SPAD_KB*64) for SPAD_KB=128 → $clog2(8192)=13
    parameter WGT_ADDR_W   = $clog2(`WGT_DEPTH_W),
    parameter PARAM_ADDR_W = 11,  // $clog2(SPAD_KB*16) for SPAD_KB=128 → $clog2(2048)=11
    parameter DATA_W       = `DATA_WIDTH,
    parameter ACC_W        = `ACC_WIDTH,
    parameter ZP_W         = `PARAM_ZP_BITS,
    parameter HAS_INT16    = `HAS_INT16
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         stall,

    // ─── Controller handshake ───
    input  wire                         start,
    output wire                         done,
    output wire                         tile_done,  // 1-cycle pulse at non-final tile boundary
    output reg                          oc_group_done, // 1-cycle pulse: oc_group finished, request weight reload
    output wire [15:0]                  oc_group_out,   // Current oc_group index (for controller weight reload)
    output wire [15:0]                  wgt_k_start,    // First K index requested for a sliced group
    input  wire                         wgt_reload_done, // Controller loaded next oc_group's weights
    input  wire [31:0]                  cfg_wgt_per_oc,  // Per-oc weight words (0=all weights fit, skip reload)
    input  wire                         cfg_wgt_layout,  // 0=legacy OC-major, 1=K-major (64-lane row)
    input  wire                         cfg_group_major, // Reuse one resident OC group across all spatial tiles
    input  wire                         cfg_ks_pp_en,    // Half-buffer K-slice ping-pong active
    input  wire                         db_prefetch_done,  // DB_EN: prefetch complete, safe to start next tile
    // Controller-owned tile mode.  Coordinates are tile indices; actual
    // dimensions are already clipped at the output boundary.  One START
    // executes exactly this tile and produces DONE without tile_done.
    input  wire                         cfg_single_tile_en,
    input  wire [15:0]                  cfg_external_tile_y,
    input  wire [15:0]                  cfg_external_tile_x,
    input  wire [15:0]                  cfg_external_out_y,
    input  wire [15:0]                  cfg_external_out_x,
    input  wire [15:0]                  cfg_external_tile_h_actual,
    input  wire [15:0]                  cfg_external_tile_w_actual,
    input  wire                         cfg_external_origin_en,
    input  wire signed [16:0]           cfg_external_origin_h,
    input  wire signed [16:0]           cfg_external_origin_w,
    input  wire [15:0]                  cfg_external_tile_in_w,
    input  wire                         cfg_halo_expand_en,
    // Per-tile store support: actual (clipped) tile output dimensions
    output wire [15:0]                  tile_out_h_actual, // Current tile's actual output height (clipped at border)
    output wire [15:0]                  tile_out_w_actual, // Current tile's actual output width (clipped at border)
    output wire [6:0]                   dbg_state,         // Live FSM state for the cycle histogram

    // ─── Layer configuration (from CSR) ───
    input  wire [7:0]                   cfg_op_type,
    input  wire                         cfg_int16,      // 1=INT16 mode, 0=INT8 mode
    input  wire [15:0]                  cfg_in_c,
    input  wire [15:0]                  cfg_out_h,
    input  wire [15:0]                  cfg_out_w,
    input  wire [15:0]                  cfg_out_c,
    input  wire [7:0]                   cfg_kernel_h,
    input  wire [7:0]                   cfg_kernel_w,
    input  wire [7:0]                   cfg_dilation_h,
    input  wire [7:0]                   cfg_dilation_w,
    input  wire [7:0]                   cfg_stride_h,
    input  wire [7:0]                   cfg_stride_w,
    input  wire [7:0]                   cfg_pad_top,
    input  wire [7:0]                   cfg_pad_left,
    input  wire [15:0]                  cfg_tile_h,
    input  wire [15:0]                  cfg_tile_w,
    input  wire [15:0]                  cfg_tile_num_h,
    input  wire [15:0]                  cfg_tile_num_w,
    input  wire [15:0]                  cfg_in_w,
    input  wire [15:0]                  cfg_in_h,
    input  wire signed [15:0]           cfg_in_zp,      // Input zero-point for padding
    input  wire [ACT_ADDR_W-1:0]        cfg_act_base,   // Input activation base (word addr)
    input  wire [ACT_ADDR_W-1:0]        cfg_out_base,   // CSR output offset inside the OFM bank
    input  wire [ACT_ADDR_W-1:0]        cfg_ofm_base,   // OFM write base, including the DB half
    input  wire [WGT_ADDR_W-1:0]        cfg_wgt_base,   // descriptor-local weight SRAM word base
    input  wire [31:0]                  cfg_wgt_depth,  // Dynamic weight partition depth (words; 0 = WGT_DEPTH_W)
    input  wire [PARAM_ADDR_W-1:0]      cfg_param_base, // selected parameter ping/pong bank
    input  wire [31:0]                  cfg_pool_cfg,   // Pooling config register
    input  wire [31:0]                  cfg_resize_cfg, // Resize config register
    input  wire [31:0]                  cfg_concat_cfg, // Concat config: [15:0]=OFFSET, [31:16]=TOTAL_C
    input  wire                         cfg_2d_load,    // 2D DMA load mode (chain: SRAM row 0 = input row 0, not padding)
    // ─── Offline precomputed geometry & scale CSRs ───
    input  wire [31:0]                  cfg_tile_in_hw,     // [31:16]=tile_in_h, [15:0]=tile_in_w
    input  wire [31:0]                  cfg_kernel_eff,     // [31:16]=kw_eff, [15:0]=kh_eff
    input  wire [31:0]                  cfg_kernel_vol,     // [31:16]=pad_left_words, [15:0]=ntap
    input  wire [31:0]                  cfg_k_depth,        // kh * kw * in_c
    input  wire [31:0]                  cfg_in_total_words, // (in_h * in_w * in_c * eb) >> 2
    input  wire [31:0]                  cfg_tile_tail_hw,   // [31:16]=last_tw, [15:0]=last_th
    input  wire [31:0]                  cfg_tile_vol_00,    // interior tile volume
    input  wire [31:0]                  cfg_tile_vol_01,    // right tail volume
    input  wire [31:0]                  cfg_tile_vol_10,    // bottom tail volume
    input  wire [31:0]                  cfg_tile_vol_11,    // corner tail volume
    input  wire [31:0]                  cfg_pool_recip,     // offline Q32 window reciprocal
    input  wire [63:0]                  cfg_rsz_scale_h,    // offline Q40 recip_scale_h
    input  wire [63:0]                  cfg_rsz_scale_w,    // offline Q40 recip_scale_w
    input  wire [63:0]                  cfg_rsz_tstep_h,    // tile_h * recip_scale_h
    input  wire [63:0]                  cfg_rsz_tstep_w,    // tile_w * recip_scale_w

    // ─── Weight SRAM Port B (read-only, 256-bit beat) ───
    output reg                          wgt_rd_en,
    output reg  [WGT_ADDR_W-1:0]       wgt_rd_addr,
    input  wire [`SRAM_B_WIDTH-1:0]     wgt_rd_data,

    // ─── Activation SRAM Port B (256-bit IFM read + OFM write) ───
    // act_wr_mask == 0: one 32-bit word in act_wr_data (pool / add / resize).
    // act_wr_mask != 0: byte enables for act_wr_wide, starting at act_wr_addr.
    // Depthwise and row-engine outputs use this wide write port.
    output reg                          act_rd_en,
    output reg  [ACT_ADDR_W-1:0]       act_rd_addr,
    input  wire [`SRAM_B_WIDTH-1:0]     act_rd_data,
    output reg                          act_rd_ofm,    // 1 = RMW read from OFM, 0 = IFM
    output reg                          act_wr_en,
    output reg  [ACT_ADDR_W-1:0]       act_wr_addr,
    output reg  [31:0]                  act_wr_data,
    output wire [63:0]                  act_wr_mask,
    output reg  [`SRAM_B_WIDTH-1:0]     act_wr_wide,

    // ─── Parameter SRAM Port B (read-only, 512-bit = 4 channels / cycle) ───
    output reg                          param_rd_en,
    output reg  [PARAM_ADDR_W-1:0]     param_rd_addr,
    input  wire [`SRAM_B_WIDTH-1:0]     param_rd_data,

    // 64-lane row issue, for the performance counter. mac_lanes is the
    // number of products started on a cycle where mac_fire is high.
    output wire                         mac_fire,
    output wire [6:0]                   mac_lanes,

    // ─── PPU (scalar lane 0 + PPU_LANES-wide time-multiplexed bank) ───
    output reg  signed [ACC_W-1:0]     ppu_acc_in /* verilator public */,
    output reg                          ppu_in_valid,
    output reg  signed [ACC_W-1:0]     ppu_bias,
    output reg  [14:0]                  ppu_mult_m,
    output reg  [5:0]                   ppu_shift_s,
    output reg  signed [ZP_W-1:0]      ppu_zero_point,
    input  wire signed [DATA_W-1:0]    ppu_out_data,
    input  wire                         ppu_out_valid,
    output reg  [ACC_W*`PPU_LANES-1:0] ppu_acc_w,
    output reg  [`PPU_LANES-1:0]       ppu_valid_w,
    output reg  [ACC_W*`PPU_LANES-1:0] ppu_bias_w,
    output reg  [15*`PPU_LANES-1:0]    ppu_mult_w,
    output reg  [6*`PPU_LANES-1:0]     ppu_shift_w,
    output reg  [ZP_W*`PPU_LANES-1:0]  ppu_zp_w,
    input  wire [DATA_W*`PPU_LANES-1:0] ppu_out_w,
    input  wire [`PPU_LANES-1:0]       ppu_vout_w,
    output reg  [1:0]                  ppu_add_phase
);

`ifndef NPU_COMPUTE_BLACKBOX
    // ─── Derived constants ───
    localparam COL_W = $clog2(ARRAY_SIZE);
    localparam [15:0] ARRAY_SIZE_16 = ARRAY_SIZE;  // 16-bit for comparisons

    // ─── Multiplier-free 7-bit x 4-bit shift-add helper (for P <= 8) ───
    function [10:0] mul7x4;
        input [6:0] a;
        input [3:0] b;
        begin
            mul7x4 = (b[0] ? {4'd0, a}        : 11'd0)
                   + (b[1] ? {3'd0, a, 1'b0}  : 11'd0)
                   + (b[2] ? {2'd0, a, 2'b00} : 11'd0)
                   + (b[3] ? {1'b0, a, 3'b000}: 11'd0);
        end
    endfunction

    // ─── FSM States ───
    localparam [6:0]
        S_IDLE        = 7'd0,
        S_TILE_SETUP  = 7'd1,
        S_OC_SETUP    = 7'd2,
        S_OC_NEXT     = 7'd16,
        S_TILE_NEXT   = 7'd17,
        S_DONE        = 7'd18,
        S_DW_WGT_LOAD = 7'd19,
        S_DW_COMPUTE  = 7'd20,
        S_DW_DRAIN    = 7'd21,
        S_DW_PARAM    = 7'd22,
        S_DW_ACT_STREAM = 7'd24,
        S_DW_PPU_WAIT   = 7'd25,
        // Pooling states (512-bit vector path only; S2 CH_ALIGN_4B=1 guarantees 4B-aligned C)
        S_POOL_SETUP    = 7'd30,
        // Eltwise Add / Mul / Concat states (512-bit vector path only)
        S_ADD_SETUP     = 7'd40,
        S_ADD_PARAM     = 7'd41,
        S_ADD_NEXT      = 7'd48,
        // Resize states (nearest vector + bilinear scalar)
        S_RESIZE_SETUP    = 7'd49,
        S_RESIZE_CH_SETUP = 7'd50,
        S_RESIZE_COORD    = 7'd51,
        S_RESIZE_READ0    = 7'd52,
        S_RESIZE_READ1    = 7'd53,
        S_RESIZE_READ2    = 7'd54,
        S_RESIZE_READ3    = 7'd55,
        S_RESIZE_PPU      = 7'd57,
        S_RESIZE_PPU_WAIT = 7'd58,
        S_RESIZE_WB       = 7'd59,
        S_RESIZE_PIX_NEXT = 7'd60,
        S_RESIZE_CH_NEXT  = 7'd61,
        S_TILE_WAIT_DB    = 7'd62, // Wait for DB_EN prefetch before next tile
        S_WAIT_WGT_RELOAD = 7'd63, // Wait for controller to reload next oc_group weights
        S_RESIZE_INTERP1  = 7'd64, // Bilinear interp cycle 1 (4 mults: top/bot)
        S_RESIZE_INTERP2  = 7'd65, // Bilinear interp cycle 2 (2 mults: val64)
        S_ROW_INIT2       = 7'd67, // Row-engine OC init stage 2 (decouples row_nch -> row_tpc/cache_cap)
        S_ROW_WGT         = 7'd68,
        S_ROW_MAC         = 7'd70,
        S_ROW_PUSH        = 7'd71,
        S_ROW_TAIL        = 7'd72,
        S_ROW_GRP         = 7'd73,
        S_ROW_FILL        = 7'd74,
        // Wide elementwise Add / Mul / Concat states
        S_ADD_VEC_READ_A  = 7'd75,
        S_ADD_VEC_COMPUTE = 7'd77,
        S_ADD_VEC_WAIT    = 7'd78,
        S_ADD_VEC_WB      = 7'd79,
        // Wide Pool states (any S2-aligned C, plus 2x/4x multi-pixel MaxPool packing)
        S_POOL_VEC_PARAM  = 7'd80,
        S_POOL_VEC_READ   = 7'd81,
        S_POOL_VEC_WAIT   = 7'd84,
        S_POOL_VEC_DIV    = 7'd87,
        // Wide Nearest-Resize states (channel-group vectorized via 16-lane PPU)
        S_RSZ_VEC_PARAM   = 7'd88,
        S_RSZ_VEC_READ    = 7'd89,
        S_RSZ_VEC_PPU     = 7'd90,
        S_RSZ_VEC_WAIT    = 7'd91,
        S_RSZ_VEC_WB      = 7'd92;
`ifdef TARGET_FPGA_XILINX
    (* fsm_encoding = "one_hot" *)
`endif
    reg [6:0] state;

    // ─── Tile iteration ───
    reg [15:0] tile_y, tile_x;
    reg        single_tile_active;
    reg [15:0] single_tile_h_actual, single_tile_w_actual;
    reg        external_origin_active, halo_expand_active;
    reg signed [16:0] external_origin_h, external_origin_w;
    reg [15:0] external_tile_in_w;
    reg        tile_done_r;
    reg        tile_wait_delay;  // DB_EN wait: skip 1 cycle, then wait for prefetch
    reg        pool_stream_r;    // Registered pool_stream (breaks r_eff_desc -> u_ctrl path)
    // Latch 1-cycle controller handshake pulses across any 1-cycle SRAM split stall
    reg  done_r;
    reg  r_pend_start, r_pend_wgt_done, r_pend_db_done;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_pend_start    <= 1'b0;
            r_pend_wgt_done <= 1'b0;
            r_pend_db_done  <= 1'b0;
        end else if (stall) begin
            if (start)            r_pend_start    <= 1'b1;
            if (wgt_reload_done)  r_pend_wgt_done <= 1'b1;
            if (db_prefetch_done) r_pend_db_done  <= 1'b1;
        end else begin
            r_pend_start    <= 1'b0;
            r_pend_wgt_done <= 1'b0;
            r_pend_db_done  <= 1'b0;
        end
    end
    wire start_eff            = start            | r_pend_start;
    wire wgt_reload_done_eff  = wgt_reload_done  | r_pend_wgt_done;
    wire db_prefetch_done_eff = db_prefetch_done | r_pend_db_done;

    assign done      = done_r      && !stall;
    assign tile_done = tile_done_r && !stall;
    // Pool stream iterates pool_ch (not oc_group) — report the pool group
    // base so the controller reloads the right slice.
    assign oc_group_out = pool_stream_r ? pool_grp_base : oc_group;
    // Expose actual (border-clipped) tile output dims for per-tile store DMA
    assign tile_out_h_actual = out_tile_h;
    assign tile_out_w_actual = out_tile_w;
    assign dbg_state = state;
    // Group-major owns the spatial loop and is therefore incompatible with
    // an externally owned single-tile invocation.
    wire group_major_active = cfg_group_major && !single_tile_active;
    wire signed [17:0] halo_global_oh = external_origin_h
                                      + $signed({1'b0, ppu_oh});
    wire signed [17:0] halo_global_ow = external_origin_w
                                      + $signed({1'b0, ppu_ow});
    wire halo_output_pad = halo_expand_active
                         && ((halo_global_oh < 0)
                             || (halo_global_oh >= $signed({2'b0, cfg_out_h}))
                             || (halo_global_ow < 0)
                             || (halo_global_ow >= $signed({2'b0, cfg_out_w})));
    reg [15:0] oc_group;

    // ─── Latched config ───
    reg [15:0] oc_groups_total;
    reg [15:0] k_depth;         // kh * kw * in_c
    reg [15:0] out_tile_h, out_tile_w;

    localparam SRAM_B_W     = `SRAM_B_WIDTH;
    reg [WGT_ADDR_W-1:0]         wgt_word_addr;    // current SRAM address

    // Shared activation-read state for pooling, add, and resize.
    reg        act_read_issued;
    reg [4:0]  act_byte_sel;    // byte position within the 256-bit beat

    // Row-engine params are pixel-invariant and cached once per OC group:
    // 64 per-channel entries (PC_W = 21 + ZP_W + ACC_W bits/ch: mult[14:0], shift[5:0],
    // zp[ZP_W-1:0], bias[ACC_W-1:0]), backed by target-abstracted npu_param_cache.
    localparam PC_W        = 21 + ZP_W + ACC_W;
    localparam VEC_OP_AC_W = (HAS_INT16 != 0) ? 17 : 9;
    localparam VEC_OP_BD_W = (HAS_INT16 != 0) ? 17 : 16;
    localparam VEC_PROD_W  = VEC_OP_AC_W + VEC_OP_BD_W;
    localparam VEC_SH_W    = (HAS_INT16 != 0) ? 33 : 25;
    localparam RSZ_TOP_W   = (HAS_INT16 != 0) ? 26 : 16;
    localparam RSZ_RND_W   = (HAS_INT16 != 0) ? 37 : 26;
    localparam OBUF_W      = (HAS_INT16 != 0) ? 1024 : 512;
    localparam PROD_M_W    = 2 * DATA_W;
    reg [8:0]              cache_issue, cache_cap;
    reg                    param_pend;           // next-OC param fill waits until PPU feed done
    reg [1:0]              pc_rd_pipe;           // 2-stage 512b Param SRAM read pipeline
    reg [3:0]              pc_rd_idx [0:1];      // 4-channel group index in flight (0..15)
    reg                    cached_param_vld;
    reg [PARAM_ADDR_W-1:0] cached_param_base;
    reg [6:0]              cached_param_nch;

    // ─── PPU state ───
    reg [15:0]                  ppu_wait_cnt;   // PPU flush wait counter
    // ─── Param read state ───
    reg [2:0]  param_word_idx;
    reg [31:0] param_buf [0:3];
    reg        param_read_issued;

    // ─── Address bases ───
    reg [WGT_ADDR_W-1:0]   wgt_base;
    reg [ACT_ADDR_W-1:0]   act_base;
    reg [PARAM_ADDR_W-1:0] param_base;
    reg [ACT_ADDR_W-1:0]   out_base;

    // ─── DW state ───
    reg [15:0] dw_ch_idx;
    reg [7:0]  dw_cnt;
    reg [1:0]  dw_wgt_wait;            // 2-cycle SRAM read latency wait counter (ready at 2'd2)
    reg [1:0]  dw_init_phase;          // 0=setup, 1=acc_clear, 2=feeding
    reg [15:0] dw_oh, dw_ow;          // Output pixel coordinates
    reg [4:0]  dw_fh, dw_fw;          // Filter position (0..16)
    reg [8:0]  dw_kernel_size;         // kh * kw (cached, up to 16x16=256)
    reg [7:0]  dw_tap_idx;             // Active kernel tap index in S_DW_ACT_STREAM
    reg [1:0]  dw_wgt_bsel_base;       // starting byte offset for weight reads
    // Act-read pipe for the OC-major / stream DW engine. With RD_PIPE=1, SRAM
    // data is visible three cycles after issue: iss -> mid -> ret.
    reg        dw_iss_vld;
    reg        dw_mid_vld;
    reg        dw_ret_vld;
    reg [1:0]  dw_iss_bsel;
    reg [1:0]  dw_mid_bsel;
    reg [1:0]  dw_ret_bsel;
    reg        dw_iss_last;
    reg        dw_mid_last;
    reg        dw_ret_last;
    reg        dw_iss_clr;
    reg        dw_mid_clr;
    reg        dw_ret_clr;
    reg        dw_kdone;              // last tap of this pixel has been issued
    reg [15:0] dw_grp_base;            // stream mode: first channel of resident 16-ch group
    reg [15:0] pool_grp_base;          // pool stream mode: ditto

    // ─── Tile geometry ───
    reg [15:0] sp_oh, sp_ow;                  // Current output pixel coordinates (tile-local)
    reg [15:0] tile_oh_origin, tile_ow_origin; // Global origin of current tile
    reg [15:0] tile_in_w;                      // Input tile width (including halo)
    reg [15:0] kw_eff;                         // Effective kernel width: (kw-1)*dw+1

    reg [15:0] px_remaining;                     // pixels left in this oc_group/tile

    // ─── Pooling state ───
    // cfg_pool_cfg[1:0]: 0=MaxPool, 1=AvgPool (with reciprocal mul), 2=SumPool (1/N folded into PPU M,S)
    wire        pool_mode       = (cfg_pool_cfg[1:0] != 2'b00); // 1=sum accumulate (AvgPool or SumPool)
    wire        pool_need_div_c = (cfg_pool_cfg[1:0] == 2'b01); // 1=online divide, 0=bypass (MaxPool or SumPool)
    reg         pool_need_div_r;
    wire        pool_need_div   = pool_need_div_r;
    wire [3:0]  pool_cfg_h    = cfg_pool_cfg[7:4];
    wire [3:0]  pool_cfg_w    = cfg_pool_cfg[11:8];
    wire [3:0]  pool_cfg_sh   = cfg_pool_cfg[15:12];
    wire [3:0]  pool_cfg_sw   = cfg_pool_cfg[19:16];
    wire        global_pool   = cfg_pool_cfg[20];
    // ─── DW global-pool streaming detect ───
    // Non-tiled DW Conv with kernel == whole input and 1x1 output whose
    // input/weight tensor (H*W*C words each) overflows act SRAM
    // (SPAD_KB*64 words). Streamed in 16-channel groups (see npu_ctrl).
    wire [31:0] dws_total_words = cfg_in_total_words;
    wire        dw_stream_c = (cfg_op_type == 8'd1) && (cfg_tile_h == 16'd0)
                           && ({8'd0, cfg_kernel_h} == cfg_in_h)
                           && ({8'd0, cfg_kernel_w} == cfg_in_w)
                           && (cfg_out_h == 16'd1) && (cfg_out_w == 16'd1)
                           && (dws_total_words > `IFM_DEPTH);
    reg         dw_stream_r;
    wire        dw_stream = dw_stream_r;

    wire [15:0] ntap_cfg    = cfg_kernel_vol[15:0];
    wire [31:0] k_depth_cfg = cfg_k_depth;
    localparam ROW_N = `MAC_LANES;
    localparam PPU_N = `PPU_LANES;
    // ─── 64-lane row engine storage ───
    //
    // Weights arrive K-major (see tools/model_packer.py), so one K index's
    // lane weights are contiguous and stream straight out of the 512-bit
    // weight port. wrow is a ring of WROW_K K slots, not the whole layer.
    // Activations are gathered a chunk of spatial taps at a time and racc
    // accumulates across chunks, so nothing here scales with k_depth.
    localparam WROW_K     = 64;    // K slots in the weight ring
    localparam ABUF_WORDS = 2048;  // im2col pool, split into 2*row_pix banks
    localparam ROW_PSH_MAX = 3;    // up to 8 output pixels packed into the lanes
    // Banked row memories: 64 independent single-write-port 1D bank arrays
    // (instantiated inside g_row_lanes below) so synthesis maps every bank
    // natively to FPGA LUTRAM (RAM32M/RAM64M) / compact ASIC RF instead of
    // flattening a 2D array into a 64-write-port FF+MUX tree.
    wire signed [DATA_W-1:0]  wrow_rd_w    [0:ROW_N-1];
    wire signed [DATA_W-1:0]  avec_rd_w    [0:ROW_N-1];
`ifndef TARGET_FPGA_XILINX
    wire [8*DATA_W-1:0]       abuf_rd_w    [0:ROW_N-1];
`endif
    localparam PV_W        = (HAS_INT16 != 0) ? 16 : 8;  // Vector MaxPool / AvgPool post-div lo-lane width
    localparam PV_HI_W     = 8;                          // Vector MaxPool / AvgPool post-div hi-lane width (INT8-only)
    localparam PV_SUM_W    = (HAS_INT16 != 0) ? 34 : 26; // DSP48E2 AvgPool sum read slice (lanes 0..31)
    localparam PV_SUM_HI_W = 26;                         // DSP48E2 AvgPool sum read slice (lanes 32..63, INT8-only)
    wire signed [ACC_W-1:0] racc_w    [0:ROW_N-1];    // 64-lane DSP48E1/E2 MACC PREG outputs (shared by AvgPool/SumPool)
    reg signed [PV_W-1:0]   pv_acc_lo [0:31];         // decoupled Vector MaxPool / post-div regs (lanes 0..31, 16b/8b)
    reg signed [PV_HI_W-1:0] pv_acc_hi [0:31];        // decoupled Vector MaxPool / post-div regs (lanes 32..63, 8b)
    reg signed [PV_W-1:0]   pv_sh_lo  [0:31];         // narrow shadow regs for async MaxPool/AvgPool PPU drain (16b/8b)
    reg signed [PV_HI_W-1:0] pv_sh_hi  [0:31];        // narrow shadow regs for async MaxPool/AvgPool PPU drain (8b)
    reg signed [ACC_W-1:0]  racc_sh   [0:ROW_N-1];    // DSP-only shadow accumulators for async Conv/DW/FC/SumPool PPU drain
    reg        row_slot_full_r; // 1 when (row_nch << row_pix_sh) == ROW_N (contiguous DW burst OK)
    reg [6:0]  row_nch;      // G: channels per pixel in this OC group
    reg [4:0]  row_pix;      // P: output pixels packed across the 64 lanes
    reg [2:0]  row_pix_sh;   // log2(P)
    reg [4:0]  row_pv;       // pixels actually valid in the current group
    reg [12:0] row_bank_sz;  // ABUF_WORDS / (2*P)
    reg [3:0]  row_bank_sh;
    reg        row_dw;
    reg [15:0] row_klen;     // K indices per pixel group
    reg [15:0] row_ks0;      // first K index resident in WGT SRAM
    reg [15:0] row_ksend;    // one past the resident K slice
    reg        row_ks_reload;
    reg [15:0] row_ki;       // K index the MAC is consuming
    reg [15:0] row_kc0;      // first K index of the chunk held in abuf
    reg [15:0] row_tpc;      // spatial taps per chunk
    reg        row_wfit;     // whole OC group's weights fit the ring
    reg [15:0] row_ntap;
    reg        mac_bank;
    reg        bg_push_on;   // background shadow->PPU feeder active
    reg        bg_push_from_pv_r; // 1: background drain reads narrow pv_sh (MaxPool/AvgPool); 0: reads racc_sh (DSP)
    reg [2:0]  bg_push_sub;  // PPU_N-lane sub-beat index pushed to PPU (0..3 or 0..7)
    reg [3:0]  bg_push_tgt;  // total PPU_N-lane sub-beats to push (1..4 or 1..8)
    reg        ppu_last;     // latched row_last for background writeback
    reg        row_ppu;
    reg        row_drain;
    reg        row_last;
    reg [7:0]  ob_n, ob_i;
    // 64 lanes of INT16 is 128 bytes (1024b); pure INT8 never exceeds 64 bytes (512b).
    reg [OBUF_W-1:0] obuf;
    reg [31:0] pk;
    reg [1:0]  pk_pos;
    reg [ACT_ADDR_W-1:0] pk_addr;
    reg [15:0] ppu_oh, ppu_ow;
    reg [8:0]  ppu_nlane;   // lanes latched at push; row_pv moves on before capture
    reg [4:0]  ppu_npix;
    reg [6:0]  ppu_nch;
    reg        row_scatter;
    reg [4:0]  scatter_p;
    reg [7:0]  scatter_bi;
    reg [2:0]  row_push_sub;  // kept for reset cleanliness (unused in shadow push)
    reg [2:0]  row_cap_sub;   // 16-lane sub-beat index captured into obuf (0..3)
    reg [3:0]  row_cap_tgt;   // Total 16-lane sub-beats expected (1..4)
    reg [2:0]  vec_ppu_sub;   // Shared Pool/Add/Resize vector 16-lane feed beat (0..3)
    reg [2:0]  vec_cap_sub;   // Shared Pool/Add/Resize vector 16-lane capture beat (0..3)

    // ─── weight streamer (1 K-index per beat, 2-stage pipeline) ───
    reg        wst_on;
    reg [31:0] wst_iss_byte;   // byte offset of the next beat to request
    reg [15:0] wst_ik;         // K index currently being issued
    reg [6:0]  wst_ic;         // channel offset within wst_ik
    reg [15:0] wst_kend;       // K end bound for current resident slice
    reg [15:0] wst_sk;         // K indices written into the ring so far
    reg [6:0]  wst_sc;         // lane offset used by DW weight loader
    reg [5:0]  wst_skip;       // byte offset used by DW weight loader
    reg [2:0]  wst_f_vld;
    reg [1:0]  wst_f_skip [0:2];
    reg [2:0]  wst_f_off3 [0:2]; // S1: 8-byte chunk index [5:3] within 64B weight beat
    reg [3:0]  wgt_rd_widx_d1, wgt_rd_widx_d2; // S1: 2-cycle word index for legacy scalar wgt reads
    reg [15:0] wst_f_k    [0:2];
    reg [6:0]  wst_f_c0   [0:2];
    reg [6:0]  wst_f_nch  [0:2];
    reg [2:0]  wst_f_kend;
    // DW weights are tap-major over all channels; streamed 1 beat/cycle via wst_f_*.
    reg [15:0] dwl_tap;
    reg [1:0]  dwl_ph;
    reg        dwl_on;

    // ─── activation gather ───
    // 3-stage pipeline (RD_PIPE=1): requests go out back to back and land in
    // abuf (conv) or avec (depthwise) three cycles later.
    reg        ga_on;          // gather pipeline enabled for this OC group
    reg [4:0]  ga_p;           // pixel slot being requested
    reg [15:0] ga_t;           // tap within the chunk (or DW monotonic tap) being requested
    reg [4:0]  gs_p;           // pixel slot being sampled
    reg [15:0] gs_t;
    reg [15:0] gs_e;           // element within the tap
    reg [15:0] gs_left;        // bytes of the tap not yet written
    reg        gs_cont_r;      // registered (gs_left != 16'd0) flag
    reg [7:0]  ga_kw_rem_r;    // remaining kernel_w taps: cfg_kernel_w - ga_fw
    reg [7:0]  ga_kw0_rem_r;   // chunk start cfg_kernel_w - ga_fw0
    reg [15:0] ga_tp_rem_r;    // remaining chunk taps: ga_tpc - ga_t
    reg        in_c_is0_r;     // registered (cfg_in_c == 16'd0) for row_start_slice
    reg [15:0] ga_k1_r;        // precomputed ga_k0 + ga_nch for row_start_slice
    reg [15:0] ga_rem_k_r;     // precomputed remaining K after current slice
    reg        ga_has_more_k_r;// precomputed (ga_rem_k_r != 0)
    reg [15:0] row_kslen_r;    // precomputed row_ksend - row_ks0
    reg        is_deconv_r;    // registered (cfg_op_type == 8'd6)
    reg [1:0]  dec_sh_h_r, dec_sh_w_r;
    reg [2:0]  dec_hole_mask_h_r, dec_hole_mask_w_r;
    reg signed [19:0] dec_org_h_hi_r, dec_org_w_hi_r;
    reg        giss_fw_run_r;
    reg        tile_h_is0_r;
    reg [1:0]  giss_rs_lo2_r;
    reg        giss_le128_r;
    reg [3:0]  giss_left_le64_by_skip_r;
    reg        ga_left_nz_r;
    reg        ga_left_le64_r;
    reg [15:0] ga_next_room_r;
    reg [15:0] ks0_room_r;
    reg [ARRAY_SIZE-1:0] dw_nz_bmp_r; // pipelined fallback DW nonzero bitmap for mac1d_lanes
    reg [7:0]  ob_rem;         // remaining pack bytes: ob_n - ob_i
    reg [4:0]  ga_f_vld;       // descriptor pipeline: G0->G1a->G1b->BRAM->RD_PIPE->sample
    reg [4:0]  ga_f_pad;
    reg [5:0]  ga_f_skip [0:4];
    reg [6:0]  ga_f_base [0:4]; // first lane this beat fills
    reg [10:0] ga_f_nelt [0:4]; // elements in the whole read, not this beat
    reg [4:0]  ga_f_step [0:4]; // dense taps / DW pixels covered by this read
    reg [3:0]  ga_f_slot [0:4]; // 4-bit destination slot in avec_b[0:15]
    reg [4:0]  ga_f_tend;       // this beat completes a depthwise tap
    reg [4:0]  ga_f_cend;       // this beat completes a 3-row DW column
    // 2-stage shared IFM address pipeline (ifm_a0 -> ifm_a1 -> act_rd_addr)
    reg        ga_a0_vld, ga_a1_vld;
    reg        ga_a0_cont, ga_a1_cont;
    reg [15:0] ga_a0_ch, ga_a1_ch;
    reg        pv_a0_vld, pv_a1_vld;
    reg        dw_a0_vld, dw_a0_last, dw_a0_clr, dw_a0_pad;
    reg        dw_a1_vld, dw_a1_last, dw_a1_clr, dw_a1_pad;
    reg        dw_iss_pad, dw_mid_pad, dw_ret_pad;
    reg        dw_s1_vld,  dw_s1_clr,  dw_s1_last;
    reg        dw_mac_vld, dw_mac_clr, dw_mac_last;
    reg [15:0] dw_oh_abs_r, dw_ow_abs_r, dw_oh_rel_r, dw_ow_rel_r, dw_fh_dil_r, dw_fw_dil_r;
    reg [15:0] pool_oh_abs_r, pool_pix_abs_w_r, pool_oh_rel_r, pool_pix_rel_w_r;
    reg [15:0] pool_org_h_sh_r, pool_org_w_sw_r;
    reg [ROW_N-1:0]         row_nz_bmp_r;
    reg signed [DATA_W-1:0] mac_s1_act0_r, mac_s2_act0_r;
    reg                     mac_s1_vld, mac_s1_clr;
    reg                     mac_s2_vld, mac_s2_clr;
    reg        px_step_busy;
    reg [3:0]  px_step_idx, px_step_tgt;
    reg [15:0] px_cur_oh, px_cur_ow;
    reg [19:0] px_cur_oh_sh, px_cur_ow_sw;
    reg [31:0] dwl_tap_inc_r;
    reg [10:0] gs_t_inc_r;
    reg [31:0] cur_tile_vol_r;
    reg [4:0]  giss_max_1beat_r;
    reg [15:0] giss_single_nbyte_r;
    reg        giss_gt64_r;
    reg [3:0]  giss_multi_by_skip_r;
    reg [15:0] giss_left_by_skip_r [0:3];
    localparam VEC_N = 4;
    localparam [1:0] VEC_SLOT_MAX = (PPU_N == 8) ? 2'd1 : 2'd3;
    reg signed [VEC_OP_AC_W-1:0] add_op_a_r [0:VEC_N-1];
    reg signed [VEC_OP_BD_W-1:0] add_op_b_r [0:VEC_N-1];
    reg        av_iss_done, av_s1_vld, av_s2_vld, av_s3_vld;
    reg        av_iss_ph_b;
    reg        av_s1_blast, av_s2_blast;
    reg [1:0]  av_iss_slot, av_s1_slot, av_s2_slot;
    reg        halo_output_pad_r;
    reg [2:0]  av_s1_sub, av_s2_sub, av_s3_sub;
    wire signed [VEC_PROD_W-1:0] av_acc_r [0:PPU_N-1];
    reg        av_pf_has_nx_r;
    reg [ACT_ADDR_W-1:0] av_pf_act_addr_r;
    reg [WGT_ADDR_W-1:0] av_pf_wgt_addr_r;
    reg [15:0] sh_ofm_oh_r, sh_ofm_ow_r;
    reg [31:0] sh_ofm_term_h_r, sh_ofm_term_w_r, sh_ofm_base_r;
    reg [31:0] pv_q_base [0:3];
    reg        pv_ofm_p0_vld, pv_ofm_p1_vld, pv_ofm_p2_vld;
    reg [1:0]  pv_ofm_p0_ptr, pv_ofm_p1_ptr, pv_ofm_p2_ptr;
    reg [31:0] scatter_pix_b_r, scatter_baddr_r;
    reg [8:0]  scatter_rem_r;
    reg [6:0]  scatter_srcb_r;
    reg [6:0]  scatter_slot_b_r;
    reg [4:0]  dw_nch_r;
    reg [15:0] ifm_a0_r, ifm_a0_c;
    // keep prevents Vivado from merging + ifm_a1_term_c into an unregistered DSP48E1
    // MREG->P adder (1.635 ns CLK->P), preserving fast FF outputs on both MACs!
`ifdef TARGET_FPGA_XILINX
    (* keep = "true" *) reg [ACT_ADDR_W+1:0] ifm_a1_term_r, ifm_a1_term_c;
`else
    reg [ACT_ADDR_W+1:0] ifm_a1_term_r, ifm_a1_term_c;
`endif
    reg [ACT_ADDR_W+1:0] act_base_elem_r;
    reg        px_rem_nz_r;
    reg        px_step_wrap_r;
    reg signed [18:0] px_cur_oh_abs_sh, px_cur_oh_inb;
    reg signed [18:0] px_cur_ow_abs_sw, px_cur_ow_inb, px_cur_ow_inb_m8, px_cur_ow_inb_m4;
    reg [6:0]  wst_rem_ch_r;
    reg        ga_t_last_r;
    reg [31:0] add_nx_el_r, add_nx_tl_r;
    reg [6:0]  ga_base_r;       // held across the beats of one read
    reg [10:0] ga_nelt_r;
    reg        ga_tend_r;
    reg        ga_cend_r;
    reg [3:0]  ga_slot_r;
    reg        ga_pad_r;        // continuation beat is zero-point pad fill
    reg [4:0]  ga_step_r;       // pixels this read covers
    reg        ga_bank;        // abuf chunk buffer being filled
    // Continuous cross-pixel DW gather + 3x3 s=1 horizontal column reuse state
    reg [15:0] ga_oh, ga_ow;
    reg [15:0] ga_ic_col;
    reg signed [18:0] ga_ic_col_abs_r;
    reg        ga_col_done;
    reg [15:0] dw_col_iss;
    reg [15:0] dw_col_smp;
    reg [15:0] dw_col_mac;
    reg [4:0]  dw_col_diff_r;   // registered (dw_col_smp - dw_col_mac), bounded in 0..7
    reg [15:0] ga_next_fh_dil_r, ga_next_fw_dil_r;
    reg [15:0] ga_next_fh0_dil_r, ga_next_fw0_dil_r;
    reg [15:0] ks0_fh_dil_r, ks0_fw_dil_r;
    reg        gs_p_done_r;
    reg        ga_p_last_r;
    reg [15:0] dw_ch_eff_r;
    reg [15:0] concat_nx_ch_r;
    reg [15:0] rsz_in_h_m1_r, rsz_in_w_m1_r;
    reg [4:0]  pv_tgt_r;
    reg signed [18:0] ga_cur_dec_oh_r, ga_cur_dec_ow_r;
    reg signed [19:0] ga_cur_dec_oh_hi_r, ga_cur_dec_ow_hi_r;
    reg signed [18:0] ga_cur_oh_abs_sh_r, ga_cur_ow_abs_sw_r;
    reg signed [18:0] ga_cur_oh_inb_r, ga_cur_ow_inb_r, ga_cur_ow_inb_m8_r, ga_cur_ow_inb_m4_r;
    reg [23:0] sh_ifm_row_stride_r;
    reg [15:0] sh_ifm_pc_r;
    reg        pv_fast_cache_hit_r;
    reg [2:0]  av_nbeats_m1_r;
    reg [2:0]  av_pf_nb_m1_r;
    reg [1:0]  dw_mac_fw, dw_mac_fh;
    reg [15:0] dw_mac_seq;
    // The P packed pixels are consecutive in raster order, so their outputs
    // are contiguous in NHWC and one origin plus row_pv describes them all.
    reg [15:0] grp_oh, grp_ow;
    // Pre-folded signed coordinates (eliminates 3-input add/sub chains from G0)
    reg signed [18:0] gp_dec_oh [0:7];
    reg signed [18:0] gp_dec_ow [0:7];
    reg signed [19:0] gp_dec_oh_hi [0:7];
    reg signed [19:0] gp_dec_ow_hi [0:7];
    reg [19:0] gp_oh_sh [0:7];
    reg [19:0] gp_ow_sw [0:7];
    reg signed [18:0] gp_oh_abs_sh [0:7];
    reg signed [18:0] gp_ow_abs_sw [0:7];
    reg signed [18:0] gp_oh_inb    [0:7];
    reg signed [18:0] gp_ow_inb    [0:7];
    reg signed [18:0] gp_ow_inb_m8 [0:7];
    reg signed [18:0] gp_ow_inb_m4 [0:7];
    reg [19:0] sp_oh_sh_r, sp_ow_sw_r;
    reg signed [18:0] sp_oh_abs_sh_r, sp_ow_abs_sw_r, sp_oh_inb_r, sp_ow_inb_r;
    reg signed [18:0] sp_ow_inb_m8_r, sp_ow_inb_m4_r;
    reg [19:0] ga_oh_sh_r, ga_ow_sw_r, ga_p_sw_r;
    reg signed [18:0] ga_oh_abs_sh_r, ga_ow_abs_sw_r, ga_oh_inb_r, ga_ow_inb_r, ga_p_abs_sw_r, ga_p_inb_r;
    reg signed [18:0] ga_p_inb_m8_r, ga_p_inb_m4_r;
    reg [15:0] ga_tap_end_r;
    reg        ga_has_more_t_r;
    reg [4:0]  ga_pv;
    reg        row_grp_pf;
    reg [4:0]  pf_pv;
    reg [15:0] pf_oh, pf_ow;
    reg [15:0] ga_fh, ga_fw;   // issuer's spatial tap
    reg [15:0] ga_fh0, ga_fw0; // spatial tap the chunk starts at
    reg [15:0] ga_next_fh0, ga_next_fw0; // next chunk's starting (fh, fw)
    // Pre-scaled (fh*dilation_h, fw*dilation_w) tracked incrementally with
    // ga_fh/ga_fw so row_gather_issue never cascades two DSP48E1s in series.
    reg [15:0] ga_fh_dil_r, ga_fw_dil_r;
    reg [15:0] ga_fh0_dil_r, ga_fw0_dil_r;
`ifdef TARGET_FPGA_XILINX
    (* max_fanout = 128 *) reg [10:0] mac_koff_r;
`else
    reg [10:0] mac_koff_r;
`endif
    reg [15:0] ga_next_tap, ga_next_ch, ga_next_fh, ga_next_fw; // next slice coords
    reg [15:0] ks0_tap_r, ks0_ch_r, ks0_fh_r, ks0_fw_r;         // saved coords at row_ks0
    reg [15:0] ga_tap0;        // first spatial tap of the chunk being gathered
    reg [15:0] ga_tpc;         // taps in the chunk being gathered
    // Set when one spatial tap is longer than an abuf bank. A chunk is then
    // a channel slice of one tap, not a run of whole taps.
    reg        row_slice;
    reg [15:0] ga_k0;          // first K index of the slice being gathered
    reg [15:0] ga_ch0;         // channel offset of that slice inside its tap
    reg [15:0] ga_nch;         // channels in the slice
    reg [31:0] ga_addr;        // next beat word address inside the current tap
    reg [15:0] ga_left;        // bytes of the current tap not yet requested
    reg [15:0] mac_kend;       // K index one past the chunk the MAC is on
    reg        ga_busy;        // issuer still inside the chunk
    reg        mac1d_fire;
    reg [6:0]  mac1d_lanes;
    reg signed [DATA_W-1:0] mac1d_act /* verilator public */; // first active lane, test trace
    assign mac_fire  = mac1d_fire && !stall;
    assign mac_lanes = mac1d_lanes;

    // The dedicated depthwise bank processes ARRAY_SIZE channels per group.
    wire [4:0] grp_oc = ARRAY_SIZE[4:0];
    // Depthwise keeps one kernel tap per channel, so the row limit is kh*kw,
    // not kh*kw*in_c. K-major conv and depthwise use the 64-lane row.
    // One spatial tap of the im2col vector has to fit an abuf bank, which in
    // the worst case (P=1) is ABUF_WORDS/2.
    wire [31:0] row_k_need = (cfg_op_type == 8'd1)
                           ? {16'd0, ntap_cfg}
                           : k_depth_cfg;
    // Pick the widest power-of-two output-channel group whose complete K
    // vector fits the active weight partition. Narrow groups use the otherwise
    // idle row lanes for more output pixels.
    wire [31:0] eff_wgt_depth = (cfg_wgt_depth != 32'd0) ? cfg_wgt_depth : `WGT_DEPTH_W;
    wire [31:0] eff_wgt_bytes = eff_wgt_depth << 2;
    wire        wgt_half_cap = cfg_wgt_per_oc[30] && !cfg_wgt_per_oc[31];
    wire [31:0] wgt_cap_bytes = wgt_half_cap ? (eff_wgt_bytes >> 1) : eff_wgt_bytes;
    wire [31:0] row_one_oc_bytes = k_depth_cfg << (cfg_int16 ? 1 : 0);
    // Narrow 18-bit capacity compare (max pool 160KB < 256KB) instead of
    // seven 32-bit shifted comparators, then latch layer-constant row mode
    // signals on S_IDLE->S_TILE_SETUP so r_eff_desc[31] never drives the
    // active compute datapath.
    wire        roc_hi_nz   = (row_one_oc_bytes[31:18] != 14'd0);
    wire [17:0] roc_b18     = row_one_oc_bytes[17:0];
    wire [17:0] wcap_b18    = wgt_cap_bytes[17:0];
    wire        rdg_c_fit64 = !roc_hi_nz && (roc_b18 <= {6'd0, wcap_b18[17:6]});
    wire        rdg_c_fit32 = !roc_hi_nz && (roc_b18 <= {5'd0, wcap_b18[17:5]});
    wire        rdg_c_fit16 = !roc_hi_nz && (roc_b18 <= {4'd0, wcap_b18[17:4]});
    wire        rdg_c_fit8  = !roc_hi_nz && (roc_b18 <= {3'd0, wcap_b18[17:3]});
    wire        rdg_c_fit4  = !roc_hi_nz && (roc_b18 <= {2'd0, wcap_b18[17:2]});
    wire        rdg_c_fit2  = !roc_hi_nz && (roc_b18 <= {1'd0, wcap_b18[17:1]});
    wire        rdg_c_fit1  = !roc_hi_nz && (roc_b18 <= wcap_b18);
    wire [6:0]  row_dense_grp_c =
        rdg_c_fit64 ? 7'd64 :
        rdg_c_fit32 ? 7'd32 :
        rdg_c_fit16 ? 7'd16 :
        rdg_c_fit8  ? 7'd8  :
        rdg_c_fit4  ? 7'd4  :
        rdg_c_fit2  ? 7'd2  :
        rdg_c_fit1  ? 7'd1  : 7'd0;
    wire [2:0]  row_dense_sh_c =
        rdg_c_fit64 ? 3'd6 :
        rdg_c_fit32 ? 3'd5 :
        rdg_c_fit16 ? 3'd4 :
        rdg_c_fit8  ? 3'd3 :
        rdg_c_fit4  ? 3'd2 :
        rdg_c_fit2  ? 3'd1 : 3'd0;
    wire        is_deconv  = is_deconv_r;
    // Hardwired K-major row-engine (legacy OC-major layout retired; only dw_stream
    // uses the fallback DW engine for oversized global depthwise kernels).
    wire        _unused_cfg_wgt_layout = cfg_wgt_layout;
    wire        row_kslice_c = cfg_wgt_per_oc[31]
                             && (cfg_op_type == 8'd0 || cfg_op_type == 8'd2
                                 || cfg_op_type == 8'd6);
    wire [6:0]  row_group_ch_c = (cfg_op_type == 8'd1 || row_kslice_c)
                               ? ROW_N[6:0] : row_dense_grp_c;
    wire [2:0]  row_group_sh_c = (cfg_op_type == 8'd1 || row_kslice_c)
                               ? 3'd6 : row_dense_sh_c;
    wire        use_row_c = !dw_stream_c
                         && (cfg_op_type == 8'd0 || cfg_op_type == 8'd1
                             || cfg_op_type == 8'd2 || cfg_op_type == 8'd6)
                         && (row_k_need != 32'd0)
                         && (cfg_op_type == 8'd1 || row_dense_grp_c != 7'd0)
                         && (cfg_op_type == 8'd1 || cfg_op_type == 8'd2
                             || {16'd0, cfg_in_c} <= (ABUF_WORDS / 2));
    reg         use_row_r;
    reg         row_kslice_r;
    reg  [6:0]  row_group_ch_r;
    reg  [2:0]  row_group_sh_r;
    wire        use_row      = use_row_r;
    wire        row_kslice   = row_kslice_r;
    wire [6:0]  row_group_ch = row_group_ch_r;
    wire [2:0]  row_group_sh = row_group_sh_r;
    wire [15:0] row_ks_cap_full = cfg_int16
                                ? eff_wgt_depth[20:5]
                                : eff_wgt_depth[19:4];
    wire [15:0] row_ks_cap = cfg_ks_pp_en ? {1'b0, row_ks_cap_full[15:1]}
                                          : row_ks_cap_full;
    assign wgt_k_start = row_ks0;
    wire [6:0]  param_nch = row_nch;
    reg  [8:0]  param_tgt_r;
    wire [8:0]  param_tgt = param_tgt_r; // pre-registered ceil(nch / 4) 512b beats
    reg         pool_cnt_nz_r;
    reg  [4:0]  ga_p_rem_r;
    reg  [3:0]  giss_dw_rem4_r, row_pv_rem4_r;
    reg         giss_dw_fits_1b_r, giss_dw_is1_r, giss_dw_le4_r;
    reg         row_pv_fits_1b_r, row_pv_is1_r, row_pv_le4_r;
    reg  [15:0] giss_boff0_rc_lut_r, giss_boff1_rc_lut_r;
    reg  [15:0] giss_multi_rc_lut_r, giss_le64_rc_lut_r;
    wire        param_feed_busy = bg_push_on || row_ppu || row_drain;
    wire        param_ready = !param_pend && !pc_rd_pipe[0] && !pc_rd_pipe[1]
                            && (cache_issue >= param_tgt)
                            && (cache_cap >= param_tgt);
    wire        row_bg_busy_w = bg_push_on || row_ppu || row_drain || !param_ready;
    wire        param_bg_ok = use_row
                            && !param_feed_busy && !param_pend
                            && (state == S_ROW_WGT || state == S_ROW_GRP
                                || state == S_ROW_FILL
                                || state == S_ROW_MAC || state == S_ROW_PUSH);
    // Registered per-tile DW row-engine mode flags (latched in S_OC_SETUP
    // row_init; breaks combinational out_tile_w -> dw_col_mode -> ga_* path).
    reg         dw_col_mode;
    reg         dw_stream_1p;
    wire [15:0] dw_cur_col_w = dw_col_mac + {14'd0, dw_mac_fw};
    // Oldest 3x3 column still needed by the current or any subsequent pixel:
    // columns dw_col_mac+1 and dw_col_mac+2 are reused by the next pixel on the
    // same row, whereas on the last pixel of a row each column retires immediately.
    wire [15:0] dw_oldest_col_w = (sp_ow + 16'd1 >= out_tile_w)
                                ? ((state == S_ROW_PUSH) ? (dw_col_mac + 16'd3) : dw_cur_col_w)
                                : (dw_col_mac + ((dw_mac_fw != 2'd0) ? 16'd1 : 16'd0));
    reg  [15:0] dw_oldest_col_r;
    wire signed [15:0] dw_smp_ahead_w = $signed(dw_col_smp - dw_cur_col_w);
    wire signed [15:0] dw_iss_ahead_w = $signed(dw_col_iss - dw_oldest_col_r);
    wire signed [15:0] dw_1p_smp_w    = $signed(gs_t - dw_mac_seq);
    wire signed [15:0] dw_1p_iss_w    = $signed(ga_t - dw_mac_seq);
    wire [15:0] dw_ch_base = oc_group << COL_W;
    wire [4:0]  dw_nch_c   = ((dw_ch_base + ARRAY_SIZE_16) > cfg_out_c)
                           ? (cfg_out_c - dw_ch_base)
                           : ARRAY_SIZE[4:0];
    wire [4:0]  dw_nch     = dw_nch_r;

    // ─── Pool global-pool streaming detect ───
    // Same SRAM-capacity problem as dw_stream but on the Pool path
    // (model_e int16 L29: AvgPool 7x7x512→1x1x512, input 12544 words >
    // 12288-word act SRAM; int8 6272 fits). Same 16-channel slice
    // streaming; Pool has no weights so the reload only refetches the
    // act slice.
    // Global-pool streaming always uses the 512-bit vector pool path.
    wire        pool_stream_c      = (cfg_op_type == 8'd3) && global_pool
                                  && (cfg_tile_h == 16'd0)
                                  && (dws_total_words > `IFM_DEPTH);
    wire        pool_vec_stream_c  = pool_stream_c;
    reg         pool_vec_stream_r;
    wire        pool_stream      = pool_stream_r;
    wire        pool_vec_stream  = pool_vec_stream_r;
    wire        slice_stream     = dw_stream | pool_stream;
    wire        resize_mode   = cfg_resize_cfg[0];   // 0=nearest, 1=bilinear
    // ─── Concat state ───
    wire [15:0] concat_offset  = cfg_concat_cfg[15:0];
    wire [15:0] concat_total_c = cfg_concat_cfg[31:16];
    wire        is_concat      = (cfg_op_type == 8'd7);
    reg [15:0]             pool_count;   // Valid element count (AvgPool)
    reg [7:0]              pool_fh, pool_fw; // Window position (8-bit for global pool >16)
    reg [15:0]             pool_oh, pool_ow; // Output pixel coords
    reg [7:0]              pool_kh, pool_kw; // Effective kernel size
    reg [7:0]              pool_sh, pool_sw; // Effective stride
    reg [2:0]              pool_rd_phase;    // SRAM read phasing
    reg [15:0]             pool_vec_ch_base;
    reg [6:0]              pool_vec_div_lane;
    // 5-stage pipelined AvgPool reciprocal divider interface (S1..S4 inside u_vec_alu)
    reg                    pd_iss_done, pd_wb_done;
    reg                    pd_s0_vld;
    reg                    pd_s0_last;
    reg [5:0]              pd_s0_lane;
    reg signed [ACC_W-1:0] pd_s0_src;
    wire                   pd_s4_vld;
    wire                   pd_s4_last;
    wire [5:0]             pd_s4_lane;
    wire signed [ACC_W-1:0] pd_s4_res;
    reg [2:0]              pool_vec_pix_idx;
    reg [2:0]              pool_vec_batch_n;
    // 5-stage 1-tap/cyc IFM read pipeline (A0->A1->SRAM->BRAM->RD_PIPE) + 4-entry PPU/WB queue
    reg [4:0]              pv_f_vld;
    reg [4:0]              pv_f_oob;
    reg [2:0]              pv_f_pix  [0:4];
    reg [4:0]              pv_f_pend;
    reg [4:0]              pv_f_bend;
    reg [15:0]             pv_f_oh   [0:4];
    reg [15:0]             pv_f_ow   [0:4];
    reg [2:0]              pv_f_bn   [0:4];
    reg [2:0]              pv_b_cd;
    reg                    pv_chgrp_done;
    reg [15:0]             pv_div_oh, pv_div_ow;
    reg [15:0]             pv_q_oh   [0:3];
    reg [15:0]             pv_q_ow   [0:3];
    reg [6:0]              pv_q_bch  [0:3];
    reg [3:0]              pv_q_nb   [0:3];
    reg [1:0]              pv_q_wptr, pv_q_rptr;
    reg [2:0]              pv_q_cnt, pv_inflight_cnt;
    // Vector AvgPool/SumPool 3-stage DSP48E2 accumulation pipeline control
    reg                    pv_avg_first_r;
    reg                    pv_avg_s1_vld, pv_avg_s1_clr, pv_avg_s1_sum_snap;
    reg                    pv_avg_s2_vld, pv_avg_s2_clr, pv_avg_s2_sum_snap;
    reg                    pv_avg_s3_sum_snap;
    // Vector Pool reuses racc[0:63] for accumulation and obuf[1023:0] for PPU output.
    // Narrow-channel max-pool fills the 512-bit vector with adjacent output
    // pixels: INT8 4x16ch / 2x32ch, or INT16 2x16ch (32 INT16 lanes = 64B).
    // Each source pixel still uses one wide SRAM read, but comparison, PPU,
    // and writeback are shared by the batch.
    wire [2:0] pool_vec_pix_cap_c =
        (!cfg_int16 && cfg_out_c == 16'd16) ? 3'd4 :
        ((!cfg_int16 && cfg_out_c == 16'd32) || (cfg_int16 && cfg_out_c == 16'd16)) ? 3'd2 : 3'd1;
    reg  [2:0] pool_vec_pix_cap_r;
    reg        pool_vec_multi_r;
    wire [2:0] pool_vec_pix_cap = pool_vec_pix_cap_r;
    wire       pool_vec_multi   = pool_vec_multi_r;

    // ─── Eltwise Add / Mul / Concat state (512-bit vector path only) ───
    reg [14:0] add_M_A, add_M_B;
    reg [5:0]  add_S_A, add_S_B;
    reg signed [15:0] mul_zp_a, mul_zp_b;
    reg               mul_bcast_c;
    reg [31:0] add_elem_cnt;      // Current element index (flat, 32-bit for >64K pools)
    reg [31:0] add_tile_elem_cnt; // Element index within current tile
    // Concat pixel/ch counters (avoids division in writeback)
    reg [15:0] concat_pixel_cnt;  // pixel = elem_cnt / in_c
    reg [15:0] concat_ch_cnt;     // ch = elem_cnt % in_c
    reg [31:0] add_total_elems;   // H * W * C
    reg [2:0]  add_rd_phase;      // SRAM read phasing (up to 0..4 for RD_PIPE=1)
    reg [1:0]  add_param_phase;   // Param read phasing
    reg [1:0]  add_param_idx;     // Which param word (0..3)
    reg [6:0]              add_vec_nch;     // Elements in current Add/Mul/Concat vector chunk (1..64)
    reg [2:0]              add_pf_phase;    // Overlapped next-chunk SRAM prefetch phase (0..4)
    reg                    add_pf_ready;    // Next vector chunk already prefetched into add_vec_a/b
    reg [6:0]              add_pf_nch;      // Elements in prefetched vector chunk (1..64)
    reg [`SRAM_B_WIDTH-1:0] add_vec_a;
    reg [`SRAM_B_WIDTH-1:0] add_vec_b;
    wire is_mul       = (cfg_op_type == 8'd8);
    wire is_mul_bcast = is_mul && mul_bcast_c;
    wire ch_step_mode = is_concat || is_mul_bcast;

    function [2:0] av_beats_m1;
        input [6:0] nch;
        begin
            if (PPU_N == 8) begin
                av_beats_m1 = (nch > 7'd56) ? 3'd7 :
                              (nch > 7'd48) ? 3'd6 :
                              (nch > 7'd40) ? 3'd5 :
                              (nch > 7'd32) ? 3'd4 :
                              (nch > 7'd24) ? 3'd3 :
                              (nch > 7'd16) ? 3'd2 :
                              (nch > 7'd8)  ? 3'd1 : 3'd0;
            end else begin
                av_beats_m1 = (nch > 7'd48) ? 3'd3 :
                              (nch > 7'd32) ? 3'd2 :
                              (nch > 7'd16) ? 3'd1 : 3'd0;
            end
        end
    endfunction

    // ─── Resize state ───
    reg [15:0]             rsz_oh, rsz_ow;
    reg [15:0]             rsz_ch;
    reg [6:0]              rsz_vec_nch;     // Channels in current wide Nearest-Resize group (1..64)
    reg [2:0]              rsz_pf_phase;    // Overlapped next-pixel prefetch phase
    reg                    rsz_pf_ready;
    wire                   rsz_vec_ok = !resize_mode
                                      && (((cfg_out_c << (cfg_int16 ? 1 : 0)) & 16'd3) == 16'd0)
                                      && (cfg_out_c >= 16'd4)
                                      && (({17'd0, cfg_out_c} * 16'd4) <= `PARAM_DEPTH_W);
    reg signed [ACC_W-1:0] rsz_v00, rsz_v01, rsz_v10, rsz_v11;
    reg [7:0]              rsz_frac_h, rsz_frac_w;
    reg [15:0]             rsz_ih0, rsz_iw0, rsz_ih1, rsz_iw1;
    reg [2:0]              rsz_rd_phase;
    reg [1:0]              rsz_wb_phase;
    reg [ACT_ADDR_W-1:0]   rsz_wb_addr;
    reg [1:0]              rsz_wb_bytesel;
    reg [15:0]             rsz_wb_byte;
    // Raster & step accumulators (eliminates online dividers and coordinate multipliers)
    reg [15:0]             tile_oh_r, tile_ow_r;
    reg [31:0]             oc_kd_acc;
    reg [31:0]             dw_grp_ntap_acc;
    reg [31:0]             dw_wgt_elem_acc;
    reg [31:0]             concat_pix_off_acc;
    reg [15:0]             ga_k_base;
    reg [71:0]             rsz_tile_q40_h, rsz_tile_q40_w;
    reg [71:0]             rsz_cur_q40_h,  rsz_cur_q40_w;
    reg [15:0]             rsz_pf_ow;
    reg                    rsz_pf_wrap_r,  rsz_wrap_r;
    // Tile-origin hoist
    reg [15:0]             rsz_tile_ih_origin;  // first input row used by this output tile
    reg [15:0]             rsz_tile_iw_origin;  // first input column used by this output tile
    // Bilinear interp pipeline register (26b INT16 / 16b pure INT8)
    reg signed [RSZ_TOP_W-1:0] rsz_top_r, rsz_bot_r;

    integer i;

    // ─── Combinational 64-bit popcount (6-level adder tree, no loop carry) ───
    function [6:0] popcnt64;
        input [63:0] v;
        integer k;
        reg [1:0] s1 [0:31];
        reg [2:0] s2 [0:15];
        reg [3:0] s3 [0:7];
        reg [4:0] s4 [0:3];
        reg [5:0] s5 [0:1];
        begin
            for (k = 0; k < 32; k = k + 1) s1[k] = {1'b0, v[2*k]} + {1'b0, v[2*k+1]};
            for (k = 0; k < 16; k = k + 1) s2[k] = {1'b0, s1[2*k]} + {1'b0, s1[2*k+1]};
            for (k = 0; k < 8;  k = k + 1) s3[k] = {1'b0, s2[2*k]} + {1'b0, s2[2*k+1]};
            for (k = 0; k < 4;  k = k + 1) s4[k] = {1'b0, s3[2*k]} + {1'b0, s3[2*k+1]};
            for (k = 0; k < 2;  k = k + 1) s5[k] = {1'b0, s4[2*k]} + {1'b0, s4[2*k+1]};
            popcnt64 = {1'b0, s5[0]} + {1'b0, s5[1]};
        end
    endfunction

    // ─── Control & banked-memory write-port wires ───
    // 3-way 5-bit parallel min for grp_pv_w (eliminates two serial 16-bit CARRY4 compares)
    wire [4:0]  grp_px_c5_w   = (|px_remaining[15:5]) ? 5'd16 : px_remaining[4:0];
    wire [15:0] grp_room_w    = out_tile_w - sp_ow;
    wire [4:0]  grp_rm_c5_w   = (!row_dw || |grp_room_w[15:5]) ? 5'd16 : grp_room_w[4:0];
    wire        gpv_pix_le_px = (row_pix <= grp_px_c5_w);
    wire        gpv_pix_le_rm = (row_pix <= grp_rm_c5_w);
    wire        gpv_px_le_rm  = (grp_px_c5_w <= grp_rm_c5_w);
    wire [4:0]  grp_pv_w      = (gpv_pix_le_px && gpv_pix_le_rm) ? row_pix
                              : gpv_px_le_rm                     ? grp_px_c5_w
                                                                 : grp_rm_c5_w;

    // 1-pixel/cycle coordinate stepper wires (registered px_step_wrap_r + 1-adder incremental coords)
    wire [15:0] px_step_nx_oh_w  = px_step_wrap_r ? (px_cur_oh + 16'd1) : px_cur_oh;
    wire [15:0] px_step_nx_ow_w  = px_step_wrap_r ? 16'd0               : (px_cur_ow + 16'd1);
    wire [19:0] px_step_nx_oh_sh = px_step_wrap_r ? (px_cur_oh_sh + {12'd0, cfg_stride_h}) : px_cur_oh_sh;
    wire [19:0] px_step_nx_ow_sw = px_step_wrap_r ? 20'd0 : (px_cur_ow_sw + {12'd0, cfg_stride_w});
    wire signed [18:0] px_step_nx_oh_abs_sh = px_step_wrap_r ? (px_cur_oh_abs_sh + $signed({11'd0, cfg_stride_h})) : px_cur_oh_abs_sh;
    wire signed [18:0] px_step_nx_oh_inb    = px_step_wrap_r ? (px_cur_oh_inb    - $signed({11'd0, cfg_stride_h})) : px_cur_oh_inb;
    wire signed [18:0] px_step_nx_ow_abs_sw = px_step_wrap_r ? org_w_sub_pl_r      : (px_cur_ow_abs_sw + $signed({11'd0, cfg_stride_w}));
    wire signed [18:0] px_step_nx_ow_inb    = px_step_wrap_r ? inw_sub_org_pl_r    : (px_cur_ow_inb    - $signed({11'd0, cfg_stride_w}));
    wire signed [18:0] px_step_nx_ow_inb_m8 = px_step_wrap_r ? inw_sub_org_pl_m8_r : (px_cur_ow_inb_m8 - $signed({11'd0, cfg_stride_w}));
    wire signed [18:0] px_step_nx_ow_inb_m4 = px_step_wrap_r ? inw_sub_org_pl_m4_r : (px_cur_ow_inb_m4 - $signed({11'd0, cfg_stride_w}));
    // Parallel Deconv coordinate pre-adds (breaks px_step_wrap_w -> CARRY4 -> CARRY4 cascade)
    wire signed [18:0] px_dec_oh_c     = dec_org_h_add_pt_r + $signed({3'd0, px_cur_oh});
    wire signed [18:0] px_dec_oh_p1    = dec_org_h_add_pt_r + $signed({3'd0, px_cur_oh}) + 19'sd1;
    wire signed [19:0] px_dec_oh_hi_c  = dec_org_h_hi_r     + $signed({4'd0, px_cur_oh});
    wire signed [19:0] px_dec_oh_hi_p1 = dec_org_h_hi_r     + $signed({4'd0, px_cur_oh}) + 20'sd1;
    wire signed [18:0] px_dec_ow_p1    = dec_org_w_add_pl_r + $signed({3'd0, px_cur_ow}) + 19'sd1;
    wire signed [19:0] px_dec_ow_hi_p1 = dec_org_w_hi_r     + $signed({4'd0, px_cur_ow}) + 20'sd1;
    // Stage-3->4 pre-registered gather sample attributes (removes row_slice & CARRY4 from Stage 4!)
    reg        ga_f_fit0_r;
    reg [6:0]  ga_f_take_b0_r;
    reg [6:0]  ga_f_take_el0_r;
    reg [11:0] ga_f_rem0_r;
    reg        ga_f_rem0_le64_r;
    reg        gs_left_le64_r;

    // Precomputed tile-constant stride products & pad-folded offsets
    // (settled >=1 cycle before any gather/DW/Pool coordinate calculation;
    // removes DSP48E1s and multi-adder chains from G0 critical path).
    reg signed [18:0] inh_add_pt_r;
    reg signed [18:0] inw_add_pl_r;
    reg signed [18:0] inw_add_pl_m8_r;
    reg signed [18:0] inw_add_pl_m4_r;
    reg signed [18:0] org_h_sh_r;
    reg signed [18:0] org_w_sw_r;
    reg signed [18:0] org_h_sub_pt_r;
    reg signed [18:0] org_w_sub_pl_r;
    reg signed [18:0] inh_sub_org_pt_r;
    reg signed [18:0] inw_sub_org_pl_r;
    reg signed [18:0] inw_sub_org_pl_m8_r;
    reg signed [18:0] inw_sub_org_pl_m4_r;
    reg signed [18:0] dec_org_h_add_pt_r;
    reg signed [18:0] dec_org_w_add_pl_r;
    wire signed [18:0] tile_org_h_s19 = external_origin_active
                                      ? {{2{external_origin_h[16]}}, external_origin_h}
                                      : $signed({3'd0, tile_oh_origin});
    wire signed [18:0] tile_org_w_s19 = external_origin_active
                                      ? {{2{external_origin_w[16]}}, external_origin_w}
                                      : $signed({3'd0, tile_ow_origin});
`ifdef TARGET_FPGA_XILINX
    // FPGA-only: map 19x4 tile origin stride multiplies to idle DSP48E2s
    (* use_dsp = "yes" *) wire signed [27:0] org_h_sh_p28 = tile_org_h_s19 * $signed({1'b0, cfg_stride_h});
    (* use_dsp = "yes" *) wire signed [27:0] org_w_sw_p28 = tile_org_w_s19 * $signed({1'b0, cfg_stride_w});
`else
    (* use_dsp = "no" *) wire signed [27:0] org_h_sh_p28 = tile_org_h_s19 * $signed({1'b0, cfg_stride_h});
    (* use_dsp = "no" *) wire signed [27:0] org_w_sw_p28 = tile_org_w_s19 * $signed({1'b0, cfg_stride_w});
`endif
    wire [15:0] giss_ch_bytes_w = (row_dw ? {9'd0, row_nch} : cfg_in_c) << (cfg_int16 ? 1 : 0);
    wire [4:0]  giss_max_1b_w   = (giss_ch_bytes_w <= 16'd7)  ? 5'd8
                                : (giss_ch_bytes_w <= 16'd8)  ? 5'd7
                                : (giss_ch_bytes_w <= 16'd10) ? 5'd6
                                : (giss_ch_bytes_w <= 16'd12) ? 5'd5
                                : (giss_ch_bytes_w <= 16'd15) ? 5'd4
                                : (giss_ch_bytes_w <= 16'd20) ? 5'd3
                                : (giss_ch_bytes_w <= 16'd30) ? 5'd2
                                                              : 5'd1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            inh_add_pt_r       <= 19'sd0;
            inw_add_pl_r       <= 19'sd0;
            inw_add_pl_m8_r    <= 19'sd0;
            inw_add_pl_m4_r    <= 19'sd0;
            org_h_sh_r         <= 19'sd0;
            org_w_sw_r         <= 19'sd0;
            org_h_sub_pt_r     <= 19'sd0;
            org_w_sub_pl_r     <= 19'sd0;
            inh_sub_org_pt_r   <= 19'sd0;
            inw_sub_org_pl_r   <= 19'sd0;
            inw_sub_org_pl_m8_r <= 19'sd0;
            inw_sub_org_pl_m4_r <= 19'sd0;
            dec_org_h_add_pt_r <= 19'sd0;
            dec_org_w_add_pl_r <= 19'sd0;
            giss_max_1beat_r   <= 5'd1;
            cur_tile_vol_r     <= 32'd0;
        end else if (!stall) begin
            inh_add_pt_r       <= $signed({3'd0, cfg_in_h}) + $signed({11'd0, cfg_pad_top});
            inw_add_pl_r       <= $signed({3'd0, cfg_in_w}) + $signed({11'd0, cfg_pad_left});
            inw_add_pl_m8_r    <= $signed({3'd0, cfg_in_w}) + $signed({11'd0, cfg_pad_left}) - 19'sd8;
            inw_add_pl_m4_r    <= $signed({3'd0, cfg_in_w}) + $signed({11'd0, cfg_pad_left}) - 19'sd4;
            org_h_sh_r         <= org_h_sh_p28[18:0];
            org_w_sw_r         <= org_w_sw_p28[18:0];
            org_h_sub_pt_r     <= org_h_sh_r - $signed({11'd0, cfg_pad_top});
            org_w_sub_pl_r     <= org_w_sw_r - $signed({11'd0, cfg_pad_left});
            inh_sub_org_pt_r   <= inh_add_pt_r    - org_h_sh_r;
            inw_sub_org_pl_r   <= inw_add_pl_r    - org_w_sw_r;
            inw_sub_org_pl_m8_r <= inw_add_pl_m8_r - org_w_sw_r;
            inw_sub_org_pl_m4_r <= inw_add_pl_m4_r - org_w_sw_r;
            dec_org_h_add_pt_r <= tile_org_h_s19 + $signed({11'd0, cfg_pad_top});
            dec_org_w_add_pl_r <= tile_org_w_s19 + $signed({11'd0, cfg_pad_left});
            giss_max_1beat_r   <= giss_max_1b_w;
            cur_tile_vol_r     <= cur_tile_vol_w;
        end
    end

    wire [6:0]  pv_max_ch_w     = cfg_int16 ? 7'd32 : 7'd64;
    wire [15:0] pv_rem_ch_w     = cfg_out_c - pool_vec_ch_base;
    wire [6:0]  pv_cur_nch_w    = (pv_rem_ch_w > {9'd0, pv_max_ch_w})
                                ? pv_max_ch_w : pv_rem_ch_w[6:0];
    wire [6:0]  pv_nch0_w       = (cfg_out_c > {9'd0, pv_max_ch_w})
                                ? pv_max_ch_w : cfg_out_c[6:0];
    wire [6:0]  pv_nch_w        = pool_vec_multi ? cfg_out_c[6:0]
                                : pv_cur_nch_w;
    wire [8:0]  pv_tgt_w        = ({2'd0, pv_nch_w} + 9'd3) >> 2;
    wire [8:0]  rv_tgt_w        = ({2'd0, rsz_vec_nch} + 9'd3) >> 2;
    wire [8:0]  dw_param_tgt_w  = ({4'd0, dw_nch} + 9'd3) >> 2;
    wire [PARAM_ADDR_W-1:0] pv_param_base_w = cfg_param_base
        + ((pool_vec_stream && (({17'd0, cfg_out_c} * 16'd4) > `PARAM_DEPTH_W))
           ? {PARAM_ADDR_W{1'b0}}
           : {pool_vec_ch_base[PARAM_ADDR_W-3:0], 2'b00});
    wire [PARAM_ADDR_W-1:0] oc_next_param_base_w =
        (cfg_wgt_per_oc != 0 && (({17'd0, cfg_out_c} << 2) > `PARAM_DEPTH_W))
            ? cfg_param_base
            : (!use_row)
              ? (cfg_param_base + ((oc_group[PARAM_ADDR_W-1:0] << COL_W) << 2))
              : (({17'd0, cfg_out_c} << 2) > `PARAM_DEPTH_W)
                ? cfg_param_base
                : (cfg_param_base + ((oc_group[PARAM_ADDR_W-1:0] << 2) << row_group_sh));
    wire        pc_we_w         = rst_n && pc_rd_pipe[1];
    wire [3:0]  pc_wgrp_w       = pc_rd_idx[1];

    // 4-channel/cycle (512-bit) per-channel parameter cache wrapper (npu_param_cache).
    // Shared 16-lane contiguous-block read port across bg_row_push_blk, S_RSZ_VEC_PPU,
    // and S_DW_PPU_WAIT, plus dedicated 16-lane zp read port for halo_output_pad in row_cap.
    wire [4*PC_W-1:0]     pc_wd_flat_w;
    wire [PC_W*PPU_N-1:0] pc_rd_flat_w;
    wire [ZP_W*PPU_N-1:0] pc_zp_cap_flat_w;

    wire [2:0] pc_bg_rblk_w = (PPU_N == 8)
                            ? ((!use_row)
                               ? ((pool_vec_pix_cap[2] || (cfg_int16 && pool_vec_pix_cap[1])) ? {2'b00, bg_push_sub[0]}
                                  : (pool_vec_pix_cap[1] ? {1'b0, bg_push_sub[1:0]} : bg_push_sub))
                               : ((row_pix_sh == 3'd0) ? bg_push_sub
                                  : (row_pix_sh == 3'd1) ? {1'b0, bg_push_sub[1:0]}
                                  : (row_pix_sh == 3'd2) ? {2'b00, bg_push_sub[0]}
                                                         : 3'd0))
                            : {1'b0, ((!use_row)
                               ? ((pool_vec_pix_cap[2] || (cfg_int16 && pool_vec_pix_cap[1])) ? 2'd0
                                  : (pool_vec_pix_cap[1] ? {1'b0, bg_push_sub[0]} : bg_push_sub[1:0]))
                               : ((row_pix_sh == 3'd0) ? bg_push_sub[1:0]
                                  : (row_pix_sh == 3'd1) ? {1'b0, bg_push_sub[0]}
                                                         : 2'd0))};
    wire [2:0] pc_rblk_w    = bg_push_on               ? pc_bg_rblk_w
                            : (state == S_RSZ_VEC_PPU) ? ((PPU_N == 8) ? vec_ppu_sub : {1'b0, vec_ppu_sub[1:0]})
                                                       : 3'd0;
    wire       pc_rdup8_w   = (PPU_N != 8) && bg_push_on && use_row && (row_pix_sh == 3'd3);
    wire [2:0] pc_zp_sub_w  = (PPU_N == 8)
                            ? ((row_pix_sh == 3'd0) ? row_cap_sub
                               : (row_pix_sh == 3'd1) ? {1'b0, row_cap_sub[1:0]}
                               : (row_pix_sh == 3'd2) ? {2'b00, row_cap_sub[0]}
                                                      : 3'd0)
                            : {1'b0, row_cap_sub[1:0]};

    genvar gp_sb;
    generate
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_pc_wd
            assign pc_wd_flat_w[PC_W*gp_sb +: PC_W] = {
                param_rd_data[128*gp_sb + 64 +: (ACC_W-16)],
                param_rd_data[128*gp_sb + 48 +: 16],
                param_rd_data[128*gp_sb + 32 +: ZP_W],
                param_rd_data[128*gp_sb + 16 +: 6],
                param_rd_data[128*gp_sb +  0 +: 15]
            };
        end
    endgenerate

    wire [2:0] pc_bg_sub_nxt_w = ({1'b0, bg_push_sub} + 4'd1 >= bg_push_tgt)
                               ? 3'd0 : (bg_push_sub + 3'd1);
    wire [2:0] pc_bg_rblk_nxt_w = (PPU_N == 8)
                            ? ((!use_row)
                               ? ((pool_vec_pix_cap[2] || (cfg_int16 && pool_vec_pix_cap[1])) ? {2'b00, pc_bg_sub_nxt_w[0]}
                                  : (pool_vec_pix_cap[1] ? {1'b0, pc_bg_sub_nxt_w[1:0]} : pc_bg_sub_nxt_w))
                               : ((row_pix_sh == 3'd0) ? pc_bg_sub_nxt_w
                                  : (row_pix_sh == 3'd1) ? {1'b0, pc_bg_sub_nxt_w[1:0]}
                                  : (row_pix_sh == 3'd2) ? {2'b00, pc_bg_sub_nxt_w[0]}
                                                         : 3'd0))
                            : {1'b0, ((!use_row)
                               ? ((pool_vec_pix_cap[2] || (cfg_int16 && pool_vec_pix_cap[1])) ? 2'd0
                                  : (pool_vec_pix_cap[1] ? {1'b0, pc_bg_sub_nxt_w[0]} : pc_bg_sub_nxt_w[1:0]))
                               : ((row_pix_sh == 3'd0) ? pc_bg_sub_nxt_w[1:0]
                                  : (row_pix_sh == 3'd1) ? {1'b0, pc_bg_sub_nxt_w[0]}
                                                         : 2'd0))};
    wire [6:0] pc_rv_nb7_w     = (PPU_N == 8) ? ((rsz_vec_nch + 7'd7) >> 3)
                                              : ((rsz_vec_nch + 7'd15) >> 4);
    wire [3:0] pc_rv_nb_w      = (pc_rv_nb7_w == 7'd0) ? 4'd1 : pc_rv_nb7_w[3:0];
    wire [2:0] pc_rsz_sub_nxt_w = ({1'b0, vec_ppu_sub} + 4'd1 >= pc_rv_nb_w)
                                ? 3'd0 : (vec_ppu_sub + 3'd1);
    wire [2:0] pc_rblk_nxt_w   = bg_push_on               ? pc_bg_rblk_nxt_w
                               : (state == S_RSZ_VEC_PPU) ? ((PPU_N == 8) ? pc_rsz_sub_nxt_w : {1'b0, pc_rsz_sub_nxt_w[1:0]})
                                                          : 3'd0;
    wire [2:0] pc_rcap_sub_nxt_w = (row_ppu && !row_drain && ppu_vout_w[0])
                                 ? (({1'b0, row_cap_sub} + 4'd1 >= row_cap_tgt) ? 3'd0 : (row_cap_sub + 3'd1))
                                 : row_cap_sub;
    wire [2:0] pc_zp_sub_nxt_w = (PPU_N == 8)
                               ? ((row_pix_sh == 3'd0) ? pc_rcap_sub_nxt_w
                                  : (row_pix_sh == 3'd1) ? {1'b0, pc_rcap_sub_nxt_w[1:0]}
                                  : (row_pix_sh == 3'd2) ? {2'b00, pc_rcap_sub_nxt_w[0]}
                                                         : 3'd0)
                               : {1'b0, pc_rcap_sub_nxt_w[1:0]};

    npu_param_cache #(
        .PC_W   (PC_W),
        .PPU_N  (PPU_N),
        .ZP_LSB (21),
        .ZP_W   (ZP_W)
    ) u_param_cache (
        .clk            (clk),
        .stall          (stall),
        .we             (pc_we_w && !stall),
        .wgrp           (pc_wgrp_w),
        .wdata_flat     (pc_wd_flat_w),
        .rblk           (pc_rblk_w),
        .rblk_nxt       (pc_rblk_nxt_w),
        .rdup8          (pc_rdup8_w),
        // Row packing is stable before the first push. Non-row cache users
        // (pool, resize and streaming DW) always read the native rows.
        .rdup8_nxt      (use_row && (row_pix_sh == 3'd3)),
        .zp_cap_sub     (pc_zp_sub_w),
        .zp_cap_sub_nxt (pc_zp_sub_nxt_w),
        .rdata_flat     (pc_rd_flat_w),
        .zp_cap_flat    (pc_zp_cap_flat_w)
    );

    // ─── Banked Row Memories (64 independent single-write-port banks) ───
    wire        wrow_we_any_w = rst_n && wst_f_vld[2];
    wire [5:0]  wrow_wr_k_w   = wst_f_k[2][5:0];
    wire [6:0]  wrow_wr_c0_w  = wst_f_c0[2];
    wire [6:0]  wrow_wr_nch_w = wst_f_nch[2];
    wire [1:0]  wrow_wr_sk_w  = wst_f_skip[2];

    // OC-major / stream DW reuses wrow_b[0..31][0..63] (8 channels × up to 256 taps),
    // eliminating the external 8×256×16-bit async-reset npu_dw_bank register array.
    wire        dw_wgt_we_w   = rst_n && (state == S_DW_WGT_LOAD)
                             && (dw_init_phase == 2'd2) && (dw_wgt_wait == 2'd2);
    wire [1:0]  dw_wgt_bs16_w = {dw_cnt[0], 1'b0} + dw_wgt_bsel_base;
    wire [1:0]  dw_wgt_bs8_w  = dw_cnt[1:0] + dw_wgt_bsel_base;
    wire [31:0] wgt_rd_word_w = (`WGT_ALIGN_64B != 0)
                              ? wgt_rd_data[32*wgt_rd_widx_d2 +: 32]
                              : wgt_rd_data[31:0];
    wire signed [DATA_W-1:0] dw_wgt_val_w;
    generate
        if (HAS_INT16 != 0) begin : g_dw_wgt_i16
            assign dw_wgt_val_w = cfg_int16
                ? (dw_wgt_bs16_w[1] ? $signed(wgt_rd_word_w[31:16]) : $signed(wgt_rd_word_w[15:0]))
                : ((dw_wgt_bs8_w == 2'd0) ? {{8{wgt_rd_word_w[7]}},  wgt_rd_word_w[7:0]}  :
                   (dw_wgt_bs8_w == 2'd1) ? {{8{wgt_rd_word_w[15]}}, wgt_rd_word_w[15:8]} :
                   (dw_wgt_bs8_w == 2'd2) ? {{8{wgt_rd_word_w[23]}}, wgt_rd_word_w[23:16]} :
                                            {{8{wgt_rd_word_w[31]}}, wgt_rd_word_w[31:24]});
        end else begin : g_dw_wgt_i8
            assign dw_wgt_val_w = (dw_wgt_bs8_w == 2'd0) ? $signed(wgt_rd_word_w[7:0])   :
                                  (dw_wgt_bs8_w == 2'd1) ? $signed(wgt_rd_word_w[15:8])  :
                                  (dw_wgt_bs8_w == 2'd2) ? $signed(wgt_rd_word_w[23:16]) :
                                                           $signed(wgt_rd_word_w[31:24]);
        end
    endgenerate

    // Stage-3 -> Stage-4 pre-registered gather sample attributes (removes row_slice
    // and 16-bit CARRY4 compare from Stage 4 abuf/avec write-enable and gs_e/gs_left!)
    wire [11:0] ga_s3_totb_w    = cfg_int16 ? {ga_f_nelt[3], 1'b0} : {1'b0, ga_f_nelt[3]};
    wire [6:0]  ga_s3_avail7_w  = 7'd64 - {5'd0, ga_f_skip[3][1:0]};
    wire        ga_s3_fit0_w    = !(|ga_s3_totb_w[11:7]) && (ga_s3_totb_w[6:0] <= ga_s3_avail7_w);
    wire [6:0]  ga_s3_take_b0_w = ga_s3_fit0_w ? ga_s3_totb_w[6:0] : ga_s3_avail7_w;
    wire [6:0]  ga_s3_take_el0_w= cfg_int16 ? {1'b0, ga_s3_take_b0_w[6:1]} : ga_s3_take_b0_w;
    wire [11:0] ga_s3_rem0_w    = ga_s3_totb_w - {5'd0, ga_s3_avail7_w};

    wire        ga_smp_en_w       = rst_n && ga_f_vld[4];
    wire        gs_fit_w          = gs_cont_r ? gs_left_le64_r : ga_f_fit0_r;
    wire [6:0]  gs_take_b7_w      = gs_cont_r
                                  ? (gs_left_le64_r ? gs_left[6:0] : 7'd64)
                                  : ga_f_take_b0_r;
    wire [6:0]  gs_take_el_w      = gs_cont_r
                                  ? (gs_left_le64_r ? (cfg_int16 ? {1'b0, gs_left[6:1]} : gs_left[6:0])
                                                    : (cfg_int16 ? 7'd32 : 7'd64))
                                  : ga_f_take_el0_r;
    wire [15:0] gs_left_nxt_w     = gs_cont_r ? (gs_left - 16'd64) : {4'd0, ga_f_rem0_r};
    wire        gs_left_le64_nxt_w= gs_cont_r ? (gs_left <= 16'd128) : ga_f_rem0_le64_r;
    // Zero-DSP incremental tap*in_c accumulators (gs_t_inc_r for Conv, dwl_tap_inc_r for DW).
    // Since row_pix_sh is in {0..3} and row_bank_sh = 10 - row_pix_sh >= 7 ALWAYS,
    // ((ga_bank << row_pix_sh) + gs_p) << row_bank_sh has bits [6:0] identically 0!
    // Splitting bits [6:0] out removes row_pix_sh/ga_bank/gs_p and 2 CARRY4s from
    // act_rot_b -> rotl512_b -> abuf_mem/avec_mem!
    wire [3:0] gs_bank_p_hi_w =
        (row_pix_sh == 3'd0) ? {ga_bank, 3'd0} :
        (row_pix_sh == 3'd1) ? {ga_bank, gs_p[0],   2'd0} :
        (row_pix_sh == 3'd2) ? {ga_bank, gs_p[1:0], 1'd0} :
                               {ga_bank, gs_p[2:0]};
    wire [6:0] gs_dbase_lo7_w  = row_dw ? ga_f_base[4] : gs_t_inc_r[6:0];
    wire [3:0] gs_dbase_hi4_w  = row_dw ? 4'd0 : (gs_bank_p_hi_w + gs_t_inc_r[10:7]);
    wire [7:0] gs_dst0_lo7_c_w = {1'b0, gs_dbase_lo7_w} + {1'b0, gs_e[6:0]};
    wire [10:0] gs_dst0_w      = { gs_dbase_hi4_w + gs_e[10:7] + {3'd0, gs_dst0_lo7_c_w[7]},
                                   gs_dst0_lo7_c_w[6:0] };

`ifndef TARGET_FPGA_XILINX
    wire [15:0] mac_koff_w    = {5'd0, mac_koff_r};
`endif
    wire        wrow_q_stale_w;
    wire        avec_q_stale_w;
    wire        mac_step_go_w = (!wrow_q_stale_w) && (row_dw
        ? ((!avec_q_stale_w) && (dw_col_mode ? (dw_col_diff_r > {3'd0, dw_mac_fw})
                                             : (dw_stream_1p ? (dw_1p_smp_w > 16'sd0) : (gs_t > row_ki))))
        : (row_ki < wst_sk || row_wfit));

    wire [3:0]  dw_slot_m_w   = dw_col_mode ? {dw_cur_col_w[1:0], dw_mac_fh[1:0]}
                              : (dw_stream_1p ? dw_mac_seq[3:0] : row_ki[3:0]);
    wire [5:0]  wgt_k_m_w     = dw_col_mode ? ({3'd0, dw_mac_fh, 1'b0} + {4'd0, dw_mac_fh} + {4'd0, dw_mac_fw})
                              : row_ki[5:0];
`ifdef TARGET_FPGA_XILINX
    // 1-cycle lookahead read addresses for Xilinx SDP BRAM wrow_bram & avec_bram
    // (mirrors abuf_bram's zero-stall synchronous prefetch).
    wire [1:0]  dw_mac_fh_nxt_w     = (dw_mac_fh < 2'd2) ? (dw_mac_fh + 2'd1) : 2'd0;
    wire [1:0]  dw_mac_fw_nxt_w     = (dw_mac_fh < 2'd2) ? dw_mac_fw : (dw_mac_fw + 2'd1);
    wire [5:0]  wgt_k_adv_w         = (row_dw && dw_col_mode)
        ? ({3'd0, dw_mac_fh_nxt_w, 1'b0} + {4'd0, dw_mac_fh_nxt_w} + {4'd0, dw_mac_fw_nxt_w})
        : (row_ki[5:0] + 6'd1);
    wire [5:0]  wrow_raddr_hi_nxt_w =
        (state == S_ROW_FILL) ? row_ki[5:0] :
        (state == S_ROW_MAC)  ? (mac_step_go_w ? wgt_k_adv_w : wgt_k_m_w) :
                                6'd0;
    wire [5:0]  dw_tap_nxt_w        = (state == S_DW_ACT_STREAM)
        ? (dw_ret_vld ? (dw_ret_last ? 6'd0 : (dw_tap_idx[5:0] + 6'd1)) : dw_tap_idx[5:0])
        : 6'd0;
    wire [5:0]  wrow_raddr_lo_nxt_w =
        ((state == S_DW_ACT_STREAM) || (state == S_DW_COMPUTE) || (state == S_DW_PPU_WAIT))
        ? dw_tap_nxt_w : wrow_raddr_hi_nxt_w;

    wire [1:0]  dw_col_push_nxt_w   = (sp_ow + 16'd1 >= out_tile_w)
                                    ? (dw_col_mac[1:0] + 2'd3)
                                    : (dw_col_mac[1:0] + 2'd1);
    wire [3:0]  avec_push_nxt_w     = dw_col_mode ? {dw_col_push_nxt_w, 2'b00}
                                                  : (dw_mac_seq[3:0] + 4'd1);
    wire [1:0]  dw_cur_col_adv_w    = dw_col_mac[1:0] + dw_mac_fw_nxt_w;
    wire [3:0]  avec_adv_w          = dw_col_mode  ? {dw_cur_col_adv_w, dw_mac_fh_nxt_w}
                                    : dw_stream_1p ? (dw_mac_seq[3:0] + 4'd1)
                                                   : (row_ki[3:0] + 4'd1);
    wire [3:0]  avec_raddr_nxt_w    =
        (state == S_ROW_PUSH) ? avec_push_nxt_w :
        (state == S_ROW_MAC)  ? (mac_step_go_w ? avec_adv_w : dw_slot_m_w) :
                                4'd0;

    // 1-cycle cross-port SDP BRAM write-during-read guard (avoids stale read
    // when writer and 1-cycle lookahead reader hit the exact same slot).
    wire        wrow_wr_hit_w = (wrow_we_any_w && ((wrow_wr_k_w == wrow_raddr_hi_nxt_w)
                                                || (wrow_wr_k_w == wrow_raddr_lo_nxt_w)))
                             || (dw_wgt_we_w   &&  (dw_cnt[5:0] == wrow_raddr_lo_nxt_w));
    wire        avec_wr_hit_w = ga_smp_en_w && row_dw && (ga_f_slot[4] == avec_raddr_nxt_w);

    reg         wrow_q_stale_r;
    reg         avec_q_stale_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wrow_q_stale_r <= 1'b0;
            avec_q_stale_r <= 1'b0;
        end else if (!stall) begin
            wrow_q_stale_r <= wrow_wr_hit_w;
            avec_q_stale_r <= avec_wr_hit_w;
        end
    end
    assign wrow_q_stale_w = wrow_q_stale_r;
    assign avec_q_stale_w = avec_q_stale_r;
`else
    assign wrow_q_stale_w = 1'b0;
    assign avec_q_stale_w = 1'b0;
    // Share the single read port on wrow_mem[0:31] between row-engine MAC and DW fallback
    // (mutually exclusive states), cutting wrow_mem[0:31] LUTRAM usage by 4x on Xilinx.
    wire [5:0]  wrow_raddr_lo_w = (state == S_DW_ACT_STREAM) ? dw_tap_idx[5:0] : wgt_k_m_w;
    // Replicate abuf_rd_a across 8 lane groups (8 lanes/group) to cut per-bit
    // fanout from 1,152 down to 144. Since row_pix_sh is in {0..3} and
    // row_bank_sh = 10 - row_pix_sh >= 7, a_full[10:6] is a carry-free bit
    // concatenation (zero CARRY4s, 1 LUT6 level) instead of an 11-bit adder.
    wire [4:0] abuf_rd_a_grp [0:7][0:7];
    genvar gag, gl;
    generate
        for (gag = 0; gag < 8; gag = gag + 1) begin : g_abuf_addr_grp
            for (gl = 0; gl < 8; gl = gl + 1) begin : g_abuf_addr
                assign abuf_rd_a_grp[gag][gl] =
                    (row_pix_sh == 3'd0) ? {mac_bank, mac_koff_r[9:6]} :
                    (row_pix_sh == 3'd1) ? {mac_bank, gl[0],   mac_koff_r[8:6]} :
                    (row_pix_sh == 3'd2) ? {mac_bank, gl[1:0], mac_koff_r[7:6]} :
                                           {mac_bank, gl[2:0], mac_koff_r[6]};
            end
        end
    endgenerate
`endif

    // 6-stage 512-bit byte left-rotator (shared across all 64 row lanes)
    function [511:0] rotl512_b;
        input [511:0] din;
        input [5:0]   sh;
        reg   [511:0] s0, s1, s2, s3, s4;
        begin
            s0        = sh[0] ? {din[503:0], din[511:504]} : din;
            s1        = sh[1] ? { s0[495:0],  s0[511:496]} : s0;
            s2        = sh[2] ? { s1[479:0],  s1[511:480]} : s1;
            s3        = sh[3] ? { s2[447:0],  s2[511:448]} : s2;
            s4        = sh[4] ? { s3[383:0],  s3[511:384]} : s3;
            rotl512_b = sh[5] ? { s4[255:0],  s4[511:256]} : s4;
        end
    endfunction

    // 4-stage 512-bit word left-rotator (S2: CH_ALIGN_4B=1, sh[5:2] only)
    function [511:0] rotl512_w;
        input [511:0] din;
        input [3:0]   sh;
        reg   [511:0] s0, s1, s2;
        begin
            s0        = sh[0] ? {din[479:0], din[511:480]} : din;
            s1        = sh[1] ? { s0[447:0],  s0[511:448]} : s0;
            s2        = sh[2] ? { s1[383:0],  s1[511:384]} : s1;
            rotl512_w = sh[3] ? { s2[255:0],  s2[511:256]} : s2;
        end
    endfunction

    // S1 (WGT_ALIGN_64B=1): power-of-two K-step byte slot (8/16/32/64B; or 128B = 2x64B
    // beats when INT16 & row_nch > 32) packed inside 64B-aligned weight beats; replaces
    // 6-stage 512b rotl512_b (~3K LUT) with a tiered ~320-LUT slice mux.
    wire [7:0]   row_nch_b_w      = cfg_int16 ? {row_nch, 1'b0} : {1'b0, row_nch};
    wire         row_wgt_2beat_w  = (row_nch_b_w > 8'd64);
    wire [6:0]   row_wgt_slot_b_w = (row_nch_b_w > 8'd32) ? 7'd64
                                  : (row_nch_b_w > 8'd16) ? 7'd32
                                  : (row_nch_b_w > 8'd8)  ? 7'd16
                                                          : 7'd8;
    wire [511:0] wgt_aln_w;
    generate
        if (`WGT_ALIGN_64B != 0) begin : g_wgt_aln_a64
            wire [2:0] wsl = wst_f_off3[2];
            genvar wb_i;
            for (wb_i = 0; wb_i < 64; wb_i = wb_i + 1) begin : g_wby
                if (wb_i >= 32) begin : g_hi32
                    assign wgt_aln_w[8*wb_i +: 8] = wgt_rd_data[8*wb_i +: 8];
                end else if (wb_i >= 16) begin : g_mid16
                    assign wgt_aln_w[8*wb_i +: 8] = wsl[2]
                        ? wgt_rd_data[8*(wb_i + 32) +: 8]
                        : wgt_rd_data[8*wb_i        +: 8];
                end else if (wb_i >= 8) begin : g_mid8
                    assign wgt_aln_w[8*wb_i +: 8] =
                        (wsl[2:1] == 2'd0) ? wgt_rd_data[8*wb_i        +: 8] :
                        (wsl[2:1] == 2'd1) ? wgt_rd_data[8*(wb_i + 16) +: 8] :
                        (wsl[2:1] == 2'd2) ? wgt_rd_data[8*(wb_i + 32) +: 8] :
                                             wgt_rd_data[8*(wb_i + 48) +: 8];
                end else begin : g_lo8
                    assign wgt_aln_w[8*wb_i +: 8] = wgt_rd_data[8*{wsl, wb_i[2:0]} +: 8];
                end
            end
        end else begin : g_wgt_aln_generic
            // Fold 0..3-byte right-skip directly into the 6-stage cyclic left-rotator:
            // every written byte satisfies (byte_idx + skip < 64), so rotl(din, rot - skip)
            // is bit-exact for all enabled lanes and eliminates two 512-bit 4:1 skip muxes.
            wire [5:0] wgt_rot_b = (cfg_int16 ? {wrow_wr_c0_w[4:0], 1'b0} : wrow_wr_c0_w[5:0])
                                 - {4'd0, wrow_wr_sk_w};
            assign wgt_aln_w = rotl512_b(wgt_rd_data, wgt_rot_b);
        end
    endgenerate

    wire [5:0]   act_rot_b_base = cfg_int16 ? {gs_dst0_w[4:0], 1'b0} : gs_dst0_w[5:0];
`ifdef TARGET_FPGA_XILINX
    // Fuse the 8-byte chunk rotation by pb=gs_dst0_w[9:7] directly into rotl512_b
    // for Conv (!row_dw) writes to the 16-BRAM abuf_mem (0 extra LUTs for blk0).
    wire [5:0]   act_rot_b_pre  = row_dw ? act_rot_b_base
                                : {(act_rot_b_base[5:3] + gs_dst0_w[9:7]), act_rot_b_base[2:0]};
`else
    wire [5:0]   act_rot_b_pre  = act_rot_b_base;
`endif
    wire [5:0]   act_rot_b      = (`CH_ALIGN_4B != 0)
                                ? {act_rot_b_pre[5:2], 2'b00}
                                : (act_rot_b_pre - {4'd0, ga_f_skip[4][1:0]});
    wire [511:0] act_aln_w      = (`CH_ALIGN_4B != 0)
                                ? rotl512_w(act_rd_data, act_rot_b_pre[5:2])
                                : rotl512_b(act_rd_data, act_rot_b);
    // Hoist zero-point padding onto the 512-bit beat BEFORE 64x16b sign-extension
    // (shared by avec_bram and abuf_bram; removes duplicate 512b + 1,024b pad muxes
    // on both FPGA and ASIC with zero cycle or functional change).
    wire [511:0] act_pad512_w;
    wire signed [DATA_W-1:0] act_pad_val_w;
    generate
        if (HAS_INT16 != 0) begin : g_pad_i16
            assign act_pad512_w  = cfg_int16 ? {32{cfg_in_zp}} : {64{cfg_in_zp[7:0]}};
            assign act_pad_val_w = cfg_int16 ? $signed(cfg_in_zp) : {{8{cfg_in_zp[7]}}, cfg_in_zp[7:0]};
        end else begin : g_pad_i8
            assign act_pad512_w  = {64{cfg_in_zp[7:0]}};
            assign act_pad_val_w = $signed(cfg_in_zp[7:0]);
        end
    endgenerate
    wire [511:0] act_beat_w = ga_f_pad[4] ? act_pad512_w : act_aln_w;

    wire [ROW_N-1:0]         wrow_we_vec_w;
    wire signed [DATA_W-1:0] wrow_wd_vec_w [0:ROW_N-1];
    wire [ROW_N-1:0]         avec_we_vec_w;
    wire signed [DATA_W-1:0] avec_wd_vec_w [0:ROW_N-1];
    wire [5:0]               wrow_wa_lo_w = dw_wgt_we_w ? dw_cnt[5:0] : wrow_wr_k_w;
    // Shared range endpoints (2x 7-bit adders replace 128 per-lane subtractors+CARRY8s
    // across both FPGA and ASIC with identical bit-exact write masks).
    wire [6:0]               wrow_wr_end_w = wrow_wr_c0_w + wrow_wr_nch_w;
    wire [6:0]               gs_end_w      = {1'b0, gs_dst0_w[5:0]} + gs_take_el_w;

    genvar gb;
    generate
        for (gb = 0; gb < ROW_N; gb = gb + 1) begin : g_row_lanes
            wire signed [DATA_W-1:0] wrow_din_w;
            wire signed [DATA_W-1:0] act_din_w;
            if (HAS_INT16 != 0) begin : g_lane_din_i16
                assign wrow_din_w = cfg_int16
                    ? $signed(wgt_aln_w[16*gb[4:0] +: 16])
                    : {{8{wgt_aln_w[8*gb + 7]}}, wgt_aln_w[8*gb +: 8]};
                assign act_din_w  = cfg_int16
                    ? $signed(act_beat_w[16*gb[4:0] +: 16])
                    : {{8{act_beat_w[8*gb + 7]}}, act_beat_w[8*gb +: 8]};
            end else begin : g_lane_din_i8
                assign wrow_din_w = $signed(wgt_aln_w[8*gb +: 8]);
                assign act_din_w  = $signed(act_beat_w[8*gb +: 8]);
            end
            /* verilator lint_off CMPCONST */
            wire act_ge_start_l = (gb[5:0] >= gs_dst0_w[5:0]);
            wire act_lt_end_l   = (gb[5:0] <  gs_end_w[5:0]);
            /* verilator lint_on CMPCONST */
            wire act_hit_w      = gs_take_el_w[6] ? 1'b1
                                : gs_end_w[6]     ? (act_ge_start_l || act_lt_end_l)
                                                  : (act_ge_start_l && act_lt_end_l);

            // Unified single-write-port mux (hoisted outside always so synthesis
            // infers 1W1R instead of 3x replicated multi-write-port RAM on lanes 0..31).
            wire wrow_dw_hit_l = (gb < 32) && dw_wgt_we_w
                              && (gb[2:0] == dw_ch_idx[2:0]) && (gb[4:3] == dw_cnt[7:6]);
            wire wrow_rg_hit_l = wrow_we_any_w && !dw_wgt_we_w
                              && (gb[6:0] >= wrow_wr_c0_w)
                              && (gb[6:0] <  wrow_wr_end_w);
            assign wrow_we_vec_w[gb] = wrow_dw_hit_l || wrow_rg_hit_l;
            assign wrow_wd_vec_w[gb] = ((gb < 32) && dw_wgt_we_w) ? dw_wgt_val_w : wrow_din_w;
            assign avec_we_vec_w[gb] = ga_smp_en_w && row_dw && act_hit_w;
            assign avec_wd_vec_w[gb] = act_din_w;

`ifndef TARGET_FPGA_XILINX
            reg signed [DATA_W-1:0] wrow_mem [0:WROW_K-1];
            reg signed [DATA_W-1:0] avec_mem [0:15];
            reg signed [DATA_W-1:0] abuf_mem [0:(ABUF_WORDS/ROW_N)-1];

            if (gb < 32) begin : g_wrow_rd_lo
                assign wrow_rd_w[gb] = wrow_mem[wrow_raddr_lo_w];
            end else begin : g_wrow_rd_hi
                assign wrow_rd_w[gb] = wrow_mem[wgt_k_m_w];
            end
            assign avec_rd_w[gb] = avec_mem[dw_slot_m_w];
            assign abuf_rd_w[gb] = { abuf_mem[abuf_rd_a_grp[gb[5:3]][7]], abuf_mem[abuf_rd_a_grp[gb[5:3]][6]],
                                     abuf_mem[abuf_rd_a_grp[gb[5:3]][5]], abuf_mem[abuf_rd_a_grp[gb[5:3]][4]],
                                     abuf_mem[abuf_rd_a_grp[gb[5:3]][3]], abuf_mem[abuf_rd_a_grp[gb[5:3]][2]],
                                     abuf_mem[abuf_rd_a_grp[gb[5:3]][1]], abuf_mem[abuf_rd_a_grp[gb[5:3]][0]] };

            wire [5:0]  wrow_wa_l      = (gb < 32) ? wrow_wa_lo_w : wrow_wr_k_w;
            wire [4:0]  abuf_wr_row_w  = gs_dst0_w[10:6] + {4'd0, !act_ge_start_l};

            always @(posedge clk) begin
                if (!stall && wrow_we_vec_w[gb])
                    wrow_mem[wrow_wa_l] <= wrow_wd_vec_w[gb];
            end

            always @(posedge clk) begin
                if (!stall && avec_we_vec_w[gb])
                    avec_mem[ga_f_slot[4]] <= avec_wd_vec_w[gb];
            end

            always @(posedge clk) begin
                if (!stall && ga_smp_en_w && !row_dw) begin
                    if (act_hit_w)
                        abuf_mem[abuf_wr_row_w] <= act_din_w;
                end
            end
`endif
        end
    endgenerate

`ifdef TARGET_FPGA_XILINX
    // ─── FPGA-targeted Byte-Enabled SDP BRAMs for wrow_mem & avec_mem ───
    // Replaces 3,208+ LUTRAMs (wrow_mem 64x64x16b + avec_mem 64x16x16b) with
    // 32 RAMB36 SDP tiles (16 tiles in pure INT8), using 1-cycle lookahead
    // read addresses + 1-bit collision guard for zero-LUTRAM storage.
    localparam WROW_BRAMS = (HAS_INT16 != 0) ? 16 : 8;
    genvar gm_w, gl_w;
    generate
        for (gm_w = 0; gm_w < WROW_BRAMS; gm_w = gm_w + 1) begin : g_wrow_bram
            wire [5:0]  wr_wa_m = (gm_w < (WROW_BRAMS / 2)) ? wrow_wa_lo_w        : wrow_wr_k_w;
            wire [5:0]  wr_ra_m = (gm_w < (WROW_BRAMS / 2)) ? wrow_raddr_lo_nxt_w : wrow_raddr_hi_nxt_w;
            wire [7:0]  wr_bwe_m;
            wire [63:0] wr_wd_m;
            wire [7:0]  av_bwe_m;
            wire [63:0] av_wd_m;

            (* ram_style = "block" *) reg [63:0] wrow_bram [0:WROW_K-1];
            (* ram_style = "block" *) reg [63:0] avec_bram [0:15];
            reg [63:0] wrow_q_r;
            reg [63:0] avec_q_r;

            // synopsys translate_off
            integer wi_init;
            initial begin
                wrow_q_r = 64'd0;
                avec_q_r = 64'd0;
                for (wi_init = 0; wi_init < WROW_K; wi_init = wi_init + 1)
                    wrow_bram[wi_init] = 64'd0;
                for (wi_init = 0; wi_init < 16; wi_init = wi_init + 1)
                    avec_bram[wi_init] = 64'd0;
            end
            // synopsys translate_on

            if (HAS_INT16 != 0) begin : g_wb_i16
                for (gl_w = 0; gl_w < 4; gl_w = gl_w + 1) begin : g_lane4
                    assign wr_bwe_m[2*gl_w  +: 2]  = {2{wrow_we_vec_w[4*gm_w + gl_w]}};
                    assign wr_wd_m[16*gl_w  +: 16] = wrow_wd_vec_w[4*gm_w + gl_w];
                    assign av_bwe_m[2*gl_w  +: 2]  = {2{avec_we_vec_w[4*gm_w + gl_w]}};
                    assign av_wd_m[16*gl_w  +: 16] = avec_wd_vec_w[4*gm_w + gl_w];
                    assign wrow_rd_w[4*gm_w + gl_w] = $signed(wrow_q_r[16*gl_w +: 16]);
                    assign avec_rd_w[4*gm_w + gl_w] = $signed(avec_q_r[16*gl_w +: 16]);
                end
            end else begin : g_wb_i8
                for (gl_w = 0; gl_w < 8; gl_w = gl_w + 1) begin : g_lane8
                    assign wr_bwe_m[gl_w]          = wrow_we_vec_w[8*gm_w + gl_w];
                    assign wr_wd_m[8*gl_w   +: 8]  = wrow_wd_vec_w[8*gm_w + gl_w];
                    assign av_bwe_m[gl_w]          = avec_we_vec_w[8*gm_w + gl_w];
                    assign av_wd_m[8*gl_w   +: 8]  = avec_wd_vec_w[8*gm_w + gl_w];
                    assign wrow_rd_w[8*gm_w + gl_w] = $signed(wrow_q_r[8*gl_w +: 8]);
                    assign avec_rd_w[8*gm_w + gl_w] = $signed(avec_q_r[8*gl_w +: 8]);
                end
            end

            integer bi_w, bi_a;
            always @(posedge clk) begin
                if (!stall) begin
                    for (bi_w = 0; bi_w < 8; bi_w = bi_w + 1) begin
                        if (wr_bwe_m[bi_w])
                            wrow_bram[wr_wa_m][8*bi_w +: 8] <= wr_wd_m[8*bi_w +: 8];
                    end
                    wrow_q_r <= wrow_bram[wr_ra_m];
                end
            end

            always @(posedge clk) begin
                if (!stall) begin
                    for (bi_a = 0; bi_a < 8; bi_a = bi_a + 1) begin
                        if (av_bwe_m[bi_a])
                            avec_bram[ga_f_slot[4]][8*bi_a +: 8] <= av_wd_m[8*bi_a +: 8];
                    end
                    avec_q_r <= avec_bram[avec_raddr_nxt_w];
                end
            end
        end
    endgenerate
`endif

    // ─── Combinational datapath wires for WGT/ACT issue & output packing ───
    // Keeping these pure wires outside always @(posedge clk) prevents Yosys
    // ProcessGenerator from multiplying CaseRules across sequential blocks.
    wire [15:0] wiss_ahead_w   = wst_ik - row_ki;
    wire        wiss_go_w      = (wst_ik < wst_kend) && (wiss_ahead_w < WROW_K[15:0]);
    wire [1:0]  wiss_boff_w    = wst_iss_byte[1:0];
    wire [7:0]  wiss_rem_b_w   = cfg_int16 ? {wst_rem_ch_r, 1'b0} : {1'b0, wst_rem_ch_r};
    wire [7:0]  wiss_avail_b_w = 8'd64 - {6'd0, wiss_boff_w};
    wire [6:0]  wiss_avail_ch_w = cfg_int16 ? wiss_avail_b_w[7:1] : wiss_avail_b_w[6:0];
    wire        wiss_kend_w    = (wiss_rem_b_w <= wiss_avail_b_w);
    wire [7:0]  wiss_take_b_w  = wiss_kend_w ? wiss_rem_b_w : wiss_avail_b_w;
    wire [6:0]  wiss_take_ch_w = cfg_int16 ? wiss_take_b_w[7:1] : wiss_take_b_w[6:0];

    // 1-beat/cycle pipelined DW weight issue wires (shared wst_f_* 2-stage pipe)
    wire [31:0] dwl_elem_w      = dwl_tap_inc_r
                                + ({16'd0, oc_group} << 6) + {25'd0, wst_ic};
    wire [31:0] dwl_boff_w      = cfg_int16 ? (dwl_elem_w << 1) : dwl_elem_w;
    wire [1:0]  dwl_iss_b2_w    = dwl_boff_w[1:0];
    wire [7:0]  dwl_iss_rem_b   = cfg_int16 ? {wst_rem_ch_r, 1'b0} : {1'b0, wst_rem_ch_r};
    wire [7:0]  dwl_iss_avail_b = 8'd64 - {6'd0, dwl_iss_b2_w};
    wire [6:0]  dwl_iss_avail_ch = cfg_int16 ? dwl_iss_avail_b[7:1] : dwl_iss_avail_b[6:0];
    wire        dwl_iss_kend_w  = (dwl_iss_rem_b <= dwl_iss_avail_b);
    wire [7:0]  dwl_iss_take_b  = dwl_iss_kend_w ? dwl_iss_rem_b : dwl_iss_avail_b;
    wire [6:0]  dwl_iss_take_ch = cfg_int16 ? dwl_iss_take_b[7:1] : dwl_iss_take_b[6:0];

    wire        giss_go_w      = row_dw
        ? (!ga_col_done && (dw_col_mode ? (dw_iss_ahead_w < 16'sd4)
                                        : (dw_stream_1p ? (dw_1p_iss_w < 16'sd14)
                                                        : ((ga_t - row_ki) < 16'd14))))
        : ga_busy;
    // (ga_fw and ga_fw_dil_r are always 0 in dw_col_mode; use ga_fw_dil_r directly!)
    // ─── Dedicated Row-Engine Gather Coordinate Unit (decoupled from DW/Pool
    // fallback sh_c_* so state_reg & !use_row muxing never sit on the ga_*
    // critical path, and ga_fh_dil_r/ga_fw_dil_r remove the serial DSP cascade) ───
    wire [7:0]  dec_ins_h      = cfg_resize_cfg[7:0];
    wire [7:0]  dec_ins_w      = cfg_resize_cfg[15:8];
    wire [1:0]  dec_sh_h       = (dec_ins_h == 8'd0) ? 2'd0
                               : (dec_ins_h == 8'd1) ? 2'd1
                               : (dec_ins_h == 8'd3) ? 2'd2 : 2'd3;
    wire [1:0]  dec_sh_w       = (dec_ins_w == 8'd0) ? 2'd0
                               : (dec_ins_w == 8'd1) ? 2'd1
                               : (dec_ins_w == 8'd3) ? 2'd2 : 2'd3;
    // Pre-folded signed coordinates, completely split into pure DW vs pure Conv/Deconv
    // so Conv 8:1 muxes (gp_ow_inb / gp_dec_ow) NEVER leak into DW paths or vice versa.
    // Note: ga_oh_*_r are initialized to sp_oh_*_r on every DW launch and only updated
    // in dw_col_mode/dw_stream_1p, so they always match sp_oh_*_r in packed DW too!
    wire [19:0] giss_dw_poh_sh_w  = ga_oh_sh_r;
    wire [19:0] giss_dw_pow_sw_w  = dw_col_mode ? {4'd0, ga_ic_col}
                                  : (dw_stream_1p ? ga_ow_sw_r : ga_p_sw_r);
    wire signed [18:0] giss_dw_poh_abs_sh_w = ga_oh_abs_sh_r;
    wire signed [18:0] giss_dw_pow_abs_sw_w = dw_col_mode ? ga_ic_col_abs_r
                                            : (dw_stream_1p ? ga_ow_abs_sw_r : ga_p_abs_sw_r);
    wire signed [18:0] giss_dw_poh_inb_w    = ga_oh_inb_r;
    wire signed [18:0] giss_dw_pow_inb_w    = dw_stream_1p ? ga_ow_inb_r : ga_p_inb_r;
    wire [15:0]        giss_dw_rel_h_w      = giss_dw_poh_sh_w[15:0] + ga_fh_dil_r;
    wire [15:0]        giss_dw_rel_w_w      = giss_dw_pow_sw_w[15:0] + ga_fw_dil_r;
    wire signed [18:0] giss_dw_ih_s19       = giss_dw_poh_abs_sh_w + $signed({3'd0, ga_fh_dil_r});
    wire signed [18:0] giss_dw_iw_s19       = giss_dw_pow_abs_sw_w + $signed({3'd0, ga_fw_dil_r});

    wire signed [18:0] dec_eh_s19   = ga_cur_dec_oh_r - $signed({3'd0, ga_fh_dil_r});
    wire signed [18:0] dec_ew_s19   = ga_cur_dec_ow_r - $signed({3'd0, ga_fw_dil_r});
    wire        dec_h_hole    = |(dec_eh_s19[2:0] & dec_hole_mask_h_r);
    wire        dec_w_hole    = |(dec_ew_s19[2:0] & dec_hole_mask_w_r);
    wire        dec_h_oob_hi  = ($signed({4'd0, ga_fh_dil_r}) <= ga_cur_dec_oh_hi_r);
    wire        dec_w_oob_hi  = ($signed({4'd0, ga_fw_dil_r}) <= ga_cur_dec_ow_hi_r);
    wire signed [18:0] dec_ih_s19 = dec_eh_s19 >>> dec_sh_h_r;
    wire signed [18:0] dec_iw_s19 = dec_ew_s19 >>> dec_sh_w_r;
    wire [1:0]  dec_ih_lo2_w = (dec_sh_h_r == 2'd0) ? dec_eh_s19[1:0]
                             : (dec_sh_h_r == 2'd1) ? dec_eh_s19[2:1]
                             : (dec_sh_h_r == 2'd2) ? dec_eh_s19[3:2] : dec_eh_s19[4:3];
    wire [1:0]  dec_iw_lo2_w = (dec_sh_w_r == 2'd0) ? dec_ew_s19[1:0]
                             : (dec_sh_w_r == 2'd1) ? dec_ew_s19[2:1]
                             : (dec_sh_w_r == 2'd2) ? dec_ew_s19[3:2] : dec_ew_s19[4:3];
    wire [15:0]        giss_c1_std_rel_h = gp_oh_sh[ga_p[2:0]][15:0] + ga_fh_dil_r;
    wire [15:0]        giss_c1_std_rel_w = gp_ow_sw[ga_p[2:0]][15:0] + ga_fw_dil_r;
    wire [15:0]        giss_c1_rel_h_w   = is_deconv ? dec_ih_s19[15:0] : giss_c1_std_rel_h;
    wire [15:0]        giss_c1_rel_w_w   = is_deconv ? dec_iw_s19[15:0] : giss_c1_std_rel_w;
    wire signed [18:0] giss_c1_std_ih_s19 = ga_cur_oh_abs_sh_r + $signed({3'd0, ga_fh_dil_r});
    wire signed [18:0] giss_c1_std_iw_s19 = ga_cur_ow_abs_sw_r + $signed({3'd0, ga_fw_dil_r});
    wire signed [18:0] giss_c1_ih_s19     = is_deconv ? dec_ih_s19 : giss_c1_std_ih_s19;
    wire signed [18:0] giss_c1_iw_s19     = is_deconv ? dec_iw_s19 : giss_c1_std_iw_s19;

    wire [15:0]        giss_rel_h_w = row_dw ? giss_dw_rel_h_w : giss_c1_rel_h_w;
    wire [15:0]        giss_rel_w_w = row_dw ? giss_dw_rel_w_w : giss_c1_rel_w_w;
    wire signed [18:0] giss_ih_s19  = row_dw ? giss_dw_ih_s19  : giss_c1_ih_s19;
    wire signed [18:0] giss_iw_s19  = row_dw ? giss_dw_iw_s19  : giss_c1_iw_s19;

    // ─── Fallback DW / Pool Zero-DSP Incremental Coordinate Unit (!use_row only) ───
    // Both dw_oh_abs_r/dw_ow_abs_r and pool_oh_abs_r/pool_pix_abs_w_r already
    // pre-fold tile origin and -pad_top/-pad_left, collapsing each coordinate
    // into a single 16-bit add with zero use_row mux on act_rd_addr.
    wire signed [15:0] pool_ih_s_w = $signed(pool_oh_abs_r) + $signed({8'd0, pool_fh});
    wire signed [15:0] pool_iw_s_w = $signed(pool_pix_abs_w_r) + $signed({8'd0, pool_fw});
    wire signed [15:0] dw_ih_s_w   = $signed(dw_oh_abs_r) + $signed(dw_fh_dil_r);
    wire signed [15:0] dw_iw_s_w   = $signed(dw_ow_abs_r) + $signed(dw_fw_dil_r);

    // Parallel 1-stage OOB & burst comparators (zero sub->OR-tree, split DW vs Conv!)
    wire        giss_dw_h_oob    = giss_dw_ih_s19[18] || (giss_dw_poh_inb_w <= $signed({3'd0, ga_fh_dil_r}));
    wire        giss_dw_w_oob_hi = dw_col_mode
                                 ? (!ga_ic_col_abs_r[18] && (ga_ic_col_abs_r >= $signed({3'd0, cfg_in_w})))
                                 : (giss_dw_pow_inb_w <= $signed({3'd0, ga_fw_dil_r}));
    wire        giss_dw_w_oob_lo = giss_dw_iw_s19[18];
    wire        giss_dw_inb_ge8  = (ga_p_inb_m8_r >= $signed({3'd0, ga_fw_dil_r}));
    wire        giss_dw_inb_ge4  = (ga_p_inb_m4_r >= $signed({3'd0, ga_fw_dil_r}));
    wire        giss_dw_is_pad_w = giss_dw_h_oob || giss_dw_w_oob_hi || giss_dw_w_oob_lo;

    wire        giss_c1_h_oob    = giss_c1_std_ih_s19[18] || (ga_cur_oh_inb_r <= $signed({3'd0, ga_fh_dil_r}));
    wire        giss_c1_w_oob_hi = (ga_cur_ow_inb_r <= $signed({3'd0, ga_fw_dil_r}));
    wire        giss_c1_w_oob_lo = giss_c1_std_iw_s19[18];
    wire        giss_c1_inb_ge8  = (ga_cur_ow_inb_m8_r >= $signed({3'd0, ga_fw_dil_r}));
    wire        giss_c1_inb_ge4  = (ga_cur_ow_inb_m4_r >= $signed({3'd0, ga_fw_dil_r}));
    wire        giss_c1_is_pad_w = is_deconv
                                 ? (dec_eh_s19[18] || dec_h_oob_hi || dec_ew_s19[18] || dec_w_oob_hi
                                    || dec_h_hole || dec_w_hole)
                                 : (giss_c1_h_oob || giss_c1_w_oob_hi || giss_c1_w_oob_lo);
    wire        giss_fw_run_w  = giss_fw_run_r;
    // Decoupled DW 4-bit step from pre-registered ga_p_rem_r / giss_dw_rem4_r (0-LUT FF head!)
    wire [3:0]  giss_dw_rem4   = giss_dw_rem4_r;
    wire        giss_dw_le4    = giss_dw_le4_r;
    wire        giss_dw_burst  = (giss_dw_h_oob || giss_dw_w_oob_hi)
                               || (!giss_dw_w_oob_lo && (giss_dw_inb_ge8 || (giss_dw_le4 && giss_dw_inb_ge4)));
    wire        dw_contig_pix_w = row_dw && !dw_col_mode && (cfg_stride_w == 8'd1)
                               && (oc_group == 16'd0) && ({9'd0, row_nch} == cfg_in_c)
                               && row_slot_full_r;
    wire        giss_dw_use_b  = row_slot_full_r
                               ? (dw_contig_pix_w ? giss_dw_burst : (!dw_col_mode && giss_dw_h_oob))
                               : 1'b0;
    wire [3:0]  giss_dw_step4  = giss_dw_use_b ? giss_dw_rem4 : 4'd1;
    wire        giss_dw_fits_1b = giss_dw_fits_1b_r;
    wire        giss_dw_is1    = giss_dw_is1_r;
    // Decoupled Conv 4-bit step: 3-way parallel min + direct parallel le4 (zero serial m0/le4)
    wire        giss_kw_gt8    = |ga_kw_rem_r[7:4] || (ga_kw_rem_r[3] && |ga_kw_rem_r[2:0]);
    wire        giss_tp_gt8    = |ga_tp_rem_r[15:4] || (ga_tp_rem_r[3] && |ga_tp_rem_r[2:0]);
    wire [3:0]  giss_kw_c4     = giss_kw_gt8 ? 4'd8 : ga_kw_rem_r[3:0];
    wire [3:0]  giss_tp_c4     = giss_tp_gt8 ? 4'd8 : ga_tp_rem_r[3:0];
    wire        giss_kw_le_tp  = (giss_kw_c4 <= giss_tp_c4);
    wire        giss_kw_le_mb  = (giss_kw_c4 <= giss_max_1beat_r[3:0]);
    wire        giss_tp_le_mb  = (giss_tp_c4 <= giss_max_1beat_r[3:0]);
    wire [3:0]  giss_c1_rem4   = (giss_kw_le_tp && giss_kw_le_mb) ? giss_kw_c4
                               : giss_tp_le_mb                    ? giss_tp_c4
                                                                  : giss_max_1beat_r[3:0];
    wire        giss_kw_le4    = (ga_kw_rem_r[7:2] == 6'd0) || (ga_kw_rem_r == 8'd4);
    wire        giss_tp_le4    = (ga_tp_rem_r[15:2] == 14'd0) || (ga_tp_rem_r == 16'd4);
    wire        giss_mb_le4    = !giss_max_1beat_r[3] && !(giss_max_1beat_r[2] && |giss_max_1beat_r[1:0]);
    wire        giss_c1_le4    = giss_kw_le4 || giss_tp_le4 || giss_mb_le4;
    wire        giss_c1_burst  = (giss_c1_h_oob || giss_c1_w_oob_hi)
                               || (!giss_c1_w_oob_lo && (giss_c1_inb_ge8 || (giss_c1_le4 && giss_c1_inb_ge4)));
    wire [3:0]  giss_c1_step4  = (giss_fw_run_w && giss_c1_burst) ? giss_c1_rem4 : 4'd1;
    wire        giss_kw_wraps_b = !giss_kw_gt8 && giss_kw_le_tp && giss_kw_le_mb;
    wire        giss_tp_wraps_b = !giss_tp_gt8 && (giss_tp_c4 <= giss_kw_c4) && giss_tp_le_mb;
    wire        giss_is_pad_w  = row_dw ? giss_dw_is_pad_w : giss_c1_is_pad_w;
    wire [4:0]  giss_step_new  = row_dw ? {1'b0, giss_dw_step4} : {1'b0, giss_c1_step4};
    wire [6:0]  giss_mul_c_w   = row_dw ? row_nch : cfg_in_c[6:0];
    // Computed in G1a from registered ga_f_step[0] (removes mul7x4 from G0 critical path!)
    wire [10:0] giss_g1a_nelt_w = (row_dw || giss_fw_run_w)
                                ? mul7x4(giss_mul_c_w, ga_f_step[0][3:0])
                                : (row_slice ? ga_nch[10:0] : cfg_in_c[10:0]);
    wire [6:0]  giss_dw_slot_w = (row_pix_sh == 3'd0) ? 7'd0
                               : (row_pix_sh == 3'd1) ? {1'b0, ga_p[0],   5'd0}
                               : (row_pix_sh == 3'd2) ? {1'b0, ga_p[1:0], 4'd0}
                                                      : {1'b0, ga_p[2:0], 3'd0};
    wire [6:0]  giss_base_new  = row_dw ? giss_dw_slot_w : 7'd0;
    wire        giss_tend_new  = row_dw
                               ? (giss_dw_is1 || (giss_dw_fits_1b && giss_dw_use_b))
                               : 1'b1;
    wire [3:0]  giss_slot_new  = dw_col_mode ? {dw_col_iss[1:0], ga_fh[1:0]} : ga_t[3:0];

    // ─── Offline Geometry Selectors & Multiplier-Free Raster Wires ───
    wire [15:0] tile_oh_w     = tile_oh_r;
    wire [15:0] tile_ow_w     = tile_ow_r;
    wire        is_last_ty_w  = (cfg_tile_h != 16'd0) && ((tile_y + 16'd1) >= cfg_tile_num_h);
    wire        is_last_tx_w  = (cfg_tile_h != 16'd0) && ((tile_x + 16'd1) >= cfg_tile_num_w);
    wire [15:0] cur_tile_h_w  = single_tile_active ? single_tile_h_actual
                              : (cfg_tile_h == 16'd0) ? cfg_out_h
                              : is_last_ty_w ? cfg_tile_tail_hw[15:0] : cfg_tile_h;
    wire [15:0] cur_tile_w_w  = single_tile_active ? single_tile_w_actual
                              : (cfg_tile_h == 16'd0) ? cfg_out_w
                              : is_last_tx_w ? cfg_tile_tail_hw[31:16] : cfg_tile_w;
    wire [31:0] cur_tile_vol_w = ({is_last_ty_w, is_last_tx_w} == 2'b00) ? cfg_tile_vol_00
                               : ({is_last_ty_w, is_last_tx_w} == 2'b01) ? cfg_tile_vol_01
                               : ({is_last_ty_w, is_last_tx_w} == 2'b10) ? cfg_tile_vol_10
                                                                         : cfg_tile_vol_11;

    // Slot-aligned span of active lanes for S_ROW_PUSH:
    //   - Single pixel (row_pix_sh == 0 or row_pv <= 1): exact row_nch lanes (fast-path writeback).
    //   - Multi-pixel (row_pv >= 2): row_pv * (64 >> row_pix_sh) lanes so obuf holds slot-aligned pixels.
    wire [10:0] row_nlane_w   = (row_pix_sh == 3'd0 || row_pv <= 5'd1) ? {4'd0, row_nch}
                              : (row_pix_sh == 3'd1) ? {1'b0, row_pv, 5'd0}
                              : (row_pix_sh == 3'd2) ? {2'd0, row_pv, 4'd0}
                                                     : {3'd0, row_pv, 3'd0};

    // Add/Concat element volume: normal tiled mode uses padded interior volume (cfg_tile_vol_00);
    // Super-Block (single_tile_active) uses registered border-clipped volume (cur_tile_vol_r).
    wire [31:0] add_ept_w        = single_tile_active ? cur_tile_vol_r : cfg_tile_vol_00;
    wire [31:0] concat_wb_boff_w = (concat_pix_off_acc
                                  + {16'd0, concat_offset} + {16'd0, concat_ch_cnt})
                                 << (cfg_int16 ? 1 : 0);

    // ─── Offline Resize Q40 Coordinate Wires (rsz_cur_q40_h/w pre-advanced in WAIT/READ) ───
    wire        rsz_h_en_w       = resize_mode ? (cfg_out_h > 16'd1) : (cfg_out_h != 16'd0);
    wire        rsz_w_en_w       = resize_mode ? (cfg_out_w > 16'd1) : (cfg_out_w != 16'd0);

    // ─── AvgPool Offline Reciprocal Selector & 5-Stage Pipeline Wires ───
    wire [8:0]               rsz_omw_w        = 9'd256 - {1'b0, rsz_frac_w};
    wire [8:0]               rsz_omh_w        = 9'd256 - {1'b0, rsz_frac_h};
    // AvgPool sums accumulate on the 64 idle DSP48E2 PREGs (racc_w); slice only the
    // live signed width (34b lo / 26b hi) to keep the divider source mux compact.
    wire signed [PV_SUM_W-1:0]    pv_div_lo_w = racc_w[{1'b0, pool_vec_div_lane[4:0]}][PV_SUM_W-1:0];
    wire signed [PV_SUM_HI_W-1:0] pv_div_hi_w = racc_w[{1'b1, pool_vec_div_lane[4:0]}][PV_SUM_HI_W-1:0];
    wire signed [PV_SUM_W-1:0]    pv_div_lane_w;
    generate
        if (PV_SUM_W > PV_SUM_HI_W) begin : g_pv_div_ext
            assign pv_div_lane_w = pool_vec_div_lane[5]
                ? {{(PV_SUM_W-PV_SUM_HI_W){pv_div_hi_w[PV_SUM_HI_W-1]}}, pv_div_hi_w}
                : pv_div_lo_w;
        end else begin : g_pv_div_eq
            assign pv_div_lane_w = pool_vec_div_lane[5]
                ? pv_div_hi_w
                : pv_div_lo_w;
        end
    endgenerate
    wire signed [ACC_W-1:0]  pool_div_src_w   = {{(ACC_W-PV_SUM_W){pv_div_lane_w[PV_SUM_W-1]}}, pv_div_lane_w};
    wire [31:0]              pool_div_rcp_u32 = (cfg_pool_recip != 32'd0) ? cfg_pool_recip
                                              : (pool_count == 16'd3)     ? 32'h5555_5556
                                              : (pool_count == 16'd6)     ? 32'h2AAA_AAAB
                                              : (pool_count == 16'd9)     ? 32'h1C71_C71D
                                              : (pool_count == 16'd25)    ? 32'h0A3D_70A4
                                              : (pool_count == 16'd49)    ? 32'h0539_782A
                                                                          : 32'h0100_0000;

    // ─── Shared 16-lane (32x 17x17) Multiplier Bank ───
    // Active in S_ADD_VEC_COMPUTE (Add & Mul); Lanes 0..7 are also shared by
    // mutually-exclusive S_DW_ACT_STREAM, S_RESIZE_INTERP1/2, and S_POOL_VEC_DIV.
    wire [SRAM_B_W-1:0] dw_fb_sh      = act_rd_data >> (dw_ret_bsel * 8);
    wire signed [15:0]  dw_fb_zp      = cfg_int16 ? cfg_in_zp
                                                  : {{8{cfg_in_zp[7]}}, cfg_in_zp[7:0]};
    // Shared PPU_N-lane sub-beat slices of add_vec_a / add_vec_b (reused by g_sh_mul17 and S_RSZ_VEC_PPU).
    // Explicit constant-slice muxes avoid per-lane 512-bit dynamic shifters ($shiftx).
    wire [8*PPU_N-1:0]  add_veca_sub8_w,  add_vecb_sub8_w;
    wire [16*PPU_N-1:0] add_veca_sub16_w, add_vecb_sub16_w;
    generate
        if (PPU_N == 8) begin : g_add_sub8
            assign add_veca_sub8_w =
                (vec_ppu_sub == 3'd0) ? add_vec_a[ 63:  0] :
                (vec_ppu_sub == 3'd1) ? add_vec_a[127: 64] :
                (vec_ppu_sub == 3'd2) ? add_vec_a[191:128] :
                (vec_ppu_sub == 3'd3) ? add_vec_a[255:192] :
                (vec_ppu_sub == 3'd4) ? add_vec_a[319:256] :
                (vec_ppu_sub == 3'd5) ? add_vec_a[383:320] :
                (vec_ppu_sub == 3'd6) ? add_vec_a[447:384] :
                                        add_vec_a[511:448];
            assign add_veca_sub16_w =
                (vec_ppu_sub[1:0] == 2'd0) ? add_vec_a[127:  0] :
                (vec_ppu_sub[1:0] == 2'd1) ? add_vec_a[255:128] :
                (vec_ppu_sub[1:0] == 2'd2) ? add_vec_a[383:256] :
                                             add_vec_a[511:384];
            assign add_vecb_sub8_w =
                (vec_ppu_sub == 3'd0) ? add_vec_b[ 63:  0] :
                (vec_ppu_sub == 3'd1) ? add_vec_b[127: 64] :
                (vec_ppu_sub == 3'd2) ? add_vec_b[191:128] :
                (vec_ppu_sub == 3'd3) ? add_vec_b[255:192] :
                (vec_ppu_sub == 3'd4) ? add_vec_b[319:256] :
                (vec_ppu_sub == 3'd5) ? add_vec_b[383:320] :
                (vec_ppu_sub == 3'd6) ? add_vec_b[447:384] :
                                        add_vec_b[511:448];
            assign add_vecb_sub16_w =
                (vec_ppu_sub[1:0] == 2'd0) ? add_vec_b[127:  0] :
                (vec_ppu_sub[1:0] == 2'd1) ? add_vec_b[255:128] :
                (vec_ppu_sub[1:0] == 2'd2) ? add_vec_b[383:256] :
                                             add_vec_b[511:384];
        end else begin : g_add_sub16
            // Factor 512->256 half selection once per vector (shared by INT16 & INT8 paths)
            wire vec_half_sel_w   = cfg_int16 ? vec_ppu_sub[0] : vec_ppu_sub[1];
            wire [255:0] veca_256 = vec_half_sel_w ? add_vec_a[511:256] : add_vec_a[255:0];
            wire [255:0] vecb_256 = vec_half_sel_w ? add_vec_b[511:256] : add_vec_b[255:0];
            assign add_veca_sub16_w = veca_256;
            assign add_vecb_sub16_w = vecb_256;
            assign add_veca_sub8_w  = vec_ppu_sub[0] ? veca_256[255:128] : veca_256[127:0];
            assign add_vecb_sub8_w  = vec_ppu_sub[0] ? vecb_256[255:128] : vecb_256[127:0];
        end
    endgenerate

    // 8-lane DW fallback operands fed directly into shared DSP48E1 MACC lanes 0..7
    // (eliminates 8 standalone DW multipliers and keeps all 64 MACC lanes uniform).
    wire signed [DATA_W-1:0] dw_fb_val_w [0:ARRAY_SIZE-1];
    wire signed [DATA_W-1:0] dw_fb_wgt_w [0:ARRAY_SIZE-1];
    generate
        genvar dfm;
        for (dfm = 0; dfm < ARRAY_SIZE; dfm = dfm + 1) begin : g_dw_fb_ops
            if (HAS_INT16 != 0) begin : g_dw_fb_i16
                wire signed [15:0] dw_fb_act = cfg_int16
                    ? $signed(dw_fb_sh[16*dfm +: 16])
                    : $signed({{8{dw_fb_sh[8*dfm + 7]}}, dw_fb_sh[8*dfm +: 8]});
                wire signed [15:0] dw_fb_raw = dw_ret_pad ? dw_fb_zp : dw_fb_act;
                assign dw_fb_val_w[dfm] = (dfm[4:0] < dw_nch) ? dw_fb_raw : 16'sd0;
            end else begin : g_dw_fb_i8
                wire signed [7:0] dw_fb_act = $signed(dw_fb_sh[8*dfm +: 8]);
                wire signed [7:0] dw_fb_raw = dw_ret_pad ? $signed(dw_fb_zp[7:0]) : dw_fb_act;
                assign dw_fb_val_w[dfm] = (dfm[4:0] < dw_nch) ? dw_fb_raw : 8'sd0;
            end
            assign dw_fb_wgt_w[dfm] = (dw_tap_idx[7:6] == 2'd0) ? wrow_rd_w[{3'd0, dfm[2:0]}]
                                    : (dw_tap_idx[7:6] == 2'd1) ? wrow_rd_w[{3'd1, dfm[2:0]}]
                                    : (dw_tap_idx[7:6] == 2'd2) ? wrow_rd_w[{3'd2, dfm[2:0]}]
                                                                : wrow_rd_w[{3'd3, dfm[2:0]}];
        end
    endgenerate

    // 4-lane time-shared slice of active PPU_N-lane sub-beat (feeds compact VEC_N=4 ALU)
    wire [31:0] av_a8_4w,  av_b8_4w;
    wire [63:0] av_a16_4w, av_b16_4w;
    generate
        if (PPU_N == 8) begin : g_av_sl8
            assign av_a8_4w  = av_iss_slot[0] ? add_veca_sub8_w[63:32]   : add_veca_sub8_w[31:0];
            assign av_b8_4w  = av_iss_slot[0] ? add_vecb_sub8_w[63:32]   : add_vecb_sub8_w[31:0];
            assign av_a16_4w = av_iss_slot[0] ? add_veca_sub16_w[127:64] : add_veca_sub16_w[63:0];
            assign av_b16_4w = av_iss_slot[0] ? add_vecb_sub16_w[127:64] : add_vecb_sub16_w[63:0];
        end else begin : g_av_sl16
            assign av_a8_4w  = (av_iss_slot == 2'd0) ? add_veca_sub8_w[ 31:  0]
                             : (av_iss_slot == 2'd1) ? add_veca_sub8_w[ 63: 32]
                             : (av_iss_slot == 2'd2) ? add_veca_sub8_w[ 95: 64]
                                                     : add_veca_sub8_w[127: 96];
            assign av_b8_4w  = (av_iss_slot == 2'd0) ? add_vecb_sub8_w[ 31:  0]
                             : (av_iss_slot == 2'd1) ? add_vecb_sub8_w[ 63: 32]
                             : (av_iss_slot == 2'd2) ? add_vecb_sub8_w[ 95: 64]
                                                     : add_vecb_sub8_w[127: 96];
            assign av_a16_4w = (av_iss_slot == 2'd0) ? add_veca_sub16_w[ 63:  0]
                             : (av_iss_slot == 2'd1) ? add_veca_sub16_w[127: 64]
                             : (av_iss_slot == 2'd2) ? add_veca_sub16_w[191:128]
                                                     : add_veca_sub16_w[255:192];
            assign av_b16_4w = (av_iss_slot == 2'd0) ? add_vecb_sub16_w[ 63:  0]
                             : (av_iss_slot == 2'd1) ? add_vecb_sub16_w[127: 64]
                             : (av_iss_slot == 2'd2) ? add_vecb_sub16_w[191:128]
                                                     : add_vecb_sub16_w[255:192];
        end
    endgenerate

    wire signed [VEC_OP_AC_W-1:0] add_def_a_w [0:VEC_N-1];
    wire signed [VEC_OP_BD_W-1:0] add_def_b_w [0:VEC_N-1];
    wire [VEC_OP_AC_W*VEC_N-1:0]  vec_op_a_flat;
    wire [VEC_OP_BD_W*VEC_N-1:0]  vec_op_b_flat;
    wire [VEC_PROD_W*PPU_N-1:0]   vec_acc_flat;
    generate
        genvar ml;
        for (ml = 0; ml < VEC_N; ml = ml + 1) begin : g_sh_mul17
            if (HAS_INT16 != 0) begin : g_mul_ops_i16
                wire signed [15:0] m_va16 = cfg_int16
                    ? $signed(av_a16_4w[16*ml +: 16])
                    : $signed({{8{av_a8_4w[8*ml + 7]}}, av_a8_4w[8*ml +: 8]});
                wire signed [15:0] m_vb16 = cfg_int16
                    ? $signed(av_b16_4w[16*ml +: 16])
                    : $signed({{8{av_b8_4w[8*ml + 7]}}, av_b8_4w[8*ml +: 8]});
                // The difference of two signed 16-bit values fits in 17 bits.
                assign add_def_a_w[ml] = $signed({m_va16[15], m_va16})
                                       - $signed({mul_zp_a[15], mul_zp_a});
                assign add_def_b_w[ml] = $signed({m_vb16[15], m_vb16})
                                       - $signed({mul_zp_b[15], mul_zp_b});
            end else begin : g_mul_ops_i8
                wire signed [7:0] m_va8 = $signed(av_a8_4w[8*ml +: 8]);
                wire signed [7:0] m_vb8 = $signed(av_b8_4w[8*ml +: 8]);
                wire signed [8:0] m_da9 = $signed({m_va8[7], m_va8})
                                        - $signed({mul_zp_a[7], mul_zp_a[7:0]});
                wire signed [8:0] m_db9 = $signed({m_vb8[7], m_vb8})
                                        - $signed({mul_zp_b[7], mul_zp_b[7:0]});
                assign add_def_a_w[ml] = m_da9;
                assign add_def_b_w[ml] = {{7{m_db9[8]}}, m_db9};
            end
            assign vec_op_a_flat[VEC_OP_AC_W*ml +: VEC_OP_AC_W] = add_op_a_r[ml];
            assign vec_op_b_flat[VEC_OP_BD_W*ml +: VEC_OP_BD_W] = add_op_b_r[ml];
        end
        for (ml = 0; ml < PPU_N; ml = ml + 1) begin : g_vec_acc_unpack
            assign av_acc_r[ml] = $signed(vec_acc_flat[VEC_PROD_W*ml +: VEC_PROD_W]);
        end
    endgenerate

    // Width-specialized Bilinear Resize operands for u_vec_alu lanes 0..1
    wire signed [VEC_OP_AC_W-1:0] rsz_ip1_a0_w, rsz_ip1_c0_w, rsz_ip1_a1_w, rsz_ip1_c1_w;
    wire signed [VEC_OP_BD_W-1:0] rsz_ip1_b0_w, rsz_ip1_d0_w, rsz_ip1_b1_w, rsz_ip1_d1_w;
    wire signed [VEC_OP_AC_W-1:0] rsz_ip2_a0_w, rsz_ip2_c0_w, rsz_ip2_a1_w, rsz_ip2_c1_w;
    wire signed [VEC_OP_BD_W-1:0] rsz_ip2_b0_w, rsz_ip2_d0_w, rsz_ip2_b1_w, rsz_ip2_d1_w;
    generate
        if (HAS_INT16 != 0) begin : g_rsz_ops_i16
            assign rsz_ip1_a0_w = {rsz_v00[15], rsz_v00[15:0]};
            assign rsz_ip1_b0_w = {8'd0, rsz_omw_w};
            assign rsz_ip1_c0_w = {rsz_v01[15], rsz_v01[15:0]};
            assign rsz_ip1_d0_w = {9'd0, rsz_frac_w};
            assign rsz_ip1_a1_w = {rsz_v10[15], rsz_v10[15:0]};
            assign rsz_ip1_b1_w = {8'd0, rsz_omw_w};
            assign rsz_ip1_c1_w = {rsz_v11[15], rsz_v11[15:0]};
            assign rsz_ip1_d1_w = {9'd0, rsz_frac_w};
            assign rsz_ip2_a0_w = {{6{rsz_top_r[25]}}, rsz_top_r[25:15]};
            assign rsz_ip2_b0_w = {8'd0, rsz_omh_w};
            assign rsz_ip2_c0_w = {2'b00, rsz_top_r[14:0]};
            assign rsz_ip2_d0_w = {8'd0, rsz_omh_w};
            assign rsz_ip2_a1_w = {{6{rsz_bot_r[25]}}, rsz_bot_r[25:15]};
            assign rsz_ip2_b1_w = {9'd0, rsz_frac_h};
            assign rsz_ip2_c1_w = {2'b00, rsz_bot_r[14:0]};
            assign rsz_ip2_d1_w = {9'd0, rsz_frac_h};
        end else begin : g_rsz_ops_i8
            assign rsz_ip1_a0_w = {rsz_v00[7], rsz_v00[7:0]};
            assign rsz_ip1_b0_w = {7'd0, rsz_omw_w};
            assign rsz_ip1_c0_w = {rsz_v01[7], rsz_v01[7:0]};
            assign rsz_ip1_d0_w = {8'd0, rsz_frac_w};
            assign rsz_ip1_a1_w = {rsz_v10[7], rsz_v10[7:0]};
            assign rsz_ip1_b1_w = {7'd0, rsz_omw_w};
            assign rsz_ip1_c1_w = {rsz_v11[7], rsz_v11[7:0]};
            assign rsz_ip1_d1_w = {8'd0, rsz_frac_w};
            assign rsz_ip2_a0_w = {rsz_top_r[15], rsz_top_r[15:8]};
            assign rsz_ip2_b0_w = {7'd0, rsz_omh_w};
            assign rsz_ip2_c0_w = {1'b0, rsz_top_r[7:0]};
            assign rsz_ip2_d0_w = {7'd0, rsz_omh_w};
            assign rsz_ip2_a1_w = {rsz_bot_r[15], rsz_bot_r[15:8]};
            assign rsz_ip2_b1_w = {8'd0, rsz_frac_h};
            assign rsz_ip2_c1_w = {1'b0, rsz_bot_r[7:0]};
            assign rsz_ip2_d1_w = {8'd0, rsz_frac_h};
        end
    endgenerate

    wire signed [RSZ_TOP_W-1:0] rsz_ip_top_w;
    wire signed [RSZ_TOP_W-1:0] rsz_ip_bot_w;
    wire signed [RSZ_RND_W-1:0] rsz_ip_rnd_w;

    npu_vec_alu #(
        .PPU_N      (PPU_N),
        .VEC_N      (VEC_N),
        .ACC_W      (ACC_W),
        .HAS_INT16  (HAS_INT16),
        .OP_AC_W    (VEC_OP_AC_W),
        .OP_BD_W    (VEC_OP_BD_W),
        .VEC_PROD_W (VEC_PROD_W),
        .VEC_SH_W   (VEC_SH_W),
        .RSZ_TOP_W  (RSZ_TOP_W),
        .RSZ_RND_W  (RSZ_RND_W)
    ) u_vec_alu (
        .clk              (clk),
        .rst_n            (rst_n),
        .stall            (stall),
        .op_a_flat        (vec_op_a_flat),
        .op_b_flat        (vec_op_b_flat),
        .mul_we           ((state == S_ADD_VEC_COMPUTE) && is_mul && av_s2_vld),
        .mul_slot         (av_s2_slot),
        .av_acc_flat      (vec_acc_flat),
        .rsz_ip_top       (rsz_ip_top_w),
        .rsz_ip_bot       (rsz_ip_bot_w),
        .rsz_ip_rnd       (rsz_ip_rnd_w),
        .pd_active        (state == S_POOL_VEC_DIV),
        .pd_s0_vld        (pd_s0_vld),
        .pd_s0_last       (pd_s0_last),
        .pd_s0_lane       (pd_s0_lane),
        .pd_s0_src        (pd_s0_src),
        .pool_count       (pool_count),
        .pool_div_rcp_u32 (pool_div_rcp_u32),
        .pd_s4_vld        (pd_s4_vld),
        .pd_s4_last       (pd_s4_last),
        .pd_s4_lane       (pd_s4_lane),
        .pd_s4_res        (pd_s4_res)
    );

    // Shared IFM (row * pitch_w + col) * pitch_c 2-stage pipelined address unit
    // across Row/DW/Pool/Resize (ifm_a0_r/c -> 2 parallel single-DSP multiplies -> ifm_a1_term_r/c).
    wire [15:0] rsz_ifm_ih_w = ((state == S_RSZ_VEC_READ) || (state == S_RSZ_VEC_PPU))
                               ? rsz_cur_q40_h[55:40]
                               : ((state == S_RESIZE_READ2) || (state == S_RESIZE_READ3))
                                 ? rsz_ih1 : rsz_ih0;
    wire [15:0] rsz_ifm_iw_w = ((state == S_RSZ_VEC_READ) || (state == S_RSZ_VEC_PPU))
                               ? rsz_cur_q40_w[55:40]
                               : ((state == S_RESIZE_READ1) || (state == S_RESIZE_READ3))
                                 ? rsz_iw1 : rsz_iw0;
    wire        sh_ifm_stream_w = (!use_row) && (((state == S_DW_ACT_STREAM) && dw_stream)
                                              || (((state == S_POOL_VEC_READ) || (state == S_POOL_VEC_WAIT)) && pool_vec_stream));
    wire        sh_ifm_abs_w    = (cfg_tile_h == 16'd0) || sh_ifm_stream_w;
    wire        dw_ifm_abs_w    = (cfg_tile_h == 16'd0) || dw_stream;
    wire        pool_ifm_abs_w  = (cfg_tile_h == 16'd0) || pool_stream || pool_vec_stream;
    wire [15:0] dw_r_w          = (dw_ifm_abs_w ? dw_oh_abs_r : dw_oh_rel_r) + dw_fh_dil_r;
    wire [15:0] dw_c_w          = (dw_ifm_abs_w ? dw_ow_abs_r : dw_ow_rel_r) + dw_fw_dil_r;
    wire [15:0] pool_r_w        = (pool_ifm_abs_w ? pool_oh_abs_r : pool_oh_rel_r) + {8'd0, pool_fh};
    wire [15:0] pool_c_w        = (pool_ifm_abs_w ? pool_pix_abs_w_r : pool_pix_rel_w_r) + {8'd0, pool_fw};
    wire [15:0] rsz_r_w         = sh_ifm_abs_w ? rsz_ifm_ih_w : (rsz_ifm_ih_w - rsz_tile_ih_origin);
    wire [15:0] rsz_c_w         = sh_ifm_abs_w ? rsz_ifm_iw_w : (rsz_ifm_iw_w - rsz_tile_iw_origin);
    wire [15:0] sh_ifm_pw_w = sh_ifm_abs_w ? cfg_in_w : tile_in_w;
    wire [15:0] sh_ifm_pc_w = sh_ifm_stream_w
                            ? (pool_vec_stream ? (cfg_int16 ? 16'd32 : 16'd64) : ARRAY_SIZE_16)
                            : cfg_in_c;
    // Precomputed tile-constant row element strides (captured during S_TILE_SETUP
    // by time-sharing the idle ifm_m_term_c_w and sh_ofm_term_w_w DSPs — 0 extra DSPs,
    // 0 extra cycles). When cfg_tile_h==0, tile_in_w==cfg_in_w so abs and tile match.
    wire        tile_setup_mul_w = (state == S_TILE_SETUP);
    wire [15:0] tile_in_w_next_w = (cfg_tile_h == 17'd0) ? cfg_in_w
                                 : (single_tile_active && external_tile_in_w != 16'd0) ? external_tile_in_w
                                 : cfg_tile_in_hw[15:0];
    reg [23:0] ifm_row_elems_tile_r;
    reg [23:0] out_tile_row_c;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ifm_row_elems_tile_r <= 24'd0;
            out_tile_row_c       <= 24'd0;
        end else if (!stall && tile_setup_mul_w) begin
            ifm_row_elems_tile_r <= ifm_m_term_c_w[23:0];
            out_tile_row_c       <= sh_ofm_term_w_w[23:0];
        end
    end

    wire [23:0] sh_ifm_stream_row_w = pool_vec_stream
                                    ? (cfg_int16 ? {3'd0, sh_ifm_pw_w, 5'd0} : {2'd0, sh_ifm_pw_w, 6'd0})
                                    : {5'd0, sh_ifm_pw_w, 3'd0}; // ARRAY_SIZE == 8
    wire [23:0] sh_ifm_row_stride_w = sh_ifm_stream_w
                                    ? sh_ifm_stream_row_w
                                    : ifm_row_elems_tile_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sh_ifm_row_stride_r <= 24'd0;
            sh_ifm_pc_r         <= 16'd0;
            act_base_elem_r     <= {(ACT_ADDR_W+2){1'b0}};
        end else if (!stall) begin
            sh_ifm_row_stride_r <= sh_ifm_row_stride_w;
            sh_ifm_pc_r         <= sh_ifm_pc_w;
            act_base_elem_r     <= cfg_int16 ? {1'b0, act_base, 1'b0} : {act_base, 2'b00};
        end
    end
    // Fold act_base_elem_r & active A0 channel offset into DSP48E1 C-ports so Stage A1
    // reduces from 3 serial adders + 10-way mux to ONE single (ACT_ADDR_W+2)-bit adder!
    wire [15:0] sh_ifm_a0_ch_w = ga_a0_vld              ? ga_a0_ch
                               : pv_a0_vld              ? (pool_vec_stream ? 16'd0 : pool_vec_ch_base)
                               : (state == S_DW_COMPUTE) ? dw_ch_eff_r
                                                        : rsz_ch;
    wire [39:0] ifm_base_40_w  = {{(40-ACT_ADDR_W-2){1'b0}}, act_base_elem_r};
    wire [31:0] ifm_ch_32_w    = {16'd0, sh_ifm_a0_ch_w};
    wire [15:0] ifm_c_op_a_w   = tile_setup_mul_w ? tile_in_w_next_w : ifm_a0_c;
    wire [15:0] ifm_c_op_b_w   = tile_setup_mul_w ? cfg_in_c         : sh_ifm_pc_r;
    wire [31:0] ifm_c_add_w    = tile_setup_mul_w ? 32'd0            : ifm_ch_32_w;
`ifdef TARGET_FPGA_XILINX
    (* use_dsp = "yes" *) wire [39:0] ifm_m_term_r_w = ifm_a0_r * sh_ifm_row_stride_r + ifm_base_40_w;
    (* use_dsp = "yes" *) wire [31:0] ifm_m_term_c_w = ifm_c_op_a_w * ifm_c_op_b_w + ifm_c_add_w;
`else
    wire [39:0] ifm_m_term_r_w = ifm_a0_r * sh_ifm_row_stride_r + ifm_base_40_w;
    wire [31:0] ifm_m_term_c_w = ifm_c_op_a_w * ifm_c_op_b_w + ifm_c_add_w;
`endif
    always @(posedge clk) begin
        if (!stall) begin
            ifm_a1_term_r <= ifm_m_term_r_w[ACT_ADDR_W+1:0];
            ifm_a1_term_c <= ifm_m_term_c_w[ACT_ADDR_W+1:0];
        end
    end
    wire [ACT_ADDR_W+1:0] ifm_a1_tot_w   = ifm_a1_term_r + ifm_a1_term_c;
    wire [ACT_ADDR_W-1:0] ifm_a1_waddr_w = cfg_int16 ? ifm_a1_tot_w[ACT_ADDR_W:1]
                                                     : ifm_a1_tot_w[ACT_ADDR_W+1:2];
    wire [1:0]            ifm_a1_bsel_w  = cfg_int16 ? {ifm_a1_tot_w[0], 1'b0}
                                                     : ifm_a1_tot_w[1:0];

    // Shared 3-stage pipelined OFM (oh * out_tile_w + ow) * cfg_out_c address unit
    // (sh_ofm_oh_r/ow_r -> parallel single-DSP sh_ofm_term_h_r/w_r -> sh_ofm_base_r)
    wire [15:0] sh_ofm_oh_w = use_row ? ppu_oh
                            : (state == S_DW_PPU_WAIT) ? dw_oh
                            : rsz_oh;
    wire [15:0] sh_ofm_ow_w = use_row ? ppu_ow
                            : (state == S_DW_PPU_WAIT) ? dw_ow
                            : rsz_ow;

    // ─── Vector Pool 1-tap/cyc Pipeline & Background Drain Control Wires ───
    wire [15:0] pv_pix_step_w = pool_vec_multi ? {13'd0, pool_vec_batch_n} : 16'd1;
    wire        pv_fw_last_w  = ({1'b0, pool_fw} + 9'd1 >= {1'b0, pool_kw});
    wire        pv_tend_w     = pv_fw_last_w && ({1'b0, pool_fh} + 9'd1 >= {1'b0, pool_kh});
    wire        pv_bend_w     = pv_tend_w && (!pool_vec_multi || (pool_vec_pix_idx + 3'd1 >= pool_vec_batch_n));
    wire        pv_cend_w     = pv_bend_w && (pool_ow + pv_pix_step_w >= out_tile_w) && (pool_oh + 16'd1 >= out_tile_h);
    wire        pv_iss_go_w   = (state == S_POOL_VEC_READ)
                              && (!pv_bend_w || ((pv_b_cd == 3'd0) && (pv_inflight_cnt < 3'd4)));
    wire        pv_inf_inc_w  = pv_iss_go_w && pv_bend_w;
    wire [15:0] pv_next_cnt_w = pv_f_oob[4] ? pool_count : (pool_count + 16'd1);
    wire        pv_smp_act_w  = ((state == S_POOL_VEC_READ) || (state == S_POOL_VEC_WAIT)) && pv_f_vld[4];
    wire        pv_avg_iss_w  = pv_smp_act_w && pool_mode;
    wire        pv_smp_div_w  = pv_smp_act_w && pv_f_bend[4] && pool_need_div && (pool_cnt_nz_r || !pv_f_oob[4]);
    wire        pv_smp_snap_w = pv_smp_act_w && pv_f_bend[4] && !pool_mode;
    wire        pv_sum_snap_w = pv_avg_s3_sum_snap;
    wire        pv_div_last_w = (pool_vec_div_lane + 7'd1 >= pv_cur_nch_w);
    wire        pv_div_snap_w = (state == S_POOL_VEC_DIV) && pd_wb_done && !bg_push_on;
    wire        pv_q_push_w   = pv_smp_snap_w || pv_div_snap_w || pv_sum_snap_w;
    wire        pv_q_pop_w    = (!use_row) && (pv_q_cnt != 3'd0) && ppu_vout_w[0]
                              && (({1'b0, vec_cap_sub} + 4'd1) >= pv_q_nb[pv_q_rptr]);
    wire [2:0]  pv_snap_bn_w  = (pv_div_snap_w || pv_sum_snap_w) ? 3'd1      : pv_f_bn[4];
    wire [15:0] pv_snap_oh_w  = (pv_div_snap_w || pv_sum_snap_w) ? pv_div_oh : pv_f_oh[4];
    wire [15:0] pv_snap_ow_w  = (pv_div_snap_w || pv_sum_snap_w) ? pv_div_ow : pv_f_ow[4];
    wire [15:0] pv_snap_mch_w = (pv_snap_bn_w[0] ? cfg_out_c : 16'd0)
                              + (pv_snap_bn_w[1] ? (cfg_out_c << 1) : 16'd0)
                              + (pv_snap_bn_w[2] ? (cfg_out_c << 2) : 16'd0);
    wire [8:0]  pv_snap_tot_w = pool_vec_multi ? pv_snap_mch_w[8:0] : {2'd0, pv_cur_nch_w};
    wire [8:0]  pv_snap_bytes_w = cfg_int16 ? {pv_snap_tot_w[7:0], 1'b0} : pv_snap_tot_w;
    wire [8:0]  pv_snap_nb9_w = (PPU_N == 8) ? ((pv_snap_tot_w + 9'd7) >> 3)
                                             : ((pv_snap_tot_w + 9'd15) >> 4);
    wire [3:0]  pv_snap_nb_w  = (pv_snap_nb9_w == 9'd0) ? 4'd1 : pv_snap_nb9_w[3:0];
    wire signed [PV_W-1:0]    pv_init_acc_lo_w = (HAS_INT16 != 0) ? -16'sd32768 : -8'sd128;
    wire signed [PV_HI_W-1:0] pv_init_acc_hi_w = -8'sd128;
    wire [63:0] pv_take;
    wire signed [PV_W-1:0]    pv_sample_lo [0:31];
    wire signed [PV_HI_W-1:0] pv_sample_hi [0:31];
    generate
        genvar pvl;
        for (pvl = 0; pvl < `MAC_LANES; pvl = pvl + 1) begin : g_pv_acc
            // Pure MaxPool comparator (AvgPool/SumPool accumulate on the 64 DSP48E2s):
            // zero fabric adders, 16b lo-lanes (8b pure INT8) and 8b hi-lanes.
            wire [7:0] pv_b8 = pool_vec_multi
                ? (pool_vec_pix_cap[2] ? act_rd_data[8*pvl[3:0] +: 8]
                                       : act_rd_data[8*pvl[4:0] +: 8])
                : act_rd_data[8*pvl[5:0] +: 8];
            if (pvl < 32) begin : g_pv_lo
                if (HAS_INT16 != 0) begin : g_pv_lo_i16
                    wire                    pv_pen   = pool_vec_multi
                        ? (cfg_int16
                           ? (pv_f_pix[4] == {2'd0, pvl[4]})
                           : (pool_vec_pix_cap[2] ? (pv_f_pix[4] == {1'b0, pvl[5:4]})
                                                  : (pv_f_pix[4] == {2'd0, pvl[5]})))
                        : 1'b1;
                    wire [15:0]             pv_h16   = pool_vec_multi
                        ? act_rd_data[16*pvl[3:0] +: 16]
                        : act_rd_data[16*pvl[4:0] +: 16];
                    wire signed [15:0]      pv_val16 = cfg_int16
                        ? $signed(pv_h16) : $signed({{8{pv_b8[7]}}, pv_b8});
`ifdef TARGET_FPGA_XILINX
                    // The sign of a widened difference implements strict
                    // signed comparison, including -32768 vs +32767.
                    (* use_dsp = "yes" *) wire signed [16:0] pv_diff;
                    assign pv_diff = $signed(pv_acc_lo[pvl]) - pv_val16;
                    wire pv_gt = pv_diff[16];
`else
                    wire                    pv_gt    = (pv_val16 > pv_acc_lo[pvl]);
`endif
                    assign pv_take[pvl] = !pv_f_oob[4] && pv_pen && pv_gt;
                    assign pv_sample_lo[pvl] = pv_val16;
                end else begin : g_pv_lo_i8
                    wire                    pv_pen  = pool_vec_multi
                        ? (pool_vec_pix_cap[2] ? (pv_f_pix[4] == {1'b0, pvl[5:4]})
                                               : (pv_f_pix[4] == {2'd0, pvl[5]}))
                        : 1'b1;
                    wire signed [7:0]       pv_val8 = $signed(pv_b8);
                    wire                    pv_gt   = (pv_val8 > pv_acc_lo[pvl]);
                    assign pv_take[pvl] = !pv_f_oob[4] && pv_pen && pv_gt;
                    assign pv_sample_lo[pvl] = pv_val8;
                end
            end else begin : g_pv_hi
                // Lanes 32..63 are INT8-only (never read in INT16): 8-bit MaxPool compare.
                wire                       pv_pen  = pool_vec_multi
                    ? (!cfg_int16 && (pool_vec_pix_cap[2] ? (pv_f_pix[4] == {1'b0, pvl[5:4]})
                                                          : (pv_f_pix[4] == {2'd0, pvl[5]})))
                    : !cfg_int16;
                wire signed [7:0]          pv_val8 = $signed(pv_b8);
                wire                       pv_gt   = (pv_val8 > pv_acc_hi[pvl-32]);
                assign pv_take[pvl] = !pv_f_oob[4] && pv_pen && pv_gt;
                assign pv_sample_hi[pvl-32] = pv_val8;
            end
        end
    endgenerate
    wire [39:0] sh_ofm_term_h_w = sh_ofm_oh_r * out_tile_row_c;
    wire [15:0] ofm_w_op_a_w    = tile_setup_mul_w ? cur_tile_w_w : sh_ofm_ow_r;
    wire [32:0] sh_ofm_term_w_w = ofm_w_op_a_w * cfg_out_c;
    wire [31:0] shared_ofm_base_w = sh_ofm_base_r;
    wire [1:0]  sh_ofm_base_lo2   = sh_ofm_base_r[1:0];

    // 1-LUT6-level thermometer mask: bit i is 1 iff i < n (replaces 64-bit
    // ((64'h1 << n) - 64'h1) which synthesized a 16-deep CARRY4 subtractor).
    // All writeback masks are contiguous. Register the interval once and
    // expand after selection, preserving byte tails and unaligned DW starts.
    reg [1:0] wr_first_byte;
    reg [6:0] wr_end_byte;
    function [63:0] mask64_lt;
        input [6:0] n;
        integer mi;
        begin
            for (mi = 0; mi < 64; mi = mi + 1)
                mask64_lt[mi] = (mi[6:0] < n);
        end
    endfunction
    assign act_wr_mask = mask64_lt(wr_end_byte) & {{61{1'b1}},
                          wr_first_byte <= 2'd2, wr_first_byte <= 2'd1, wr_first_byte == 2'd0};

    // ─── Dedicated 64-lane 3-Stage Pipelined MAC Datapath & Unified racc / racc_sh ───
    // Stage M0 (row_mac_fire_w): RAMD32/mux -> m_act_r / m_wgt_r (DSP48E1 AREG/BREG)
    // Stage M1 (mac_s1_vld):     m_act_r * m_wgt_r -> m_prod_r (DSP48E1 PREG) + popcnt64
    // Stage M2 (mac_s2_vld):     m_prod_r + racc -> racc (pure 44-bit CARRY4)
    // Zero throughput loss (1 MAC/cycle); S_ROW_PUSH drains 2 pipeline cycles safely.
    wire        row_mac_fire_w  = (state == S_ROW_MAC) && mac_step_go_w;
    wire        row_mac_kdone_w = row_dw ? (row_ki + 16'd1 >= row_klen)
                                : ((row_ki + 16'd1 >= (row_kslice ? row_ksend : row_klen))
                                   && !(row_kslice && row_ksend < row_klen));
    wire        row_push_snap_w = (state == S_ROW_PUSH) && !row_bg_busy_w
                               && !mac_s1_vld && !mac_s2_vld;

    wire        dw_mac_fire_w   = (state == S_DW_ACT_STREAM) && dw_mac_vld;
    wire        dw_clr_w        = dw_mac_clr;

    wire        pv_fast_path_w  = (state == S_POOL_SETUP) && pv_fast_cache_hit_r;
    reg         pv_cap_last_r;
    wire        pv_param_done_w = (state == S_POOL_VEC_PARAM) && pc_rd_pipe[1] && pv_cap_last_r;
    wire        pv_racc_acc_w   = pv_smp_act_w && !pool_mode && !pv_f_bend[4];
    wire        pv_racc_clr_w   = pv_fast_path_w || pv_param_done_w || pv_smp_snap_w;
    wire        pv_div_step_w   = (state == S_POOL_VEC_DIV) && pd_s4_vld;
    wire        racc_sh_we_w    = row_push_snap_w || pv_sum_snap_w;
    wire        pv_sh_we_w      = pv_smp_snap_w   || pv_div_snap_w;

    wire signed [DATA_W-1:0] row_pix_act_w [0:7];
    wire [ROW_N-1:0]         row_nz_bmp_w;

`ifdef TARGET_FPGA_XILINX
    // ─── FPGA-targeted 16x (32x64b) Byte-Enabled SDP BRAM abuf_mem ───
    // Replaces 6,912 LUTRAMs + ~2,000 logic LUTs (8-read-port distributed RAM)
    // with 16 RAMB36E1 tiles, zero write collisions, zero read collisions, and
    // zero stall cycles via 1-cycle synchronous prefetch into S_ROW_MAC.
    //
    // Addressing bijection for element a[10:0] (bank=a[10], pb=a[9:7]):
    //   64B-block parity: par = cfg_int16 ? a[5]   : a[6]   (Selects Set 0 vs Set 1)
    //   8B chunk index:   c   = cfg_int16 ? a[4:2] : a[5:3] (0..7)
    //   BRAM ID in set:   m   = (pb + c) & 3'd7             (0..7, collision-free)
    //   5-bit BRAM addr:  row = {bank, (cfg_int16 ? a[6] : 1'b0), c}
    wire        abuf_fill_go_w  = (state == S_ROW_FILL) && !ga_busy
                               && (ga_f_vld == 5'd0) && gs_p_done_r && !px_step_busy;
    wire        abuf_rd_en_w    = abuf_fill_go_w || (row_mac_fire_w && !row_dw);
    wire        abuf_rd_bank_w  = abuf_fill_go_w ? ga_bank : mac_bank;
    wire [6:0]  abuf_rd_koff_w  = abuf_fill_go_w ? 7'd0 : (mac_koff_r[6:0] + 7'd1);
    wire [4:0]  abuf_raddr_w    = { abuf_rd_bank_w,
                                    (cfg_int16 ? abuf_rd_koff_w[6] : 1'b0),
                                    (cfg_int16 ? abuf_rd_koff_w[4:2] : abuf_rd_koff_w[5:3]) };

    wire        abuf_wr_en_w    = ga_smp_en_w && !row_dw;
    // S2 gathers whole words: C, the slice boundaries and the 64-byte
    // continuation step are word-aligned. Share each four-byte write enable.
    wire [5:0]  abuf_wr_off0_w  = (`CH_ALIGN_4B != 0) ? {act_rot_b_base[5:2], 2'b00}
                                                       : act_rot_b_base;
    wire [6:0]  abuf_take_b_w   = cfg_int16 ? {gs_take_el_w[5:0], 1'b0} : gs_take_el_w;
    wire [6:0]  abuf_wr_nb_w    = (`CH_ALIGN_4B != 0) ? {abuf_take_b_w[6:2], 2'b00}
                                                       : abuf_take_b_w;
    wire [6:0]  abuf_wr_end_w   = {1'b0, abuf_wr_off0_w} + abuf_wr_nb_w;

    wire        abuf_b0_par_w   = cfg_int16 ? gs_dst0_w[5] : gs_dst0_w[6];
    wire        abuf_b0_bank_w  = gs_dst0_w[10];
    wire [2:0]  abuf_b0_pb_w    = gs_dst0_w[9:7];
    wire        abuf_b0_u6_w    = cfg_int16 ? gs_dst0_w[6] : 1'b0;

    wire [4:0]  abuf_blk1_i8_w  = gs_dst0_w[10:6] + 5'd1;
    wire [5:0]  abuf_blk1_i16_w = gs_dst0_w[10:5] + 6'd1;
    wire        abuf_b1_bank_w  = cfg_int16 ? abuf_blk1_i16_w[5]   : abuf_blk1_i8_w[4];
    wire [2:0]  abuf_b1_pb_w    = cfg_int16 ? abuf_blk1_i16_w[4:2] : abuf_blk1_i8_w[3:1];
    wire        abuf_b1_u6_w    = cfg_int16 ? abuf_blk1_i16_w[1]   : 1'b0;
    wire        abuf_b1_pbinc_w = cfg_int16 ? (gs_dst0_w[6:5] == 2'b11) : gs_dst0_w[6];
    wire        _unused_abuf_fpga = &{1'b0, abuf_rd_koff_w[1:0], abuf_blk1_i8_w[0], abuf_blk1_i16_w[0]};

    wire        abuf_s0_bank_w  = abuf_b0_par_w ? abuf_b1_bank_w : abuf_b0_bank_w;
    wire [2:0]  abuf_s0_pb_w    = abuf_b0_par_w ? abuf_b1_pb_w   : abuf_b0_pb_w;
    wire        abuf_s0_u6_w    = abuf_b0_par_w ? abuf_b1_u6_w   : abuf_b0_u6_w;
    // A 128-element boundary always goes from odd to even parity.
    // Set 1 therefore stays in block 0's pixel bank, even on a split.
    wire        abuf_s0_sh_w    = abuf_b1_pbinc_w;

    // rot_blk0 already has chunks rotated left by b0_pb inside rotl512_b above;
    // reuses shared 512-bit pad-muxed act_beat_w (zero duplicate 512b pad mux).
    wire [511:0] abuf_rot0_w    = act_beat_w;

    wire [7:0]  abuf_bwe_blk0_w [0:7];
    wire [7:0]  abuf_bwe_blk1_w [0:7];
    wire signed [DATA_W-1:0] abuf_m_elem_w [0:7];

    wire        abuf_rpar_w     = cfg_int16 ? mac_koff_r[5] : mac_koff_r[6];
    wire [2:0]  abuf_rc_w       = cfg_int16 ? mac_koff_r[4:2] : mac_koff_r[5:3];
    wire [2:0]  abuf_rb_lo_w    = cfg_int16 ? {mac_koff_r[1:0], 1'b0} : mac_koff_r[2:0];
    wire [2:0]  abuf_rb_hi_w    = {mac_koff_r[1:0], 1'b1};

    genvar gc_ab, gby_ab, gm_ab;
    generate
        for (gc_ab = 0; gc_ab < 8; gc_ab = gc_ab + 1) begin : g_abuf_bwe_c
            for (gby_ab = 0; gby_ab < 8; gby_ab = gby_ab + 1) begin : g_abuf_bwe_b
                localparam [5:0] BYTE_IDX = {gc_ab[2:0], gby_ab[2:0]};
                /* verilator lint_off CMPCONST */
                assign abuf_bwe_blk0_w[gc_ab][gby_ab] = abuf_wr_en_w
                    && (BYTE_IDX >= abuf_wr_off0_w) && ({1'b0, BYTE_IDX} < abuf_wr_end_w);
                assign abuf_bwe_blk1_w[gc_ab][gby_ab] = abuf_wr_en_w
                    && ({1'b1, BYTE_IDX} < abuf_wr_end_w);
                /* verilator lint_on CMPCONST */
            end
        end

        for (gm_ab = 0; gm_ab < 8; gm_ab = gm_ab + 1) begin : g_abuf_bram
            localparam [2:0] PREV_M = gm_ab[2:0] - 3'd1;
            wire [2:0]  c_s0_w     = gm_ab[2:0] - abuf_s0_pb_w;
            wire [2:0]  c_s1_w     = gm_ab[2:0] - abuf_b0_pb_w;
            wire [4:0]  waddr_s0_w = {abuf_s0_bank_w, abuf_s0_u6_w, c_s0_w};
            wire [4:0]  waddr_s1_w = {abuf_b0_bank_w, abuf_b0_u6_w, c_s1_w};
            wire [7:0]  bwe_s0_w   = abuf_b0_par_w ? abuf_bwe_blk1_w[c_s0_w] : abuf_bwe_blk0_w[c_s0_w];
            wire [7:0]  bwe_s1_w   = abuf_b0_par_w ? abuf_bwe_blk0_w[c_s1_w] : abuf_bwe_blk1_w[c_s1_w];
            wire [63:0] wdata_s0_w = abuf_s0_sh_w ? abuf_rot0_w[64*PREV_M +: 64] : abuf_rot0_w[64*gm_ab +: 64];
            wire [63:0] wdata_s1_w = abuf_rot0_w[64*gm_ab +: 64];

            (* ram_style = "block" *) reg [63:0] bram_s0 [0:31];
            (* ram_style = "block" *) reg [63:0] bram_s1 [0:31];
            reg [63:0] q_s0_r;
            reg [63:0] q_s1_r;
            integer bi_ab0, bi_ab1;

            always @(posedge clk) begin
                if (!stall) begin
                    for (bi_ab0 = 0; bi_ab0 < 8; bi_ab0 = bi_ab0 + 1) begin
                        if (bwe_s0_w[bi_ab0])
                            bram_s0[waddr_s0_w][8*bi_ab0 +: 8] <= wdata_s0_w[8*bi_ab0 +: 8];
                    end
                end
                if (abuf_rd_en_w && !stall)
                    q_s0_r <= bram_s0[abuf_raddr_w];
            end

            always @(posedge clk) begin
                if (!stall) begin
                    for (bi_ab1 = 0; bi_ab1 < 8; bi_ab1 = bi_ab1 + 1) begin
                        if (bwe_s1_w[bi_ab1])
                            bram_s1[waddr_s1_w][8*bi_ab1 +: 8] <= wdata_s1_w[8*bi_ab1 +: 8];
                    end
                end
                if (abuf_rd_en_w && !stall)
                    q_s1_r <= bram_s1[abuf_raddr_w];
            end

            wire [63:0] q_sel_w = abuf_rpar_w ? q_s1_r : q_s0_r;
            wire [7:0]  b_lo_w  = q_sel_w[8*abuf_rb_lo_w +: 8];
            if (HAS_INT16 != 0) begin : g_ab_elem_i16
                wire [7:0] b_hi_w = q_sel_w[8*abuf_rb_hi_w +: 8];
                assign abuf_m_elem_w[gm_ab] = cfg_int16
                    ? $signed({b_hi_w, b_lo_w})
                    : {{8{b_lo_w[7]}}, b_lo_w};
            end else begin : g_ab_elem_i8
                assign abuf_m_elem_w[gm_ab] = $signed(b_lo_w);
            end
        end
    endgenerate
`endif

    genvar gp_pa, gl_acc;
    generate
        for (gp_pa = 0; gp_pa < 8; gp_pa = gp_pa + 1) begin : g_row_pix_act
`ifdef TARGET_FPGA_XILINX
            wire [2:0] pix_pb_w = (row_pix_sh == 3'd0) ? mac_koff_r[9:7]
                                : (row_pix_sh == 3'd1) ? {gp_pa[0],   mac_koff_r[8:7]}
                                : (row_pix_sh == 3'd2) ? {gp_pa[1:0], mac_koff_r[7]}
                                                       : gp_pa[2:0];
            wire [2:0] pix_m_w  = pix_pb_w + abuf_rc_w;
            assign row_pix_act_w[gp_pa] = abuf_m_elem_w[pix_m_w];
`else
            assign row_pix_act_w[gp_pa] =
                $signed(abuf_rd_w[mac_koff_w[5:0]][gp_pa*DATA_W +: DATA_W]);
`endif
        end

        for (gl_acc = 0; gl_acc < ROW_N; gl_acc = gl_acc + 1) begin : g_racc_regs
            // Slot-aligned pixel packing: pixel p occupies lanes [p*slot .. p*slot + row_nch - 1]
            // where slot = ROW_N >> row_pix_sh[1:0] (64/32/16/8; ROW_PSH_MAX=3).
            wire [1:0] rpsh2_l  = row_pix_sh[1:0];
            wire [5:0] lane_c_l = (rpsh2_l == 2'd0) ? gl_acc[5:0]
                                : (rpsh2_l == 2'd1) ? {1'b0, gl_acc[4:0]}
                                : (rpsh2_l == 2'd2) ? {2'd0, gl_acc[3:0]}
                                                    : {3'd0, gl_acc[2:0]};
            wire [2:0] lane_p_l = (rpsh2_l == 2'd0) ? 3'd0
                                : (rpsh2_l == 2'd1) ? {2'd0, gl_acc[5]}
                                : (rpsh2_l == 2'd2) ? {1'b0, gl_acc[5:4]}
                                                    : gl_acc[5:3];
            wire signed [DATA_W-1:0] row_m_act_l = row_dw ? avec_rd_w[gl_acc]
                : ((rpsh2_l == 2'd0) ? row_pix_act_w[0]
                 : (rpsh2_l == 2'd1) ? row_pix_act_w[gl_acc[5]]
                 : (rpsh2_l == 2'd2) ? row_pix_act_w[gl_acc[5:4]]
                                     : row_pix_act_w[gl_acc[5:3]]);
            wire signed [DATA_W-1:0] row_m_wgt_l =
                  (rpsh2_l == 2'd0) ? wrow_rd_w[gl_acc]
                : (rpsh2_l == 2'd1) ? wrow_rd_w[{1'b0, gl_acc[4:0]}]
                : (rpsh2_l == 2'd2) ? wrow_rd_w[{2'd0, gl_acc[3:0]}]
                                    : wrow_rd_w[{3'd0, gl_acc[2:0]}];
            wire                     lane_act_l = ({1'b0, lane_c_l} < row_nch)
                                               && ({2'd0, lane_p_l} < row_pv);
            wire                     div_hit_l  = (pd_s4_lane == gl_acc[5:0]);
            // Direct AvgPool/SumPool activation feed (pool_vec_multi is always 0 when pool_mode==1).
            // OOB taps zero the 1-bit m_wgt_l LSB (act * 0 = 0), eliminating a 1,024-bit AND layer here.
            wire signed [DATA_W-1:0] pv_avg_val_l;
            if ((HAS_INT16 != 0) && (gl_acc < 32)) begin : g_pv_avg_i16
                wire [7:0]  pv_ab8_l  = act_rd_data[8*gl_acc +: 8];
                wire [15:0] pv_ah16_l = act_rd_data[16*gl_acc +: 16];
                assign pv_avg_val_l   = cfg_int16 ? $signed(pv_ah16_l)
                                                  : $signed({{8{pv_ab8_l[7]}}, pv_ab8_l});
            end else if (HAS_INT16 != 0) begin : g_pv_avg_hi
                wire [7:0] pv_ab8_l = act_rd_data[8*gl_acc +: 8];
                assign pv_avg_val_l = $signed({{8{pv_ab8_l[7]}}, pv_ab8_l});
            end else begin : g_pv_avg_i8
                assign pv_avg_val_l = $signed(act_rd_data[8*gl_acc +: 8]);
            end

            wire signed [DATA_W-1:0] pv_avg_wgt_l = {{(DATA_W-1){1'b0}}, !pv_f_oob[4]};
            wire signed [DATA_W-1:0] m_act_l;
            wire signed [DATA_W-1:0] m_wgt_l;
            wire                     m_acc_en_l;
            wire                     m_acc_clr_l;

            if (gl_acc < ARRAY_SIZE) begin : g_mac_dw_mux
                wire dw_stream_l = (state == S_DW_ACT_STREAM);
                assign m_act_l     = pv_avg_iss_w ? pv_avg_val_l
                                   : dw_stream_l  ? dw_fb_val_w[gl_acc]
                                                  : row_m_act_l;
                assign m_wgt_l     = pv_avg_iss_w ? pv_avg_wgt_l
                                   : dw_stream_l  ? dw_fb_wgt_w[gl_acc]
                                                  : row_m_wgt_l;
                assign m_acc_en_l  = dw_mac_fire_w || pv_avg_s2_vld || (mac_s2_vld && lane_act_l);
                assign m_acc_clr_l = dw_mac_fire_w ? dw_clr_w
                                   : pv_avg_s2_vld ? pv_avg_s2_clr
                                                   : mac_s2_clr;
            end else begin : g_mac_row_only
                assign m_act_l     = pv_avg_iss_w ? pv_avg_val_l : row_m_act_l;
                assign m_wgt_l     = pv_avg_iss_w ? pv_avg_wgt_l : row_m_wgt_l;
                assign m_acc_en_l  = pv_avg_s2_vld || (mac_s2_vld && lane_act_l);
                assign m_acc_clr_l = pv_avg_s2_vld ? pv_avg_s2_clr : mac_s2_clr;
            end

            // 1-bit registered non-zero flag (optional perf counter only; decoupled from Pool/DW)
            if (`HAS_PERF_NZ != 0) begin : g_perf_nz
                reg m_act_nz_l_r;
                always @(posedge clk)
                    if (!stall)
                        m_act_nz_l_r <= (row_m_act_l != {DATA_W{1'b0}});
                assign row_nz_bmp_w[gl_acc] = lane_act_l && m_act_nz_l_r;
            end else begin : g_perf_nz_off
                assign row_nz_bmp_w[gl_acc] = 1'b0;
            end

            // Pure 3-stage DSP48E1 MACC template (AREG/BREG + MREG + 44-bit PREG):
            // zero external writers (Vector Pool decoupled into pv_acc) and no reset,
            // mapping all 64 lanes into 1 DSP48E1 each with 0 fabric adder LUTs.
            reg signed [DATA_W-1:0]   m_act_l_r;
            reg signed [DATA_W-1:0]   m_wgt_l_r;
            `ifdef TARGET_FPGA_XILINX
            (* use_dsp = "yes" *)
            `endif
            reg signed [PROD_M_W-1:0] m_prod_l_r;
            `ifdef TARGET_FPGA_XILINX
            (* use_dsp = "yes" *)
            `endif
            reg signed [ACC_W-1:0]    m_acc_l_r;
            wire signed [ACC_W-1:0]   m_prod_ext_l =
                $signed({{(ACC_W-PROD_M_W){m_prod_l_r[PROD_M_W-1]}}, m_prod_l_r});
            always @(posedge clk) begin
                if (!stall) begin
                    m_act_l_r  <= m_act_l;
                    m_wgt_l_r  <= m_wgt_l;
                    m_prod_l_r <= m_act_l_r * m_wgt_l_r;
                    if (m_acc_en_l) begin
                        if (m_acc_clr_l)
                            m_acc_l_r <= m_prod_ext_l;
                        else
                            m_acc_l_r <= m_acc_l_r + m_prod_ext_l;
                    end
                end
            end
            assign racc_w[gl_acc] = m_acc_l_r;

            // Decoupled shadows:
            //   - racc_sh (64x44b) captures ONLY DSP48E2 racc_w (Conv/DW/FC/SumPool) -> 0 LUTs under CH_ALIGN_4B=1
            //   - pv_sh (32x16b + 32x8b = 768b) captures MaxPool/AvgPool -> cuts ~2,000+ upper-bit mux LUTs
            // Hold a losing MaxPool sample with CE. On the final tap the
            // shadow sees the winning sample while the accumulator clears.
            wire pv_acc_we_l = (pv_racc_acc_w && pv_take[gl_acc])
                            || (pv_div_step_w && div_hit_l);
            wire pv_snap_take_l = pv_smp_snap_w && pv_take[gl_acc];
            if (gl_acc < 32) begin : g_pv_reg_lo
                always @(posedge clk) begin
                    if (!stall) begin
                        if (pv_racc_clr_w)
                            pv_acc_lo[gl_acc] <= pv_init_acc_lo_w;
                        else if (pv_acc_we_l)
                            pv_acc_lo[gl_acc] <= pv_racc_acc_w ? pv_sample_lo[gl_acc] : pd_s4_res[PV_W-1:0];
                        if (pv_sh_we_w)
                            pv_sh_lo[gl_acc] <= pv_snap_take_l ? pv_sample_lo[gl_acc] : pv_acc_lo[gl_acc];
                    end
                end
            end else begin : g_pv_reg_hi
                always @(posedge clk) begin
                    if (!stall) begin
                        if (pv_racc_clr_w)
                            pv_acc_hi[gl_acc-32] <= pv_init_acc_hi_w;
                        else if (pv_acc_we_l)
                            pv_acc_hi[gl_acc-32] <= pv_racc_acc_w ? pv_sample_hi[gl_acc-32] : pd_s4_res[PV_HI_W-1:0];
                        if (pv_sh_we_w)
                            pv_sh_hi[gl_acc-32] <= pv_snap_take_l ? pv_sample_hi[gl_acc-32] : pv_acc_hi[gl_acc-32];
                    end
                end
            end

            always @(posedge clk) begin
                if (!stall && racc_sh_we_w) begin
                    if ((`CH_ALIGN_4B != 0) || pv_sum_snap_w || lane_act_l)
                        racc_sh[gl_acc] <= racc_w[gl_acc];
                    else
                        racc_sh[gl_acc] <= $signed({ACC_W{1'b0}});
                end
            end
        end
    endgenerate

    // ─── Dedicated 16-Lane Wide PPU Feeder (decoupled from main 50-state FSM) ───
    // Extracting the 2,000-bit wide PPU operand bus (acc/bias/mult/shift/zp) into
    // a standalone per-lane register block with explicit 4-way/2-way muxes and
    // native FDRE clock enables eliminates giant FSM priority-mux trees and
    // redundant per-bit lane-active zero-gating (inactive lanes are gated by
    // ppu_valid_w[l] == 0 inside npu_ppu).
    wire ppu_w_from_bg      = bg_push_on;
    wire ppu_w_from_racc    = bg_push_on && !bg_push_from_pv_r;
    wire ppu_w_from_pv      = bg_push_on &&  bg_push_from_pv_r;
    wire ppu_w_from_dw      = !bg_push_on && (state == S_DW_PPU_WAIT) && (ppu_wait_cnt == 0);
    wire ppu_w_from_add_ppu = !bg_push_on && (state == S_ADD_VEC_COMPUTE) && !is_mul && !av_iss_done;
    wire ppu_w_from_mul_alu = !bg_push_on && (state == S_ADD_VEC_COMPUTE) &&  is_mul && av_s3_vld;
    wire ppu_w_from_add     = ppu_w_from_add_ppu || ppu_w_from_mul_alu;
    wire ppu_w_from_rsz     = !bg_push_on && (state == S_RSZ_VEC_PPU);
    wire ppu_w_acc_en       = ppu_w_from_bg || ppu_w_from_dw || ppu_w_from_add || ppu_w_from_rsz;
    wire ppu_w_pc_en        = ppu_w_from_bg || ppu_w_from_dw || ppu_w_from_rsz;
    wire ppu_w_mul_msb_en   = (state == S_ADD_PARAM) && (add_param_phase == 2'd2)
                           && is_mul && (add_param_idx == 2'd2);
    wire ppu_w_mul_zp_en    = (state == S_ADD_PARAM) && (add_param_phase == 2'd2)
                           && is_mul && (add_param_idx == 2'd3);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            ppu_add_phase <= 2'd0;
        else if (!stall)
            ppu_add_phase <= ppu_w_from_add_ppu
                           ? (is_concat ? 2'd3 : (av_iss_ph_b ? 2'd2 : 2'd1))
                           : 2'd0;
    end

    // ─── Dedicated add_vec_a / add_vec_b Capture (decoupled from 50-state FSM) ───
    wire add_veca_we_w       = ((state == S_ADD_VEC_READ_A) && (add_rd_phase == 3'd3))
                            || ((state == S_ADD_VEC_WAIT)   && (add_pf_phase == 3'd3))
                            || ((state == S_RSZ_VEC_READ)   && (rsz_rd_phase == 3'd5))
                            || ((state == S_RSZ_VEC_WAIT)   && (rsz_pf_phase == 3'd5));
    wire add_vecb_from_wgt_w = is_mul_bcast
                            && (((state == S_ADD_VEC_READ_A) && (add_rd_phase == 3'd3))
                             || ((state == S_ADD_VEC_WAIT)   && (add_pf_phase == 3'd3)));
    wire add_vecb_from_act_w = !ch_step_mode
                            && (((state == S_ADD_VEC_READ_A) && (add_rd_phase == 3'd4))
                             || ((state == S_ADD_VEC_WAIT)   && (add_pf_phase == 3'd4)));
    always @(posedge clk) begin
        if (!stall) begin
            if (add_veca_we_w)
                add_vec_a <= act_rd_data;
            if (add_vecb_from_wgt_w || add_vecb_from_act_w)
                add_vec_b <= add_vecb_from_wgt_w ? wgt_rd_data : act_rd_data;
        end
    end

    wire [2:0] wf_av_sub_w = is_mul ? av_s3_sub : vec_ppu_sub;
    wire       wf_use_b_w  = ppu_w_from_add_ppu && av_iss_ph_b;
    wire [8*PPU_N-1:0]  wf_vec_sub8_w  = wf_use_b_w ? add_vecb_sub8_w  : add_veca_sub8_w;
    wire [16*PPU_N-1:0] wf_vec_sub16_w = wf_use_b_w ? add_vecb_sub16_w : add_veca_sub16_w;

    genvar gp_wf;
    generate
        for (gp_wf = 0; gp_wf < PPU_N; gp_wf = gp_wf + 1) begin : g_ppu_wfeed
            wire [5:0] wf_bg_idx  = (PPU_N == 8) ? {bg_push_sub[2:0], gp_wf[2:0]} : {bg_push_sub[1:0], gp_wf[3:0]};
            wire [5:0] wf_add_idx = (PPU_N == 8) ? {wf_av_sub_w[2:0], gp_wf[2:0]} : {wf_av_sub_w[1:0], gp_wf[3:0]};
            wire [5:0] wf_rsz_idx = (PPU_N == 8) ? {vec_ppu_sub[2:0], gp_wf[2:0]} : {vec_ppu_sub[1:0], gp_wf[3:0]};

            wire wf_vld_nxt = ppu_w_from_bg  ? ({3'd0, wf_bg_idx}  < ppu_nlane)
                            : ppu_w_from_dw  ? (gp_wf[4:0]         < dw_nch)
                            : ppu_w_from_add ? ({1'b0, wf_add_idx} < add_vec_nch)
                            : ppu_w_from_rsz ? ({1'b0, wf_rsz_idx} < rsz_vec_nch)
                                             : 1'b0;

            wire signed [DATA_W-1:0] wf_vec_el;
            if (HAS_INT16 != 0) begin : g_wf_rsz_i16
                assign wf_vec_el = cfg_int16
                    ? $signed(wf_vec_sub16_w[16*gp_wf +: 16])
                    : $signed({{8{wf_vec_sub8_w[8*gp_wf + 7]}}, wf_vec_sub8_w[8*gp_wf +: 8]});
            end else begin : g_wf_rsz_i8
                assign wf_vec_el = $signed(wf_vec_sub8_w[8*gp_wf +: 8]);
            end

            // Narrow 16b/8b Pool shadow read (shares narrow sign-extended slot with Add/Concat/Resize)
            wire signed [PV_W-1:0]    wf_pv_lo_w = pv_sh_lo[wf_bg_idx[4:0]];
            wire signed [PV_HI_W-1:0] wf_pv_hi_w = pv_sh_hi[wf_bg_idx[4:0]];
            wire signed [DATA_W-1:0]  wf_pv_el;
            if (PV_W > PV_HI_W) begin : g_wf_pv_ext
                assign wf_pv_el = wf_bg_idx[5]
                    ? $signed({{(PV_W-PV_HI_W){wf_pv_hi_w[PV_HI_W-1]}}, wf_pv_hi_w})
                    : wf_pv_lo_w;
            end else begin : g_wf_pv_eq
                assign wf_pv_el = wf_bg_idx[5] ? wf_pv_hi_w : wf_pv_lo_w;
            end

            wire signed [DATA_W-1:0] wf_narrow_el  = ppu_w_from_pv ? wf_pv_el : wf_vec_el;
            wire signed [ACC_W-1:0]  wf_mul_acc    = {{(ACC_W-VEC_PROD_W){av_acc_r[gp_wf][VEC_PROD_W-1]}}, av_acc_r[gp_wf]};
            wire signed [ACC_W-1:0]  wf_bg_acc     = racc_sh[wf_bg_idx];
            wire signed [ACC_W-1:0]  wf_narrow_acc = {{(ACC_W-DATA_W){wf_narrow_el[DATA_W-1]}}, wf_narrow_el};
            wire signed [ACC_W-1:0]  wf_acc_nxt;

            if (gp_wf < ARRAY_SIZE) begin : g_wf_acc_dw
                assign wf_acc_nxt = ppu_w_from_racc    ? wf_bg_acc
                                  : ppu_w_from_dw      ? racc_w[gp_wf]
                                  : ppu_w_from_mul_alu ? wf_mul_acc
                                                       : wf_narrow_acc;
            end else begin : g_wf_acc_nodw
                // Lanes >= ARRAY_SIZE are never valid during dw_stream (dw_nch <= ARRAY_SIZE).
                assign wf_acc_nxt = ppu_w_from_racc    ? wf_bg_acc
                                  : ppu_w_from_mul_alu ? wf_mul_acc
                                                       : wf_narrow_acc;
            end

            wire [14:0]      wf_mult_nxt  = ppu_w_from_add_ppu ? (av_iss_ph_b ? add_M_B : add_M_A)
                                          : ppu_w_mul_msb_en   ? param_rd_data[14:0]
                                                               : pc_rd_flat_w[PC_W*gp_wf +  0 +: 15];
            wire [5:0]       wf_shift_nxt = ppu_w_from_add_ppu ? (av_iss_ph_b ? add_S_B : add_S_A)
                                          : ppu_w_mul_msb_en   ? param_rd_data[21:16]
                                                               : pc_rd_flat_w[PC_W*gp_wf + 15 +: 6];
            wire [ZP_W-1:0]  wf_zp_nxt    = ppu_w_mul_zp_en    ? param_rd_data[ZP_W-1:0]
                                                               : pc_rd_flat_w[PC_W*gp_wf + 21 +: ZP_W];

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n)
                    ppu_valid_w[gp_wf] <= 1'b0;
                else if (!stall)
                    ppu_valid_w[gp_wf] <= wf_vld_nxt;
            end

            always @(posedge clk) begin
                if (!stall) begin
                    if (ppu_w_acc_en)
                        ppu_acc_w[ACC_W*gp_wf +: ACC_W] <= wf_acc_nxt;
                    if (ppu_w_pc_en || ppu_w_mul_msb_en || ppu_w_from_add_ppu) begin
                        ppu_mult_w[15*gp_wf +: 15]       <= wf_mult_nxt;
                        ppu_shift_w[6*gp_wf +: 6]        <= wf_shift_nxt;
                    end
                    // OP_MUL gates bias_en=0 in npu_top, so ppu_bias_w wires 1:1 from param cache.
                    if (ppu_w_pc_en)
                        ppu_bias_w[ACC_W*gp_wf +: ACC_W] <= pc_rd_flat_w[PC_W*gp_wf + (21+ZP_W) +: ACC_W];
                    if (ppu_w_pc_en || ppu_w_mul_zp_en)
                        ppu_zp_w[ZP_W*gp_wf +: ZP_W] <= wf_zp_nxt;
                end
            end
        end
    endgenerate

    // ─── Shared 1024->512-bit Byte Right-Shifter for row_scatter_pack & row_pack ───
    // Mutually exclusive drain modes share one 7-stage narrowed barrel shifter instead of
    // two full 1024-bit dynamic shifters + 1024-bit subtractor mask.
    function [511:0] shr1024to512_b;
        input [1023:0] din;
        input [6:0]    sh;
        reg [1015:0] s6;
        reg [759:0]  s5;
        reg [631:0]  s4;
        reg [567:0]  s3;
        reg [535:0]  s2;
        reg [519:0]  s1;
        begin
            s6 = sh[6] ? {504'd0, din[1023:512]} : din[1015:0];
            s5 = sh[5] ? s6[1015:256]            : s6[759:0];
            s4 = sh[4] ? s5[759:128]             : s5[631:0];
            s3 = sh[3] ? s4[631:64]              : s4[567:0];
            s2 = sh[2] ? s3[567:32]              : s3[535:0];
            s1 = sh[1] ? s2[535:16]              : s2[519:0];
            shr1024to512_b = sh[0] ? s1[519:8]   : s1[511:0];
        end
    endfunction

    // Pure INT8 512->512-bit right-shifters (eliminates 512 FFs + top shift stage)
    function [511:0] shr512to512_b;
        input [511:0] din;
        input [5:0]   sh;
        reg [511:0] s5, s4, s3, s2, s1;
        begin
            s5 = sh[5] ? {256'd0, din[511:256]} : din;
            s4 = sh[4] ? {128'd0, s5[511:128]}  : s5;
            s3 = sh[3] ? { 64'd0, s4[511:64]}   : s4;
            s2 = sh[2] ? { 32'd0, s3[511:32]}   : s3;
            s1 = sh[1] ? { 16'd0, s2[511:16]}   : s2;
            shr512to512_b = sh[0] ? {8'd0, s1[511:8]} : s1;
        end
    endfunction

    wire [8:0]   obuf_snbytes_w = cfg_int16 ? ({2'd0, ppu_nch} << 1) : {2'd0, ppu_nch};
    wire [6:0]   ppu_slot_bytes_w = (row_pix_sh == 3'd1) ? (cfg_int16 ? 7'd64 : 7'd32)
                                  : (row_pix_sh == 3'd2) ? (cfg_int16 ? 7'd32 : 7'd16)
                                  : (row_pix_sh == 3'd3) ? (cfg_int16 ? 7'd16 : 7'd8)
                                                         : obuf_snbytes_w[6:0];
    wire [6:0]   obuf_rsh_w     = row_scatter ? scatter_srcb_r : ob_i[6:0];
    wire [511:0] obuf_sh512_w;
    generate
        if (`CH_ALIGN_4B != 0) begin : g_obuf_slots
            // Scatter addresses are multiples of the power-of-two pixel slot
            // (8/16/32/64 B), plus 64 B for the second INT16 beat. Selecting
            // a smaller slot only changes the low bytes enabled by act_wr_mask.
            wire [511:0] beat;
            if (HAS_INT16 != 0) begin : g_two_beats
                assign beat = scatter_srcb_r[6] ? obuf[1023:512] : obuf[511:0];
            end else begin : g_one_beat
                assign beat = obuf[511:0];
            end
            wire [255:0] half = scatter_srcb_r[5] ? beat[511:256] : beat[255:0];
            wire [127:0] quad = scatter_srcb_r[4] ? half[255:128] : half[127:0];
            wire [63:0] slot8 = scatter_srcb_r[3] ? quad[127:64] : quad[63:0];
            assign obuf_sh512_w = {beat[511:256], half[255:128], quad[127:64], slot8};
        end else if (HAS_INT16 != 0) begin : g_obuf_sh_i16
            assign obuf_sh512_w = shr1024to512_b(obuf, obuf_rsh_w);
        end else begin : g_obuf_sh_i8
            assign obuf_sh512_w = shr512to512_b(obuf, obuf_rsh_w[5:0]);
        end
    endgenerate

    // (Shared 16-lane rounding right-shifter lives in u_vec_alu above)

    // ─── Unified Packed obuf Capture & Dedicated 512-bit act_wr_wide Feeder ───
    // All 4 wide-PPU capture paths (row_cap, pv_cap, S_ADD_VEC, S_RSZ_VEC) store packed
    // bytes in obuf (128b/beat INT8, 256b/beat INT16), eliminating 3 redundant 1024->512
    // packers and keeping obuf[1023:512] single-writer (row_cap INT16 >32ch only).
    // Extracting obuf & act_wr_wide out of the 50-state FSM also drops 1,536 FFs from rst_n.
    wire obuf_is_row_cap_w = row_ppu && !row_drain && ppu_vout_w[0];
    wire obuf_is_pv_wb_w   = !use_row && (pv_q_cnt != 3'd0) && ppu_vout_w[0];
    wire obuf_is_vec_cap_w = ((state == S_ADD_VEC_COMPUTE) || (state == S_ADD_VEC_WAIT)
                           || (state == S_RSZ_VEC_PPU)     || (state == S_RSZ_VEC_WAIT))
                          && ppu_vout_w[0];
    wire obuf_cap_any_w    = obuf_is_row_cap_w || obuf_is_pv_wb_w || obuf_is_vec_cap_w;
    wire [2:0] obuf_cap_sub_w = obuf_is_row_cap_w ? row_cap_sub : vec_cap_sub;
    wire       obuf_use_halo_w = obuf_is_row_cap_w && halo_output_pad_r;

    wire [8*PPU_N-1:0]  obuf_chunk8_w;
    wire [511:0] obuf_base_lo_w = (`CH_ALIGN_4B != 0) ? obuf[511:0]
                                : ((obuf_cap_sub_w == 3'd0) ? 512'd0 : obuf[511:0]);
    wire [511:0] obuf_merged_lo_w;
    genvar gp_ob;
    generate
        if (HAS_INT16 != 0) begin : g_obuf_cap_i16
            wire [16*PPU_N-1:0] obuf_chunk16_w;
            for (gp_ob = 0; gp_ob < PPU_N; gp_ob = gp_ob + 1) begin : g_obuf_chunk
                wire [DATA_W-1:0] ob_lane_v = ppu_vout_w[gp_ob]
                    ? (obuf_use_halo_w ? pc_zp_cap_flat_w[ZP_W*gp_ob +: ZP_W]
                                       : ppu_out_w[DATA_W*gp_ob +: DATA_W])
                    : {DATA_W{1'b0}};
                assign obuf_chunk16_w[16*gp_ob +: 16] = ob_lane_v;
                assign obuf_chunk8_w[8*gp_ob   +: 8]  = ob_lane_v[7:0];
            end

            if (PPU_N == 8) begin : g_obuf_merge8
                wire [511:0] obuf_base_hi_w = (`CH_ALIGN_4B != 0) ? obuf[1023:512]
                                            : ((row_cap_sub == 3'd0) ? 512'd0 : obuf[1023:512]);
                wire [511:0] obuf_merged_hi_w;
                assign obuf_merged_lo_w = cfg_int16
                    ? { (obuf_cap_sub_w == 3'd3) ? obuf_chunk16_w : obuf_base_lo_w[511:384],
                        (obuf_cap_sub_w == 3'd2) ? obuf_chunk16_w : obuf_base_lo_w[383:256],
                        (obuf_cap_sub_w == 3'd1) ? obuf_chunk16_w : obuf_base_lo_w[255:128],
                        (obuf_cap_sub_w == 3'd0) ? obuf_chunk16_w : obuf_base_lo_w[127:  0] }
                    : { (obuf_cap_sub_w == 3'd7) ? obuf_chunk8_w  : obuf_base_lo_w[511:448],
                        (obuf_cap_sub_w == 3'd6) ? obuf_chunk8_w  : obuf_base_lo_w[447:384],
                        (obuf_cap_sub_w == 3'd5) ? obuf_chunk8_w  : obuf_base_lo_w[383:320],
                        (obuf_cap_sub_w == 3'd4) ? obuf_chunk8_w  : obuf_base_lo_w[319:256],
                        (obuf_cap_sub_w == 3'd3) ? obuf_chunk8_w  : obuf_base_lo_w[255:192],
                        (obuf_cap_sub_w == 3'd2) ? obuf_chunk8_w  : obuf_base_lo_w[191:128],
                        (obuf_cap_sub_w == 3'd1) ? obuf_chunk8_w  : obuf_base_lo_w[127: 64],
                        (obuf_cap_sub_w == 3'd0) ? obuf_chunk8_w  : obuf_base_lo_w[ 63:  0] };
                assign obuf_merged_hi_w = {
                    (row_cap_sub == 3'd7) ? obuf_chunk16_w : obuf_base_hi_w[511:384],
                    (row_cap_sub == 3'd6) ? obuf_chunk16_w : obuf_base_hi_w[383:256],
                    (row_cap_sub == 3'd5) ? obuf_chunk16_w : obuf_base_hi_w[255:128],
                    (row_cap_sub == 3'd4) ? obuf_chunk16_w : obuf_base_hi_w[127:  0]
                };
                always @(posedge clk) begin
                    if (!stall) begin
                        if (obuf_cap_any_w)
                            obuf[511:0] <= obuf_merged_lo_w;
                        if (obuf_is_row_cap_w && cfg_int16)
                            obuf[1023:512] <= obuf_merged_hi_w;
                    end
                end
            end else begin : g_obuf_merge16
                // Factor cfg_int16 mux once per 128b half (256 LUTs shared across 4 chunks)
                // and use per-chunk FDRE clock enables on obuf[1023:0] when CH_ALIGN_4B!=0.
                wire [127:0] ob_d_even_w = cfg_int16 ? obuf_chunk16_w[127:  0] : obuf_chunk8_w;
                wire [127:0] ob_d_odd_w  = cfg_int16 ? obuf_chunk16_w[255:128] : obuf_chunk8_w;
                wire ob_sel0_w = (obuf_cap_sub_w[1:0] == 2'd0);
                wire ob_sel1_w = cfg_int16 ? (obuf_cap_sub_w[1:0] == 2'd0) : (obuf_cap_sub_w[1:0] == 2'd1);
                wire ob_sel2_w = cfg_int16 ? (obuf_cap_sub_w[1:0] == 2'd1) : (obuf_cap_sub_w[1:0] == 2'd2);
                wire ob_sel3_w = cfg_int16 ? (obuf_cap_sub_w[1:0] == 2'd1) : (obuf_cap_sub_w[1:0] == 2'd3);
                assign obuf_merged_lo_w = {
                    ob_sel3_w ? ob_d_odd_w  : obuf_base_lo_w[511:384],
                    ob_sel2_w ? ob_d_even_w : obuf_base_lo_w[383:256],
                    ob_sel1_w ? ob_d_odd_w  : obuf_base_lo_w[255:128],
                    ob_sel0_w ? ob_d_even_w : obuf_base_lo_w[127:  0]
                };
                if (`CH_ALIGN_4B != 0) begin : g_obuf_ce16
                    always @(posedge clk) begin
                        if (!stall) begin
                            if (obuf_cap_any_w && ob_sel0_w) obuf[127:  0] <= ob_d_even_w;
                            if (obuf_cap_any_w && ob_sel1_w) obuf[255:128] <= ob_d_odd_w;
                            if (obuf_cap_any_w && ob_sel2_w) obuf[383:256] <= ob_d_even_w;
                            if (obuf_cap_any_w && ob_sel3_w) obuf[511:384] <= ob_d_odd_w;
                            if (obuf_is_row_cap_w && cfg_int16 && (row_cap_sub[1:0] == 2'd2))
                                obuf[767:512]  <= obuf_chunk16_w;
                            if (obuf_is_row_cap_w && cfg_int16 && (row_cap_sub[1:0] == 2'd3))
                                obuf[1023:768] <= obuf_chunk16_w;
                        end
                    end
                end else begin : g_obuf_clr16
                    wire [511:0] obuf_base_hi_w = (row_cap_sub == 3'd0) ? 512'd0 : obuf[1023:512];
                    wire [511:0] obuf_merged_hi_w = {
                        (row_cap_sub[1:0] == 2'd3) ? obuf_chunk16_w : obuf_base_hi_w[511:256],
                        (row_cap_sub[1:0] == 2'd2) ? obuf_chunk16_w : obuf_base_hi_w[255:  0]
                    };
                    always @(posedge clk) begin
                        if (!stall) begin
                            if (obuf_cap_any_w)
                                obuf[511:0] <= obuf_merged_lo_w;
                            if (obuf_is_row_cap_w && cfg_int16)
                                obuf[1023:512] <= obuf_merged_hi_w;
                        end
                    end
                end
            end
        end else begin : g_obuf_cap_i8
            for (gp_ob = 0; gp_ob < PPU_N; gp_ob = gp_ob + 1) begin : g_obuf_chunk
                wire [7:0] ob_lane_v = ppu_vout_w[gp_ob]
                    ? (obuf_use_halo_w ? pc_zp_cap_flat_w[8*gp_ob +: 8]
                                       : ppu_out_w[8*gp_ob +: 8])
                    : 8'd0;
                assign obuf_chunk8_w[8*gp_ob +: 8] = ob_lane_v;
            end

            if (PPU_N == 8) begin : g_obuf_merge8
                assign obuf_merged_lo_w = {
                    (obuf_cap_sub_w == 3'd7) ? obuf_chunk8_w : obuf_base_lo_w[511:448],
                    (obuf_cap_sub_w == 3'd6) ? obuf_chunk8_w : obuf_base_lo_w[447:384],
                    (obuf_cap_sub_w == 3'd5) ? obuf_chunk8_w : obuf_base_lo_w[383:320],
                    (obuf_cap_sub_w == 3'd4) ? obuf_chunk8_w : obuf_base_lo_w[319:256],
                    (obuf_cap_sub_w == 3'd3) ? obuf_chunk8_w : obuf_base_lo_w[255:192],
                    (obuf_cap_sub_w == 3'd2) ? obuf_chunk8_w : obuf_base_lo_w[191:128],
                    (obuf_cap_sub_w == 3'd1) ? obuf_chunk8_w : obuf_base_lo_w[127: 64],
                    (obuf_cap_sub_w == 3'd0) ? obuf_chunk8_w : obuf_base_lo_w[ 63:  0]
                };
            end else begin : g_obuf_merge16
                assign obuf_merged_lo_w = {
                    (obuf_cap_sub_w[1:0] == 2'd3) ? obuf_chunk8_w : obuf_base_lo_w[511:384],
                    (obuf_cap_sub_w[1:0] == 2'd2) ? obuf_chunk8_w : obuf_base_lo_w[383:256],
                    (obuf_cap_sub_w[1:0] == 2'd1) ? obuf_chunk8_w : obuf_base_lo_w[255:128],
                    (obuf_cap_sub_w[1:0] == 2'd0) ? obuf_chunk8_w : obuf_base_lo_w[127:  0]
                };
            end

            always @(posedge clk) begin
                if (!stall && obuf_cap_any_w)
                    obuf[511:0] <= obuf_merged_lo_w;
            end
        end
    endgenerate

    // Shared 0..3-byte alignment shifter + row_pack word combiner for act_wr_wide
    wire       row_cap_last_w        = ({1'b0, row_cap_sub} + 4'd1 >= row_cap_tgt);
    wire [8:0] row_cap_nbytes_w      = cfg_int16 ? {ppu_nlane[7:0], 1'b0} : ppu_nlane;
    wire [1:0] row_cap_grp_lo2_w     = (row_group_sh == 3'd0) ? oc_group[1:0]
                                     : (row_group_sh == 3'd1) ? {oc_group[0], 1'b0} : 2'b00;
    wire [1:0] row_cap_elem_lo2_w    = sh_ofm_base_lo2 + row_cap_grp_lo2_w;
    wire [1:0] row_cap_bbase_lo2_w   = cfg_int16 ? {row_cap_elem_lo2_w[0], 1'b0} : row_cap_elem_lo2_w;
    wire       row_cap_use_scatter_w = (ppu_npix > 5'd1) || (cfg_out_c > {9'd0, row_group_ch});
    wire       row_cap_fast_wr_w     = obuf_is_row_cap_w && row_cap_last_w && !row_cap_use_scatter_w
                                    && (row_cap_bbase_lo2_w == 2'b00)
                                    && (row_cap_nbytes_w[1:0] == 2'b00) && (row_cap_nbytes_w != 9'd0);
    wire       pv_wb_last_w          = obuf_is_pv_wb_w
                                    && ({1'b0, vec_cap_sub} + 4'd1 >= pv_q_nb[pv_q_rptr]);
    wire       wb_is_dw_w            = (state == S_DW_PPU_WAIT) && (ppu_wait_cnt != 0) && ppu_vout_w[0];
    wire       wb_is_scatter_w       = !obuf_is_row_cap_w && row_drain && row_scatter;

    wire [1:0] dw_elem_lo2_w = sh_ofm_base_lo2 + dw_ch_base[1:0];
    wire [1:0] dw_boff_lo2_w = cfg_int16 ? {dw_elem_lo2_w[0], 1'b0} : dw_elem_lo2_w;
    wire [127:0] dw_packed_128_w;
    genvar gp_dw;
    generate
        if (HAS_INT16 != 0) begin : g_dw_wb_i16
            wire [127:0] dw_b16_w;
            wire [63:0]  dw_b8_w;
            for (gp_dw = 0; gp_dw < ARRAY_SIZE; gp_dw = gp_dw + 1) begin : g_dw_wb_pack
                wire [DATA_W-1:0] dw_ov_l = ppu_out_w[DATA_W*gp_dw +: DATA_W];
                assign dw_b16_w[16*gp_dw +: 16] = ((`CH_ALIGN_4B != 0) || (gp_dw[4:0] < dw_nch)) ? dw_ov_l      : 16'd0;
                assign dw_b8_w[8*gp_dw   +: 8]  = ((`CH_ALIGN_4B != 0) || (gp_dw[4:0] < dw_nch)) ? dw_ov_l[7:0] : 8'd0;
            end
            assign dw_packed_128_w = cfg_int16 ? dw_b16_w : {64'd0, dw_b8_w};
        end else begin : g_dw_wb_i8
            wire [63:0] dw_b8_w;
            for (gp_dw = 0; gp_dw < ARRAY_SIZE; gp_dw = gp_dw + 1) begin : g_dw_wb_pack
                wire [7:0] dw_ov_l = ppu_out_w[8*gp_dw +: 8];
                assign dw_b8_w[8*gp_dw +: 8] = ((`CH_ALIGN_4B != 0) || (gp_dw[4:0] < dw_nch)) ? dw_ov_l : 8'd0;
            end
            assign dw_packed_128_w = {64'd0, dw_b8_w};
        end
    endgenerate

    wire [1:0]  sc_sboff_w    = scatter_baddr_r[1:0];
    wire        sc_s_over64_w = ((scatter_rem_r + {7'd0, sc_sboff_w}) > 9'd64);
    wire [8:0]  sc_schunk_w   = sc_s_over64_w ? (9'd64 - {7'd0, sc_sboff_w}) : scatter_rem_r;
    wire [63:0] sc_mask64_w   = (sc_schunk_w >= 9'd64) ? 64'hFFFF_FFFF_FFFF_FFFF
                                                       : mask64_lt({1'b0, sc_schunk_w[5:0]});
    wire [511:0] sc_m512_w;
    genvar gp_sc;
    generate
        if (`CH_ALIGN_4B != 0) begin : g_sc_mask_bypass
            // Under CH_ALIGN_4B, act_wr_mask already byte-enables only valid scatter bytes.
            assign sc_m512_w = obuf_sh512_w;
        end else begin : g_sc_mask_zero
            for (gp_sc = 0; gp_sc < 64; gp_sc = gp_sc + 1) begin : g_sc_mask
                assign sc_m512_w[8*gp_sc +: 8] = sc_mask64_w[gp_sc] ? obuf_sh512_w[8*gp_sc +: 8] : 8'd0;
            end
        end
    endgenerate

    wire [511:0] wb_sh_in_w  = { (`CH_ALIGN_4B != 0) ? sc_m512_w[511:128]
                                                     : (wb_is_dw_w ? 384'd0 : sc_m512_w[511:128]),
                                 (wb_is_dw_w ? dw_packed_128_w : sc_m512_w[127:0]) };
    wire [1:0]   wb_sh_amt_w = wb_is_dw_w ? dw_boff_lo2_w : sc_sboff_w;
    wire [511:0] wb_sh_out_w = (`CH_ALIGN_4B != 0) ? wb_sh_in_w
                             : (wb_sh_amt_w == 2'd0) ? wb_sh_in_w
                             : (wb_sh_amt_w == 2'd1) ? {wb_sh_in_w[503:0],  8'd0}
                             : (wb_sh_amt_w == 2'd2) ? {wb_sh_in_w[495:0], 16'd0}
                                                     : {wb_sh_in_w[487:0], 24'd0};

    // Shared row_pack combinational word builder (used by both row_pack & act_wr_wide[31:0])
    wire [2:0]  pk_proom_w  = 3'd4 - {1'b0, pk_pos};
    wire        pk_pwrote_w = (|ob_rem[7:3]) || (ob_rem[2:0] >= pk_proom_w);
    wire        pk_pdone_w  = !(|ob_rem[7:3]) && (ob_rem[2:0] <= pk_proom_w);
    wire [2:0]  pk_ptake_w  = pk_pwrote_w ? pk_proom_w : ob_rem[2:0];
    wire [31:0] pk_pkeep_w  = (32'h1 << {pk_pos, 3'b000}) - 32'h1;
    wire [31:0] pk_psmask_w = pk_pwrote_w ? 32'hFFFF_FFFF
                                          : ((32'h1 << {pk_ptake_w[1:0], 3'b000}) - 32'h1);
    wire [31:0] pk_pmword_w = (pk & pk_pkeep_w) | ((obuf_sh512_w[31:0] & pk_psmask_w) << {pk_pos, 3'b000});
    wire [31:0] pk_pnword_w = pk_pwrote_w ? 32'd0 : pk_pmword_w;
    wire [1:0]  pk_pnpos_w  = pk_pwrote_w ? 2'd0  : (pk_pos + pk_ptake_w[1:0]);

    wire wb_sc_rsz_w  = (state == S_RESIZE_WB) && (rsz_wb_phase  == 2'd3);
    wire wb_from_sc_w = wb_sc_rsz_w;
    wire [1:0]  wb_sc_bsel_w = rsz_wb_bytesel;
    wire [15:0] wb_sc_byte_w = rsz_wb_byte;
    wire [31:0] wb_sc_merged_w = cfg_int16
        ? (wb_sc_bsel_w[1] ? {wb_sc_byte_w, act_rd_data[15:0]}
                           : {act_rd_data[31:16], wb_sc_byte_w})
        : (wb_sc_bsel_w == 2'd0 ? {act_rd_data[31:8],  wb_sc_byte_w[7:0]} :
           wb_sc_bsel_w == 2'd1 ? {act_rd_data[31:16], wb_sc_byte_w[7:0], act_rd_data[7:0]} :
           wb_sc_bsel_w == 2'd2 ? {act_rd_data[31:24], wb_sc_byte_w[7:0], act_rd_data[15:0]} :
                                  {wb_sc_byte_w[7:0],  act_rd_data[23:0]});

    wire wb_from_obuf_w  = (state == S_ADD_VEC_WB) || (state == S_RSZ_VEC_WB);
    wire wb_from_cap_w   = pv_wb_last_w || row_cap_fast_wr_w;
    wire wb_from_shift_w = wb_is_dw_w || wb_is_scatter_w;
    wire wb_from_pk_w    = (`CH_ALIGN_4B != 0) ? 1'b0
                        : (!obuf_is_row_cap_w && row_drain && !row_scatter
                           && (pk_pwrote_w || (pk_pdone_w && ppu_last && (pk_pnpos_w != 2'd0))));
    wire wb_wide_en_w    = wb_from_obuf_w || wb_from_cap_w || wb_from_shift_w;

    always @(posedge clk) begin
        if (!stall) begin
            if (wb_wide_en_w) begin
                act_wr_wide <= wb_from_obuf_w ? obuf[511:0]
                             : wb_from_cap_w  ? obuf_merged_lo_w
                                              : wb_sh_out_w;
            end else if (wb_from_pk_w || wb_from_sc_w) begin
                act_wr_wide[31:0] <= wb_from_pk_w ? (pk_pwrote_w ? pk_pmword_w : pk_pnword_w)
                                                  : wb_sc_merged_w;
            end
        end
    end

    // Fast 2-bit modulo-4 byte skip via pre-registered 16-bit (r_lo2, c_lo2) LUTs,
    // split cleanly between DW and Conv (eliminates 2-bit muls, 3-input add, cfg_int16
    // shift, and 4:1 skip muxes from G0 critical paths!).
    wire [1:0]  giss_dw_r_lo2     = tile_h_is0_r ? giss_dw_ih_s19[1:0] : giss_dw_rel_h_w[1:0];
    wire [1:0]  giss_dw_c_lo2     = tile_h_is0_r ? giss_dw_iw_s19[1:0] : giss_dw_rel_w_w[1:0];
    wire [3:0]  giss_dw_rc_idx    = {giss_dw_r_lo2, giss_dw_c_lo2};
    wire [1:0]  giss_dw_boff_lo2  = {giss_boff1_rc_lut_r[giss_dw_rc_idx],
                                     giss_boff0_rc_lut_r[giss_dw_rc_idx]};
    wire        giss_dw_multi_new = giss_dw_is_pad_w ? giss_gt64_r
                                                     : giss_multi_rc_lut_r[giss_dw_rc_idx];
    wire        giss_dw_le64_new  = giss_dw_is_pad_w ? giss_le128_r
                                                     : giss_le64_rc_lut_r[giss_dw_rc_idx];
    wire        giss_dw_last_w    = ga_left_nz_r ? ga_left_le64_r : ~giss_dw_multi_new;

    wire [1:0]  giss_c1_r_lo2     = is_deconv ? dec_ih_lo2_w
                                  : (tile_h_is0_r ? giss_c1_std_ih_s19[1:0] : giss_c1_std_rel_h[1:0]);
    wire [1:0]  giss_c1_c_lo2     = is_deconv ? dec_iw_lo2_w
                                  : (tile_h_is0_r ? giss_c1_std_iw_s19[1:0] : giss_c1_std_rel_w[1:0]);
    wire [3:0]  giss_c1_rc_idx    = {giss_c1_r_lo2, giss_c1_c_lo2};
    wire [1:0]  giss_c1_boff_lo2  = {giss_boff1_rc_lut_r[giss_c1_rc_idx],
                                     giss_boff0_rc_lut_r[giss_c1_rc_idx]};
    wire        giss_c1_multi_new = giss_c1_is_pad_w ? giss_gt64_r
                                                     : giss_multi_rc_lut_r[giss_c1_rc_idx];
    wire        giss_c1_le64_new  = giss_c1_is_pad_w ? giss_le128_r
                                                     : giss_le64_rc_lut_r[giss_c1_rc_idx];
    wire        giss_c1_last_w    = ga_left_nz_r ? ga_left_le64_r : ~giss_c1_multi_new;
    // When giss_fw_run_r == 1, nb_s <= 16 <= 61 so giss_c1_last_w == 1 ALWAYS;
    // decoupling removes giss_c1_multi_new from the Conv burst advance path!
    wire        giss_c1_adv_w     = giss_fw_run_r ? 1'b1 : giss_c1_last_w;

    wire [1:0]  giss_boff_lo2     = row_dw ? giss_dw_boff_lo2  : giss_c1_boff_lo2;
    wire [5:0]  giss_skip_w       = {4'd0, giss_boff_lo2};
    wire        giss_multi_new    = row_dw ? giss_dw_multi_new : giss_c1_multi_new;
    wire [15:0] giss_left_new     = giss_is_pad_w ? giss_left_by_skip_r[0]
                                                  : giss_left_by_skip_r[giss_boff_lo2];
    wire        giss_left_le64_new = row_dw ? giss_dw_le64_new : giss_c1_le64_new;
    wire        giss_fh_last_w    = (ga_fh[7:0] + 8'd1 >= cfg_kernel_h);
    wire        giss_tdone_w      = ga_left_nz_r ? ga_tend_r : giss_tend_new;
    wire        giss_dw_use_b_eff = !ga_left_nz_r && giss_dw_use_b;
    wire [3:0]  giss_dw_step_eff  = ga_left_nz_r ? ga_step_r[3:0] : giss_dw_step4;
    // Parallel next-cycle DW remaining-pixel attributes (removes row_pv-ga_p from G0!)
    wire [4:0]  giss_dw_rem_m1    = ga_p_rem_r - 5'd1;
    wire        giss_dw_gt8_m1    = giss_dw_rem_m1[4] || (giss_dw_rem_m1[3] && |giss_dw_rem_m1[2:0]);
    wire [3:0]  giss_dw_c4_m1     = giss_dw_gt8_m1 ? 4'd8 : giss_dw_rem_m1[3:0];
    wire [3:0]  giss_dw_r4_m1     = (giss_dw_c4_m1 > giss_max_1beat_r[3:0]) ? giss_max_1beat_r[3:0] : giss_dw_c4_m1;
    wire        giss_dw_f1_m1     = !giss_dw_gt8_m1 && (giss_dw_rem_m1[3:0] <= giss_max_1beat_r[3:0]);
    wire        giss_dw_i1_m1     = (giss_dw_rem_m1 == 5'd1);
    wire        giss_dw_l4_m1     = !giss_dw_r4_m1[3] && !(giss_dw_r4_m1[2] && |giss_dw_r4_m1[1:0]);
    wire [4:0]  giss_dw_rem_mb    = ga_p_rem_r - {1'b0, giss_dw_rem4_r};
    wire        giss_dw_gt8_mb    = giss_dw_rem_mb[4] || (giss_dw_rem_mb[3] && |giss_dw_rem_mb[2:0]);
    wire [3:0]  giss_dw_c4_mb     = giss_dw_gt8_mb ? 4'd8 : giss_dw_rem_mb[3:0];
    wire [3:0]  giss_dw_r4_mb     = (giss_dw_c4_mb > giss_max_1beat_r[3:0]) ? giss_max_1beat_r[3:0] : giss_dw_c4_mb;
    wire        giss_dw_f1_mb     = !giss_dw_gt8_mb && (giss_dw_rem_mb[3:0] <= giss_max_1beat_r[3:0]);
    wire        giss_dw_i1_mb     = (giss_dw_rem_mb == 5'd1);
    wire        giss_dw_l4_mb     = !giss_dw_r4_mb[3] && !(giss_dw_r4_mb[2] && |giss_dw_r4_mb[1:0]);
    wire        giss_c1_burst_eff = !ga_left_nz_r && giss_fw_run_r && giss_c1_burst;
    wire        giss_dw_fw_wrap   = (ga_kw_rem_r <= 8'd1);
    wire        giss_c1_fw_wrap   = giss_c1_burst_eff ? giss_kw_wraps_b : (ga_kw_rem_r <= 8'd1);
    wire        giss_tp_wrap      = giss_c1_burst_eff ? giss_tp_wraps_b : (ga_tp_rem_r <= 16'd1);
    wire [15:0] giss_nfh_dw_w     = giss_dw_fw_wrap
                                  ? (giss_fh_last_w ? 16'd0 : (ga_fh + 16'd1))
                                  : ga_fh;
    wire [15:0] giss_nfh_dil_dw_w = giss_dw_fw_wrap
                                  ? (giss_fh_last_w ? 16'd0 : (ga_fh_dil_r + {8'd0, cfg_dilation_h}))
                                  : ga_fh_dil_r;
    wire [15:0] giss_nfh_c1_w     = giss_c1_fw_wrap
                                  ? (giss_fh_last_w ? 16'd0 : (ga_fh + 16'd1))
                                  : ga_fh;
    wire [15:0] giss_nfh_dil_c1_w = giss_c1_fw_wrap
                                  ? (giss_fh_last_w ? 16'd0 : (ga_fh_dil_r + {8'd0, cfg_dilation_h}))
                                  : ga_fh_dil_r;
    // Parallel burst vs single-step pre-adds/subs (decouples giss_c1_burst_eff
    // from CARRY4 arithmetic into ga_kw_rem_r / ga_tp_rem_r / ga_fw / ga_t / ga_fw_dil_r)
    wire [15:0] giss_c1_t_b      = ga_t + {12'd0, giss_c1_rem4};
    wire [15:0] giss_c1_t_1      = ga_t + 16'd1;
    wire [15:0] giss_c1_tp_rem_b = ga_tp_rem_r - {12'd0, giss_c1_rem4};
    wire [15:0] giss_c1_tp_rem_1 = ga_tp_rem_r - 16'd1;
    // keep prevents Vivado from factoring giss_c1_burst back in front of the CARRY4;
    // giss_fw_run_r guarantees cfg_dilation_w == 1 so ga_fw_dil_r == ga_fw (8-bit) on burst!
`ifdef TARGET_FPGA_XILINX
    (* keep = "true" *) wire [7:0] giss_c1_fw_b8 = ga_fw[7:0] + {4'd0, giss_c1_rem4};
`else
    wire [7:0] giss_c1_fw_b8 = ga_fw[7:0] + {4'd0, giss_c1_rem4};
`endif
    wire [15:0] giss_c1_fw_b     = {8'd0, giss_c1_fw_b8};
    wire [15:0] giss_c1_fw_1     = {8'd0, ga_fw[7:0] + 8'd1};
    wire [7:0]  giss_c1_kw_rem_b = ga_kw_rem_r - {4'd0, giss_c1_rem4};
    wire [7:0]  giss_c1_kw_rem_1 = ga_kw_rem_r - 8'd1;
    wire [15:0] giss_c1_fwd_b    = {8'd0, giss_c1_fw_b8};
    wire [15:0] giss_c1_fwd_1    = ga_fw_dil_r + {8'd0, cfg_dilation_w};
    wire [15:0] giss_nfw_dw_w     = giss_dw_fw_wrap ? 16'd0 : giss_c1_fw_1;
    wire [15:0] giss_nfw_dil_dw_w = giss_dw_fw_wrap ? 16'd0 : giss_c1_fwd_1;
    wire [15:0] giss_nfw_c1_w     = giss_c1_fw_wrap ? 16'd0 : (giss_c1_burst_eff ? giss_c1_fw_b  : giss_c1_fw_1);
    wire [15:0] giss_nfw_dil_c1_w = giss_c1_fw_wrap ? 16'd0 : (giss_c1_burst_eff ? giss_c1_fwd_b : giss_c1_fwd_1);

    // Unified Row-Engine Gather Launch & Pixel-Group Init decode (collapses 7
    // inlined task call sites & 3 gp_*[0] copies into 1 clean launch path so
    // the 50-state case(state) priority tree never sits on ga_*/gs_*/gp_* FFs!)
    wire        row_grp_go_w      = (state == S_ROW_GRP) && !row_grp_pf && !(!row_dw && px_step_busy);
    wire        row_fill_go_w     = (state == S_ROW_FILL) && !ga_busy && (ga_f_vld == 5'd0)
                                  && gs_p_done_r && !px_step_busy;
    wire        row_ks_go_w       = (state == S_WAIT_WGT_RELOAD) && wgt_reload_done_eff && row_ks_reload;
    wire        ga_launch_dw_w    = row_grp_go_w && row_dw;
    wire        ga_l_sl_grp_w     = row_grp_go_w && !row_dw && row_slice;
    wire        ga_l_sl_more_w    = row_fill_go_w && row_slice && ga_has_more_k_r;
    wire        ga_l_sl_next_w    = row_fill_go_w && row_slice && !ga_has_more_k_r
                                  && !row_kslice && px_rem_nz_r;
    wire        ga_launch_slice_w = ga_l_sl_grp_w || ga_l_sl_more_w || ga_l_sl_next_w || row_ks_go_w;
    wire        ga_l_ch_grp_w     = row_grp_go_w && !row_dw && !row_slice;
    wire        ga_l_ch_more_w    = row_fill_go_w && !row_slice && ga_has_more_t_r;
    wire        ga_l_ch_next_w    = row_fill_go_w && !row_slice && !ga_has_more_t_r
                                  && !row_kslice && px_rem_nz_r;
    wire        ga_launch_chunk_w = ga_l_ch_grp_w || ga_l_ch_more_w || ga_l_ch_next_w;
    wire        ga_launch_any_w   = ga_launch_dw_w || ga_launch_slice_w || ga_launch_chunk_w;
    wire        px_init0_w        = (row_grp_go_w && !row_dw) || ga_l_sl_next_w || ga_l_ch_next_w;
    wire        ga_pv_is1_launch_w = px_init0_w ? (grp_pv_w <= 5'd1) : (ga_pv <= 5'd1);

    // Decouple launch DATA muxes from row_fill_go_w (gs_p_done_r / ga_busy / ga_f_vld / px_step_busy):
    // when ga_launch_slice_w / ga_launch_chunk_w fires, state + ga_has_more_*_r alone select the source!
    wire        sl_is_more_w      = (state == S_ROW_FILL) && ga_has_more_k_r;
    wire        sl_use_ks0_w      = (state == S_WAIT_WGT_RELOAD) || ((state == S_ROW_GRP) && row_kslice);
    wire [15:0] sl_k0_w           = sl_is_more_w ? ga_k1_r          : (sl_use_ks0_w ? row_ks0      : 16'd0);
    wire [15:0] sl_rem_k_w        = sl_is_more_w ? ga_rem_k_r       : (sl_use_ks0_w ? row_kslen_r  : row_klen);
    wire [15:0] sl_tap_w          = sl_is_more_w ? ga_next_tap      : (sl_use_ks0_w ? ks0_tap_r    : 16'd0);
    wire [15:0] sl_ch_w           = sl_is_more_w ? ga_next_ch       : (sl_use_ks0_w ? ks0_ch_r     : 16'd0);
    wire [15:0] sl_room_w         = sl_is_more_w ? ga_next_room_r   : (sl_use_ks0_w ? ks0_room_r   : cfg_in_c);
    wire [15:0] sl_fh_w           = sl_is_more_w ? ga_next_fh       : (sl_use_ks0_w ? ks0_fh_r     : 16'd0);
    wire [15:0] sl_fw_w           = sl_is_more_w ? ga_next_fw       : (sl_use_ks0_w ? ks0_fw_r     : 16'd0);
    wire [15:0] sl_fh_dil_w       = sl_is_more_w ? ga_next_fh_dil_r : (sl_use_ks0_w ? ks0_fh_dil_r : 16'd0);
    wire [15:0] sl_fw_dil_w       = sl_is_more_w ? ga_next_fw_dil_r : (sl_use_ks0_w ? ks0_fw_dil_r : 16'd0);
    wire        sl_bank_w         = (state == S_ROW_FILL) ? ~ga_bank : 1'b0;

    wire        ch_is_more_w      = (state == S_ROW_FILL) && ga_has_more_t_r;
    wire [15:0] ch_tap0_w         = ch_is_more_w ? ga_tap_end_r      : 16'd0;
    wire [15:0] ch_fh0_w          = ch_is_more_w ? ga_next_fh0       : 16'd0;
    wire [15:0] ch_fw0_w          = ch_is_more_w ? ga_next_fw0       : 16'd0;
    wire [15:0] ch_fh0_dil_w      = ch_is_more_w ? ga_next_fh0_dil_r : 16'd0;
    wire [15:0] ch_fw0_dil_w      = ch_is_more_w ? ga_next_fw0_dil_r : 16'd0;
    wire        ch_bank_w         = (state == S_ROW_FILL) ? ~ga_bank : 1'b0;
    wire [15:0] ga_tv_inc_w       = (row_tpc == 16'd9) ? ((cfg_in_c << 3) + cfg_in_c)
                                  : (row_tpc == 16'd8) ? (cfg_in_c << 3)
                                  : (row_tpc == 16'd4) ? (cfg_in_c << 2)
                                  : (row_tpc == 16'd3) ? ((cfg_in_c << 1) + cfg_in_c)
                                  : (row_tpc == 16'd2) ? (cfg_in_c << 1)
                                                       : cfg_in_c;
    wire        ga_k_base_en_w    = (row_grp_go_w && !row_dw && !row_slice)
                                 || (row_fill_go_w && !row_slice);

    // 5-bit incremental tracker for (dw_col_smp - dw_col_mac) so mac_step_go_w
    // replaces 5 serial CARRY4s with a 1-LUT compare (dw_col_diff_r > dw_mac_fw).
    wire        dw_col_smp_inc_w  = !ga_launch_any_w && ga_f_vld[4] && gs_fit_w && row_dw && ga_f_cend[4];
    wire        dw_col_mac_go_w   = row_push_snap_w && row_dw && dw_col_mode
                                  && !(px_remaining <= {11'd0, row_pv});
    wire [4:0]  dw_col_mac_sub_w  = dw_col_mac_go_w ? ((sp_ow + 16'd1 >= out_tile_w) ? 5'd3 : 5'd1) : 5'd0;

    // Constant-threshold byte-count predicates for parallel min-free LUT fill
    function [3:0] gt61_64_of;
        input [15:0] x;
        input        is_i16;
        begin
            if (is_i16)
                gt61_64_of = { (x > 16'd30), (x > 16'd31), (x > 16'd31), (x > 16'd32) };
            else
                gt61_64_of = { (x > 16'd61), (x > 16'd62), (x > 16'd63), (x > 16'd64) };
        end
    endfunction

    function [3:0] le125_128_of;
        input [15:0] x;
        input        is_i16;
        begin
            if (is_i16)
                le125_128_of = { (x <= 16'd62), (x <= 16'd63), (x <= 16'd63), (x <= 16'd64) };
            else
                le125_128_of = { (x <= 16'd125), (x <= 16'd126), (x <= 16'd127), (x <= 16'd128) };
        end
    endfunction

    // ════════════════════════════════════════════════════════════════════
    // Main FSM
    // ════════════════════════════════════════════════════════════════════

    // Populate precomputed 16-entry (r_lo2, c_lo2) byte-offset / multi-beat LUTs
    task giss_fill_rc_luts_pre;
        input [15:0] nb;
        input [3:0]  multi_by_s;
        input [3:0]  le64_by_s;
        input [1:0]  ch0_lo2;
        integer idx;
        reg [1:0] rl, cl, el, bo;
        begin
            giss_single_nbyte_r      <= nb;
            giss_gt64_r              <= multi_by_s[0];
            giss_multi_by_skip_r     <= multi_by_s;
            giss_le128_r             <= le64_by_s[0];
            giss_left_le64_by_skip_r <= le64_by_s;
            giss_left_by_skip_r[0]   <= multi_by_s[0] ? (nb - 16'd64) : 16'd0;
            giss_left_by_skip_r[1]   <= multi_by_s[1] ? (nb - 16'd63) : 16'd0;
            giss_left_by_skip_r[2]   <= multi_by_s[2] ? (nb - 16'd62) : 16'd0;
            giss_left_by_skip_r[3]   <= multi_by_s[3] ? (nb - 16'd61) : 16'd0;
            for (idx = 0; idx < 16; idx = idx + 1) begin
                rl = idx[3:2];
                cl = idx[1:0];
                el = (rl * giss_rs_lo2_r) + (cl * cfg_in_c[1:0]) + ch0_lo2;
                bo = cfg_int16 ? {el[0], 1'b0} : el;
                giss_boff0_rc_lut_r[idx] <= bo[0];
                giss_boff1_rc_lut_r[idx] <= bo[1];
                giss_multi_rc_lut_r[idx] <= multi_by_s[bo];
                giss_le64_rc_lut_r[idx]  <= le64_by_s[bo];
            end
        end
    endtask

    task giss_fill_rc_luts;
        input [15:0] nb;
        input [1:0]  ch0_lo2;
        reg [3:0] multi_by_s, le64_by_s;
        begin
            multi_by_s = { (nb > 16'd61), (nb > 16'd62), (nb > 16'd63), (nb > 16'd64) };
            le64_by_s  = { (nb <= 16'd125), (nb <= 16'd126), (nb <= 16'd127), (nb <= 16'd128) };
            giss_fill_rc_luts_pre(nb, multi_by_s, le64_by_s, ch0_lo2);
        end
    endtask

    // Point the gather at a fresh chunk: taps [tap0, tap0+row_tpc) of every
    // packed pixel, landing in abuf bank `bank`. (fh0, fw0) are tracked
    // incrementally without hardware division.
    task row_start_chunk;
        input [15:0] tap0;
        input [15:0] fh0;
        input [15:0] fw0;
        input [15:0] fh0_dil;
        input [15:0] fw0_dil;
        input        bank;
        reg [15:0] nb_c, tpc_c;
        begin
            nb_c  = cfg_int16 ? {cfg_in_c[14:0], 1'b0} : cfg_in_c;
            tpc_c = ((tap0 + row_tpc) > row_ntap) ? (row_ntap - tap0) : row_tpc;
            ga_tap0 <= tap0;
            ga_tap_end_r    <= tap0 + row_tpc;
            ga_has_more_t_r <= ((tap0 + row_tpc) < row_ntap);
            ga_tpc      <= tpc_c;
            ga_tp_rem_r <= tpc_c;
            ga_bank <= bank;
            ga_p    <= 5'd0;
            ga_t    <= 16'd0;
            gs_p    <= 5'd0;
            gs_p_done_r <= 1'b0;
            gs_t    <= 16'd0;
            gs_t_inc_r <= 11'd0;
            giss_fill_rc_luts(nb_c, 2'd0);
            gs_e           <= 16'd0;
            gs_left        <= 16'd0;
            gs_left_le64_r <= 1'b1;
            gs_cont_r      <= 1'b0;
            ga_left        <= 16'd0;
            ga_left_nz_r   <= 1'b0;
            ga_left_le64_r <= 1'b1;
            ga_pad_r<= 1'b0;
            ga_fh   <= fh0;
            ga_fw   <= fw0;
            ga_fh0  <= fh0;
            ga_fw0  <= fw0;
            ga_kw_rem_r  <= cfg_kernel_w - fw0[7:0];
            ga_kw0_rem_r <= cfg_kernel_w - fw0[7:0];
            ga_fh_dil_r  <= fh0_dil;
            ga_fw_dil_r  <= fw0_dil;
            ga_fh0_dil_r <= fh0_dil;
            ga_fw0_dil_r <= fw0_dil;
            ga_busy <= 1'b1;
            ga_on   <= 1'b1;
        end
    endtask

    // One channel slice of a single tap. Coordinates (tap, ch, fh, fw),
    // remaining K (rem_k), and remaining tap room (room_in = cfg_in_c - ch)
    // are stepped incrementally without division, modulo, or serial subtractors.
    task row_start_slice;
        input [15:0] k0;
        input [15:0] rem_k;
        input [15:0] tap;
        input [15:0] ch;
        input [15:0] room_in;
        input [15:0] fh;
        input [15:0] fw;
        input [15:0] fh_dil;
        input [15:0] fw_dil;
        input        bank;
        reg [15:0] room, bsz16, len, nb_s;
        reg [3:0]  sl_multi_s, sl_le64_s;
        reg        cmp_r_le_k, cmp_r_le_b, cmp_k_le_b, tap_fin;
        begin
            // Pre-registered room_in + 3-way parallel min eliminates both
            // (cfg_in_c - ch) and serial min(min(room, rem_k), row_bank_sz)!
            room       = in_c_is0_r ? 16'd0 : room_in;
            bsz16      = {3'd0, row_bank_sz};
            cmp_r_le_k = (room <= rem_k);
            cmp_r_le_b = (room <= bsz16);
            cmp_k_le_b = (rem_k <= bsz16);
            len        = (cmp_r_le_k && cmp_r_le_b) ? room
                       : cmp_k_le_b                 ? rem_k
                                                    : bsz16;
            tap_fin    = !in_c_is0_r && cmp_r_le_k && cmp_r_le_b;
            nb_s       = cfg_int16 ? {len[14:0], 1'b0} : len;
            // Min-free parallel threshold checks cut CARRY4 compare out of RC LUTs!
            sl_multi_s = gt61_64_of(room, cfg_int16)
                       & gt61_64_of(rem_k, cfg_int16)
                       & gt61_64_of(bsz16, cfg_int16);
            sl_le64_s  = le125_128_of(room, cfg_int16)
                       | le125_128_of(rem_k, cfg_int16)
                       | le125_128_of(bsz16, cfg_int16);
            ga_k0           <= k0;
            ga_k1_r         <= k0 + len;
            ga_rem_k_r      <= rem_k - len;
            ga_has_more_k_r <= (rem_k > len);
            ga_ch0  <= ch;
            ga_nch  <= len;
            giss_fill_rc_luts_pre(nb_s, sl_multi_s, sl_le64_s, ch[1:0]);
            ga_tap0 <= tap;
            ga_tpc      <= 16'd1;
            ga_tp_rem_r <= 16'd1;
            ga_bank <= bank;
            ga_p    <= 5'd0;
            ga_t    <= 16'd0;
            gs_p    <= 5'd0;
            gs_p_done_r <= 1'b0;
            gs_t    <= 16'd0;
            gs_t_inc_r <= 11'd0;
            gs_e           <= 16'd0;
            gs_left        <= 16'd0;
            gs_left_le64_r <= 1'b1;
            gs_cont_r      <= 1'b0;
            ga_left        <= 16'd0;
            ga_left_nz_r   <= 1'b0;
            ga_left_le64_r <= 1'b1;
            ga_pad_r<= 1'b0;
            ga_fh   <= fh;
            ga_fw   <= fw;
            ga_fh0  <= fh;
            ga_fw0  <= fw;
            ga_kw_rem_r  <= cfg_kernel_w - fw[7:0];
            ga_kw0_rem_r <= cfg_kernel_w - fw[7:0];
            ga_fh_dil_r  <= fh_dil;
            ga_fw_dil_r  <= fw_dil;
            ga_fh0_dil_r <= fh_dil;
            ga_fw0_dil_r <= fw_dil;
            if (tap_fin) begin
                ga_next_ch     <= 16'd0;
                ga_next_room_r <= cfg_in_c;
                ga_next_tap    <= tap + 16'd1;
                if (fw + 16'd1 >= {8'd0, cfg_kernel_w}) begin
                    ga_next_fw       <= 16'd0;
                    ga_next_fh       <= fh + 16'd1;
                    ga_next_fw_dil_r <= 16'd0;
                    ga_next_fh_dil_r <= fh_dil + {8'd0, cfg_dilation_h};
                end else begin
                    ga_next_fw       <= fw + 16'd1;
                    ga_next_fh       <= fh;
                    ga_next_fw_dil_r <= fw_dil + {8'd0, cfg_dilation_w};
                    ga_next_fh_dil_r <= fh_dil;
                end
            end else begin
                ga_next_ch       <= ch + len;
                ga_next_room_r   <= room - len;
                ga_next_tap      <= tap;
                ga_next_fh       <= fh;
                ga_next_fw       <= fw;
                ga_next_fh_dil_r <= fh_dil;
                ga_next_fw_dil_r <= fw_dil;
            end
            ga_busy <= 1'b1;
            ga_on   <= 1'b1;
        end
    endtask

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done_r <= 1'b0;
            tile_done_r <= 1'b0;
            oc_group_done <= 1'b0;
            tile_wait_delay <= 1'b0;
            // All outputs idle
            wgt_rd_en   <= 1'b0;
            wgt_rd_addr <= 0;
            act_rd_en   <= 1'b0;
            act_rd_addr <= 0;
            act_rd_ofm  <= 1'b0;
            act_wr_en   <= 1'b0;
            act_wr_addr <= 0;
            act_wr_data <= 32'd0;
            wr_first_byte <= 2'd0;
            wr_end_byte   <= 7'd0;
            param_rd_en <= 1'b0;
            param_rd_addr <= 0;
            ppu_acc_in   <= 0;
            ppu_in_valid <= 1'b0;
            ppu_bias     <= 0;
            ppu_mult_m   <= 0;
            ppu_shift_s  <= 0;
            ppu_zero_point <= 0;
            // Internal state
            tile_y <= 0; tile_x <= 0; oc_group <= 0;
            pool_stream_r <= 1'b0;
            dw_stream_r <= 1'b0;
            pool_vec_stream_r <= 1'b0;
            pool_vec_pix_cap_r <= 3'd1;
            pool_vec_multi_r <= 1'b0;
            pool_need_div_r <= 1'b0;
            row_nz_bmp_r <= {ROW_N{1'b0}};
            mac_s1_act0_r <= {DATA_W{1'b0}};
            mac_s2_act0_r <= {DATA_W{1'b0}};
            mac_s1_vld <= 1'b0; mac_s1_clr <= 1'b0;
            mac_s2_vld <= 1'b0; mac_s2_clr <= 1'b0;
            pv_avg_first_r <= 1'b1;
            pv_avg_s1_vld <= 1'b0; pv_avg_s1_clr <= 1'b0; pv_avg_s1_sum_snap <= 1'b0;
            pv_avg_s2_vld <= 1'b0; pv_avg_s2_clr <= 1'b0; pv_avg_s2_sum_snap <= 1'b0;
            pv_avg_s3_sum_snap <= 1'b0;
            single_tile_active <= 1'b0;
            single_tile_h_actual <= 16'd0;
            single_tile_w_actual <= 16'd0;
            external_origin_active <= 1'b0;
            halo_expand_active <= 1'b0;
            external_origin_h <= 17'sd0;
            external_origin_w <= 17'sd0;
            external_tile_in_w <= 16'd0;
            oc_groups_total <= 1; k_depth <= 1;
            out_tile_h <= 1; out_tile_w <= 1;
            wgt_word_addr <= 0;
            act_read_issued <= 0; act_byte_sel <= 0;
            ppu_wait_cnt <= 0;
            param_word_idx <= 0; param_read_issued <= 0;
            wgt_base <= 0; act_base <= 0; param_base <= 0; out_base <= 0;
            dw_ch_idx <= 0; dw_cnt <= 0; dw_wgt_wait <= 2'd0; dw_init_phase <= 0;
            dw_oh <= 0; dw_ow <= 0; dw_fh <= 0; dw_fw <= 0;
            dw_kernel_size <= 0; dw_tap_idx <= 8'd0;
            dw_wgt_bsel_base <= 0;
            dw_iss_vld <= 1'b0; dw_mid_vld <= 1'b0; dw_ret_vld <= 1'b0;
            dw_a0_pad <= 1'b0; dw_a1_pad <= 1'b0;
            dw_iss_pad <= 1'b0; dw_mid_pad <= 1'b0; dw_ret_pad <= 1'b0;
            dw_s1_vld  <= 1'b0; dw_s1_clr  <= 1'b0; dw_s1_last <= 1'b0;
            dw_mac_vld <= 1'b0; dw_mac_clr <= 1'b0; dw_mac_last <= 1'b0;
            dw_oh_abs_r <= 16'd0; dw_ow_abs_r <= 16'd0;
            dw_oh_rel_r <= 16'd0; dw_ow_rel_r <= 16'd0;
            dw_fh_dil_r <= 16'd0; dw_fw_dil_r <= 16'd0;
            pool_oh_abs_r <= 16'd0; pool_pix_abs_w_r <= 16'd0;
            pool_oh_rel_r <= 16'd0; pool_pix_rel_w_r <= 16'd0;
            pool_org_h_sh_r <= 16'd0; pool_org_w_sw_r <= 16'd0;
            px_step_busy <= 1'b0; px_step_idx <= 4'd0; px_step_tgt <= 4'd0;
            px_cur_oh <= 16'd0; px_cur_ow <= 16'd0;
            px_cur_oh_sh <= 20'd0; px_cur_ow_sw <= 20'd0;
            dwl_tap_inc_r <= 32'd0;
            gs_t_inc_r <= 11'd0;
            gs_cont_r <= 1'b0;
            ga_kw_rem_r <= 8'd1; ga_kw0_rem_r <= 8'd1; ga_tp_rem_r <= 16'd1;
            in_c_is0_r <= 1'b0;
            ga_k1_r <= 16'd0; ga_rem_k_r <= 16'd0; ga_has_more_k_r <= 1'b0;
            row_kslen_r <= 16'd0;
            is_deconv_r <= 1'b0;
            dec_sh_h_r <= 2'd0; dec_sh_w_r <= 2'd0;
            dec_hole_mask_h_r <= 3'd0; dec_hole_mask_w_r <= 3'd0;
            dec_org_h_hi_r <= 20'sd0; dec_org_w_hi_r <= 20'sd0;
            giss_fw_run_r <= 1'b0;
            tile_h_is0_r <= 1'b0;
            giss_rs_lo2_r <= 2'd0;
            giss_le128_r <= 1'b1;
            giss_left_le64_by_skip_r <= 4'hF;
            ga_left_nz_r <= 1'b0;
            ga_left_le64_r <= 1'b1;
            ga_next_room_r <= 16'd0;
            ks0_room_r <= 16'd0;
            dw_nz_bmp_r <= {ARRAY_SIZE{1'b0}};
            ob_rem <= 8'd0;
            dw_oldest_col_r <= 16'd0;
            giss_single_nbyte_r <= 16'd0;
            giss_gt64_r <= 1'b0; giss_multi_by_skip_r <= 4'd0;
            giss_left_by_skip_r[0] <= 16'd0; giss_left_by_skip_r[1] <= 16'd0;
            giss_left_by_skip_r[2] <= 16'd0; giss_left_by_skip_r[3] <= 16'd0;
            av_iss_done <= 1'b0; av_s1_vld <= 1'b0; av_s2_vld <= 1'b0; av_s3_vld <= 1'b0;
            av_iss_ph_b <= 1'b0;
            av_s1_blast <= 1'b0; av_s2_blast <= 1'b0;
            av_iss_slot <= 2'd0; av_s1_slot <= 2'd0; av_s2_slot <= 2'd0;
            halo_output_pad_r <= 1'b0;
            av_s1_sub <= 3'd0; av_s2_sub <= 3'd0; av_s3_sub <= 3'd0;
            av_pf_has_nx_r <= 1'b0;
            av_pf_act_addr_r <= {ACT_ADDR_W{1'b0}};
            av_pf_wgt_addr_r <= {WGT_ADDR_W{1'b0}};
            sh_ofm_oh_r <= 16'd0; sh_ofm_ow_r <= 16'd0;
            sh_ofm_term_h_r <= 32'd0; sh_ofm_term_w_r <= 32'd0; sh_ofm_base_r <= 32'd0;
            pv_ofm_p0_vld <= 1'b0; pv_ofm_p1_vld <= 1'b0; pv_ofm_p2_vld <= 1'b0;
            pv_ofm_p0_ptr <= 2'd0; pv_ofm_p1_ptr <= 2'd0; pv_ofm_p2_ptr <= 2'd0;
            scatter_pix_b_r <= 32'd0; scatter_baddr_r <= 32'd0; scatter_rem_r <= 9'd0;
            scatter_srcb_r <= 7'd0;
            scatter_slot_b_r <= 7'd0;
            dw_nch_r <= ARRAY_SIZE[4:0];
            dw_iss_bsel <= 2'd0; dw_mid_bsel <= 2'd0; dw_ret_bsel <= 2'd0;
            dw_iss_last <= 1'b0; dw_mid_last <= 1'b0; dw_ret_last <= 1'b0;
            dw_iss_clr <= 1'b0; dw_mid_clr <= 1'b0; dw_ret_clr <= 1'b0;
            dw_kdone <= 1'b0;
            dw_col_mode <= 1'b0; dw_stream_1p <= 1'b0;
            dw_grp_base <= 0;
            pool_grp_base <= 0;
            mac1d_fire <= 1'b0;
            bg_push_on <= 1'b0;
            bg_push_from_pv_r <= 1'b0;
            bg_push_sub <= 3'd0;
            bg_push_tgt <= 4'd1;
            ppu_last <= 1'b0;
            row_ppu <= 1'b0;
            row_drain <= 1'b0;
            wst_ik <= 16'd0;
            wst_ic <= 7'd0;
            wst_kend <= 16'd0;
            wst_f_kend <= 3'd0;
            wst_f_off3[0] <= 3'd0; wst_f_off3[1] <= 3'd0; wst_f_off3[2] <= 3'd0;
            wgt_rd_widx_d1 <= 4'd0; wgt_rd_widx_d2 <= 4'd0;
            row_ki <= 16'd0;
            row_kc0 <= 16'd0;
            mac_koff_r <= 11'd0;
            use_row_r <= 1'b0;
            row_kslice_r <= 1'b0;
            row_group_ch_r <= 7'd0;
            row_group_sh_r <= 3'd0;
            ga_fh_dil_r <= 16'd0;
            ga_fw_dil_r <= 16'd0;
            ga_fh0_dil_r <= 16'd0;
            ga_fw0_dil_r <= 16'd0;
            ga_pad_r <= 1'b0;
            ga_cend_r <= 1'b0;
            ga_slot_r <= 4'd0;
            ga_oh <= 16'd0;
            ga_ow <= 16'd0;
            ga_ic_col <= 16'd0;
            ga_ic_col_abs_r <= 19'sd0;
            ga_col_done <= 1'b0;
            dw_col_iss <= 16'd0;
            dw_col_smp <= 16'd0;
            dw_col_mac <= 16'd0;
            dw_mac_fw <= 2'd0;
            dw_mac_fh <= 2'd0;
            dw_mac_seq <= 16'd0;
            ga_next_fh0 <= 16'd0;
            ga_next_fw0 <= 16'd0;
            ga_next_tap <= 16'd0;
            ga_next_ch <= 16'd0;
            ga_next_fh <= 16'd0;
            ga_next_fw <= 16'd0;
            ks0_tap_r <= 16'd0;
            ks0_ch_r <= 16'd0;
            ks0_fh_r <= 16'd0;
            ks0_fw_r <= 16'd0;
            row_slot_full_r <= 1'b0;
            ga_on <= 1'b0;
            ga_busy <= 1'b0;
            ga_pv <= 5'd1;
            ga_p_last_r <= 1'b1;
            dw_ch_eff_r <= 16'd0;
            concat_nx_ch_r <= 16'd0;
            rsz_in_h_m1_r <= 16'd0;
            rsz_in_w_m1_r <= 16'd0;
            row_grp_pf <= 1'b0;
            pf_pv <= 5'd1;
            pf_oh <= 16'd0;
            pf_ow <= 16'd0;
            row_slice <= 1'b0;
            ga_f_vld <= 5'd0;
            ga_f_cend <= 5'd0;
            ga_f_pad  <= 5'd0;
            ga_f_tend <= 5'd0;
            for (i = 0; i < 5; i = i + 1) begin
                ga_f_skip[i] <= 6'd0;
                ga_f_base[i] <= 7'd0;
                ga_f_nelt[i] <= 11'd0;
                ga_f_slot[i] <= 4'd0;
                ga_f_step[i] <= 5'd1;
            end
            ga_a0_vld <= 1'b0; ga_a1_vld <= 1'b0;
            ga_a0_cont <= 1'b0; ga_a1_cont <= 1'b0;
            ga_a0_ch <= 16'd0; ga_a1_ch <= 16'd0;
            pv_a0_vld <= 1'b0; pv_a1_vld <= 1'b0;
            dw_a0_vld <= 1'b0; dw_a0_last <= 1'b0; dw_a0_clr <= 1'b0;
            dw_a1_vld <= 1'b0; dw_a1_last <= 1'b0; dw_a1_clr <= 1'b0;
            ifm_a0_r <= 16'd0; ifm_a0_c <= 16'd0;
            pv_tgt_r <= 5'd1;
            pv_cap_last_r <= 1'b0;
            ga_cur_dec_oh_r <= 19'sd0; ga_cur_dec_ow_r <= 19'sd0;
            ga_cur_dec_oh_hi_r <= 20'sd0; ga_cur_dec_ow_hi_r <= 20'sd0;
            ga_cur_oh_abs_sh_r <= 19'sd0; ga_cur_ow_abs_sw_r <= 19'sd0;
            ga_cur_oh_inb_r <= 19'sd0; ga_cur_ow_inb_r <= 19'sd0;
            ga_cur_ow_inb_m8_r <= 19'sd0; ga_cur_ow_inb_m4_r <= 19'sd0;
            px_step_wrap_r <= 1'b0;
            px_cur_oh_abs_sh <= 19'sd0; px_cur_oh_inb <= 19'sd0;
            px_cur_ow_abs_sw <= 19'sd0; px_cur_ow_inb <= 19'sd0;
            px_cur_ow_inb_m8 <= 19'sd0; px_cur_ow_inb_m4 <= 19'sd0;
            wst_rem_ch_r <= 7'd0;
            ga_t_last_r <= 1'b0;
            add_nx_el_r <= 32'd0; add_nx_tl_r <= 32'd0;
            sp_oh_sh_r <= 20'd0; sp_ow_sw_r <= 20'd0;
            sp_oh_abs_sh_r <= 19'sd0; sp_ow_abs_sw_r <= 19'sd0; sp_oh_inb_r <= 19'sd0; sp_ow_inb_r <= 19'sd0;
            sp_ow_inb_m8_r <= 19'sd0; sp_ow_inb_m4_r <= 19'sd0;
            ga_oh_sh_r <= 20'd0; ga_ow_sw_r <= 20'd0; ga_p_sw_r <= 20'd0;
            ga_oh_abs_sh_r <= 19'sd0; ga_ow_abs_sw_r <= 19'sd0; ga_oh_inb_r <= 19'sd0; ga_ow_inb_r <= 19'sd0;
            ga_p_abs_sw_r <= 19'sd0; ga_p_inb_r <= 19'sd0;
            ga_p_inb_m8_r <= 19'sd0; ga_p_inb_m4_r <= 19'sd0;
            ga_tap_end_r <= 16'd0; ga_has_more_t_r <= 1'b0;
            for (i = 0; i < 8; i = i + 1) begin
                gp_dec_oh[i] <= 19'sd0;
                gp_dec_ow[i] <= 19'sd0;
                gp_dec_oh_hi[i] <= 20'sd0;
                gp_dec_ow_hi[i] <= 20'sd0;
                gp_oh_sh[i] <= 20'd0;
                gp_ow_sw[i] <= 20'd0;
                gp_oh_abs_sh[i] <= 19'sd0;
                gp_ow_abs_sw[i] <= 19'sd0;
                gp_oh_inb[i] <= 19'sd0;
                gp_ow_inb[i] <= 19'sd0;
                gp_ow_inb_m8[i] <= 19'sd0;
                gp_ow_inb_m4[i] <= 19'sd0;
            end
            wst_on <= 1'b0;
            wst_f_vld <= 3'd0;
            dwl_on <= 1'b0;
            ppu_npix <= 5'd1;
            ppu_nch <= 7'd1;
            row_scatter <= 1'b0;
            scatter_p <= 5'd0;
            scatter_bi <= 8'd0;
            row_push_sub <= 3'd0;
            row_cap_sub  <= 3'd0;
            row_cap_tgt  <= 4'd1;
            vec_ppu_sub  <= 3'd0;
            vec_cap_sub  <= 3'd0;
            row_ks0 <= 16'd0;
            row_ksend <= 16'd0;
            row_ks_reload <= 1'b0;
            param_pend <= 1'b0;
            pc_rd_pipe <= 2'b00;
            pc_rd_idx[0] <= 4'd0;
            pc_rd_idx[1] <= 4'd0;
            cached_param_vld <= 1'b0;
            cached_param_base <= {PARAM_ADDR_W{1'b0}};
            cached_param_nch <= 7'd0;
            param_tgt_r <= 9'd0;
            ga_f_fit0_r <= 1'b1;
            ga_f_take_b0_r <= 7'd0;
            ga_f_take_el0_r <= 7'd0;
            ga_f_rem0_r <= 12'd0;
            ga_f_rem0_le64_r <= 1'b1;
            gs_left_le64_r <= 1'b1;
            gs_p_done_r <= 1'b0;
            dw_col_diff_r <= 5'd0;
            ga_next_fh_dil_r <= 16'd0;
            ga_next_fw_dil_r <= 16'd0;
            ga_next_fh0_dil_r <= 16'd0;
            ga_next_fw0_dil_r <= 16'd0;
            ks0_fh_dil_r <= 16'd0;
            ks0_fw_dil_r <= 16'd0;
            pv_fast_cache_hit_r <= 1'b0;
            av_nbeats_m1_r <= 3'd0;
            ga_p_rem_r <= 5'd1;
            giss_dw_rem4_r <= 4'd1;
            row_pv_rem4_r <= 4'd1;
            giss_dw_fits_1b_r <= 1'b1;
            giss_dw_is1_r <= 1'b1;
            giss_dw_le4_r <= 1'b1;
            row_pv_fits_1b_r <= 1'b1;
            row_pv_is1_r <= 1'b1;
            row_pv_le4_r <= 1'b1;
            giss_boff0_rc_lut_r <= 16'd0;
            giss_boff1_rc_lut_r <= 16'd0;
            giss_multi_rc_lut_r <= 16'd0;
            giss_le64_rc_lut_r  <= 16'hFFFF;
            sp_oh <= 0; sp_ow <= 0; tile_oh_origin <= 0; tile_ow_origin <= 0;
            // Pooling resets
            pool_count <= 0; pool_cnt_nz_r <= 1'b0;
            pool_fh <= 0; pool_fw <= 0; pool_oh <= 0; pool_ow <= 0;
            pool_kh <= 0; pool_kw <= 0; pool_sh <= 0; pool_sw <= 0;
            pool_rd_phase <= 0;
            pool_vec_ch_base <= 0; pool_vec_div_lane <= 0;
            pd_iss_done <= 1'b0; pd_wb_done <= 1'b0;
            pd_s0_vld <= 1'b0; pd_s0_last <= 1'b0;
            pd_s0_lane <= 6'd0; pd_s0_src <= {ACC_W{1'b0}};
            pool_vec_pix_idx <= 0; pool_vec_batch_n <= 1;
            pv_f_vld <= 5'd0; pv_f_oob <= 5'd0;
            pv_f_pend <= 5'd0; pv_f_bend <= 5'd0;
            for (i = 0; i < 5; i = i + 1) begin
                pv_f_pix[i] <= 3'd0;
                pv_f_oh[i]  <= 16'd0;
                pv_f_ow[i]  <= 16'd0;
                pv_f_bn[i]  <= 3'd1;
            end
            pv_b_cd <= 3'd0; pv_chgrp_done <= 1'b0;
            pv_div_oh <= 16'd0; pv_div_ow <= 16'd0;
            for (i = 0; i < 4; i = i + 1) begin
                pv_q_oh[i]  <= 16'd0;
                pv_q_ow[i]  <= 16'd0;
                pv_q_bch[i] <= 7'd64;
                pv_q_nb[i]  <= 4'd1;
            end
            px_rem_nz_r <= 1'b0;
            pv_q_wptr <= 2'd0; pv_q_rptr <= 2'd0;
            pv_q_cnt <= 3'd0; pv_inflight_cnt <= 3'd0;
            // Add / Mul resets
            add_M_A <= 0; add_M_B <= 0; add_S_A <= 0; add_S_B <= 0;
            mul_zp_a <= 16'sd0; mul_zp_b <= 16'sd0; mul_bcast_c <= 1'b0;
            add_elem_cnt <= 0; add_total_elems <= 0; add_tile_elem_cnt <= 0;
            add_rd_phase <= 0; add_param_phase <= 0; add_param_idx <= 0;
            add_vec_nch <= 7'd0; av_pf_nb_m1_r <= 3'd0;
            add_pf_phase <= 3'd0; add_pf_ready <= 1'b0; add_pf_nch <= 7'd0;
            // Resize resets
            rsz_oh <= 0; rsz_ow <= 0; rsz_ch <= 0;
            rsz_vec_nch <= 7'd0; rsz_pf_phase <= 3'd0; rsz_pf_ready <= 1'b0;
            rsz_v00 <= 0; rsz_v01 <= 0; rsz_v10 <= 0; rsz_v11 <= 0;
            rsz_frac_h <= 0; rsz_frac_w <= 0;
            rsz_ih0 <= 0; rsz_iw0 <= 0; rsz_ih1 <= 0; rsz_iw1 <= 0;
            rsz_rd_phase <= 0; rsz_wb_phase <= 0;
            rsz_wb_addr <= 0; rsz_wb_bytesel <= 0; rsz_wb_byte <= 0;
            tile_oh_r <= 16'd0; tile_ow_r <= 16'd0;
            oc_kd_acc <= 32'd0; dw_grp_ntap_acc <= 32'd0; dw_wgt_elem_acc <= 32'd0;
            concat_pix_off_acc <= 32'd0; ga_k_base <= 16'd0;
            rsz_tile_q40_h <= 72'd0; rsz_tile_q40_w <= 72'd0;
            rsz_cur_q40_h  <= 72'd0; rsz_cur_q40_w  <= 72'd0;
            rsz_pf_ow      <= 16'd0;
            rsz_pf_wrap_r  <= 1'b0;  rsz_wrap_r     <= 1'b0;
            rsz_tile_ih_origin <= 16'd0; rsz_tile_iw_origin <= 16'd0;
            rsz_top_r <= {RSZ_TOP_W{1'b0}}; rsz_bot_r <= {RSZ_TOP_W{1'b0}};
        end else if (!stall) begin
            // ─── Default pulse deassertion ───
            done_r       <= 1'b0;
            tile_done_r  <= 1'b0;
            wgt_rd_en   <= 1'b0;
            act_rd_en   <= 1'b0;
            act_rd_ofm  <= 1'b0;
            act_wr_en   <= 1'b0;
            wr_first_byte <= 2'd0;
            wr_end_byte   <= 7'd0;
            mac1d_fire  <= 1'b0;
            param_rd_en <= 1'b0;
            ppu_in_valid <= 1'b0;

            // Param cache fill: 512-bit Port B loads 4 channels (16 words) per cycle.
            // Do not overwrite pc_* while a background PPU is still feeding.
            pc_rd_pipe   <= {pc_rd_pipe[0], 1'b0};
            pc_rd_idx[1] <= pc_rd_idx[0];
            if (param_pend && !param_feed_busy) begin
                cache_issue <= 9'd0;
                cache_cap   <= 9'd0;
                pc_rd_pipe  <= 2'b00;
                param_pend  <= 1'b0;
            end else if (param_bg_ok && (cache_issue < param_tgt || pc_rd_pipe != 2'b00)) begin
                if (cache_issue < param_tgt) begin
                    param_rd_en   <= 1'b1;
                    param_rd_addr <= param_base + {{(PARAM_ADDR_W-8){1'b0}}, cache_issue[3:0], 4'b0000};
                    pc_rd_pipe[0] <= 1'b1;
                    pc_rd_idx[0]  <= cache_issue[3:0];
                    cache_issue   <= cache_issue + 9'd1;
                end
                if (pc_rd_pipe[1] && cache_cap < param_tgt) begin
                    cache_cap <= cache_cap + 9'd1;
                    if (cache_cap + 9'd1 >= param_tgt && param_tgt != 9'd0) begin
                        cached_param_vld  <= 1'b1;
                        cached_param_base <= param_base;
                        cached_param_nch  <= param_nch;
                    end
                end
            end

            // ══════════════════════════════════════════════════════════════
            // Activation gather for the 64-lane row, two stages deep.
            //
            // The issuer puts one read per cycle on the activation port and
            // pushes a descriptor down ga_f_*; two cycles later the sampler
            // pops that descriptor and scatters the beat. Padding taps travel
            // the same pipeline with pad=1 and no read, which keeps the two
            // walkers in lockstep without recomputing the padding test.
            //
            // Conv destination is abuf[(bank*P + p)*bank_sz + t*in_c + e], one
            // chunk of taps for all P packed pixels. Depthwise writes avec as
            // a four-deep tap ring, which is what lets it retire a tap per
            // cycle instead of stalling on every read.
            // ══════════════════════════════════════════════════════════════
            // ══════════════════════════════════════════════════════════════
            // Weight streamer. K-major weights make one K index's lanes
            // contiguous, so the 512-bit port feeds the ring directly and the
            // old full-layer scatter into registers is gone. Same two-stage
            // pipeline as the gather: request every cycle, sample two later.
            // ══════════════════════════════════════════════════════════════
            wgt_rd_widx_d2 <= wgt_rd_widx_d1;
            wgt_rd_widx_d1 <= wgt_rd_addr[3:0];

            wst_f_vld[2]  <= wst_f_vld[1];
            wst_f_skip[2] <= wst_f_skip[1];
            wst_f_off3[2] <= wst_f_off3[1];
            wst_f_k[2]    <= wst_f_k[1];
            wst_f_c0[2]   <= wst_f_c0[1];
            wst_f_nch[2]  <= wst_f_nch[1];
            wst_f_kend[2] <= wst_f_kend[1];
            wst_f_vld[1]  <= wst_f_vld[0];
            wst_f_skip[1] <= wst_f_skip[0];
            wst_f_off3[1] <= wst_f_off3[0];
            wst_f_k[1]    <= wst_f_k[0];
            wst_f_c0[1]   <= wst_f_c0[0];
            wst_f_nch[1]  <= wst_f_nch[0];
            wst_f_kend[1] <= wst_f_kend[0];
            wst_f_vld[0]  <= 1'b0;
            wst_f_kend[0] <= 1'b0;

            if (wst_on) begin : row_wgt_issue
                if (wiss_go_w) begin
                    wgt_rd_en     <= 1'b1;
                    if (`WGT_ALIGN_64B != 0) begin
                        wgt_rd_addr   <= {wgt_base[WGT_ADDR_W-1:4] + wst_iss_byte[WGT_ADDR_W+1:6], 4'd0};
                        wst_f_vld[0]  <= 1'b1;
                        wst_f_skip[0] <= 2'd0;
                        wst_f_off3[0] <= row_wgt_2beat_w ? 3'd0 : wst_iss_byte[5:3];
                        wst_f_k[0]    <= wst_ik;
                        wst_f_c0[0]   <= wst_ic;
                        wst_iss_byte  <= wst_iss_byte + {25'd0, row_wgt_slot_b_w};
                        if (row_wgt_2beat_w && (wst_ic == 7'd0)) begin
                            wst_f_nch[0]  <= 7'd32;
                            wst_f_kend[0] <= 1'b0;
                            wst_ic        <= 7'd32;
                            wst_rem_ch_r  <= row_nch - 7'd32;
                        end else begin
                            wst_f_nch[0]  <= wst_rem_ch_r;
                            wst_f_kend[0] <= 1'b1;
                            wst_ic        <= 7'd0;
                            wst_rem_ch_r  <= row_nch;
                            wst_ik        <= wst_ik + 16'd1;
                        end
                    end else begin
                        wgt_rd_addr   <= wgt_base + wst_iss_byte[WGT_ADDR_W+1:2];
                        wst_f_vld[0]  <= 1'b1;
                        wst_f_skip[0] <= wiss_boff_w;
                        wst_f_off3[0] <= 3'd0;
                        wst_f_k[0]    <= wst_ik;
                        wst_f_c0[0]   <= wst_ic;
                        wst_f_nch[0]  <= wiss_take_ch_w;
                        wst_f_kend[0] <= wiss_kend_w;
                        wst_iss_byte  <= wst_iss_byte + {24'd0, wiss_take_b_w};
                        if (wiss_kend_w) begin
                            wst_ic       <= 7'd0;
                            wst_rem_ch_r <= row_nch;
                            wst_ik       <= wst_ik + 16'd1;
                        end else begin
                            wst_ic       <= wst_ic + wiss_avail_ch_w;
                            wst_rem_ch_r <= wst_rem_ch_r - wiss_avail_ch_w;
                        end
                    end
                end else
                    wgt_rd_en <= 1'b0;
            end

            if (wst_f_vld[2] && wst_f_kend[2]) begin
                wst_sk <= wst_f_k[2] + 16'd1;
            end

            // Depthwise weight load: 1 beat per cycle pipelined via wst_f_*.
            if (dwl_on) begin : row_dw_wgt
                wgt_rd_en     <= 1'b1;
                if (`WGT_ALIGN_64B != 0) begin
                    wgt_rd_addr   <= {wgt_base[WGT_ADDR_W-1:4] + dwl_tap_inc_r[WGT_ADDR_W+1:6], 4'd0};
                    wst_f_vld[0]  <= 1'b1;
                    wst_f_skip[0] <= 2'd0;
                    wst_f_off3[0] <= row_wgt_2beat_w ? 3'd0 : dwl_tap_inc_r[5:3];
                    wst_f_k[0]    <= dwl_tap;
                    wst_f_c0[0]   <= wst_ic;
                    if (row_wgt_2beat_w && (wst_ic == 7'd0)) begin
                        wst_f_nch[0]  <= 7'd32;
                        wst_f_kend[0] <= 1'b0;
                        wst_ic        <= 7'd32;
                        wst_rem_ch_r  <= row_nch - 7'd32;
                        dwl_tap_inc_r <= dwl_tap_inc_r + 32'd64;
                    end else begin
                        wst_f_nch[0]  <= wst_rem_ch_r;
                        wst_f_kend[0] <= 1'b1;
                        wst_ic        <= 7'd0;
                        wst_rem_ch_r  <= row_nch;
                        if (dwl_tap + 16'd1 >= row_klen)
                            dwl_on <= 1'b0;
                        else begin
                            dwl_tap       <= dwl_tap + 16'd1;
                            dwl_tap_inc_r <= dwl_tap_inc_r + {25'd0, row_wgt_slot_b_w};
                        end
                    end
                end else begin
                    wgt_rd_addr   <= wgt_base + dwl_boff_w[WGT_ADDR_W+1:2];
                    wst_f_vld[0]  <= 1'b1;
                    wst_f_skip[0] <= dwl_iss_b2_w;
                    wst_f_off3[0] <= 3'd0;
                    wst_f_k[0]    <= dwl_tap;
                    wst_f_c0[0]   <= wst_ic;
                    wst_f_nch[0]  <= dwl_iss_take_ch;
                    wst_f_kend[0] <= dwl_iss_kend_w;
                    if (dwl_iss_kend_w) begin
                        wst_ic       <= 7'd0;
                        wst_rem_ch_r <= row_nch;
                        if (dwl_tap + 16'd1 >= row_klen)
                            dwl_on <= 1'b0;
                        else begin
                            dwl_tap       <= dwl_tap + 16'd1;
                            dwl_tap_inc_r <= dwl_tap_inc_r + {16'd0, cfg_in_c};
                        end
                    end else begin
                        wst_ic       <= wst_ic + dwl_iss_avail_ch;
                        wst_rem_ch_r <= wst_rem_ch_r - dwl_iss_avail_ch;
                    end
                end
            end

            // (ifm_a1_term_r/c moved to dedicated sync-only DSP48E1 PREG block above)

            // ─── Shared 3-Stage OFM Address Pipeline (oh/ow -> parallel DSPs -> sh_ofm_base_r) ───
            sh_ofm_oh_r     <= pv_q_push_w ? pv_snap_oh_w : sh_ofm_oh_w;
            sh_ofm_ow_r     <= pv_q_push_w ? pv_snap_ow_w : sh_ofm_ow_w;
            sh_ofm_term_h_r <= sh_ofm_term_h_w[31:0];
            sh_ofm_term_w_r <= sh_ofm_term_w_w[31:0];
            sh_ofm_base_r   <= sh_ofm_term_h_r + sh_ofm_term_w_r;
            pv_ofm_p0_vld   <= pv_q_push_w;
            pv_ofm_p0_ptr   <= pv_q_wptr;
            pv_ofm_p1_vld   <= pv_ofm_p0_vld;
            pv_ofm_p1_ptr   <= pv_ofm_p0_ptr;
            pv_ofm_p2_vld   <= pv_ofm_p1_vld;
            pv_ofm_p2_ptr   <= pv_ofm_p1_ptr;
            if (pv_ofm_p2_vld)
                pv_q_base[pv_ofm_p2_ptr] <= sh_ofm_base_r;

            // ─── 1-Pixel/Cycle Group Coordinate Stepper (replaces 9-copy divider) ───
            if (px_init0_w) begin
                gp_dec_oh[0]    <= dec_org_h_add_pt_r + $signed({3'd0, sp_oh});
                gp_dec_ow[0]    <= dec_org_w_add_pl_r + $signed({3'd0, sp_ow});
                gp_dec_oh_hi[0] <= dec_org_h_hi_r     + $signed({4'd0, sp_oh});
                gp_dec_ow_hi[0] <= dec_org_w_hi_r     + $signed({4'd0, sp_ow});
                gp_oh_sh[0]     <= sp_oh_sh_r;
                gp_ow_sw[0]     <= sp_ow_sw_r;
                gp_oh_abs_sh[0] <= sp_oh_abs_sh_r;
                gp_ow_abs_sw[0] <= sp_ow_abs_sw_r;
                gp_oh_inb[0]    <= sp_oh_inb_r;
                gp_ow_inb[0]    <= sp_ow_inb_r;
                gp_ow_inb_m8[0] <= sp_ow_inb_m8_r;
                gp_ow_inb_m4[0] <= sp_ow_inb_m4_r;
                px_cur_oh        <= sp_oh;
                px_cur_ow        <= sp_ow;
                px_cur_oh_sh     <= sp_oh_sh_r;
                px_cur_ow_sw     <= sp_ow_sw_r;
                px_cur_oh_abs_sh <= sp_oh_abs_sh_r;
                px_cur_oh_inb    <= sp_oh_inb_r;
                px_cur_ow_abs_sw <= sp_ow_abs_sw_r;
                px_cur_ow_inb    <= sp_ow_inb_r;
                px_cur_ow_inb_m8 <= sp_ow_inb_m8_r;
                px_cur_ow_inb_m4 <= sp_ow_inb_m4_r;
                px_step_wrap_r   <= ((sp_ow + 16'd1) >= out_tile_w);
                px_step_idx      <= 4'd1;
                px_step_tgt      <= grp_pv_w[3:0];
                px_step_busy     <= 1'b1;
            end else if (px_step_busy) begin
                if (px_step_idx < px_step_tgt) begin
                    gp_dec_oh[px_step_idx[2:0]]    <= px_step_wrap_r ? px_dec_oh_p1    : px_dec_oh_c;
                    gp_dec_ow[px_step_idx[2:0]]    <= px_step_wrap_r ? dec_org_w_add_pl_r : px_dec_ow_p1;
                    gp_dec_oh_hi[px_step_idx[2:0]] <= px_step_wrap_r ? px_dec_oh_hi_p1 : px_dec_oh_hi_c;
                    gp_dec_ow_hi[px_step_idx[2:0]] <= px_step_wrap_r ? dec_org_w_hi_r  : px_dec_ow_hi_p1;
                    gp_oh_sh[px_step_idx[2:0]]     <= px_step_nx_oh_sh;
                    gp_ow_sw[px_step_idx[2:0]]     <= px_step_nx_ow_sw;
                    gp_oh_abs_sh[px_step_idx[2:0]] <= px_step_nx_oh_abs_sh;
                    gp_ow_abs_sw[px_step_idx[2:0]] <= px_step_nx_ow_abs_sw;
                    gp_oh_inb[px_step_idx[2:0]]    <= px_step_nx_oh_inb;
                    gp_ow_inb[px_step_idx[2:0]]    <= px_step_nx_ow_inb;
                    gp_ow_inb_m8[px_step_idx[2:0]] <= px_step_nx_ow_inb_m8;
                    gp_ow_inb_m4[px_step_idx[2:0]] <= px_step_nx_ow_inb_m4;
                    px_cur_oh                      <= px_step_nx_oh_w;
                    px_cur_ow                      <= px_step_nx_ow_w;
                    px_cur_oh_sh                   <= px_step_nx_oh_sh;
                    px_cur_ow_sw                   <= px_step_nx_ow_sw;
                    px_cur_oh_abs_sh               <= px_step_nx_oh_abs_sh;
                    px_cur_oh_inb                  <= px_step_nx_oh_inb;
                    px_cur_ow_abs_sw               <= px_step_nx_ow_abs_sw;
                    px_cur_ow_inb                  <= px_step_nx_ow_inb;
                    px_cur_ow_inb_m8               <= px_step_nx_ow_inb_m8;
                    px_cur_ow_inb_m4               <= px_step_nx_ow_inb_m4;
                    px_step_wrap_r                 <= px_step_wrap_r ? (16'd1 >= out_tile_w) : ((px_cur_ow + 16'd2) >= out_tile_w);
                    px_step_idx                    <= px_step_idx + 4'd1;
                end else begin
                    sp_oh          <= px_step_nx_oh_w;
                    sp_ow          <= px_step_nx_ow_w;
                    sp_oh_sh_r     <= px_step_nx_oh_sh;
                    sp_ow_sw_r     <= px_step_nx_ow_sw;
                    sp_oh_abs_sh_r <= px_step_nx_oh_abs_sh;
                    sp_ow_abs_sw_r <= px_step_nx_ow_abs_sw;
                    sp_oh_inb_r    <= px_step_nx_oh_inb;
                    sp_ow_inb_r    <= px_step_nx_ow_inb;
                    sp_ow_inb_m8_r <= px_step_nx_ow_inb_m8;
                    sp_ow_inb_m4_r <= px_step_nx_ow_inb_m4;
                    px_step_busy   <= 1'b0;
                end
            end

            // ─── 64-lane Row-Engine MAC Pipeline Control & Perf Counters ───
            mac_s1_vld    <= row_mac_fire_w;
            mac_s1_clr    <= (row_ki == 16'd0);
            mac_s1_act0_r <= row_dw ? {DATA_W{1'b0}} : row_pix_act_w[0];
            mac_s2_vld    <= mac_s1_vld;
            mac_s2_clr    <= mac_s1_clr;
            mac_s2_act0_r <= mac_s1_act0_r;
            row_nz_bmp_r  <= row_nz_bmp_w;
            if (mac_s2_vld) begin
                mac1d_fire  <= 1'b1;
                mac1d_act   <= mac_s2_act0_r;
                mac1d_lanes <= popcnt64(row_nz_bmp_r);
            end

            // ─── Vector AvgPool/SumPool 3-stage DSP48E2 Accumulation Pipeline ───
            pv_avg_s1_vld      <= pv_avg_iss_w;
            pv_avg_s1_clr      <= pv_avg_first_r;
            pv_avg_s1_sum_snap <= pv_avg_iss_w && pv_f_bend[4] && !pv_smp_div_w;
            if (pv_avg_iss_w)
                pv_avg_first_r <= pv_f_bend[4];
            pv_avg_s2_vld      <= pv_avg_s1_vld;
            pv_avg_s2_clr      <= pv_avg_s1_clr;
            pv_avg_s2_sum_snap <= pv_avg_s1_sum_snap;
            pv_avg_s3_sum_snap <= pv_avg_s2_sum_snap;

            halo_output_pad_r <= halo_output_pad;
            if (state != S_ADD_VEC_COMPUTE) begin
                av_iss_done <= 1'b0;
                av_iss_ph_b <= 1'b0;
                av_iss_slot <= 2'd0;
                av_s1_vld   <= 1'b0;
                av_s1_blast <= 1'b0;
                av_s1_slot  <= 2'd0;
                av_s2_vld   <= 1'b0;
                av_s2_blast <= 1'b0;
                av_s2_slot  <= 2'd0;
                av_s3_vld   <= 1'b0;
            end
            dw_oldest_col_r <= dw_oldest_col_w;

            // Row Gather G1a -> G1b & Vector Pool A0 -> A1 pipeline shift
            // (SRAM act_rd_addr issue moved after endcase so it sits at top of mux!)
            ga_a1_vld  <= ga_a0_vld;
            ga_a1_cont <= ga_a0_cont;
            ga_a1_ch   <= ga_a0_ch;
            ga_a0_vld  <= 1'b0;
            pv_a1_vld  <= pv_a0_vld;
            pv_a0_vld  <= 1'b0;

            // 5-stage Row Gather descriptor pipeline: G0->G1a->G1b->BRAM->RD_PIPE->sample
            // ga_f_nelt[1] is computed in G1a from registered ga_f_step[0] (removes mul7x4 from G0).
            for (i = 4; i > 0; i = i - 1) begin
                ga_f_vld[i]  <= ga_f_vld[i-1];
                ga_f_pad[i]  <= ga_f_pad[i-1];
                ga_f_skip[i] <= ga_f_skip[i-1];
                ga_f_base[i] <= ga_f_base[i-1];
                if (i == 1)
                    ga_f_nelt[1] <= giss_g1a_nelt_w;
                else
                    ga_f_nelt[i] <= ga_f_nelt[i-1];
                ga_f_step[i] <= ga_f_step[i-1];
                ga_f_slot[i] <= ga_f_slot[i-1];
                ga_f_tend[i] <= ga_f_tend[i-1];
                ga_f_cend[i] <= ga_f_cend[i-1];
            end
            ga_f_fit0_r      <= ga_s3_fit0_w;
            ga_f_take_b0_r   <= ga_s3_take_b0_w;
            ga_f_take_el0_r  <= ga_s3_take_el0_w;
            ga_f_rem0_r      <= ga_s3_rem0_w;
            ga_f_rem0_le64_r <= (ga_s3_rem0_w <= 12'd64);
            ga_f_vld[0]  <= 1'b0;
            ga_f_base[0] <= 7'd0;
            ga_f_nelt[0] <= 11'd0;
            ga_f_step[0] <= 5'd1;
            ga_f_tend[0] <= 1'b0;
            ga_f_cend[0] <= 1'b0;

            // Pre-register (add_vec_nch -> beat count - 1), 5-bit (dw_col_smp - dw_col_mac),
            // DW channel offset, concat next-channel sum, and hoisted ga_k_base update.
            if (state == S_ADD_VEC_READ_A)
                av_nbeats_m1_r <= av_beats_m1(add_vec_nch);
            dw_col_diff_r  <= ga_launch_dw_w ? 5'd0
                            : (dw_col_diff_r + {4'd0, dw_col_smp_inc_w} - dw_col_mac_sub_w);
            dw_ch_eff_r    <= dw_stream ? (dw_ch_base - dw_grp_base) : dw_ch_base;
            concat_nx_ch_r <= concat_ch_cnt + {9'd0, add_vec_nch};
            add_nx_el_r    <= add_elem_cnt      + {25'd0, add_vec_nch};
            add_nx_tl_r    <= add_tile_elem_cnt + {25'd0, add_vec_nch};
            pv_tgt_r       <= pv_tgt_w[4:0];
            if (ga_k_base_en_w)
                ga_k_base <= ch_is_more_w ? (ga_k_base + ga_tv_inc_w) : 16'd0;

            // Unconditional when ga_on: ifm_a0_r/c are only consumed when
            // ga_a0_vld && !ga_a0_cont, decoupling ga_t -> giss_go_w from ifm_a0_r/c/CE.
            if (ga_on) begin
                ifm_a0_r <= tile_h_is0_r ? giss_ih_s19[15:0] : giss_rel_h_w;
                ifm_a0_c <= tile_h_is0_r ? giss_iw_s19[15:0] : giss_rel_w_w;
            end

            // Unified Row Gather launch + issue + advance + sample (outside case(state)
            // so the 50-state priority tree never appends LUTs to ga_*/gs_* FFs!)
            if (ga_launch_dw_w) begin : row_dw_launch_blk
                reg [15:0] nb_dw;
                reg [4:0]  pv_init;
                reg        pv_gt8;
                reg [3:0]  pv_c4, pv_r4;
                reg        pv_f1, pv_i1, pv_l4;
                nb_dw   = cfg_int16 ? {8'd0, row_nch, 1'b0} : {9'd0, row_nch};
                pv_init = (grp_pv_w == 5'd0) ? 5'd1 : grp_pv_w;
                pv_gt8  = pv_init[4] || (pv_init[3] && |pv_init[2:0]);
                pv_c4   = pv_gt8 ? 4'd8 : pv_init[3:0];
                pv_r4   = (pv_c4 > giss_max_1beat_r[3:0]) ? giss_max_1beat_r[3:0] : pv_c4;
                pv_f1   = !pv_gt8 && (pv_init[3:0] <= giss_max_1beat_r[3:0]);
                pv_i1   = (pv_init == 5'd1);
                pv_l4   = (!pv_init[4] && !pv_init[3] && !(pv_init[2] && |pv_init[1:0])) || giss_mb_le4;
                ga_p_rem_r        <= pv_init;
                giss_dw_rem4_r    <= pv_r4;
                giss_dw_fits_1b_r <= pv_f1;
                giss_dw_is1_r     <= pv_i1;
                giss_dw_le4_r     <= pv_l4;
                row_pv_rem4_r     <= pv_r4;
                row_pv_fits_1b_r  <= pv_f1;
                row_pv_is1_r      <= pv_i1;
                row_pv_le4_r      <= pv_l4;
                giss_fill_rc_luts(nb_dw, 2'd0);
                ga_t           <= 16'd0;
                ga_t_last_r    <= (row_klen <= 16'd1);
                gs_t           <= 16'd0;
                gs_t_inc_r     <= 11'd0;
                ga_fh          <= 16'd0;
                ga_fw          <= 16'd0;
                ga_kw_rem_r    <= cfg_kernel_w;
                ga_kw0_rem_r   <= cfg_kernel_w;
                ga_tp_rem_r    <= 16'd1;
                ga_fh_dil_r    <= 16'd0;
                ga_fw_dil_r    <= 16'd0;
                gs_e           <= 16'd0;
                gs_left        <= 16'd0;
                gs_left_le64_r <= 1'b1;
                gs_cont_r      <= 1'b0;
                ga_f_vld       <= 5'd0;
                ga_f_cend      <= 5'd0;
                ga_a0_vld      <= 1'b0;
                ga_a1_vld      <= 1'b0;
                ga_p           <= 5'd0;
                ga_left        <= 16'd0;
                ga_left_nz_r   <= 1'b0;
                ga_left_le64_r <= 1'b1;
                ga_oh          <= sp_oh;
                ga_ow          <= sp_ow;
                ga_oh_sh_r     <= sp_oh_sh_r;
                ga_ow_sw_r     <= sp_ow_sw_r;
                ga_p_sw_r      <= sp_ow_sw_r;
                ga_oh_abs_sh_r <= sp_oh_abs_sh_r;
                ga_ow_abs_sw_r <= sp_ow_abs_sw_r;
                ga_oh_inb_r    <= sp_oh_inb_r;
                ga_ow_inb_r    <= sp_ow_inb_r;
                ga_p_abs_sw_r  <= sp_ow_abs_sw_r;
                ga_p_inb_r     <= sp_ow_inb_r;
                ga_p_inb_m8_r  <= sp_ow_inb_m8_r;
                ga_p_inb_m4_r  <= sp_ow_inb_m4_r;
                ga_ic_col      <= 16'd0;
                ga_ic_col_abs_r<= org_w_sub_pl_r;
                ga_col_done    <= 1'b0;
                dw_col_iss     <= 16'd0;
                dw_col_smp     <= 16'd0;
                gs_p_done_r    <= 1'b0;
                ga_on          <= 1'b1;
            end else if (ga_launch_slice_w) begin
                row_start_slice(sl_k0_w, sl_rem_k_w, sl_tap_w, sl_ch_w,
                                sl_room_w, sl_fh_w, sl_fw_w,
                                sl_fh_dil_w, sl_fw_dil_w, sl_bank_w);
                ga_p_last_r        <= ga_pv_is1_launch_w;
                ga_cur_dec_oh_r    <= px_init0_w ? (dec_org_h_add_pt_r + $signed({3'd0, sp_oh})) : gp_dec_oh[0];
                ga_cur_dec_ow_r    <= px_init0_w ? (dec_org_w_add_pl_r + $signed({3'd0, sp_ow})) : gp_dec_ow[0];
                ga_cur_dec_oh_hi_r <= px_init0_w ? (dec_org_h_hi_r     + $signed({4'd0, sp_oh})) : gp_dec_oh_hi[0];
                ga_cur_dec_ow_hi_r <= px_init0_w ? (dec_org_w_hi_r     + $signed({4'd0, sp_ow})) : gp_dec_ow_hi[0];
                ga_cur_oh_abs_sh_r <= px_init0_w ? sp_oh_abs_sh_r : gp_oh_abs_sh[0];
                ga_cur_ow_abs_sw_r <= px_init0_w ? sp_ow_abs_sw_r : gp_ow_abs_sw[0];
                ga_cur_oh_inb_r    <= px_init0_w ? sp_oh_inb_r    : gp_oh_inb[0];
                ga_cur_ow_inb_r    <= px_init0_w ? sp_ow_inb_r    : gp_ow_inb[0];
                ga_cur_ow_inb_m8_r <= px_init0_w ? sp_ow_inb_m8_r : gp_ow_inb_m8[0];
                ga_cur_ow_inb_m4_r <= px_init0_w ? sp_ow_inb_m4_r : gp_ow_inb_m4[0];
            end else if (ga_launch_chunk_w) begin
                row_start_chunk(ch_tap0_w, ch_fh0_w, ch_fw0_w,
                                ch_fh0_dil_w, ch_fw0_dil_w, ch_bank_w);
                ga_p_last_r        <= ga_pv_is1_launch_w;
                ga_cur_dec_oh_r    <= px_init0_w ? (dec_org_h_add_pt_r + $signed({3'd0, sp_oh})) : gp_dec_oh[0];
                ga_cur_dec_ow_r    <= px_init0_w ? (dec_org_w_add_pl_r + $signed({3'd0, sp_ow})) : gp_dec_ow[0];
                ga_cur_dec_oh_hi_r <= px_init0_w ? (dec_org_h_hi_r     + $signed({4'd0, sp_oh})) : gp_dec_oh_hi[0];
                ga_cur_dec_ow_hi_r <= px_init0_w ? (dec_org_w_hi_r     + $signed({4'd0, sp_ow})) : gp_dec_ow_hi[0];
                ga_cur_oh_abs_sh_r <= px_init0_w ? sp_oh_abs_sh_r : gp_oh_abs_sh[0];
                ga_cur_ow_abs_sw_r <= px_init0_w ? sp_ow_abs_sw_r : gp_ow_abs_sw[0];
                ga_cur_oh_inb_r    <= px_init0_w ? sp_oh_inb_r    : gp_oh_inb[0];
                ga_cur_ow_inb_r    <= px_init0_w ? sp_ow_inb_r    : gp_ow_inb[0];
                ga_cur_ow_inb_m8_r <= px_init0_w ? sp_ow_inb_m8_r : gp_ow_inb_m8[0];
                ga_cur_ow_inb_m4_r <= px_init0_w ? sp_ow_inb_m4_r : gp_ow_inb_m4[0];
            end else begin
                if (ga_on) begin : row_gather_issue
                    if (giss_go_w) begin
                        if (ga_left_nz_r) begin
                            // Continuation beat of a read (or pad fill) wider than 64 bytes.
                            // Multi-beat reads always have step == 1.
                            ga_a0_vld      <= ~ga_pad_r;
                            ga_a0_cont     <= 1'b1;
                            ga_left        <= ga_left_le64_r ? 16'd0 : (ga_left - 16'd64);
                            ga_left_nz_r   <= ~ga_left_le64_r;
                            ga_left_le64_r <= (ga_left <= 16'd128);
                            ga_f_vld[0]    <= 1'b1;
                            ga_f_pad[0]    <= ga_pad_r;
                            ga_f_skip[0]   <= 6'd0;
                            ga_f_base[0]   <= ga_base_r;
                            ga_f_step[0]   <= 5'd1;
                            ga_f_slot[0]   <= ga_slot_r;
                            ga_f_tend[0]   <= ga_left_le64_r && ga_tend_r;
                            ga_f_cend[0]   <= ga_left_le64_r && ga_cend_r;
                        end else begin
                            ga_base_r      <= giss_base_new;
                            ga_tend_r      <= giss_tend_new;
                            ga_cend_r      <= dw_col_mode && (ga_fh == 16'd2);
                            ga_slot_r      <= giss_slot_new;
                            ga_pad_r       <= giss_is_pad_w;
                            ga_step_r      <= giss_step_new;
                            ga_f_vld[0]    <= 1'b1;
                            ga_f_pad[0]    <= giss_is_pad_w;
                            ga_f_base[0]   <= giss_base_new;
                            ga_f_step[0]   <= giss_step_new;
                            ga_f_slot[0]   <= giss_slot_new;
                            ga_left        <= giss_left_new;
                            ga_left_nz_r   <= giss_multi_new;
                            ga_left_le64_r <= giss_left_le64_new;
                            ga_f_tend[0]   <= giss_multi_new ? 1'b0 : giss_tend_new;
                            ga_f_cend[0]   <= giss_multi_new ? 1'b0 : (dw_col_mode && (ga_fh == 16'd2));
                            ga_a0_vld      <= ~giss_is_pad_w;
                            ga_a0_cont     <= 1'b0;
                            ga_a0_ch       <= row_dw ? {oc_group[9:0], 6'd0}
                                            : (row_slice ? ga_ch0 : 16'd0);
                            ga_f_skip[0]   <= giss_is_pad_w ? 6'd0 : giss_skip_w;
                        end
                    end
                end

                // Flattened gather coordinate advance: gated on per-mode flow control
                // so dw_col_mode/dw_stream_1p/Conv never depend on (ga_t - row_ki) and
                // Conv uses D-side giss_c1_adv_w & giss_c1_fw_wrap.
                if (ga_on) begin : row_gather_adv
                    reg [3:0]  dw_step_mul;
                    reg [19:0] dw_mul_sw_v, step_sw_v;
                    // Compute dw_mul_sw_v in parallel with giss_dw_h_oob (removes 3 CARRY4s from multiplier input!)
                    dw_step_mul = ga_left_nz_r ? ga_step_r[3:0] : giss_dw_rem4;
                    dw_mul_sw_v = (dw_step_mul[0] ? {12'd0, cfg_stride_w}       : 20'd0)
                                + (dw_step_mul[1] ? {11'd0, cfg_stride_w, 1'b0} : 20'd0)
                                + (dw_step_mul[2] ? {10'd0, cfg_stride_w, 2'b0} : 20'd0)
                                + (dw_step_mul[3] ? { 9'd0, cfg_stride_w, 3'b0} : 20'd0);
                    step_sw_v   = dw_contig_pix_w ? {16'd0, giss_dw_step_eff}
                                : ((ga_left_nz_r || (row_slot_full_r && !dw_col_mode && giss_dw_h_oob)) ? dw_mul_sw_v
                                                                                                        : {12'd0, cfg_stride_w});
                    if (row_dw) begin
                        if (!ga_col_done && giss_dw_last_w) begin
                            if (dw_col_mode) begin
                                if (dw_iss_ahead_w < 16'sd4) begin
                                    ga_t <= ga_t + 16'd1;
                                    if (ga_fh < 16'd2) begin
                                        ga_fh       <= ga_fh + 16'd1;
                                        ga_fh_dil_r <= ga_fh_dil_r + {8'd0, cfg_dilation_h};
                                    end else begin
                                        ga_fh       <= 16'd0;
                                        ga_fh_dil_r <= 16'd0;
                                        dw_col_iss  <= dw_col_iss + 16'd1;
                                        if (ga_ic_col + 16'd1 < out_tile_w + 16'd2) begin
                                            ga_ic_col       <= ga_ic_col + 16'd1;
                                            ga_ic_col_abs_r <= ga_ic_col_abs_r + 19'sd1;
                                        end else begin
                                            ga_ic_col       <= 16'd0;
                                            ga_ic_col_abs_r <= org_w_sub_pl_r;
                                            if (ga_oh + 16'd1 >= out_tile_h)
                                                ga_col_done <= 1'b1;
                                            else begin
                                                ga_oh          <= ga_oh + 16'd1;
                                                ga_oh_sh_r     <= ga_oh_sh_r + {12'd0, cfg_stride_h};
                                                ga_oh_abs_sh_r <= ga_oh_abs_sh_r + $signed({11'd0, cfg_stride_h});
                                                ga_oh_inb_r    <= ga_oh_inb_r    - $signed({11'd0, cfg_stride_h});
                                            end
                                        end
                                    end
                                end
                            end else if (dw_stream_1p) begin
                                if (dw_1p_iss_w < 16'sd14) begin
                                    ga_t        <= ga_t + 16'd1;
                                    ga_fh       <= giss_nfh_dw_w;
                                    ga_fw       <= giss_nfw_dw_w;
                                    ga_kw_rem_r <= giss_dw_fw_wrap ? cfg_kernel_w : giss_c1_kw_rem_1;
                                    ga_fh_dil_r <= giss_nfh_dil_dw_w;
                                    ga_fw_dil_r <= giss_nfw_dil_dw_w;
                                    if (giss_dw_fw_wrap && giss_fh_last_w) begin
                                        if (ga_ow + 16'd1 >= out_tile_w) begin
                                            ga_ow          <= 16'd0;
                                            ga_ow_sw_r     <= 20'd0;
                                            ga_ow_abs_sw_r <= org_w_sub_pl_r;
                                            ga_ow_inb_r    <= inw_sub_org_pl_r;
                                            if (ga_oh + 16'd1 >= out_tile_h)
                                                ga_col_done <= 1'b1;
                                            else begin
                                                ga_oh          <= ga_oh + 16'd1;
                                                ga_oh_sh_r     <= ga_oh_sh_r + {12'd0, cfg_stride_h};
                                                ga_oh_abs_sh_r <= ga_oh_abs_sh_r + $signed({11'd0, cfg_stride_h});
                                                ga_oh_inb_r    <= ga_oh_inb_r    - $signed({11'd0, cfg_stride_h});
                                            end
                                        end else begin
                                            ga_ow          <= ga_ow + 16'd1;
                                            ga_ow_sw_r     <= ga_ow_sw_r + {12'd0, cfg_stride_w};
                                            ga_ow_abs_sw_r <= ga_ow_abs_sw_r + $signed({11'd0, cfg_stride_w});
                                            ga_ow_inb_r    <= ga_ow_inb_r - $signed({11'd0, cfg_stride_w});
                                        end
                                    end
                                end
                            end else if ((ga_t - row_ki) < 16'd14) begin
                                ga_p             <= giss_tdone_w ? 5'd0              : (ga_p + {1'b0, giss_dw_step_eff});
                                ga_p_rem_r       <= giss_tdone_w ? row_pv            : (giss_dw_use_b_eff ? giss_dw_rem_mb : giss_dw_rem_m1);
                                giss_dw_rem4_r   <= giss_tdone_w ? row_pv_rem4_r     : (giss_dw_use_b_eff ? giss_dw_r4_mb  : giss_dw_r4_m1);
                                giss_dw_fits_1b_r<= giss_tdone_w ? row_pv_fits_1b_r  : (giss_dw_use_b_eff ? giss_dw_f1_mb  : giss_dw_f1_m1);
                                giss_dw_is1_r    <= giss_tdone_w ? row_pv_is1_r      : (giss_dw_use_b_eff ? giss_dw_i1_mb  : giss_dw_i1_m1);
                                giss_dw_le4_r    <= giss_tdone_w ? row_pv_le4_r      : (giss_dw_use_b_eff ? giss_dw_l4_mb  : giss_dw_l4_m1);
                                ga_p_sw_r        <= giss_tdone_w ? sp_ow_sw_r        : (ga_p_sw_r + step_sw_v);
                                ga_p_abs_sw_r    <= giss_tdone_w ? sp_ow_abs_sw_r    : (ga_p_abs_sw_r + $signed(step_sw_v[18:0]));
                                ga_p_inb_r       <= giss_tdone_w ? sp_ow_inb_r       : (ga_p_inb_r    - $signed(step_sw_v[18:0]));
                                ga_p_inb_m8_r    <= giss_tdone_w ? sp_ow_inb_m8_r    : (ga_p_inb_m8_r - $signed(step_sw_v[18:0]));
                                ga_p_inb_m4_r    <= giss_tdone_w ? sp_ow_inb_m4_r    : (ga_p_inb_m4_r - $signed(step_sw_v[18:0]));
                                ga_t             <= giss_tdone_w ? (ga_t + 16'd1)    : ga_t;
                                ga_t_last_r      <= giss_tdone_w ? (ga_t + 16'd2 >= row_klen) : ga_t_last_r;
                                if (giss_tdone_w && ga_t_last_r)
                                    ga_col_done <= 1'b1;
                                ga_fh            <= giss_tdone_w ? giss_nfh_dw_w     : ga_fh;
                                ga_fw            <= giss_tdone_w ? giss_nfw_dw_w     : ga_fw;
                                ga_kw_rem_r      <= giss_tdone_w ? (giss_dw_fw_wrap ? cfg_kernel_w : giss_c1_kw_rem_1) : ga_kw_rem_r;
                                ga_fh_dil_r      <= giss_tdone_w ? giss_nfh_dil_dw_w : ga_fh_dil_r;
                                ga_fw_dil_r      <= giss_tdone_w ? giss_nfw_dil_dw_w : ga_fw_dil_r;
                            end
                        end
                    end else if (ga_busy) begin
                        if (giss_c1_adv_w && giss_tp_wrap && (ga_p == 5'd0)) begin
                            ga_next_fh0       <= giss_nfh_c1_w;
                            ga_next_fw0       <= giss_nfw_c1_w;
                            ga_next_fh0_dil_r <= giss_nfh_dil_c1_w;
                            ga_next_fw0_dil_r <= giss_nfw_dil_c1_w;
                        end
                        ga_t        <= !giss_c1_adv_w ? ga_t        : (giss_tp_wrap ? 16'd0        : (giss_c1_burst_eff ? giss_c1_t_b      : giss_c1_t_1));
                        ga_tp_rem_r <= !giss_c1_adv_w ? ga_tp_rem_r : (giss_tp_wrap ? ga_tpc       : (giss_c1_burst_eff ? giss_c1_tp_rem_b : giss_c1_tp_rem_1));
                        ga_fh       <= !giss_c1_adv_w ? ga_fh       : (giss_tp_wrap ? ga_fh0       : giss_nfh_c1_w);
                        ga_fw       <= !giss_c1_adv_w ? ga_fw       : (giss_tp_wrap ? ga_fw0       : giss_nfw_c1_w);
                        ga_kw_rem_r <= !giss_c1_adv_w ? ga_kw_rem_r : (giss_tp_wrap ? ga_kw0_rem_r : (giss_c1_fw_wrap ? cfg_kernel_w : (giss_c1_burst_eff ? giss_c1_kw_rem_b : giss_c1_kw_rem_1)));
                        ga_fh_dil_r <= !giss_c1_adv_w ? ga_fh_dil_r : (giss_tp_wrap ? ga_fh0_dil_r : giss_nfh_dil_c1_w);
                        ga_fw_dil_r <= !giss_c1_adv_w ? ga_fw_dil_r : (giss_tp_wrap ? ga_fw0_dil_r : giss_nfw_dil_c1_w);
                        ga_busy     <= (giss_c1_adv_w && giss_tp_wrap && ga_p_last_r)  ? 1'b0 : ga_busy;
                        ga_p        <= (giss_c1_adv_w && giss_tp_wrap && !ga_p_last_r) ? (ga_p + 5'd1) : ga_p;
                        ga_p_last_r <= (giss_c1_adv_w && giss_tp_wrap && !ga_p_last_r) ? (ga_p + 5'd2 >= ga_pv) : ga_p_last_r;
                        if (giss_c1_adv_w && giss_tp_wrap && !ga_p_last_r) begin
                            if (px_step_busy && (px_step_idx[2:0] == (ga_p[2:0] + 3'd1))) begin
                                ga_cur_dec_oh_r    <= px_step_wrap_r ? px_dec_oh_p1       : px_dec_oh_c;
                                ga_cur_dec_ow_r    <= px_step_wrap_r ? dec_org_w_add_pl_r : px_dec_ow_p1;
                                ga_cur_dec_oh_hi_r <= px_step_wrap_r ? px_dec_oh_hi_p1    : px_dec_oh_hi_c;
                                ga_cur_dec_ow_hi_r <= px_step_wrap_r ? dec_org_w_hi_r     : px_dec_ow_hi_p1;
                                ga_cur_oh_abs_sh_r <= px_step_nx_oh_abs_sh;
                                ga_cur_ow_abs_sw_r <= px_step_nx_ow_abs_sw;
                                ga_cur_oh_inb_r    <= px_step_nx_oh_inb;
                                ga_cur_ow_inb_r    <= px_step_nx_ow_inb;
                                ga_cur_ow_inb_m8_r <= px_step_nx_ow_inb_m8;
                                ga_cur_ow_inb_m4_r <= px_step_nx_ow_inb_m4;
                            end else begin
                                ga_cur_dec_oh_r    <= gp_dec_oh[ga_p[2:0] + 3'd1];
                                ga_cur_dec_ow_r    <= gp_dec_ow[ga_p[2:0] + 3'd1];
                                ga_cur_dec_oh_hi_r <= gp_dec_oh_hi[ga_p[2:0] + 3'd1];
                                ga_cur_dec_ow_hi_r <= gp_dec_ow_hi[ga_p[2:0] + 3'd1];
                                ga_cur_oh_abs_sh_r <= gp_oh_abs_sh[ga_p[2:0] + 3'd1];
                                ga_cur_ow_abs_sw_r <= gp_ow_abs_sw[ga_p[2:0] + 3'd1];
                                ga_cur_oh_inb_r    <= gp_oh_inb[ga_p[2:0] + 3'd1];
                                ga_cur_ow_inb_r    <= gp_ow_inb[ga_p[2:0] + 3'd1];
                                ga_cur_ow_inb_m8_r <= gp_ow_inb_m8[ga_p[2:0] + 3'd1];
                                ga_cur_ow_inb_m4_r <= gp_ow_inb_m4[ga_p[2:0] + 3'd1];
                            end
                        end
                    end
                end

                // Banked writes into abuf_b / avec_b occur in g_row_lanes above;
                // only the closed-form scalar pointers update here.
                if (ga_f_vld[4]) begin : row_gather_sample
                    if (gs_fit_w) begin
                        gs_e           <= 16'd0;
                        gs_left        <= 16'd0;
                        gs_left_le64_r <= 1'b1;
                        gs_cont_r      <= 1'b0;
                        if (row_dw) begin
                            if (ga_f_tend[4])
                                gs_t <= gs_t + 16'd1;
                            if (ga_f_cend[4])
                                dw_col_smp <= dw_col_smp + 16'd1;
                        end else if (gs_t + {11'd0, ga_f_step[4]} >= ga_tpc) begin
                            gs_t       <= 16'd0;
                            gs_t_inc_r <= 11'd0;
                            gs_p       <= gs_p + 5'd1;
                            if (gs_p + 5'd1 >= ga_pv)
                                gs_p_done_r <= 1'b1;
                        end else begin
                            gs_t       <= gs_t + {11'd0, ga_f_step[4]};
                            gs_t_inc_r <= gs_t_inc_r + ga_f_nelt[4];
                        end
                    end else begin
                        gs_e           <= gs_e + {9'd0, gs_take_el_w};
                        gs_left        <= gs_left_nxt_w;
                        gs_left_le64_r <= gs_left_le64_nxt_w;
                        gs_cont_r      <= 1'b1;
                    end
                end
            end

            // Vector Pool 5-stage IFM read shift & batch cooldown
            for (i = 4; i > 0; i = i - 1) begin
                pv_f_vld[i]  <= pv_f_vld[i-1];
                pv_f_oob[i]  <= pv_f_oob[i-1];
                pv_f_pix[i]  <= pv_f_pix[i-1];
                pv_f_pend[i] <= pv_f_pend[i-1];
                pv_f_bend[i] <= pv_f_bend[i-1];
                pv_f_oh[i]   <= pv_f_oh[i-1];
                pv_f_ow[i]   <= pv_f_ow[i-1];
                pv_f_bn[i]   <= pv_f_bn[i-1];
            end
            pv_f_vld[0]  <= 1'b0;
            pv_f_oob[0]  <= 1'b0;
            pv_f_pend[0] <= 1'b0;
            pv_f_bend[0] <= 1'b0;
            if (pv_b_cd != 3'd0)
                pv_b_cd <= pv_b_cd - 3'd1;

            // Background shadow->PPU feeder control (wide PPU bus is driven by g_ppu_wfeed).
            // Placed before case(state) so back-to-back snapshot handoff overrides bg_push_on<=0 cleanly.
            // Note: npu_ppu_bank always selects wide lane 0 when ppu_valid_w[0]==1, so scalar
            // PPU registers do not need to be written here.
            if (bg_push_on) begin : bg_row_push_blk
                if ({1'b0, bg_push_sub} + 4'd1 >= bg_push_tgt) begin
                    bg_push_on  <= 1'b0;
                    bg_push_sub <= 3'd0;
                end else begin
                    bg_push_sub <= bg_push_sub + 3'd1;
                end
            end

            // 5-stage AvgPool reciprocal divider S1..S4 lives in u_vec_alu; clear S0 outside DIV.
            if (state != S_POOL_VEC_DIV) begin
                pd_iss_done <= 1'b0;
                pd_wb_done  <= 1'b0;
                pd_s0_vld   <= 1'b0;
            end

            (* parallel_case, full_case *)
            case (state)

            // ══════════════════════════════════════════════════════════════
            S_IDLE: begin
                if (start_eff) begin
                    cached_param_vld <= 1'b0;
                    pc_rd_pipe       <= 2'b00;
                    use_row_r        <= use_row_c;
                    row_kslice_r     <= row_kslice_c;
                    row_group_ch_r   <= row_group_ch_c;
                    row_group_sh_r   <= row_group_sh_c;

                    k_depth <= k_depth_cfg[15:0];
                    kw_eff  <= cfg_kernel_eff[31:16];

                    single_tile_active <= cfg_single_tile_en;
                    single_tile_h_actual <= cfg_external_tile_h_actual;
                    single_tile_w_actual <= cfg_external_tile_w_actual;
                    external_origin_active <= cfg_external_origin_en;
                    external_origin_h <= cfg_external_origin_h;
                    external_origin_w <= cfg_external_origin_w;
                    external_tile_in_w <= cfg_external_tile_in_w;
                    halo_expand_active <= cfg_halo_expand_en;

                    if (cfg_single_tile_en) begin
                        out_tile_h <= cfg_external_tile_h_actual;
                        out_tile_w <= cfg_external_tile_w_actual;
                    end else if (cfg_tile_h == 17'd0) begin
                        out_tile_h <= cfg_out_h;
                        out_tile_w <= cfg_out_w;
                    end else begin
                        out_tile_h <= cfg_tile_h;
                        out_tile_w <= cfg_tile_w;
                    end

                    tile_y <= cfg_single_tile_en ? cfg_external_tile_y : 16'd0;
                    tile_x <= cfg_single_tile_en ? cfg_external_tile_x : 16'd0;
                    dw_stream_r        <= dw_stream_c;
                    pool_stream_r      <= pool_stream_c;
                    pool_vec_stream_r  <= pool_vec_stream_c;
                    pool_need_div_r    <= pool_need_div_c;
                    mac_s1_vld         <= 1'b0;
                    mac_s2_vld         <= 1'b0;
                    pv_avg_first_r     <= 1'b1;
                    pv_avg_s1_vld      <= 1'b0;
                    pv_avg_s1_sum_snap <= 1'b0;
                    pv_avg_s2_vld      <= 1'b0;
                    pv_avg_s2_sum_snap <= 1'b0;
                    pv_avg_s3_sum_snap <= 1'b0;
                    tile_oh_r <= cfg_single_tile_en ? cfg_external_out_y : 16'd0;
                    tile_ow_r <= cfg_single_tile_en ? cfg_external_out_x : 16'd0;
                    rsz_tile_q40_h <= 72'd0;
                    rsz_tile_q40_w <= 72'd0;
                    oc_group <= 0;
                    oc_kd_acc <= 32'd0;
                    dw_grp_ntap_acc <= 32'd0;
                    // A layer with no output channels has nothing to compute;
                    // the OC loop would otherwise still run one group and
                    // stall waiting for a drain that never arrives.
                    if (cfg_out_c == 16'd0) begin
                        state <= S_DONE;
                    end else begin
                        dw_col_mode  <= 1'b0;
                        dw_stream_1p <= 1'b0;
                        state <= S_TILE_SETUP;
                    end
                end
            end

            // ══════════════════════════════════════════════════════════════
            S_TILE_SETUP: begin
                // Compute oc_groups_total from registered use_row_r/row_group_ch_r/row_group_sh_r
                // (cuts latched_wgt_banks -> use_row_c -> oc_groups_total by ~2.4 ns!)
                if (use_row_r)
                    oc_groups_total <= (cfg_out_c + {9'd0, row_group_ch_r} - 16'd1)
                                     >> row_group_sh_r;
                else if (cfg_op_type == 8'd3 || cfg_op_type == 8'd5)
                    oc_groups_total <= cfg_out_c;
                else
                    oc_groups_total <= (cfg_out_c + ARRAY_SIZE_16 - 16'd1) >> COL_W;
                rsz_in_h_m1_r <= cfg_in_h - 16'd1;
                rsz_in_w_m1_r <= cfg_in_w - 16'd1;
                // Compute base addresses
                wgt_base <= cfg_wgt_base;
                param_base <= cfg_param_base;
                // Input: always use cfg_act_base; tile offset is folded into
                // conv_ih_base/conv_iw_base via tile_oh_origin/tile_ow_origin
                act_base <= cfg_act_base;
                // Reset tile dims to full before clipping.
                // Without this, border-tile clipping persists into next tile
                // (e.g., tile(0,3) clips out_tile_w to 4, tile(1,0) inherits 4).
                // For non-tiled (cfg_tile_h=0): use full output dims.
                out_tile_h <= cur_tile_h_w;
                out_tile_w <= cur_tile_w_w;
                if (cfg_tile_h == 17'd0 && !single_tile_active) begin
                    tile_oh_origin <= 16'd0;
                    tile_ow_origin <= 16'd0;
                    rsz_tile_ih_origin <= 16'd0;
                    rsz_tile_iw_origin <= 16'd0;
                end else begin
                    tile_oh_origin <= tile_oh_w;
                    tile_ow_origin <= tile_ow_w;
                    if (cfg_op_type == 8'd5) begin
                        rsz_tile_ih_origin <= rsz_h_en_w
                            ? (resize_mode ? rsz_tile_q40_h[63:48] : rsz_tile_q40_h[55:40]) : 16'd0;
                        rsz_tile_iw_origin <= rsz_w_en_w
                            ? (resize_mode ? rsz_tile_q40_w[63:48] : rsz_tile_q40_w[55:40]) : 16'd0;
                    end
                end
                `ifdef NPU_SIM_DEBUG
                if (cfg_tile_h != 0)
                    $display("[CMP_TILE] t=%0t tile(%0d,%0d) act_base=%0d out_base=%0d ow_origin_reg=%0d out_tw=%0d tile_in_w=%0d",
                             $time, tile_y, tile_x, act_base, act_base + cfg_out_base,
                             tile_ow_origin, out_tile_w, tile_in_w);
                `endif
                // Input tile width from offline CSR (or Super-Block override).
                if (cfg_tile_h == 17'd0) begin
                    tile_in_w <= cfg_in_w;
                end else if (single_tile_active && external_tile_in_w != 0) begin
                    tile_in_w <= external_tile_in_w;
                end else begin
                    tile_in_w <= cfg_tile_in_hw[15:0];
                end
                // OFM is a separate bank from IFM. cfg_ofm_base already
                // selects the double-buffer half the store DMA will read.
                // Adding cfg_act_base here used the IFM half (3072) while
                // the store reads the OFM half (6144), so every odd tile
                // was stored as zeros.
                // DW stream mode: act SRAM[0] holds the resident slice;
                // the 1x1xC output accumulates in the fixed high region
                // (npu_ctrl stores from DW_STREAM_OUT_BASE for these layers).
                if (slice_stream) begin
                    out_base    <= `DW_STREAM_OUT_BASE;
                    dw_grp_base <= 16'd0;
                end else begin
                    out_base <= cfg_ofm_base;
                end

                // The normal schedule starts each spatial tile at OC group 0.
                // Group-major keeps the resident group while walking all tiles.
                if (!group_major_active) begin
                    oc_group <= 0;
                    oc_kd_acc <= 32'd0;
                    dw_grp_ntap_acc <= 32'd0;
                end
                row_ks0 <= 16'd0;
                row_ks_reload <= 1'b0;
                // Pre-register multi-pixel MaxPool eligibility & param cache hit 1 cycle
                // before S_POOL_SETUP (all Pool layers run on S_POOL_VEC_* under S2 CH_ALIGN_4B).
                begin : pv_multi_elig_blk
                    reg multi_ok;
                    multi_ok = !pool_stream && !pool_mode
                        && ((!cfg_int16 && ((cfg_out_c == 16'd16 && cur_tile_w_w[1:0] == 2'd0)
                                            || (cfg_out_c == 16'd32 && cur_tile_w_w[0] == 1'b0)))
                            || (cfg_int16 && cfg_out_c == 16'd16 && cur_tile_w_w[0] == 1'b0))
                        && (pool_cfg_h == 4'd2) && (pool_cfg_w == 4'd2)
                        && (pool_cfg_sh == 4'd2) && (pool_cfg_sw == 4'd2)
                        && (cfg_pad_top == 8'd0) && (cfg_pad_left == 8'd0);
                    pool_vec_multi_r   <= multi_ok;
                    pool_vec_pix_cap_r <= multi_ok ? pool_vec_pix_cap_c : 3'd1;
                end
                pv_fast_cache_hit_r <= !pool_vec_stream && cached_param_vld
                    && (cached_param_base == cfg_param_base)
                    && (cached_param_nch >= pv_nch0_w);

                if (cfg_op_type == 8'd1 && dw_stream) begin
                    dw_cnt <= 0;
                    dw_ch_idx <= 16'd0;
                    dw_wgt_elem_acc <= 32'd0;
                    dw_wgt_wait <= 2'd0;
                    dw_init_phase <= 2'd0;
                    state <= S_DW_WGT_LOAD;
                end else if (cfg_op_type == 8'd3) begin
                    state <= S_POOL_SETUP;
                end else if (cfg_op_type == 8'd4 || cfg_op_type == 8'd7 || cfg_op_type == 8'd8) begin
                    state <= S_ADD_SETUP;
                end else if (cfg_op_type == 8'd5) begin
                    state <= S_RESIZE_SETUP;
                end else begin
                    // In the normal tile-major schedule, SRAM still contains
                    // the previous tile's final group and group 0 must be
                    // restored on subsequent tiles. Group 0 for tile(0,0) was
                    // already loaded in S_LOAD_WGT before compute_start.
                    if (!group_major_active
                        && (tile_y != 16'd0 || tile_x != 16'd0)
                        && ((cfg_wgt_per_oc != 0)
                            || (use_row
                                && (({17'd0, cfg_out_c} * 16'd4) > `PARAM_DEPTH_W)))) begin
                        oc_group_done <= 1'b1;  // Request reload of oc_group 0
                        state <= S_WAIT_WGT_RELOAD;
                    end else begin
                        state <= S_OC_SETUP;
                    end
                end
            end

            // ══════════════════════════════════════════════════════════════
            S_OC_SETUP: begin
                // Weight base is descriptor-relative. Per-OC reloads replace
                // the contents at cfg_wgt_base; resident groups add offsets.
                begin : oc_wgt_base_blk
                    reg [31:0] oc_kd_prod;
                    oc_kd_prod = oc_kd_acc;
                    if (cfg_wgt_per_oc != 0)
                        wgt_base <= cfg_wgt_base;
                    else if (!use_row) begin
                        if (cfg_int16)
                            wgt_base <= cfg_wgt_base + ((oc_kd_prod << COL_W) >> 1);
                        else
                            wgt_base <= cfg_wgt_base + ((oc_kd_prod << COL_W) >> 2);
                    end else if (cfg_op_type == 8'd1)
                        wgt_base <= (`WGT_ALIGN_64B != 0)
                                  ? (cfg_wgt_base + (cfg_int16
                                        ? ((dw_grp_ntap_acc << 5) >> COL_W)
                                        : ((dw_grp_ntap_acc << 4) >> COL_W)))
                                  : cfg_wgt_base;
                    else if (`WGT_ALIGN_64B != 0)
                        wgt_base <= cfg_wgt_base + (oc_kd_prod << 4);
                    else if (cfg_int16)
                        wgt_base <= cfg_wgt_base + ((oc_kd_prod << row_group_sh) >> 1);
                    else
                        wgt_base <= cfg_wgt_base + ((oc_kd_prod << row_group_sh) >> 2);
                end
                // Param base: 4 words per channel, ARRAY_SIZE channels per group.
                param_base <= oc_next_param_base_w;
                dw_nch_r   <= dw_nch_c;

                // Reset spatial coords for first pixel
                sp_oh <= 0;
                sp_ow <= 0;
                sp_oh_sh_r <= 20'd0;
                sp_ow_sw_r <= 20'd0;

                px_remaining <= cur_tile_vol_w[15:0];
                px_rem_nz_r  <= (cur_tile_vol_w[15:0] != 16'd0);

                if (use_row) begin
                    begin : row_init
                        reg [15:0] rem_oc, klen, ntap, kslen;
                        reg [6:0]  nch;
                        reg [31:0] group_byte;
                        rem_oc = cfg_out_c - (oc_group << row_group_sh);
                        nch = (rem_oc >= {9'd0, row_group_ch})
                            ? row_group_ch : rem_oc[6:0];
                        row_nch      <= nch;
                        wst_rem_ch_r <= nch;
                        row_dw       <= (cfg_op_type == 8'd1);
                        ntap = ntap_cfg;
                        klen = (cfg_op_type == 8'd1) ? ntap : k_depth;
                        kslen = (row_kslice && klen > row_ks_cap)
                              ? row_ks_cap : klen;
                        row_klen <= klen;
                        row_ks0 <= 16'd0;
                        row_ksend <= kslen;
                        row_kslen_r <= kslen;
                        row_ks_reload <= 1'b0;
                        row_ntap <= ntap;
                        pk <= 0;
                        group_byte = {16'd0, oc_group} << row_group_sh;
                        if (cfg_int16)
                            group_byte = group_byte << 1;
                        pk_pos     <= group_byte[1:0];
                        pk_addr    <= out_base
                                   + group_byte[ACT_ADDR_W+1:2];
                    end
                    state <= S_ROW_INIT2;
                end else if (cfg_op_type == 8'd1) begin
                    dw_init_phase <= 2'd0;
                    dw_ch_idx <= 16'd0;
                    dw_wgt_elem_acc <= dw_grp_ntap_acc;
                    dw_cnt <= 16'd0;
                    dw_wgt_wait <= 2'd0;
                    state <= S_DW_WGT_LOAD;
                end else
                    state <= S_DONE;
            end

            S_ROW_INIT2: begin : row_init2_blk
                reg [8:0]  ptgt_init;
                reg [2:0]  psh;
                reg [3:0]  bsh;
                reg [12:0] bsz;
                reg [15:0] tpc;
                integer ps;
                // Stage 2 of row init: compute packing/bank/tpc/param cache from
                // registered row_nch & settled org_h_sh_r/org_w_sw_r (cuts DSP->CARRY4).
                sp_oh_abs_sh_r <= org_h_sh_r - $signed({11'd0, cfg_pad_top});
                sp_ow_abs_sw_r <= org_w_sw_r - $signed({11'd0, cfg_pad_left});
                sp_oh_inb_r    <= inh_add_pt_r    - org_h_sh_r;
                sp_ow_inb_r    <= inw_add_pl_r    - org_w_sw_r;
                sp_ow_inb_m8_r <= inw_add_pl_m8_r - org_w_sw_r;
                sp_ow_inb_m4_r <= inw_add_pl_m4_r - org_w_sw_r;
                in_c_is0_r     <= (cfg_in_c == 16'd0);
                is_deconv_r    <= (cfg_op_type == 8'd6);
                tile_h_is0_r   <= (cfg_tile_h == 16'd0);
                giss_rs_lo2_r  <= ifm_row_elems_tile_r[1:0];
                dec_sh_h_r     <= dec_sh_h;
                dec_sh_w_r     <= dec_sh_w;
                dec_hole_mask_h_r <= (dec_ins_h == 8'd1) ? 3'b001
                                   : (dec_ins_h == 8'd3) ? 3'b011
                                   : (dec_ins_h == 8'd7) ? 3'b111 : 3'b000;
                dec_hole_mask_w_r <= (dec_ins_w == 8'd1) ? 3'b001
                                   : (dec_ins_w == 8'd3) ? 3'b011
                                   : (dec_ins_w == 8'd7) ? 3'b111 : 3'b000;
                dec_org_h_hi_r <= {dec_org_h_add_pt_r[18], dec_org_h_add_pt_r}
                                - $signed({4'd0, cfg_in_h} << dec_sh_h);
                dec_org_w_hi_r <= {dec_org_w_add_pl_r[18], dec_org_w_add_pl_r}
                                - $signed({4'd0, cfg_in_w} << dec_sh_w);
                ptgt_init = ({2'd0, row_nch} + 9'd3) >> 2;
                param_tgt_r <= ptgt_init;
                pc_rd_pipe <= 2'b00;
                if (cached_param_vld
                        && (cached_param_base == param_base)
                        && (cached_param_nch >= row_nch)) begin
                    cache_issue <= ptgt_init;
                    cache_cap   <= ptgt_init;
                    param_pend  <= 1'b0;
                end else begin
                    cached_param_vld <= 1'b0;
                    if (param_feed_busy) begin
                        param_pend <= 1'b1;
                    end else begin
                        cache_issue <= 9'd0;
                        cache_cap   <= 9'd0;
                        param_pend  <= 1'b0;
                    end
                end
                psh = 3'd0;
                if (!halo_expand_active && (((cfg_op_type != 8'd1)
                        && (((cfg_out_c << (cfg_int16 ? 1 : 0)) & 16'd3) == 0)
                        && ((({9'd0, row_nch} << (cfg_int16 ? 1 : 0)) & 16'd3) == 0))
                        || ((cfg_op_type == 8'd1)
                            && cfg_in_c == cfg_out_c))) begin
                    for (ps = 1; ps <= ROW_PSH_MAX; ps = ps + 1)
                        if ((row_nch != 7'd0) && (({9'd0, row_nch} << ps) <= ROW_N))
                            psh = ps[2:0];
                end
                row_pix_sh      <= psh;
                row_pix         <= 5'd1 << psh;
                row_slot_full_r <= (({9'd0, row_nch} << psh) == ROW_N);
                dw_col_mode <= (cfg_op_type == 8'd1) && (psh == 3'd0)
                            && (cfg_kernel_h == 8'd3) && (cfg_kernel_w == 8'd3)
                            && (cfg_stride_w == 8'd1) && (cfg_dilation_w == 8'd1)
                            && (out_tile_w >= 16'd2);
                dw_stream_1p <= (cfg_op_type == 8'd1) && (psh == 3'd0)
                             && !((cfg_kernel_h == 8'd3) && (cfg_kernel_w == 8'd3)
                                  && (cfg_stride_w == 8'd1) && (cfg_dilation_w == 8'd1)
                                  && (out_tile_w >= 16'd2));
                bsh = 4'd10 - {1'b0, psh};          // ABUF_WORDS/(2*P)
                bsz = 13'd1 << bsh;
                row_bank_sh <= bsh;
                row_bank_sz <= bsz;
                row_slice <= (cfg_op_type != 8'd1)
                          && (row_kslice || ({3'd0, bsz} < cfg_in_c));
                giss_fw_run_r <= (cfg_op_type != 8'd1)
                              && !(row_kslice || ({3'd0, bsz} < cfg_in_c))
                              && (cfg_op_type != 8'd6)
                              && (cfg_dilation_w == 8'd1)
                              && (cfg_in_c <= (cfg_int16 ? 16'd8 : 16'd16));
                if (cfg_op_type == 8'd1)
                    tpc = row_ntap;
                else if (cfg_in_c == 16'd0)
                    tpc = 16'd1;
                else if (k_depth_cfg <= {19'd0, bsz})
                    tpc = row_ntap;
                else if ((({16'd0, cfg_in_c} << 3) + {16'd0, cfg_in_c}) <= {19'd0, bsz} && row_ntap >= 16'd9)
                    tpc = 16'd9;
                else if (({16'd0, cfg_in_c} << 3) <= {19'd0, bsz} && row_ntap >= 16'd8)
                    tpc = 16'd8;
                else if (({16'd0, cfg_in_c} << 2) <= {19'd0, bsz} && row_ntap >= 16'd4)
                    tpc = 16'd4;
                else if ((({16'd0, cfg_in_c} << 1) + {16'd0, cfg_in_c}) <= {19'd0, bsz} && row_ntap >= 16'd3)
                    tpc = 16'd3;
                else if (({16'd0, cfg_in_c} << 1) <= {19'd0, bsz} && row_ntap >= 16'd2)
                    tpc = 16'd2;
                else
                    tpc = 16'd1;
                row_tpc    <= tpc;
                row_wfit   <= (row_klen <= WROW_K[15:0]);
                row_ki     <= 0;
                row_kc0    <= 0;
                mac_koff_r <= 11'd0;
                mac_kend   <= 0;
                mac_bank   <= 1'b0;
                ga_on      <= 1'b0;
                ga_busy    <= 1'b0;
                ga_bank    <= 1'b0;
                ga_f_vld   <= 5'd0;
                ga_a0_vld  <= 1'b0;
                ga_a1_vld  <= 1'b0;
                row_grp_pf <= 1'b0;
                ks0_tap_r  <= 16'd0;
                ks0_ch_r   <= 16'd0;
                ks0_room_r <= cfg_in_c;
                ks0_fh_r     <= 16'd0;
                ks0_fw_r     <= 16'd0;
                ks0_fh_dil_r <= 16'd0;
                ks0_fw_dil_r <= 16'd0;
                wst_on     <= 1'b0;
                wst_f_vld  <= 3'd0;
                wst_f_kend <= 3'd0;
                wst_ik       <= 16'd0;
                wst_ic       <= 7'd0;
                wst_rem_ch_r <= row_nch;
                wst_kend     <= row_ksend;
                wst_sk     <= 16'd0;
                wst_sc     <= 7'd0;
                wst_skip   <= 6'd0;
                wst_iss_byte <= 32'd0;
                dwl_on     <= 1'b0;
                dwl_tap    <= 16'd0;
                dwl_tap_inc_r <= 32'd0;
                dwl_ph     <= 2'd0;
                bg_push_on <= 1'b0;
                bg_push_from_pv_r <= 1'b0;
                bg_push_sub <= 3'd0;
                bg_push_tgt <= 4'd1;
                ppu_last   <= 1'b0;
                row_ppu    <= 1'b0;
                row_drain  <= 1'b0;
                row_scatter <= 1'b0;
                scatter_bi <= 8'd0;
                scatter_srcb_r <= 7'd0;
                scatter_slot_b_r <= 7'd0;
                row_push_sub <= 3'd0;
                row_cap_sub  <= 3'd0;
                row_cap_tgt  <= 4'd1;
                row_last   <= 1'b0;
                state      <= S_ROW_WGT;
            end

            // ══════════════════════════════════════════════════════════════
            // 64-lane row engine.
            //
            // Lanes are (p, oc): P output pixels packed side by side when the
            // OC group is narrower than 64. The K axis is walked one index per
            // cycle, weights streaming out of the ring and activations out of
            // the abuf chunk the gather filled one chunk ahead. racc carries
            // the partial sum across chunks, so k_depth is unbounded.
            // ══════════════════════════════════════════════════════════════
            S_ROW_WGT: begin : row_wgt_st
                if (row_dw) begin
                    // 1-beat/cycle pipelined DW weight load via wst_f_*.
                    if (!dwl_on && dwl_tap == 16'd0 && wst_sk == 16'd0 && wst_f_vld == 3'd0)
                        dwl_on <= 1'b1;
                    else if (!dwl_on && wst_sk >= row_klen)
                        state <= S_ROW_GRP;
                end else if (row_wfit) begin
                    // Whole group fits the ring: stream it once and reuse it
                    // for every pixel group instead of re-reading per pixel.
                    wst_on <= 1'b1;
                    if (wst_sk >= row_klen) begin
                        wst_on <= 1'b0;
                        state  <= S_ROW_GRP;
                    end
                end else
                    state <= S_ROW_GRP;
            end

            // Start a new group of P output pixels.
            S_ROW_GRP: begin : row_grp
                row_ki     <= row_kslice ? row_ks0 : 16'd0;
                row_kc0    <= row_kslice ? row_ks0 : 16'd0;
                mac_koff_r <= 11'd0;
`ifdef DBG_ROW
                $display("[ROWGRP] t=%0t sp=(%0d,%0d) pv=%0d pix=%0d psh=%0d bsh=%0d tpc=%0d ntap=%0d klen=%0d nch=%0d pxrem=%0d otw=%0d pf=%0d",
                         $time, sp_oh, sp_ow, grp_pv_w, row_pix, row_pix_sh, row_bank_sh, row_tpc, row_ntap, row_klen, row_nch, px_remaining, out_tile_w, row_grp_pf);
`endif
                if (!row_grp_pf && !row_dw && px_step_busy) begin
                    // Wait for prior group's 1-pixel/cycle coordinate stepper to finish updating sp_*
                end else begin
                    // Conv re-streams the weights per pixel group unless the whole
                    // group already fits the ring.
                    if (!row_dw && !row_wfit) begin
                        wst_iss_byte <= 32'd0;
                        wst_ik       <= row_kslice ? row_ks0 : 16'd0;
                        wst_ic       <= 7'd0;
                        wst_rem_ch_r <= row_nch;
                        wst_kend     <= row_kslice ? row_ksend : row_klen;
                        wst_sk       <= row_kslice ? row_ks0 : 16'd0;
                        wst_sc       <= 7'd0;
                        wst_f_vld    <= 3'd0;
                        wst_f_kend   <= 3'd0;
                        wst_on       <= 1'b1;
                    end
                    if (row_grp_pf) begin
                        row_grp_pf <= 1'b0;
                        row_pv     <= pf_pv;
                        grp_oh     <= pf_oh;
                        grp_ow     <= pf_ow;
                        state      <= S_ROW_FILL;
                    end else begin
                        row_pv <= grp_pv_w;
                        ga_pv  <= grp_pv_w;
                        grp_oh <= sp_oh;
                        grp_ow <= sp_ow;
                        // Depthwise advances sp itself in S_ROW_PUSH, by the whole
                        // packed group, and comes back here for the next one.
                        // gp_*[0] and px_step_* are initialized by px_init0_w above.
                        if (!row_dw) begin
                            px_remaining <= px_remaining - {11'd0, grp_pv_w};
                            px_rem_nz_r  <= (px_remaining > {11'd0, grp_pv_w});
                        end
                        // Gather launch (DW / slice / chunk) is unified outside case(state) above.
                        if (row_dw) begin
                            dw_col_mac      <= 16'd0;
                            dw_oldest_col_r <= 16'd0;
                            dw_mac_fw       <= 2'd0;
                            dw_mac_fh       <= 2'd0;
                            dw_mac_seq      <= 16'd0;
                            state           <= S_ROW_MAC;
                            mac_kend        <= row_klen;
                        end else begin
                            state <= S_ROW_FILL;
                        end
                    end
                end
            end

            // Wait for the chunk the gather is filling, then hand it to the
            // MAC and immediately start prefetching the next chunk (or next
            // pixel group's chunk 0 across group boundaries).
            S_ROW_FILL: begin
                if (!ga_busy && ga_f_vld == 5'd0 && gs_p_done_r && !px_step_busy) begin : row_swap
                    if (row_slice) begin
                        mac_bank   <= ga_bank;
                        row_kc0    <= ga_k0;
                        mac_koff_r <= 11'd0;
                        mac_kend   <= ga_k1_r;
                        ga_bank    <= ~ga_bank;
                        if (ga_has_more_k_r) begin
                            // Next slice launched by ga_launch_slice_w above
                        end else if (!row_kslice && px_rem_nz_r) begin
                            // gp_*[0]/px_step_* and next slice launched above
                            pf_pv        <= grp_pv_w;
                            pf_oh        <= sp_oh;
                            pf_ow        <= sp_ow;
                            ga_pv        <= grp_pv_w;
                            row_grp_pf   <= 1'b1;
                            px_remaining <= px_remaining - {11'd0, grp_pv_w};
                            px_rem_nz_r  <= (px_remaining > {11'd0, grp_pv_w});
                        end else
                            ga_on <= 1'b0;
                    end else begin : row_chunk_k_blk
                        reg [15:0] tv_inc;
                        mac_bank   <= ga_bank;
                        row_kc0    <= ga_k_base;
                        mac_koff_r <= 11'd0;
                        mac_kend   <= ga_has_more_t_r ? (ga_k_base + ga_tv_inc_w) : k_depth;
                        ga_bank    <= ~ga_bank;
                        if (ga_has_more_t_r) begin
                            // Next chunk & ga_k_base update handled outside case(state)
                        end else if (!row_kslice && px_rem_nz_r) begin
                            // gp_*[0]/px_step_* and next chunk launched above
                            pf_pv        <= grp_pv_w;
                            pf_oh        <= sp_oh;
                            pf_ow        <= sp_ow;
                            ga_pv        <= grp_pv_w;
                            row_grp_pf   <= 1'b1;
                            px_remaining <= px_remaining - {11'd0, grp_pv_w};
                            px_rem_nz_r  <= (px_remaining > {11'd0, grp_pv_w});
                        end else
                            ga_on <= 1'b0;
                    end
                    state <= S_ROW_MAC;
                end
            end

            S_ROW_MAC: begin
                if (mac_step_go_w) begin : mac_step_blk
                    reg [15:0] next_end;
                    reg        k_done_m;
                    k_done_m  = row_mac_kdone_w;
                    if (k_done_m) begin
                        // Drain 2-cycle pipelined DSP MAC (M1->M2) cleanly in S_ROW_PUSH
                        // before snapping racc -> racc_sh.
                        if (row_dw && !dw_col_mode && !dw_stream_1p)
                            ga_on <= 1'b0;
                        state <= S_ROW_PUSH;
                    end else if (row_dw) begin
                        row_ki     <= row_ki + 16'd1;
                        mac_koff_r <= mac_koff_r + 11'd1;
                        if (dw_col_mode) begin
                            if (dw_mac_fh < 2'd2) begin
                                dw_mac_fh <= dw_mac_fh + 2'd1;
                            end else begin
                                dw_mac_fh <= 2'd0;
                                dw_mac_fw <= dw_mac_fw + 2'd1;
                            end
                        end else if (dw_stream_1p) begin
                            dw_mac_seq <= dw_mac_seq + 16'd1;
                        end
                    end else if (row_ki + 16'd1 >= (row_kslice ? row_ksend : row_klen)) begin
                        next_end = row_ksend + row_ks_cap;
                        if (next_end > row_klen)
                            next_end = row_klen;
                        row_ks0 <= row_ksend;
                        row_ksend <= next_end;
                        row_kslen_r <= next_end - row_ksend;
                        ks0_tap_r  <= ga_next_tap;
                        ks0_ch_r   <= ga_next_ch;
                        ks0_room_r <= ga_next_room_r;
                        ks0_fh_r     <= ga_next_fh;
                        ks0_fw_r     <= ga_next_fw;
                        ks0_fh_dil_r <= ga_next_fh_dil_r;
                        ks0_fw_dil_r <= ga_next_fw_dil_r;
                        row_ks_reload <= 1'b1;
                        wst_on <= 1'b0;
                        ga_on <= 1'b0;
                        oc_group_done <= 1'b1;
                        state <= S_WAIT_WGT_RELOAD;
                    end else begin
                        row_ki     <= row_ki + 16'd1;
                        mac_koff_r <= mac_koff_r + 11'd1;
                        if (row_ki + 16'd1 >= mac_kend)
                            state <= S_ROW_FILL;
                    end
                end
            end

            S_ROW_PUSH: begin
                // Single-cycle shadow handoff once MAC pipe (M1/M2) and background PPU/drain finish
                if (!row_bg_busy_w && !mac_s1_vld && !mac_s2_vld) begin : row_push_handoff
                    reg [10:0] nlane_p;
                    reg [3:0]  nbeats_p;
                    reg        is_last_p;
                    nlane_p   = row_nlane_w;
                    nbeats_p  = (nlane_p == 11'd0) ? 4'd1
                              : ((PPU_N == 8) ? ((nlane_p + 11'd7) >> 3) : ((nlane_p + 11'd15) >> 4));
                    is_last_p = row_dw ? (px_remaining <= {11'd0, row_pv})
                              : (!px_rem_nz_r && !row_grp_pf);
                    bg_push_on        <= 1'b1;
                    bg_push_from_pv_r <= 1'b0;
                    bg_push_sub       <= 3'd0;
                    bg_push_tgt <= nbeats_p;
                    row_ppu     <= 1'b1;
                    row_cap_sub <= 3'd0;
                    row_cap_tgt <= nbeats_p;
                    ppu_oh      <= row_dw ? sp_oh : grp_oh;
                    ppu_ow      <= row_dw ? sp_ow : grp_ow;
                    ppu_nlane   <= nlane_p[8:0];
                    ppu_npix    <= row_pv;
                    ppu_nch     <= row_nch;
                    ppu_last    <= is_last_p;
                    row_last    <= is_last_p;
                    if (row_dw) begin
                        if (!is_last_p) begin : row_dw_sp_adv
                            reg [19:0] pv_sw_v;
                            pv_sw_v = (row_pv[0] ? {12'd0, cfg_stride_w}       : 20'd0)
                                    + (row_pv[1] ? {11'd0, cfg_stride_w, 1'b0} : 20'd0)
                                    + (row_pv[2] ? {10'd0, cfg_stride_w, 2'b0} : 20'd0)
                                    + (row_pv[3] ? { 9'd0, cfg_stride_w, 3'b0} : 20'd0);
                            px_remaining <= px_remaining - {11'd0, row_pv};
                            px_rem_nz_r  <= (px_remaining > {11'd0, row_pv});
                            if (sp_ow + {11'd0, row_pv} >= out_tile_w) begin
                                sp_ow          <= 16'd0;
                                sp_oh          <= sp_oh + 16'd1;
                                sp_ow_sw_r     <= 20'd0;
                                sp_oh_sh_r     <= sp_oh_sh_r + {12'd0, cfg_stride_h};
                                sp_ow_abs_sw_r <= org_w_sub_pl_r;
                                sp_ow_inb_r    <= inw_sub_org_pl_r;
                                sp_ow_inb_m8_r <= inw_sub_org_pl_m8_r;
                                sp_ow_inb_m4_r <= inw_sub_org_pl_m4_r;
                                sp_oh_abs_sh_r <= sp_oh_abs_sh_r + $signed({11'd0, cfg_stride_h});
                                sp_oh_inb_r    <= sp_oh_inb_r    - $signed({11'd0, cfg_stride_h});
                            end else begin
                                sp_ow          <= sp_ow + {11'd0, row_pv};
                                sp_ow_sw_r     <= sp_ow_sw_r + pv_sw_v;
                                sp_ow_abs_sw_r <= sp_ow_abs_sw_r + $signed(pv_sw_v[18:0]);
                                sp_ow_inb_r    <= sp_ow_inb_r    - $signed(pv_sw_v[18:0]);
                                sp_ow_inb_m8_r <= sp_ow_inb_m8_r - $signed(pv_sw_v[18:0]);
                                sp_ow_inb_m4_r <= sp_ow_inb_m4_r - $signed(pv_sw_v[18:0]);
                            end
                            if (dw_col_mode) begin
                                row_ki     <= 16'd0;
                                mac_koff_r <= 11'd0;
                                dw_mac_fh  <= 2'd0;
                                dw_mac_fw  <= 2'd0;
                                dw_col_mac <= (sp_ow + 16'd1 >= out_tile_w)
                                            ? (dw_col_mac + 16'd3)
                                            : (dw_col_mac + 16'd1);
                                state      <= S_ROW_MAC;
                            end else if (dw_stream_1p) begin
                                row_ki     <= 16'd0;
                                mac_koff_r <= 11'd0;
                                dw_mac_seq <= dw_mac_seq + 16'd1;
                                state      <= S_ROW_MAC;
                            end else begin
                                ga_on <= 1'b0;
                                state <= S_ROW_GRP;
                            end
                        end else begin
                            ga_on <= 1'b0;
                            state <= S_ROW_TAIL;
                        end
                    end else if (!is_last_p) begin
                        state <= S_ROW_GRP;
                    end else begin
                        wst_on <= 1'b0;
                        state  <= S_ROW_TAIL;
                    end
                end
            end

            S_ROW_TAIL: begin
                if (!bg_push_on && !row_ppu && !row_drain)
                    state <= S_OC_NEXT;
            end


            S_OC_NEXT: begin
                if (group_major_active) begin
                    // One OC group has completed for this tile. Keep its
                    // weights resident and advance spatially. At the last
                    // tile, request the next group only after the controller
                    // has written this group's channel slice to DDR.
                    if (cfg_tile_h == 17'd0) begin
                        state <= S_DONE;
                    end else if (tile_x + 1 < cfg_tile_num_w) begin
                        tile_x <= tile_x + 1'b1;
                        tile_ow_r <= tile_ow_r + cfg_tile_w;
                        tile_done_r <= 1'b1;
                        state <= S_TILE_WAIT_DB;
                    end else if (tile_y + 1 < cfg_tile_num_h) begin
                        tile_x <= 0;
                        tile_y <= tile_y + 1'b1;
                        tile_ow_r <= 16'd0;
                        tile_oh_r <= tile_oh_r + cfg_tile_h;
                        tile_done_r <= 1'b1;
                        state <= S_TILE_WAIT_DB;
                    end else if (oc_group + 1 >= oc_groups_total) begin
                        state <= S_DONE;
                    end else begin
                        // oc_group_out changes to the requested group. The
                        // controller derives the just-completed store group as
                        // oc_group_out-1 while oc_group_done is asserted.
                        tile_x <= 0;
                        tile_y <= 0;
                        tile_ow_r <= 16'd0;
                        tile_oh_r <= 16'd0;
                        oc_group <= oc_group + 1'b1;
                        if (`WGT_ALIGN_64B != 0 && use_row && cfg_op_type != 8'd1) begin : oc_kd_a64_gm
                            reg [3:0] fsh;
                            fsh = (({1'b0, row_group_sh} + {3'd0, cfg_int16}) < 4'd3)
                                ? 4'd3 : ({1'b0, row_group_sh} + {3'd0, cfg_int16});
                            oc_kd_acc <= oc_kd_acc + (((({16'd0, k_depth} << fsh) + 32'd63) >> 6));
                        end else
                            oc_kd_acc <= oc_kd_acc + {16'd0, k_depth};
                        dw_grp_ntap_acc <= dw_grp_ntap_acc + ({16'd0, ntap_cfg} << COL_W);
                        tile_done_r <= 1'b1;
                        oc_group_done <= 1'b1;
                        state <= S_WAIT_WGT_RELOAD;
                    end
                end else if (oc_group + 1 >= oc_groups_total) begin
                    state <= S_TILE_NEXT;
                end else begin
                    oc_group <= oc_group + 1;
                    if (`WGT_ALIGN_64B != 0 && use_row && cfg_op_type != 8'd1) begin : oc_kd_a64_nm
                        reg [3:0] fsh;
                        fsh = (({1'b0, row_group_sh} + {3'd0, cfg_int16}) < 4'd3)
                            ? 4'd3 : ({1'b0, row_group_sh} + {3'd0, cfg_int16});
                        oc_kd_acc <= oc_kd_acc + (((({16'd0, k_depth} << fsh) + 32'd63) >> 6));
                    end else
                        oc_kd_acc <= oc_kd_acc + {16'd0, k_depth};
                    dw_grp_ntap_acc <= dw_grp_ntap_acc + ({16'd0, ntap_cfg} << COL_W);
                    if (cfg_op_type == 8'd1 && dw_stream) begin
                        dw_ch_idx <= 16'd0;
                        // Stream mode group boundary: oc_group+1 is the next
                        // 16-channel group's base. Request act slice + weight
                        // block reload from the controller.
                        dw_grp_base <= (oc_group + 16'd1) << COL_W;
                        oc_group_done <= 1'b1;
                        state <= S_WAIT_WGT_RELOAD;
                    end else if (cfg_op_type == 8'd1 && !use_row) begin
                        if (({17'd0, cfg_out_c} * 16'd4) > `PARAM_DEPTH_W) begin
                            oc_group_done <= 1'b1;
                            state <= S_WAIT_WGT_RELOAD;
                        end else begin
                            state <= S_OC_SETUP;
                        end
                    end else if (cfg_op_type == 8'd5) begin
                        rsz_ch <= rsz_ch + 1;
                        param_word_idx <= 0;
                        param_read_issued <= 1'b0;
                        state <= S_RESIZE_CH_SETUP;
                    end else begin
                        // Conv2D/FC: request weight reload if per-oc enabled
                        if (cfg_wgt_per_oc != 0) begin
                            row_ks0 <= 16'd0;
                            row_ks_reload <= 1'b0;
                            oc_group_done <= 1'b1;
                            state <= S_WAIT_WGT_RELOAD;
                        end else if (use_row
                                     && (({17'd0, cfg_out_c} * 16'd4) > `PARAM_DEPTH_W)) begin
                            // Params overflow the parameter SRAM. Ask the
                            // controller for this group's block even though
                            // the weights stayed resident.
                            oc_group_done <= 1'b1;
                            state <= S_WAIT_WGT_RELOAD;
                        end else begin
                            // All weights fit in SRAM, go directly
                            state <= S_OC_SETUP;
                        end
                    end
                end
            end

            S_WAIT_WGT_RELOAD: begin
                // Wait for controller to DMA next oc_group's weights
                // (DW stream mode: act slice + weight block for next 16-ch group)
                // (Pool stream mode: act slice only)
                cached_param_vld <= 1'b0;
                if (wgt_reload_done_eff) begin
                    oc_group_done <= 1'b0;
                    if (row_ks_reload) begin
                        row_ks_reload <= 1'b0;
                        wgt_base <= cfg_wgt_base;
                        row_ki <= row_ks0;
                        row_kc0 <= row_ks0;
                        mac_koff_r <= 11'd0;
                        wst_iss_byte <= 32'd0;
                        wst_ik       <= row_ks0;
                        wst_ic       <= 7'd0;
                        wst_rem_ch_r <= row_nch;
                        wst_kend     <= row_ksend;
                        wst_sk <= row_ks0;
                        wst_sc <= 7'd0;
                        wst_f_vld <= 3'd0;
                        wst_f_kend <= 3'd0;
                        wst_on <= 1'b1;
                        // Next K-slice launched by ga_launch_slice_w above
                        state <= S_ROW_FILL;
                    end else if (dw_stream) begin
                        dw_cnt <= 0;
                        dw_wgt_elem_acc <= 32'd0;
                        dw_wgt_wait <= 2'd0;
                        dw_init_phase <= 2'd0;
                        state <= S_DW_WGT_LOAD;
                    end else if (pool_vec_stream) begin
                        pc_rd_pipe  <= 2'b00;
                        cache_issue <= 9'd0;
                        cache_cap   <= 9'd0;
                        state       <= S_POOL_VEC_PARAM;
                    end else if (group_major_active) begin
                        // Weight, params, and tile(0,0) activation are all
                        // resident when the controller acknowledges a
                        // group-major reload.
                        state <= S_TILE_SETUP;
                    end else begin
                        state <= S_OC_SETUP;
                    end
                end
            end

            S_TILE_NEXT: begin
                if (single_tile_active) begin
                    state <= S_DONE;
                end else if (cfg_tile_h == 17'd0) begin
                    state <= S_DONE;
                end else if (tile_x + 1 >= cfg_tile_num_w) begin
                    if (tile_y + 1 >= cfg_tile_num_h) begin
                        state <= S_DONE;  // Final tile — no pulse, done handles it
                    end else begin
                        tile_x <= 0;
                        tile_y <= tile_y + 1;
                        tile_ow_r <= 16'd0;
                        tile_oh_r <= tile_oh_r + cfg_tile_h;
                        rsz_tile_q40_w <= 72'd0;
                        rsz_tile_q40_h <= rsz_tile_q40_h + {8'd0, cfg_rsz_tstep_h};
                        tile_done_r <= 1'b1;  // PULSE: more tiles coming
                        state <= S_TILE_WAIT_DB;
                    end
                end else begin
                    tile_x <= tile_x + 1;
                    tile_ow_r <= tile_ow_r + cfg_tile_w;
                    rsz_tile_q40_w <= rsz_tile_q40_w + {8'd0, cfg_rsz_tstep_w};
                    tile_done_r <= 1'b1;  // PULSE: more tiles coming
                    state <= S_TILE_WAIT_DB;
                end
            end

            // Wait for DB_EN prefetch to complete before starting next tile.
            // On entry, db_prefetch_done might still be deasserting (1 cycle lag
            // from controller). Skip one cycle, then check:
            //   - If db_prefetch_done=1 (no DB_EN or prefetch already done): go
            //   - If db_prefetch_done=0 (prefetch in flight): wait for reassert
            S_TILE_WAIT_DB: begin
                if (tile_wait_delay) begin
                    if (db_prefetch_done_eff) begin
                        tile_wait_delay <= 1'b0;
                        if (cfg_op_type == 8'd4 || cfg_op_type == 8'd7 || cfg_op_type == 8'd8) begin
                            // Add/Mul/Concat: clip tile dims for new tile, then read
                            // Re-latch act_base and out_base here since this path skips S_TILE_SETUP
                            act_base <= cfg_act_base;
                            out_base <= cfg_ofm_base;
                            if (cfg_tile_h != 17'd0) begin
                                out_tile_h <= cur_tile_h_w;
                                out_tile_w <= cur_tile_w_w;
                            end
                            add_elem_cnt <= add_elem_cnt + {25'd0, add_vec_nch};
                            add_rd_phase <= 0;
                            add_pf_phase <= 3'd0;
                            add_pf_ready <= 1'b0;
                            if (ch_step_mode) begin
                                add_vec_nch <= (cfg_in_c > (cfg_int16 ? 16'd32 : 16'd64))
                                             ? (cfg_int16 ? 7'd32 : 7'd64) : cfg_in_c[6:0];
                            end else begin
                                add_vec_nch <= (add_ept_w > (cfg_int16 ? 32'd32 : 32'd64))
                                             ? (cfg_int16 ? 7'd32 : 7'd64) : add_ept_w[6:0];
                            end
                            state <= S_ADD_VEC_READ_A;
                        end else begin
                            state <= S_TILE_SETUP;
                        end
                    end
                end else begin
                    tile_wait_delay <= 1'b1;
                end
            end

            S_DONE: begin
                done_r <= 1'b1;
                state  <= S_IDLE;
            end

            // ══════════════════════════════════════════════════════════════
            // OC-major / stream DW. K-major depthwise uses the 64-lane row
            // (S_ROW_*); this engine is ARRAY_SIZE npu_dw_conv lanes.
            // Flow: WGT_LOAD → PARAM → COMPUTE → (ACT_STREAM → PPU_WAIT)* → OC_NEXT
            // ACT_STREAM issues one tap per cycle. The wide port returns two
            // cycles later and already holds the whole channel group, so the
            // group is stored as one masked beat instead of a per-channel RMW.
            // ══════════════════════════════════════════════════════════════
            S_DW_WGT_LOAD: begin
                // Load kh*kw weights for channel group into wrow_b banks
                case (dw_init_phase)
                2'd0: begin
                    // Phase 0: setup
                    dw_nch_r       <= dw_nch_c;
                    dw_kernel_size <= ntap_cfg[8:0];
                    begin : dw_wgt_addr_setup
                        reg [31:0] wgt_byte_start;
                        wgt_byte_start = cfg_int16 ? (dw_wgt_elem_acc << 1) : dw_wgt_elem_acc;
                        wgt_word_addr <= wgt_base + wgt_byte_start[WGT_ADDR_W+1:2];
                        dw_wgt_bsel_base <= wgt_byte_start[1:0];
                    end
                    dw_init_phase <= 2'd1;
                end
                2'd1: begin
                    // Phase 1: issue first SRAM read
                    wgt_rd_en   <= 1'b1;
                    wgt_rd_addr <= wgt_word_addr;
                    dw_wgt_wait <= 2'd0;
                    dw_init_phase <= 2'd2;
                end
                2'd2: begin
                    // Phase 2+: weight feeding loop (writes to wrow_b via g_row_lanes)
                    if (dw_wgt_wait != 2'd2) begin
                        dw_wgt_wait <= dw_wgt_wait + 2'd1;
                    end else begin
                        dw_cnt <= dw_cnt + 16'd1;

                        if (dw_cnt + 16'd1 >= {7'd0, dw_kernel_size}) begin
                            if (dw_ch_idx + 16'd1 < {11'd0, dw_nch}) begin
                                dw_ch_idx <= dw_ch_idx + 16'd1;
                                dw_wgt_elem_acc <= dw_wgt_elem_acc + {16'd0, ntap_cfg};
                                dw_cnt <= 16'd0;
                                dw_init_phase <= 2'd0;
                                dw_wgt_wait <= 2'd0;
                            end else begin
                                dw_ch_idx <= 16'd0;
                                state <= S_DW_DRAIN;
                            end
                        end else begin
                            // Check if need next SRAM word
                            if (cfg_int16) begin
                                if (({dw_cnt[0], 1'b0} + dw_wgt_bsel_base) >= 2'd2) begin
                                    wgt_word_addr <= wgt_word_addr + 1;
                                    wgt_rd_en    <= 1'b1;
                                    wgt_rd_addr  <= wgt_word_addr + 1'b1;
                                    dw_wgt_wait  <= 2'd0;
                                end
                            end else begin
                                if ((dw_cnt[1:0] + dw_wgt_bsel_base) == 2'd3) begin
                                    wgt_word_addr <= wgt_word_addr + 1;
                                    wgt_rd_en    <= 1'b1;
                                    wgt_rd_addr  <= wgt_word_addr + 1'b1;
                                    dw_wgt_wait  <= 2'd0;
                                end
                            end
                        end
                    end
                end
                default: dw_init_phase <= 2'd0;
                endcase
            end

            S_DW_DRAIN: begin
                dw_cnt <= 16'd0;
                param_word_idx <= 0;
                param_read_issued <= 1'b0;
                cache_issue <= 9'd0;
                cache_cap <= 9'd0;
                pc_rd_pipe <= 2'b00;
                cached_param_vld <= 1'b0;
                state <= S_DW_PARAM;
            end

            S_DW_PARAM: begin
                // 512-bit Port B loads 4 channels (16 words) per cycle.
                if (cache_issue < dw_param_tgt_w) begin
                    param_rd_en   <= 1'b1;
                    param_rd_addr <= cfg_param_base
                                   + ((({17'd0, cfg_out_c} * 16'd4) > `PARAM_DEPTH_W)
                                      ? {PARAM_ADDR_W{1'b0}}
                                      : {dw_ch_base[PARAM_ADDR_W-3:0], 2'b00})
                                   + {{(PARAM_ADDR_W-8){1'b0}}, cache_issue[3:0], 4'b0000};
                    pc_rd_pipe[0] <= 1'b1;
                    pc_rd_idx[0]  <= cache_issue[3:0];
                    cache_issue   <= cache_issue + 9'd1;
                end
                if (pc_rd_pipe[1] && cache_cap < dw_param_tgt_w) begin
                    cache_cap <= cache_cap + 9'd1;
                    if (cache_cap + 9'd1 >= dw_param_tgt_w) begin
                        cache_issue <= 9'd0;
                        cache_cap   <= 9'd0;
                        state       <= S_DW_COMPUTE;
                    end
                end
            end

            S_DW_COMPUTE: begin
                // Initialize pixel loop
                dw_oh <= 16'd0;
                dw_ow <= 16'd0;
                dw_fh <= 5'd0;
                dw_fw <= 5'd0;
                dw_oh_abs_r <= org_h_sub_pt_r[15:0];
                dw_ow_abs_r <= org_w_sub_pl_r[15:0];
                dw_oh_rel_r <= 16'd0;
                dw_ow_rel_r <= 16'd0;
                dw_fh_dil_r <= 16'd0;
                dw_fw_dil_r <= 16'd0;
                dw_tap_idx <= 8'd0;
                dw_wgt_wait <= 2'd0;
                dw_kdone <= 1'b0;
                dw_a0_vld <= 1'b0; dw_a0_pad <= 1'b0;
                dw_a1_vld <= 1'b0; dw_a1_pad <= 1'b0;
                dw_iss_vld <= 1'b0; dw_iss_pad <= 1'b0;
                dw_mid_vld <= 1'b0; dw_mid_pad <= 1'b0;
                dw_ret_vld <= 1'b0; dw_ret_pad <= 1'b0;
                dw_s1_vld  <= 1'b0; dw_s1_clr  <= 1'b0; dw_s1_last  <= 1'b0;
                dw_mac_vld <= 1'b0; dw_mac_clr <= 1'b0; dw_mac_last <= 1'b0;
                state <= S_DW_ACT_STREAM;
            end

            S_DW_ACT_STREAM: begin
                // One kernel tap per cycle once the pipe is full (both in-bounds
                // and pad taps flow uniformly through a0->a1->iss->mid->ret->s1->mac).
                // Stage M0 (dw_ret_vld): dw_fb_val/wgt -> DSP48E1 AREG/BREG (lanes 0..7)
                // Stage M1 (dw_s1_vld):  DSP48E1 MREG product
                // Stage M2 (dw_mac_vld): DSP48E1 PREG accumulate into racc_w[0..7].
                begin : dw_act_stream_blk
                    reg signed [15:0] ih_s, iw_s;
                    reg               is_pad, is_last, is_first, consumed_last;
                    reg [1:0]         bsel;
                    reg signed [DATA_W-1:0] zp, act_ci, val_ci;
                    reg [ARRAY_SIZE-1:0] dw_nz_bmp;
                    integer ci;
                    reg [SRAM_B_W-1:0] sh;
                    reg [ACT_ADDR_W+15:0] elem_off, byte_off;

                    zp = act_pad_val_w;
                    consumed_last = dw_mac_vld && dw_mac_last;
                    ih_s = dw_ih_s_w;
                    iw_s = dw_iw_s_w;
                    is_pad = (ih_s < 0) || (ih_s >= $signed({1'b0, cfg_in_h}))
                          || (iw_s < 0) || (iw_s >= $signed({1'b0, cfg_in_w}));
                    is_last = (dw_fw + 5'd1 >= cfg_kernel_w[4:0])
                           && (dw_fh + 5'd1 >= cfg_kernel_h[4:0]);
                    is_first = (dw_fh == 5'd0) && (dw_fw == 5'd0);

                    // Stage M0 -> M1 -> M2 pipeline tracking (lanes 0..7 share DSP48E1 MACC)
                    dw_s1_vld   <= dw_ret_vld;
                    dw_s1_clr   <= dw_ret_clr;
                    dw_s1_last  <= dw_ret_last;
                    dw_mac_vld  <= dw_s1_vld;
                    dw_mac_clr  <= dw_s1_clr;
                    dw_mac_last <= dw_s1_last;
                    if (dw_s1_vld) begin
                        mac1d_fire  <= 1'b1;
                        mac1d_lanes <= popcnt64({56'd0, dw_nz_bmp_r});
                    end

                    if (dw_ret_vld) begin
                        sh = dw_fb_sh;
                        dw_nz_bmp = {ARRAY_SIZE{1'b0}};
                        for (ci = 0; ci < ARRAY_SIZE; ci = ci + 1) begin
                            if (HAS_INT16 != 0)
                                act_ci = cfg_int16 ? $signed(sh[16*ci +: 16])
                                                   : {{8{sh[8*ci+7]}}, sh[8*ci +: 8]};
                            else
                                act_ci = $signed(sh[8*ci +: 8]);
                            val_ci = dw_ret_pad ? zp : act_ci;
                            dw_nz_bmp[ci] = (ci[4:0] < dw_nch) && (val_ci != 0);
                        end
                        dw_nz_bmp_r <= dw_nz_bmp;
                        dw_tap_idx  <= dw_ret_last ? 8'd0 : (dw_tap_idx + 8'd1);
                    end

                    dw_ret_vld  <= dw_mid_vld;
                    dw_ret_pad  <= dw_mid_pad;
                    dw_ret_bsel <= dw_mid_bsel;
                    dw_ret_last <= dw_mid_last;
                    dw_ret_clr  <= dw_mid_clr;
                    dw_mid_vld  <= dw_iss_vld;
                    dw_mid_pad  <= dw_iss_pad;
                    dw_mid_bsel <= dw_iss_bsel;
                    dw_mid_last <= dw_iss_last;
                    dw_mid_clr  <= dw_iss_clr;
                    if (dw_a1_vld) begin
                        dw_iss_vld  <= 1'b1;
                        dw_iss_pad  <= dw_a1_pad;
                        dw_iss_last <= dw_a1_last;
                        dw_iss_clr  <= dw_a1_clr;
                        if (!dw_a1_pad) begin
                            act_rd_en   <= 1'b1;
                            act_rd_addr <= ifm_a1_waddr_w;
                            dw_iss_bsel <= ifm_a1_bsel_w;
                        end else begin
                            dw_iss_bsel <= 2'd0;
                        end
                    end else begin
                        dw_iss_vld  <= 1'b0;
                        dw_iss_pad  <= 1'b0;
                    end
                    dw_a1_vld  <= dw_a0_vld;
                    dw_a1_pad  <= dw_a0_pad;
                    dw_a1_last <= dw_a0_last;
                    dw_a1_clr  <= dw_a0_clr;
                    dw_a0_vld  <= 1'b0;
                    dw_a0_pad  <= 1'b0;

                    if (consumed_last) begin
                        dw_a0_vld <= 1'b0; dw_a1_vld <= 1'b0;
                        dw_iss_vld <= 1'b0; dw_mid_vld <= 1'b0;
                        dw_ret_vld <= 1'b0; dw_s1_vld <= 1'b0; dw_mac_vld <= 1'b0;
                        state <= S_DW_PPU_WAIT;
                        ppu_wait_cnt <= 0;
                    end else if (!dw_kdone) begin
                        if (!is_pad) begin
                            ifm_a0_r <= dw_r_w;
                            ifm_a0_c <= dw_c_w;
                        end
                        dw_a0_vld  <= 1'b1;
                        dw_a0_pad  <= is_pad;
                        dw_a0_last <= is_last;
                        dw_a0_clr  <= is_first;
                        if (is_last)
                            dw_kdone <= 1'b1;
                        else if (dw_fw + 5'd1 >= cfg_kernel_w[4:0]) begin
                            dw_fw       <= 5'd0;
                            dw_fw_dil_r <= 16'd0;
                            dw_fh       <= dw_fh + 5'd1;
                            dw_fh_dil_r <= dw_fh_dil_r + {8'd0, cfg_dilation_h};
                        end else begin
                            dw_fw       <= dw_fw + 5'd1;
                            dw_fw_dil_r <= dw_fw_dil_r + {8'd0, cfg_dilation_w};
                        end
                    end
                end
            end

            S_DW_PPU_WAIT: begin
                // Feed racc_w[0..7] into 8-lane PPU (wide bus driven by g_ppu_wfeed), then write back.
                // npu_ppu_bank always selects wide lane 0 when ppu_valid_w[0]==1 (no scalar write needed).
                if (ppu_wait_cnt == 0) begin
                    ppu_wait_cnt <= 1;
                end else begin
                    if (ppu_vout_w[0]) begin
                        // act_wr_wide is driven by the shared 0..3B alignment shifter in g_obuf_wb.
                        begin : dw_wide_wb
                            reg [31:0]  elem_off, boff;
                            reg [5:0]   nbytes;
                            elem_off = shared_ofm_base_w + {16'd0, dw_ch_base};
                            boff     = cfg_int16 ? (elem_off << 1) : elem_off;
                            nbytes   = cfg_int16 ? {dw_nch, 1'b0} : {1'b0, dw_nch};
                            act_wr_en   <= 1'b1;
                            act_wr_addr <= out_base + boff[ACT_ADDR_W+1:2];
                            wr_first_byte <= dw_boff_lo2_w;
                            wr_end_byte   <= {1'b0, nbytes} + {5'd0, dw_boff_lo2_w};
                        end
                        dw_kdone   <= 1'b0;
                        dw_a0_vld  <= 1'b0; dw_a1_vld  <= 1'b0;
                        dw_iss_vld <= 1'b0;
                        dw_mid_vld <= 1'b0;
                        dw_ret_vld <= 1'b0;
                        dw_s1_vld  <= 1'b0;
                        dw_mac_vld <= 1'b0;
                        dw_fh <= 5'd0;
                        dw_fw <= 5'd0;
                        dw_fh_dil_r <= 16'd0;
                        dw_fw_dil_r <= 16'd0;
                        dw_tap_idx <= 8'd0;
                        if (dw_ow + 16'd1 >= out_tile_w) begin
                            dw_ow       <= 16'd0;
                            dw_ow_abs_r <= org_w_sub_pl_r[15:0];
                            dw_ow_rel_r <= 16'd0;
                            if (dw_oh + 16'd1 >= out_tile_h)
                                state <= S_OC_NEXT;
                            else begin
                                dw_oh       <= dw_oh + 16'd1;
                                dw_oh_abs_r <= dw_oh_abs_r + {8'd0, cfg_stride_h};
                                dw_oh_rel_r <= dw_oh_rel_r + {8'd0, cfg_stride_h};
                                state <= S_DW_ACT_STREAM;
                            end
                        end else begin
                            dw_ow       <= dw_ow + 16'd1;
                            dw_ow_abs_r <= dw_ow_abs_r + {8'd0, cfg_stride_w};
                            dw_ow_rel_r <= dw_ow_rel_r + {8'd0, cfg_stride_w};
                            state <= S_DW_ACT_STREAM;
                        end
                    end else begin
                        ppu_wait_cnt <= ppu_wait_cnt + 1;
                    end
                end
            end

            // ══════════════════════════════════════════════════════════════
            // POOLING Path (op_type=3)
            // Flow: SETUP → CH_SETUP → [READ → ACC]* → DIV → PPU → PPU_WAIT → WB → PIX_NEXT → CH_NEXT
            // ══════════════════════════════════════════════════════════════
            S_POOL_SETUP: begin : pool_setup_blk
                reg [15:0] p_org_h_c, p_org_w_c;
                // Latch effective pool kernel/stride (global override) and
                // pre-fold -cfg_pad_top / -cfg_pad_left into pool_org_h_sh_r / pool_org_w_sw_r.
                if (global_pool) begin
                    pool_kh <= cfg_in_h[7:0];
                    pool_kw <= cfg_in_w[7:0];
                    pool_sh <= cfg_in_h[7:0];
                    pool_sw <= cfg_in_w[7:0];
                    p_org_h_c = 16'd0 - {8'd0, cfg_pad_top};
                    p_org_w_c = 16'd0 - {8'd0, cfg_pad_left};
                end else begin
                    pool_kh <= {4'd0, pool_cfg_h};
                    pool_kw <= {4'd0, pool_cfg_w};
                    pool_sh <= {4'd0, pool_cfg_sh};
                    pool_sw <= {4'd0, pool_cfg_sw};
                    p_org_h_c = (pool_cfg_sh[0] ? tile_oh_origin             : 16'd0)
                              + (pool_cfg_sh[1] ? {tile_oh_origin[14:0], 1'b0} : 16'd0)
                              + (pool_cfg_sh[2] ? {tile_oh_origin[13:0], 2'b0} : 16'd0)
                              + (pool_cfg_sh[3] ? {tile_oh_origin[12:0], 3'b0} : 16'd0)
                              - {8'd0, cfg_pad_top};
                    p_org_w_c = (pool_cfg_sw[0] ? tile_ow_origin             : 16'd0)
                              + (pool_cfg_sw[1] ? {tile_ow_origin[14:0], 1'b0} : 16'd0)
                              + (pool_cfg_sw[2] ? {tile_ow_origin[13:0], 2'b0} : 16'd0)
                              + (pool_cfg_sw[3] ? {tile_ow_origin[12:0], 3'b0} : 16'd0)
                              - {8'd0, cfg_pad_left};
                end
                pool_org_h_sh_r <= p_org_h_c;
                pool_org_w_sw_r <= p_org_w_c;
                // Set output base (same as S_TILE_SETUP — Pool also goes through S_TILE_SETUP
                // which sets tile_oh/ow_origin and out_tile_h/w, so don't override here)
                // Pool stream: fixed high region (slice at SRAM[0]).
                if (pool_stream) begin
                    out_base      <= `DW_STREAM_OUT_BASE;
                    pool_grp_base <= 16'd0;
                end else begin
                    out_base <= cfg_ofm_base;
                end
                // S2 (CH_ALIGN_4B=1) guarantees 4B-aligned channels; all Pool layers
                // execute on the 512-bit vector engine (AvgPool serializes only the
                // final reciprocal multiply to avoid 64 divider units).
                pool_vec_ch_base <= 0;
                pool_vec_pix_idx <= 0;
                pool_vec_batch_n <=
                    (out_tile_w < {13'd0, pool_vec_pix_cap})
                        ? out_tile_w[2:0] : pool_vec_pix_cap;
                pc_rd_pipe <= 2'b00;
                if (pv_fast_cache_hit_r) begin
                    pool_oh          <= 0;
                    pool_ow          <= 0;
                    pool_oh_abs_r    <= p_org_h_c;
                    pool_pix_abs_w_r <= p_org_w_c;
                    pool_oh_rel_r    <= 16'd0;
                    pool_pix_rel_w_r <= 16'd0;
                    pool_fh       <= 0;
                    pool_fw       <= 0;
                    pool_rd_phase <= 0;
                    pool_count    <= 0;
                    pool_cnt_nz_r <= 1'b0;
                    vec_cap_sub   <= 3'd0;
                    pv_b_cd       <= 3'd0;
                    pv_chgrp_done <= 1'b0;
                    pv_q_wptr     <= 2'd0;
                    pv_q_rptr     <= 2'd0;
                    pv_avg_first_r <= 1'b1;
                    state <= S_POOL_VEC_READ;
                end else begin
                    cached_param_vld <= 1'b0;
                    cache_issue      <= 9'd0;
                    cache_cap        <= 9'd0;
                    state            <= S_POOL_VEC_PARAM;
                end
            end

            // Fill one channel group's PPU parameters into the shared cache (4 ch/cyc).
            S_POOL_VEC_PARAM: begin : pool_vec_param_blk
                if (cache_issue == 9'd0)
                    pv_cap_last_r <= (pv_tgt_w[4:0] <= 5'd1);
                if (cache_issue < pv_tgt_w) begin
                    param_rd_en   <= 1'b1;
                    param_rd_addr <= pv_param_base_w
                                   + {{(PARAM_ADDR_W-8){1'b0}}, cache_issue[3:0], 4'b0000};
                    pc_rd_pipe[0] <= 1'b1;
                    pc_rd_idx[0]  <= cache_issue[3:0];
                    cache_issue   <= cache_issue + 9'd1;
                end
                if (pc_rd_pipe[1] && cache_cap < {4'd0, pv_tgt_r}) begin
                    cache_cap     <= cache_cap + 9'd1;
                    pv_cap_last_r <= (cache_cap[4:0] + 5'd2 == pv_tgt_r);
                    if (pv_cap_last_r) begin
                        cached_param_vld  <= !pool_vec_stream;
                        cached_param_base <= pv_param_base_w;
                        cached_param_nch  <= pv_nch_w;
                        pool_oh          <= 0;
                        pool_ow          <= 0;
                        pool_oh_abs_r    <= pool_org_h_sh_r;
                        pool_pix_abs_w_r <= pool_org_w_sw_r;
                        pool_oh_rel_r    <= 16'd0;
                        pool_pix_rel_w_r <= 16'd0;
                        pool_fh <= 0;
                        pool_fw <= 0;
                        pool_vec_pix_idx  <= 3'd0;
                        pool_vec_batch_n <= (out_tile_w < {13'd0, pool_vec_pix_cap})
                                          ? out_tile_w[2:0] : pool_vec_pix_cap;
                        pool_rd_phase <= 0;
                        pool_count <= 0;
                        pool_cnt_nz_r <= 1'b0;
                        vec_cap_sub <= 3'd0;
                        pv_b_cd <= 3'd0;
                        pv_chgrp_done <= 1'b0;
                        pv_q_wptr <= 2'd0;
                        pv_q_rptr <= 2'd0;
                        pv_avg_first_r <= 1'b1;
                        state <= S_POOL_VEC_READ;
                    end
                end
            end

            // 1-tap/cyc pipelined IFM window streamer + overlapped 2-cycle-delayed
            // vector accumulator & shadow snapshot into shared 16-lane PPU.
            S_POOL_VEC_READ: begin : pool_vec_read_blk
                integer l;
                reg signed [15:0] ih_s, iw_s;
                reg               is_oob;
                reg [31:0]        elem_off, byte_off;
                reg [15:0]        remain;
                if (pv_iss_go_w) begin
                    ih_s   = pool_ih_s_w;
                    iw_s   = pool_iw_s_w;
                    is_oob = (ih_s < 0) || (ih_s >= $signed({1'b0, cfg_in_h}))
                          || (iw_s < 0) || (iw_s >= $signed({1'b0, cfg_in_w}));
                    pv_f_vld[0]  <= 1'b1;
                    pv_f_oob[0]  <= is_oob;
                    pv_f_pix[0]  <= pool_vec_pix_idx;
                    pv_f_pend[0] <= pv_tend_w;
                    pv_f_bend[0] <= pv_bend_w;
                    pv_f_oh[0]   <= pool_oh;
                    pv_f_ow[0]   <= pool_ow;
                    pv_f_bn[0]   <= pool_vec_batch_n;
                    if (!is_oob) begin
                        pv_a0_vld <= 1'b1;
                        ifm_a0_r  <= pool_r_w;
                        ifm_a0_c  <= pool_c_w;
                    end
                    if (!pv_fw_last_w) begin
                        pool_fw <= pool_fw + 8'd1;
                    end else begin
                        pool_fw <= 8'd0;
                        if (!pv_tend_w) begin
                            pool_fh <= pool_fh + 8'd1;
                        end else begin
                            pool_fh <= 8'd0;
                            if (!pv_bend_w) begin
                                pool_vec_pix_idx <= pool_vec_pix_idx + 3'd1;
                                pool_pix_abs_w_r <= pool_pix_abs_w_r + {8'd0, pool_sw};
                                pool_pix_rel_w_r <= pool_pix_rel_w_r + {8'd0, pool_sw};
                            end else begin
                                pool_vec_pix_idx <= 3'd0;
                                pv_b_cd          <= (PPU_N == 8) ? 3'd7 : 3'd3;
                                if (pv_cend_w) begin
                                    pool_ow          <= 16'd0;
                                    pool_oh          <= 16'd0;
                                    pool_pix_abs_w_r <= pool_org_w_sw_r;
                                    pool_oh_abs_r    <= pool_org_h_sh_r;
                                    pool_pix_rel_w_r <= 16'd0;
                                    pool_oh_rel_r    <= 16'd0;
                                    pv_chgrp_done <= 1'b1;
                                    state         <= S_POOL_VEC_WAIT;
                                end else if (pool_ow + pv_pix_step_w >= out_tile_w) begin
                                    pool_ow          <= 16'd0;
                                    pool_pix_abs_w_r <= pool_org_w_sw_r;
                                    pool_pix_rel_w_r <= 16'd0;
                                    pool_oh          <= pool_oh + 16'd1;
                                    pool_oh_abs_r    <= pool_oh_abs_r + {8'd0, pool_sh};
                                    pool_oh_rel_r    <= pool_oh_rel_r + {8'd0, pool_sh};
                                    pool_vec_batch_n <= (out_tile_w < {13'd0, pool_vec_pix_cap})
                                                      ? out_tile_w[2:0] : pool_vec_pix_cap;
                                    if (pool_need_div)
                                        state <= S_POOL_VEC_WAIT;
                                end else begin
                                    pool_ow          <= pool_ow + pv_pix_step_w;
                                    pool_pix_abs_w_r <= pool_pix_abs_w_r + {8'd0, pool_sw};
                                    pool_pix_rel_w_r <= pool_pix_rel_w_r + {8'd0, pool_sw};
                                    remain            = out_tile_w - (pool_ow + pv_pix_step_w);
                                    pool_vec_batch_n <= (remain < {13'd0, pool_vec_pix_cap})
                                                      ? remain[2:0] : pool_vec_pix_cap;
                                    if (pool_need_div)
                                        state <= S_POOL_VEC_WAIT;
                                end
                            end
                        end
                    end
                end
                if (pv_f_vld[4]) begin
                    if (!pv_f_bend[4]) begin
                        pool_count    <= pv_f_pend[4] ? 16'd0 : pv_next_cnt_w;
                        pool_cnt_nz_r <= pv_f_pend[4] ? 1'b0  : (pool_cnt_nz_r || !pv_f_oob[4]);
                    end else if (pv_smp_div_w) begin
                        pool_count        <= pv_next_cnt_w;
                        pool_cnt_nz_r     <= 1'b1;
                        pv_div_oh         <= pv_f_oh[4];
                        pv_div_ow         <= pv_f_ow[4];
                        pool_vec_div_lane <= 7'd0;
                        state             <= S_POOL_VEC_DIV;
                    end else begin
                        pool_count    <= 16'd0;
                        pool_cnt_nz_r <= 1'b0;
                        if (pool_mode) begin
                            pv_div_oh <= pv_f_oh[4];
                            pv_div_ow <= pv_f_ow[4];
                        end
                    end
                end
            end

            // 5-stage pipelined reciprocal multiply streams 1 lane/cycle from
            // DSP48E2 PREGs (racc_w) into pv_acc[0..N-1], then snaps pv_acc -> racc_sh.
            S_POOL_VEC_DIV: begin : pool_vec_div_blk
                if (!pd_iss_done && !pv_avg_s1_vld && !pv_avg_s2_vld) begin
                    pd_s0_vld  <= 1'b1;
                    pd_s0_lane <= pool_vec_div_lane[5:0];
                    pd_s0_last <= pv_div_last_w;
                    pd_s0_src  <= pool_div_src_w;
                    if (pv_div_last_w)
                        pd_iss_done <= 1'b1;
                    else
                        pool_vec_div_lane <= pool_vec_div_lane + 7'd1;
                end else begin
                    pd_s0_vld <= 1'b0;
                end
                if (pd_s4_vld && pd_s4_last)
                    pd_wb_done <= 1'b1;
                if (pd_wb_done && !bg_push_on) begin
                    pd_wb_done    <= 1'b0;
                    pd_iss_done   <= 1'b0;
                    pool_count    <= 16'd0;
                    pool_cnt_nz_r <= 1'b0;
                    if (PPU_N == 8)
                        pv_b_cd <= 3'd1;
                    state         <= pv_chgrp_done ? S_POOL_VEC_WAIT : S_POOL_VEC_READ;
                end
            end

            // End-of-channel-group (or pre-AvgPool-div) pipeline drain state.
            S_POOL_VEC_WAIT: begin : pool_vec_wait_blk
                if (pv_f_vld[4]) begin
                    if (!pv_f_bend[4]) begin
                        pool_count    <= pv_f_pend[4] ? 16'd0 : pv_next_cnt_w;
                        pool_cnt_nz_r <= pv_f_pend[4] ? 1'b0  : (pool_cnt_nz_r || !pv_f_oob[4]);
                    end else if (pv_smp_div_w) begin
                        pool_count        <= pv_next_cnt_w;
                        pool_cnt_nz_r     <= 1'b1;
                        pv_div_oh         <= pv_f_oh[4];
                        pv_div_ow         <= pv_f_ow[4];
                        pool_vec_div_lane <= 7'd0;
                        state             <= S_POOL_VEC_DIV;
                    end else begin
                        pool_count    <= 16'd0;
                        pool_cnt_nz_r <= 1'b0;
                        if (pool_mode) begin
                            pv_div_oh <= pv_f_oh[4];
                            pv_div_ow <= pv_f_ow[4];
                        end else if (!pv_chgrp_done) begin
                            state <= S_POOL_VEC_READ;
                        end
                    end
                end else if (pv_avg_s3_sum_snap && !pv_chgrp_done) begin
                    state <= S_POOL_VEC_READ;
                end else if (pv_chgrp_done && (pv_f_vld[3:0] == 4'd0)
                             && !pv_avg_s1_vld && !pv_avg_s2_vld && !pv_avg_s3_sum_snap
                             && !bg_push_on && (pv_q_cnt == 3'd0)) begin
                    pv_chgrp_done <= 1'b0;
                    if (pool_vec_ch_base + (cfg_int16 ? 16'd32 : 16'd64) >= cfg_out_c) begin
                        state <= S_TILE_NEXT;
                    end else if (pool_vec_stream) begin
                        pool_vec_ch_base <= pool_vec_ch_base + (cfg_int16 ? 16'd32 : 16'd64);
                        pool_grp_base    <= pool_vec_ch_base + (cfg_int16 ? 16'd32 : 16'd64);
                        oc_group_done    <= 1'b1;
                        state            <= S_WAIT_WGT_RELOAD;
                    end else begin
                        pool_vec_ch_base <= pool_vec_ch_base + (cfg_int16 ? 16'd32 : 16'd64);
                        cached_param_vld <= 1'b0;
                        pc_rd_pipe       <= 2'b00;
                        cache_issue      <= 9'd0;
                        cache_cap        <= 9'd0;
                        state            <= S_POOL_VEC_PARAM;
                    end
                end
            end

            // ══════════════════════════════════════════════════════════════
            // Eltwise Add Path (op_type=4)
            // Flow: SETUP → PARAM → [READ_A → READ_B → COMPUTE → PPU → PPU_WAIT → WB → NEXT]*
            // ══════════════════════════════════════════════════════════════
            S_ADD_SETUP: begin
                // Concat scatters its INPUT elements (in_c per pixel) into a
                // wider output buffer — the loop must cover in_c, not out_c.
                // Add is element-wise 1:1 and legitimately uses out_c.
                add_total_elems <= cfg_tile_vol_00;
                add_elem_cnt <= 32'd0;
                add_tile_elem_cnt <= 32'd0;
                concat_pixel_cnt <= 0;
                concat_pix_off_acc <= 32'd0;
                concat_ch_cnt <= 0;
                add_param_idx <= 0;
                add_param_phase <= 0;
                add_vec_nch <= 7'd1;
                add_pf_phase <= 3'd0;
                add_pf_ready <= 1'b0;
                tile_x <= single_tile_active ? tile_x : 16'd0;
                tile_y <= single_tile_active ? tile_y : 16'd0;
                tile_ow_r <= single_tile_active ? tile_ow_r : 16'd0;
                tile_oh_r <= single_tile_active ? tile_oh_r : 16'd0;
                out_tile_h <= cur_tile_h_w;
                out_tile_w <= cur_tile_w_w;
                state <= S_ADD_PARAM;
            end

            S_ADD_PARAM: begin : add_param_blk
                reg [6:0]  vmax_p;
                reg [31:0] bnd_p;
                // Read 1 word (Concat), 2 words (Add), or 4 words (Mul) from Param SRAM
                if (add_param_phase == 0) begin
                    param_rd_en   <= 1'b1;
                    param_rd_addr <= cfg_param_base + {{(PARAM_ADDR_W-2){1'b0}}, add_param_idx};
                    add_param_phase <= 1;
                end else if (add_param_phase == 1) begin
                    // Wait SRAM latency
                    add_param_phase <= 2;
                end else begin
                    // Capture
                    vmax_p = cfg_int16 ? 7'd32 : 7'd64;
                    bnd_p  = (cfg_tile_h == 17'd0 && !single_tile_active)
                           ? add_total_elems : add_ept_w;
                    if (add_param_idx == 2'd0) begin
                        if (is_mul) begin
                            mul_zp_a    <= $signed(param_rd_data[15:0]);
                            mul_bcast_c <= param_rd_data[16];
                            add_param_idx   <= 2'd1;
                            add_param_phase <= 2'd0;
                        end else begin
                            add_M_A <= param_rd_data[14:0];
                            add_S_A <= param_rd_data[21:16];
                            if (is_concat) begin
                                // Concat: only 1 param word needed
                                add_rd_phase <= 0;
                                add_pf_phase <= 3'd0;
                                add_pf_ready <= 1'b0;
                                if (add_total_elems == 32'd0) begin
                                    state <= S_DONE;
                                end else begin
                                    add_vec_nch <= (cfg_in_c > {9'd0, vmax_p}) ? vmax_p : cfg_in_c[6:0];
                                    state       <= S_ADD_VEC_READ_A;
                                end
                            end else begin
                                add_param_idx <= 2'd1;
                                add_param_phase <= 2'd0;
                            end
                        end
                    end else if (is_mul && add_param_idx == 2'd1) begin
                        mul_zp_b        <= $signed(param_rd_data[15:0]);
                        add_param_idx   <= 2'd2;
                        add_param_phase <= 2'd0;
                    end else if (is_mul && add_param_idx == 2'd2) begin
                        ppu_mult_m      <= param_rd_data[14:0];
                        ppu_shift_s     <= param_rd_data[21:16];
                        ppu_bias        <= {ACC_W{1'b0}};
                        add_param_idx   <= 2'd3;
                        add_param_phase <= 2'd0;
                    end else begin
                        if (is_mul) begin
                            ppu_zero_point <= $signed(param_rd_data[ZP_W-1:0]);
                        end else begin
                            add_M_B <= param_rd_data[14:0];
                            add_S_B <= param_rd_data[21:16];
                        end
                        add_rd_phase <= 0;
                        add_pf_phase <= 3'd0;
                        add_pf_ready <= 1'b0;
                        if (bnd_p == 32'd0) begin
                            state <= S_DONE;
                        end else if (ch_step_mode) begin
                            add_vec_nch <= (cfg_in_c > {9'd0, vmax_p}) ? vmax_p : cfg_in_c[6:0];
                            state       <= S_ADD_VEC_READ_A;
                        end else begin
                            add_vec_nch <= (bnd_p > {25'd0, vmax_p}) ? vmax_p : bnd_p[6:0];
                            state       <= S_ADD_VEC_READ_A;
                        end
                    end
                end
            end

            // Wide Add / Mul / Concat vector path (16-lane PPU + overlapped next-chunk SRAM prefetch).
            S_ADD_VEC_READ_A: begin : add_vec_read_a_blk
                reg [31:0] byte_off, bcast_boff;
                byte_off   = cfg_int16 ? (add_tile_elem_cnt << 1)
                                       : add_tile_elem_cnt;
                bcast_boff = cfg_int16 ? {15'd0, concat_ch_cnt, 1'b0}
                                       : {16'd0, concat_ch_cnt};
                if (ch_step_mode) begin
                    if (add_rd_phase == 3'd0) begin
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= act_base + byte_off[ACT_ADDR_W+1:2];
                        if (is_mul_bcast) begin
                            wgt_rd_en   <= 1'b1;
                            wgt_rd_addr <= wgt_base + bcast_boff[WGT_ADDR_W+1:2];
                        end
                        add_rd_phase <= 3'd1;
                    end else if (add_rd_phase == 3'd1) begin
                        add_rd_phase <= 3'd2;
                    end else if (add_rd_phase == 3'd2) begin
                        add_rd_phase <= 3'd3;
                    end else begin
                        // add_vec_a/b captured by dedicated standalone block above
                        add_rd_phase <= 3'd0;
                        vec_ppu_sub  <= 3'd0;
                        vec_cap_sub  <= 3'd0;
                        add_pf_phase <= 3'd0;
                        add_pf_ready <= 1'b0;
                        state        <= S_ADD_VEC_COMPUTE;
                    end
                end else begin
                    // Pipelined 2-beat read (RD_PIPE=1): iss A cyc 0, iss B cyc 1, wait cyc 2, cap A cyc 3, cap B cyc 4.
                    if (add_rd_phase == 3'd0) begin
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= act_base + byte_off[ACT_ADDR_W+1:2];
                        add_rd_phase <= 3'd1;
                    end else if (add_rd_phase == 3'd1) begin
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= act_base + cfg_out_base + byte_off[ACT_ADDR_W+1:2];
                        add_rd_phase <= 3'd2;
                    end else if (add_rd_phase == 3'd2) begin
                        add_rd_phase <= 3'd3;
                    end else if (add_rd_phase == 3'd3) begin
                        add_rd_phase <= 3'd4;
                    end else begin
                        add_rd_phase <= 3'd0;
                        vec_ppu_sub  <= 3'd0;
                        vec_cap_sub  <= 3'd0;
                        add_pf_phase <= 3'd0;
                        add_pf_ready <= 1'b0;
                        state        <= S_ADD_VEC_COMPUTE;
                    end
                end
            end

            S_ADD_VEC_COMPUTE: begin : add_vec_compute_blk
                integer l;
                reg [31:0]             ept_c, nx_el_c, nx_tl_c, nx_boff_c, nx_bcast_c, bnd_c, cur_c, rem_el_c;
                reg [15:0]             nx_ch_pf, rem_ch_pf;
                reg [6:0]              vmax_c, nch_pf_c;
                reg                    has_nx_c;
                // Pre-register next-chunk prefetch condition & SRAM addresses on Cycle 0
                // (or during is_mul Stage 1) so the final beat launches act_rd_addr /
                // wgt_rd_addr purely FF->FF.
                if ((!is_mul && !av_iss_done && (vec_ppu_sub == 3'd0) && !av_iss_ph_b)
                    || (is_mul && av_s1_vld)) begin
                    vmax_c  = cfg_int16 ? 7'd32 : 7'd64;
                    ept_c   = add_ept_w;
                    nx_el_c = add_elem_cnt + {25'd0, add_vec_nch};
                    nx_tl_c = add_tile_elem_cnt + {25'd0, add_vec_nch};
                    bnd_c   = ((cfg_tile_h == 17'd0 && !single_tile_active) || ept_c == 32'd0)
                            ? add_total_elems : ept_c;
                    cur_c   = ((cfg_tile_h == 17'd0 && !single_tile_active) || ept_c == 32'd0)
                            ? nx_el_c : nx_tl_c;
                    has_nx_c = (cur_c < bnd_c);
                    nx_boff_c  = cfg_int16 ? (nx_tl_c << 1) : nx_tl_c;
                    nx_ch_pf   = (concat_ch_cnt + {9'd0, add_vec_nch} >= cfg_in_c)
                               ? 16'd0 : (concat_ch_cnt + {9'd0, add_vec_nch});
                    nx_bcast_c = cfg_int16 ? {15'd0, nx_ch_pf, 1'b0} : {16'd0, nx_ch_pf};
                    rem_ch_pf  = cfg_in_c - nx_ch_pf;
                    rem_el_c   = bnd_c - cur_c;
                    nch_pf_c   = ch_step_mode
                               ? ((rem_ch_pf > {9'd0, vmax_c}) ? vmax_c : rem_ch_pf[6:0])
                               : ((rem_el_c  > {25'd0, vmax_c}) ? vmax_c : rem_el_c[6:0]);
                    av_pf_has_nx_r   <= has_nx_c;
                    av_pf_act_addr_r <= act_base + nx_boff_c[ACT_ADDR_W+1:2];
                    av_pf_wgt_addr_r <= wgt_base + nx_bcast_c[WGT_ADDR_W+1:2];
                    add_pf_nch       <= nch_pf_c;
                    av_pf_nb_m1_r    <= av_beats_m1(nch_pf_c);
                end
                if (ppu_vout_w[0])
                    vec_cap_sub <= vec_cap_sub + 3'd1;

                if (!is_mul) begin
                    // Direct 16-lane u_ppu_bank feed (g_ppu_wfeed reads vec_ppu_sub/av_iss_ph_b):
                    //   Eltwise Add: 2 cycles per PPU_N-lane sub-beat (Phase A -> Phase B)
                    //   Concat:      1 cycle  per PPU_N-lane sub-beat (Phase A only)
                    if (!av_iss_done) begin
                        if (!is_concat && !av_iss_ph_b) begin
                            av_iss_ph_b <= 1'b1;
                        end else begin
                            av_iss_ph_b <= 1'b0;
                            if (vec_ppu_sub >= av_nbeats_m1_r) begin
                                if (is_concat && (av_nbeats_m1_r == 3'd0)) begin
                                    // 1-beat Concat: wait 1 cycle for Cycle-0 av_pf_* latch
                                    av_iss_done <= 1'b1;
                                    vec_ppu_sub <= 3'd0;
                                end else begin
                                    vec_ppu_sub <= 3'd0;
                                    if (av_pf_has_nx_r) begin
                                        act_rd_en    <= 1'b1;
                                        act_rd_addr  <= av_pf_act_addr_r;
                                        add_pf_phase <= 3'd1;
                                        add_pf_ready <= 1'b0;
                                    end else begin
                                        add_pf_phase <= 3'd0;
                                        add_pf_ready <= 1'b0;
                                    end
                                    state <= S_ADD_VEC_WAIT;
                                end
                            end else begin
                                vec_ppu_sub <= vec_ppu_sub + 3'd1;
                            end
                        end
                    end else begin
                        av_iss_done <= 1'b0;
                        vec_ppu_sub <= 3'd0;
                        if (av_pf_has_nx_r) begin
                            act_rd_en    <= 1'b1;
                            act_rd_addr  <= av_pf_act_addr_r;
                            add_pf_phase <= 3'd1;
                            add_pf_ready <= 1'b0;
                        end else begin
                            add_pf_phase <= 3'd0;
                            add_pf_ready <= 1'b0;
                        end
                        state <= S_ADD_VEC_WAIT;
                    end
                end else begin
                    // OP_MUL: 4-lane time-shared 17x17 signed multiply via u_vec_alu
                    if (!av_iss_done) begin
                        for (l = 0; l < VEC_N; l = l + 1) begin
                            add_op_a_r[l] <= add_def_a_w[l];
                            add_op_b_r[l] <= add_def_b_w[l];
                        end
                        av_s1_vld   <= 1'b1;
                        av_s1_sub   <= vec_ppu_sub;
                        av_s1_slot  <= av_iss_slot;
                        av_s1_blast <= (av_iss_slot == VEC_SLOT_MAX);
                        if (av_iss_slot == VEC_SLOT_MAX) begin
                            av_iss_slot <= 2'd0;
                            if (vec_ppu_sub >= av_nbeats_m1_r) begin
                                av_iss_done <= 1'b1;
                                vec_ppu_sub <= 3'd0;
                            end else begin
                                vec_ppu_sub <= vec_ppu_sub + 3'd1;
                            end
                        end else begin
                            av_iss_slot <= av_iss_slot + 2'd1;
                        end
                    end else begin
                        av_s1_vld   <= 1'b0;
                        av_s1_blast <= 1'b0;
                    end
                    av_s2_vld   <= av_s1_vld;
                    av_s2_sub   <= av_s1_sub;
                    av_s2_slot  <= av_s1_slot;
                    av_s2_blast <= av_s1_blast;
                    av_s3_vld   <= av_s2_vld && av_s2_blast;
                    av_s3_sub   <= av_s2_sub;
                    if (av_s3_vld && (av_s3_sub >= av_nbeats_m1_r)) begin
                        av_iss_done <= 1'b0;
                        av_iss_slot <= 2'd0;
                        av_s1_vld   <= 1'b0;
                        av_s1_blast <= 1'b0;
                        av_s1_slot  <= 2'd0;
                        av_s2_vld   <= 1'b0;
                        av_s2_blast <= 1'b0;
                        av_s2_slot  <= 2'd0;
                        av_s3_vld   <= 1'b0;
                        vec_ppu_sub <= 3'd0;
                        if (av_pf_has_nx_r) begin
                            act_rd_en    <= 1'b1;
                            act_rd_addr  <= av_pf_act_addr_r;
                            if (is_mul_bcast) begin
                                wgt_rd_en   <= 1'b1;
                                wgt_rd_addr <= av_pf_wgt_addr_r;
                            end
                            add_pf_phase <= 3'd1;
                            add_pf_ready <= 1'b0;
                        end else begin
                            add_pf_phase <= 3'd0;
                            add_pf_ready <= 1'b0;
                        end
                        state <= S_ADD_VEC_WAIT;
                    end
                end
            end

            S_ADD_VEC_WAIT: begin : add_vec_wait_blk
                reg [31:0] nx_tl_w, nx_boff_w;
                // Advance overlapped next-chunk SRAM prefetch alongside PPU drain (RD_PIPE=1)
                if (add_pf_phase == 3'd1) begin
                    if (!ch_step_mode) begin
                        nx_tl_w   = add_tile_elem_cnt + {25'd0, add_vec_nch};
                        nx_boff_w = cfg_int16 ? (nx_tl_w << 1) : nx_tl_w;
                        act_rd_en   <= 1'b1;
                        act_rd_addr <= act_base + cfg_out_base + nx_boff_w[ACT_ADDR_W+1:2];
                    end
                    add_pf_phase <= 3'd2;
                end else if (add_pf_phase == 3'd2) begin
                    add_pf_phase <= 3'd3;
                end else if (add_pf_phase == 3'd3) begin
                    // add_vec_a/b captured by standalone block above
                    if (ch_step_mode) begin
                        add_pf_phase <= 3'd0;
                        add_pf_ready <= 1'b1;
                    end else begin
                        add_pf_phase <= 3'd4;
                    end
                end else if (add_pf_phase == 3'd4) begin
                    add_pf_phase <= 3'd0;
                    add_pf_ready <= 1'b1;
                end
                // obuf capture is driven by g_obuf_wb.
                if (ppu_vout_w[0]) begin
                    if (vec_cap_sub >= av_nbeats_m1_r) begin
                        vec_cap_sub <= 3'd0;
                        state <= S_ADD_VEC_WB;
                    end else begin
                        vec_cap_sub <= vec_cap_sub + 3'd1;
                    end
                end
            end

            S_ADD_VEC_WB: begin : add_vec_wb_blk
                reg [31:0]  byte_off;
                reg [7:0]   wb_nbytes;
                if (is_concat) begin
                    byte_off = concat_wb_boff_w;
                end else begin
                    byte_off = cfg_int16 ? (add_tile_elem_cnt << 1)
                                         : add_tile_elem_cnt;
                end
                wb_nbytes = cfg_int16 ? {add_vec_nch, 1'b0} : {1'b0, add_vec_nch};
                // act_wr_wide <= obuf[511:0] is driven by g_obuf_wb (already packed bytes).
                act_wr_en   <= 1'b1;
                act_wr_addr <= (ch_step_mode ? out_base : (out_base - cfg_out_base))
                             + byte_off[ACT_ADDR_W+1:2];
                wr_end_byte <= (wb_nbytes >= 8'd64) ? 7'd64 : wb_nbytes[6:0];
                if (add_pf_ready) begin
                    // Zero-bubble steady-state loop: next chunk is already in add_vec_a/b!
                    add_pf_ready      <= 1'b0;
                    add_elem_cnt      <= add_elem_cnt + {25'd0, add_vec_nch};
                    add_tile_elem_cnt <= add_tile_elem_cnt + {25'd0, add_vec_nch};
                    add_vec_nch       <= add_pf_nch;
                    av_nbeats_m1_r    <= av_pf_nb_m1_r;
                    if (ch_step_mode) begin
                        if (concat_nx_ch_r >= cfg_in_c) begin
                            concat_ch_cnt      <= 16'd0;
                            concat_pixel_cnt   <= concat_pixel_cnt + 16'd1;
                            concat_pix_off_acc <= concat_pix_off_acc + {16'd0, concat_total_c};
                        end else begin
                            concat_ch_cnt <= concat_nx_ch_r;
                        end
                    end
                    vec_ppu_sub <= 3'd0;
                    vec_cap_sub <= 3'd0;
                    state       <= S_ADD_VEC_COMPUTE;
                end else begin
                    state <= S_ADD_NEXT;
                end
            end

            S_ADD_NEXT: begin : add_next_blk
                reg [31:0] elems_per_tile, rem_el_n;
                reg [15:0] nx_ch_n, rem_ch_n;
                reg [6:0]  vmax_n;
                act_wr_en <= 1'b0;  // Clear write enable
                ppu_in_valid <= 1'b0;  // Clear PPU input valid
                vmax_n = cfg_int16 ? 7'd32 : 7'd64;
                // Use padded tile size for SRAM layout (DMA skips padding via src_row_len)
                // Concat iterates input elements (in_c per pixel), not out_c.
                elems_per_tile = add_ept_w;
                if ((cfg_tile_h == 17'd0 && !single_tile_active)
                    || elems_per_tile == 0) begin
                    // Non-tiled
                    if (add_nx_el_r >= add_total_elems) begin
                        state <= S_DONE;
                    end else begin
                        add_elem_cnt      <= add_nx_el_r;
                        add_tile_elem_cnt <= add_nx_tl_r;
                        nx_ch_n           = concat_nx_ch_r;
                        if (ch_step_mode) begin
                            if (nx_ch_n >= cfg_in_c) begin
                                concat_ch_cnt      <= 16'd0;
                                concat_pixel_cnt   <= concat_pixel_cnt + 16'd1;
                                concat_pix_off_acc <= concat_pix_off_acc + {16'd0, concat_total_c};
                                nx_ch_n            = 16'd0;
                            end else begin
                                concat_ch_cnt <= nx_ch_n;
                            end
                            rem_ch_n    = cfg_in_c - nx_ch_n;
                            add_vec_nch <= (rem_ch_n > {9'd0, vmax_n}) ? vmax_n : rem_ch_n[6:0];
                        end else begin
                            rem_el_n    = add_total_elems - add_nx_el_r;
                            add_vec_nch <= (rem_el_n > {25'd0, vmax_n}) ? vmax_n : rem_el_n[6:0];
                        end
                        add_rd_phase <= 0;
                        add_pf_phase <= 3'd0;
                        add_pf_ready <= 1'b0;
                        state        <= S_ADD_VEC_READ_A;
                    end
                end else if (add_nx_tl_r >= elems_per_tile) begin
                    // Current tile done — use tile-local counter for boundary check
                    if (single_tile_active) begin
                        state <= S_DONE;
                    end else if (tile_x + 1 >= cfg_tile_num_w) begin
                        if (tile_y + 1 >= cfg_tile_num_h) begin
                            state <= S_DONE;  // Final tile
                        end else begin
                            tile_x <= 0;
                            tile_y <= tile_y + 1;
                            tile_ow_r <= 16'd0;
                            tile_oh_r <= tile_oh_r + cfg_tile_h;
                            tile_done_r <= 1'b1;
                            add_tile_elem_cnt <= 32'd0;
                            concat_pixel_cnt <= 0;
                            concat_pix_off_acc <= 32'd0;
                            concat_ch_cnt <= 0;
                            state <= S_TILE_WAIT_DB;
                        end
                    end else begin
                        tile_x <= tile_x + 1;
                        tile_ow_r <= tile_ow_r + cfg_tile_w;
                        tile_done_r <= 1'b1;
                        add_tile_elem_cnt <= 32'd0;
                        concat_pixel_cnt <= 0;
                        concat_pix_off_acc <= 32'd0;
                        concat_ch_cnt <= 0;
                        state <= S_TILE_WAIT_DB;
                    end
                end else begin
                    // Same tile, next chunk
                    add_elem_cnt      <= add_nx_el_r;
                    add_tile_elem_cnt <= add_nx_tl_r;
                    nx_ch_n           = concat_nx_ch_r;
                    if (ch_step_mode) begin
                        if (nx_ch_n >= cfg_in_c) begin
                            concat_ch_cnt      <= 16'd0;
                            concat_pixel_cnt   <= concat_pixel_cnt + 16'd1;
                            concat_pix_off_acc <= concat_pix_off_acc + {16'd0, concat_total_c};
                            nx_ch_n            = 16'd0;
                        end else begin
                            concat_ch_cnt <= nx_ch_n;
                        end
                        rem_ch_n    = cfg_in_c - nx_ch_n;
                        add_vec_nch <= (rem_ch_n > {9'd0, vmax_n}) ? vmax_n : rem_ch_n[6:0];
                    end else begin
                        rem_el_n    = elems_per_tile - add_nx_tl_r;
                        add_vec_nch <= (rem_el_n > {25'd0, vmax_n}) ? vmax_n : rem_el_n[6:0];
                    end
                    add_rd_phase <= 0;
                    add_pf_phase <= 3'd0;
                    add_pf_ready <= 1'b0;
                    state        <= S_ADD_VEC_READ_A;
                end
            end

            // ══════════════════════════════════════════════════════════════
            // Resize Path (op_type=5)
            // Flow: TILE_SETUP → SETUP → CH_SETUP → COORD → READ0[/1/2/3] → INTERP → PPU → WB
            // (Reciprocals & step factors are precomputed offline in CSRs; 0 dividers!)
            // ══════════════════════════════════════════════════════════════
            S_RESIZE_SETUP: begin
                rsz_ch <= 0;
                rsz_oh <= 0;
                rsz_ow <= 0;
                param_word_idx <= 0;
                param_read_issued <= 1'b0;
                rsz_rd_phase <= 0;
                rsz_pf_phase <= 3'd0;
                rsz_pf_ready <= 1'b0;
                if (rsz_vec_ok && out_tile_h != 16'd0 && out_tile_w != 16'd0) begin
                    rsz_vec_nch      <= (cfg_out_c > (cfg_int16 ? 16'd32 : 16'd64))
                                      ? (cfg_int16 ? 7'd32 : 7'd64) : cfg_out_c[6:0];
                    cached_param_vld <= 1'b0;
                    pc_rd_pipe       <= 2'b00;
                    cache_issue      <= 9'd0;
                    cache_cap        <= 9'd0;
                    state            <= S_RSZ_VEC_PARAM;
                end else begin
                    state <= S_RESIZE_CH_SETUP;
                end
            end

            // Wide Nearest-Resize channel-group vector path (512-bit read + 16-lane PPU + 512-bit write)
            S_RSZ_VEC_PARAM: begin
                if (cache_issue < rv_tgt_w) begin
                    param_rd_en   <= 1'b1;
                    param_rd_addr <= cfg_param_base
                                   + {rsz_ch[PARAM_ADDR_W-3:0], 2'b00}
                                   + {{(PARAM_ADDR_W-8){1'b0}}, cache_issue[3:0], 4'b0000};
                    pc_rd_pipe[0] <= 1'b1;
                    pc_rd_idx[0]  <= cache_issue[3:0];
                    cache_issue   <= cache_issue + 9'd1;
                end
                if (pc_rd_pipe[1] && cache_cap < rv_tgt_w) begin
                    cache_cap <= cache_cap + 9'd1;
                    if (cache_cap + 9'd1 >= rv_tgt_w) begin
                        rsz_oh        <= 16'd0;
                        rsz_ow        <= 16'd0;
                        rsz_pf_ow     <= 16'd0;
                        rsz_pf_wrap_r <= (out_tile_w <= 16'd1);
                        rsz_cur_q40_h <= rsz_tile_q40_h;
                        rsz_cur_q40_w <= rsz_tile_q40_w;
                        rsz_rd_phase  <= 2'd0;
                        rsz_pf_phase  <= 3'd0;
                        rsz_pf_ready  <= 1'b0;
                        state         <= S_RSZ_VEC_READ;
                    end
                end
            end

            S_RSZ_VEC_READ: begin : rsz_vec_read_blk
                reg [31:0] elem_off, byte_off;
                if (rsz_rd_phase == 3'd0) begin
                    ifm_a0_r     <= rsz_r_w;
                    ifm_a0_c     <= rsz_c_w;
                    rsz_rd_phase <= 3'd1;
                end else if (rsz_rd_phase == 3'd1) begin
                    // Pre-advance rsz_cur_q40_h/w to pixel 1 so S_RSZ_VEC_PPU reads
                    // registered rsz_cur_q40_h/w directly (eliminates 28-level Q40 add->sub).
                    if (rsz_pf_wrap_r) begin
                        rsz_pf_ow     <= 16'd0;
                        rsz_pf_wrap_r <= (out_tile_w <= 16'd1);
                        rsz_cur_q40_w <= rsz_tile_q40_w;
                        rsz_cur_q40_h <= rsz_cur_q40_h + {8'd0, cfg_rsz_scale_h};
                    end else begin
                        rsz_pf_ow     <= rsz_pf_ow + 16'd1;
                        rsz_pf_wrap_r <= (rsz_pf_ow + 16'd2 >= out_tile_w);
                        rsz_cur_q40_w <= rsz_cur_q40_w + {8'd0, cfg_rsz_scale_w};
                    end
                    rsz_rd_phase <= 3'd2;
                end else if (rsz_rd_phase == 3'd2) begin
                    act_rd_en    <= 1'b1;
                    act_rd_addr  <= ifm_a1_waddr_w;
                    rsz_rd_phase <= 3'd3;
                end else if (rsz_rd_phase == 3'd3) begin
                    rsz_rd_phase <= 3'd4;
                end else if (rsz_rd_phase == 3'd4) begin
                    rsz_rd_phase <= 3'd5;
                end else begin
                    // add_vec_a captured by standalone block above
                    rsz_rd_phase <= 3'd0;
                    vec_ppu_sub  <= 3'd0;
                    vec_cap_sub  <= 3'd0;
                    rsz_pf_phase <= 3'd0;
                    rsz_pf_ready <= 1'b0;
                    state        <= S_RSZ_VEC_PPU;
                end
            end

            S_RSZ_VEC_PPU: begin : rsz_vec_ppu_blk
                reg [9:0]              rv_nb10;
                reg [3:0]              rv_nbeats;
                reg                    has_nx_r;
                rv_nb10   = (PPU_N == 8) ? (({3'd0, rsz_vec_nch} + 10'd7) >> 3)
                                         : (({3'd0, rsz_vec_nch} + 10'd15) >> 4);
                rv_nbeats = (rv_nb10 == 10'd0) ? 4'd1 : rv_nb10[3:0];
                // Wide PPU feed driven by g_ppu_wfeed; obuf capture driven by g_obuf_wb.
                if (ppu_vout_w[0])
                    vec_cap_sub <= vec_cap_sub + 3'd1;
                if ({1'b0, vec_ppu_sub} + 4'd1 >= rv_nbeats) begin
                    vec_ppu_sub <= 3'd0;
                    has_nx_r = !(rsz_ow + 16'd1 >= out_tile_w && rsz_oh + 16'd1 >= out_tile_h);
                    if (has_nx_r) begin
                        ifm_a0_r     <= rsz_r_w;
                        ifm_a0_c     <= rsz_c_w;
                        rsz_pf_phase <= 3'd1;
                        rsz_pf_ready <= 1'b0;
                    end else begin
                        rsz_pf_phase <= 3'd0;
                        rsz_pf_ready <= 1'b0;
                    end
                    state <= S_RSZ_VEC_WAIT;
                end else begin
                    vec_ppu_sub <= vec_ppu_sub + 3'd1;
                end
            end

            S_RSZ_VEC_WAIT: begin : rsz_vec_wait_blk
                reg [9:0]  rv_nb10;
                reg [3:0]  rv_nbeats;
                reg [31:0] elem_nx, byte_nx;
                rv_nb10   = (PPU_N == 8) ? (({3'd0, rsz_vec_nch} + 10'd7) >> 3)
                                         : (({3'd0, rsz_vec_nch} + 10'd15) >> 4);
                rv_nbeats = (rv_nb10 == 10'd0) ? 4'd1 : rv_nb10[3:0];
                if (rsz_pf_phase == 3'd1) begin
                    // Pre-advance rsz_cur_q40_h/w to pixel N+2 while pixel N+1 is in flight
                    if (rsz_pf_wrap_r) begin
                        rsz_pf_ow     <= 16'd0;
                        rsz_pf_wrap_r <= (out_tile_w <= 16'd1);
                        rsz_cur_q40_w <= rsz_tile_q40_w;
                        rsz_cur_q40_h <= rsz_cur_q40_h + {8'd0, cfg_rsz_scale_h};
                    end else begin
                        rsz_pf_ow     <= rsz_pf_ow + 16'd1;
                        rsz_pf_wrap_r <= (rsz_pf_ow + 16'd2 >= out_tile_w);
                        rsz_cur_q40_w <= rsz_cur_q40_w + {8'd0, cfg_rsz_scale_w};
                    end
                    rsz_pf_phase <= 3'd2;
                end else if (rsz_pf_phase == 3'd2) begin
                    act_rd_en    <= 1'b1;
                    act_rd_addr  <= ifm_a1_waddr_w;
                    rsz_pf_phase <= 3'd3;
                end else if (rsz_pf_phase == 3'd3) begin
                    rsz_pf_phase <= 3'd4;
                end else if (rsz_pf_phase == 3'd4) begin
                    rsz_pf_phase <= 3'd5;
                end else if (rsz_pf_phase == 3'd5) begin
                    // add_vec_a captured by standalone block above
                    rsz_pf_phase <= 3'd0;
                    rsz_pf_ready <= 1'b1;
                end
                // obuf capture is driven by g_obuf_wb.
                if (ppu_vout_w[0]) begin
                    if ({1'b0, vec_cap_sub} + 4'd1 >= rv_nbeats) begin
                        vec_cap_sub <= 3'd0;
                        state <= S_RSZ_VEC_WB;
                    end else begin
                        vec_cap_sub <= vec_cap_sub + 3'd1;
                    end
                end
            end

            S_RSZ_VEC_WB: begin : rsz_vec_wb_blk
                reg [31:0]  elem_off, byte_off;
                reg [7:0]   wb_nbytes;
                reg [15:0]  nx_ch_rv, rem_ch_rv;
                reg [6:0]   vmax_rv;
                elem_off  = shared_ofm_base_w + {16'd0, rsz_ch};
                byte_off  = cfg_int16 ? (elem_off << 1) : elem_off;
                wb_nbytes = cfg_int16 ? {rsz_vec_nch, 1'b0} : {1'b0, rsz_vec_nch};
                // act_wr_wide <= obuf[511:0] is driven by g_obuf_wb (already packed bytes).
                act_wr_en   <= 1'b1;
                act_wr_addr <= out_base + byte_off[ACT_ADDR_W+1:2];
                wr_end_byte <= (wb_nbytes >= 8'd64) ? 7'd64 : wb_nbytes[6:0];
                if (rsz_pf_ready) begin
                    rsz_pf_ready  <= 1'b0;
                    if (rsz_ow + 16'd1 >= out_tile_w) begin
                        rsz_ow <= 16'd0;
                        rsz_oh <= rsz_oh + 16'd1;
                    end else begin
                        rsz_ow <= rsz_ow + 16'd1;
                    end
                    vec_ppu_sub <= 3'd0;
                    vec_cap_sub <= 3'd0;
                    state       <= S_RSZ_VEC_PPU;
                end else begin
                    vmax_rv  = cfg_int16 ? 7'd32 : 7'd64;
                    nx_ch_rv = rsz_ch + {9'd0, rsz_vec_nch};
                    if (nx_ch_rv >= cfg_out_c) begin
                        state <= S_TILE_NEXT;
                    end else begin
                        rem_ch_rv        = cfg_out_c - nx_ch_rv;
                        rsz_ch           <= nx_ch_rv;
                        rsz_vec_nch      <= (rem_ch_rv > {9'd0, vmax_rv}) ? vmax_rv : rem_ch_rv[6:0];
                        cached_param_vld <= 1'b0;
                        pc_rd_pipe       <= 2'b00;
                        cache_issue      <= 9'd0;
                        cache_cap        <= 9'd0;
                        state            <= S_RSZ_VEC_PARAM;
                    end
                end
            end

            S_RESIZE_CH_SETUP: begin
                if (!param_read_issued) begin
                    param_rd_en   <= 1'b1;
                    param_rd_addr <= cfg_param_base
                                   + ({rsz_ch, 2'b00}) + param_word_idx;
                    param_read_issued <= 1'b1;
                    act_read_issued <= 1'b0;
                end else if (!act_read_issued) begin
                    act_read_issued <= 1'b1;
                end else begin
                    param_buf[param_word_idx] <= param_rd_data[31:0];
                    if (param_word_idx == 3'd3) begin
                        ppu_mult_m     <= param_buf[0][14:0];
                        ppu_shift_s    <= param_buf[0][21:16];
                        ppu_zero_point <= $signed(param_buf[1][ZP_W-1:0]);
                        // Use param_rd_data for word 3 (param_buf[3] not yet updated this cycle)
                        ppu_bias       <= $signed({param_rd_data[15:0], param_buf[2],
                                                   param_buf[1][31:16]});
                        rsz_oh <= 0;
                        rsz_ow <= 0;
                        rsz_wrap_r <= (out_tile_w <= 16'd1);
                        rsz_cur_q40_h <= rsz_tile_q40_h;
                        rsz_cur_q40_w <= rsz_tile_q40_w;
                        rsz_rd_phase <= 0;
                        state <= S_RESIZE_COORD;
                    end else begin
                        param_word_idx <= param_word_idx + 1;
                        param_read_issued <= 1'b0;
                    end
                end
            end

            S_RESIZE_COORD: begin
                // Single-cycle coord computation from offline-stepped Q40 accumulators
                begin : rsz_coord_blk
                    reg [15:0] ih_nearest, iw_nearest;
                    reg [31:0] src_h_q8, src_w_q8;

                    if (!resize_mode) begin
                        ih_nearest = rsz_cur_q40_h[55:40];
                        iw_nearest = rsz_cur_q40_w[55:40];
                        rsz_ih0 <= ih_nearest;
                        rsz_iw0 <= iw_nearest;
                        rsz_ih1 <= ih_nearest;
                        rsz_iw1 <= iw_nearest;
                        rsz_frac_h <= 0;
                        rsz_frac_w <= 0;
                    end else begin
                        src_h_q8 = (cfg_out_h > 16'd1) ? rsz_cur_q40_h[71:40] : 32'd0;
                        src_w_q8 = (cfg_out_w > 16'd1) ? rsz_cur_q40_w[71:40] : 32'd0;
                        rsz_ih0 <= src_h_q8[23:8];
                        rsz_iw0 <= src_w_q8[23:8];
                        rsz_frac_h <= src_h_q8[7:0];
                        rsz_frac_w <= src_w_q8[7:0];
                        if ((src_h_q8[31:24] != 8'd0) || (src_h_q8[23:8] >= rsz_in_h_m1_r))
                            rsz_ih1 <= rsz_in_h_m1_r;
                        else
                            rsz_ih1 <= src_h_q8[23:8] + 16'd1;
                        if ((src_w_q8[31:24] != 8'd0) || (src_w_q8[23:8] >= rsz_in_w_m1_r))
                            rsz_iw1 <= rsz_in_w_m1_r;
                        else
                            rsz_iw1 <= src_w_q8[23:8] + 16'd1;
                    end
                end
                rsz_rd_phase <= 0;
                state <= S_RESIZE_READ0;
            end

            S_RESIZE_READ0: begin
                case (rsz_rd_phase)
                3'd0: begin
                    ifm_a0_r     <= rsz_r_w;
                    ifm_a0_c     <= rsz_c_w;
                    rsz_rd_phase <= 3'd1;
                end
                3'd1: begin
                    rsz_rd_phase <= 3'd2;
                end
                3'd2: begin
                    begin : rsz_read0_addr
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= ifm_a1_waddr_w;
                        act_byte_sel <= ifm_a1_bsel_w;
                    end
                    rsz_rd_phase <= 3'd3;
                end
                3'd3: begin
                    rsz_rd_phase <= 3'd4;
                end
                3'd4: begin
                    rsz_rd_phase <= 3'd5;
                end
                3'd5: begin
                    begin : rsz_read0_cap
                        reg signed [ACC_W-1:0] val;
                        if (cfg_int16) begin
                            case (act_byte_sel[1])
                                1'b0: val = $signed(act_rd_data[15:0]);
                                1'b1: val = $signed(act_rd_data[31:16]);
                            endcase
                        end else begin
                            case (act_byte_sel)
                                2'd0: val = {{(ACC_W-8){act_rd_data[7]}},  act_rd_data[7:0]};
                                2'd1: val = {{(ACC_W-8){act_rd_data[15]}}, act_rd_data[15:8]};
                                2'd2: val = {{(ACC_W-8){act_rd_data[23]}}, act_rd_data[23:16]};
                                2'd3: val = {{(ACC_W-8){act_rd_data[31]}}, act_rd_data[31:24]};
                            endcase
                        end
                        rsz_v00 <= val;
                    end
                    rsz_rd_phase <= 0;
                    if (resize_mode)
                        state <= S_RESIZE_READ1;
                    else
                        state <= S_RESIZE_PPU;
                end
                default: rsz_rd_phase <= 0;
                endcase
            end

            S_RESIZE_READ1: begin
                case (rsz_rd_phase)
                3'd0: begin
                    ifm_a0_r     <= rsz_r_w;
                    ifm_a0_c     <= rsz_c_w;
                    rsz_rd_phase <= 3'd1;
                end
                3'd1: begin
                    rsz_rd_phase <= 3'd2;
                end
                3'd2: begin
                    begin : rsz_read1_addr
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= ifm_a1_waddr_w;
                        act_byte_sel <= ifm_a1_bsel_w;
                    end
                    rsz_rd_phase <= 3'd3;
                end
                3'd3: begin
                    rsz_rd_phase <= 3'd4;
                end
                3'd4: begin
                    rsz_rd_phase <= 3'd5;
                end
                3'd5: begin
                    begin : rsz_read1_cap
                        reg signed [ACC_W-1:0] val;
                        if (cfg_int16) begin
                            case (act_byte_sel[1])
                                1'b0: val = $signed(act_rd_data[15:0]);
                                1'b1: val = $signed(act_rd_data[31:16]);
                            endcase
                        end else begin
                            case (act_byte_sel)
                                2'd0: val = {{(ACC_W-8){act_rd_data[7]}},  act_rd_data[7:0]};
                                2'd1: val = {{(ACC_W-8){act_rd_data[15]}}, act_rd_data[15:8]};
                                2'd2: val = {{(ACC_W-8){act_rd_data[23]}}, act_rd_data[23:16]};
                                2'd3: val = {{(ACC_W-8){act_rd_data[31]}}, act_rd_data[31:24]};
                            endcase
                        end
                        rsz_v01 <= val;
                    end
                    rsz_rd_phase <= 0;
                    state <= S_RESIZE_READ2;
                end
                default: rsz_rd_phase <= 0;
                endcase
            end

            S_RESIZE_READ2: begin
                case (rsz_rd_phase)
                3'd0: begin
                    ifm_a0_r     <= rsz_r_w;
                    ifm_a0_c     <= rsz_c_w;
                    rsz_rd_phase <= 3'd1;
                end
                3'd1: begin
                    rsz_rd_phase <= 3'd2;
                end
                3'd2: begin
                    begin : rsz_read2_addr
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= ifm_a1_waddr_w;
                        act_byte_sel <= ifm_a1_bsel_w;
                    end
                    rsz_rd_phase <= 3'd3;
                end
                3'd3: begin
                    rsz_rd_phase <= 3'd4;
                end
                3'd4: begin
                    rsz_rd_phase <= 3'd5;
                end
                3'd5: begin
                    begin : rsz_read2_cap
                        reg signed [ACC_W-1:0] val;
                        if (cfg_int16) begin
                            case (act_byte_sel[1])
                                1'b0: val = $signed(act_rd_data[15:0]);
                                1'b1: val = $signed(act_rd_data[31:16]);
                            endcase
                        end else begin
                            case (act_byte_sel)
                                2'd0: val = {{(ACC_W-8){act_rd_data[7]}},  act_rd_data[7:0]};
                                2'd1: val = {{(ACC_W-8){act_rd_data[15]}}, act_rd_data[15:8]};
                                2'd2: val = {{(ACC_W-8){act_rd_data[23]}}, act_rd_data[23:16]};
                                2'd3: val = {{(ACC_W-8){act_rd_data[31]}}, act_rd_data[31:24]};
                            endcase
                        end
                        rsz_v10 <= val;
                    end
                    rsz_rd_phase <= 0;
                    state <= S_RESIZE_READ3;
                end
                default: rsz_rd_phase <= 0;
                endcase
            end

            S_RESIZE_READ3: begin
                case (rsz_rd_phase)
                3'd0: begin
                    ifm_a0_r     <= rsz_r_w;
                    ifm_a0_c     <= rsz_c_w;
                    rsz_rd_phase <= 3'd1;
                end
                3'd1: begin
                    rsz_rd_phase <= 3'd2;
                end
                3'd2: begin
                    begin : rsz_read3_addr
                        act_rd_en    <= 1'b1;
                        act_rd_addr  <= ifm_a1_waddr_w;
                        act_byte_sel <= ifm_a1_bsel_w;
                    end
                    rsz_rd_phase <= 3'd3;
                end
                3'd3: begin
                    rsz_rd_phase <= 3'd4;
                end
                3'd4: begin
                    rsz_rd_phase <= 3'd5;
                end
                3'd5: begin
                    begin : rsz_read3_cap
                        reg signed [ACC_W-1:0] val;
                        if (cfg_int16) begin
                            case (act_byte_sel[1])
                                1'b0: val = $signed(act_rd_data[15:0]);
                                1'b1: val = $signed(act_rd_data[31:16]);
                            endcase
                        end else begin
                            case (act_byte_sel)
                                2'd0: val = {{(ACC_W-8){act_rd_data[7]}},  act_rd_data[7:0]};
                                2'd1: val = {{(ACC_W-8){act_rd_data[15]}}, act_rd_data[15:8]};
                                2'd2: val = {{(ACC_W-8){act_rd_data[23]}}, act_rd_data[23:16]};
                                2'd3: val = {{(ACC_W-8){act_rd_data[31]}}, act_rd_data[31:24]};
                            endcase
                        end
                        rsz_v11 <= val;
                    end
                    rsz_rd_phase <= 0;
                    state <= S_RESIZE_INTERP1;
                end
                default: rsz_rd_phase <= 0;
                endcase
            end

            S_RESIZE_INTERP1: begin
                case (rsz_rd_phase)
                3'd0: begin
                    add_op_a_r[0] <= rsz_ip1_a0_w;
                    add_op_b_r[0] <= rsz_ip1_b0_w;
                    add_op_a_r[1] <= rsz_ip1_c0_w;
                    add_op_b_r[1] <= rsz_ip1_d0_w;
                    add_op_a_r[2] <= rsz_ip1_a1_w;
                    add_op_b_r[2] <= rsz_ip1_b1_w;
                    add_op_a_r[3] <= rsz_ip1_c1_w;
                    add_op_b_r[3] <= rsz_ip1_d1_w;
                    rsz_rd_phase  <= 3'd1;
                end
                3'd1: begin
                    rsz_rd_phase <= 3'd2;
                end
                default: begin
                    rsz_top_r    <= rsz_ip_top_w;
                    rsz_bot_r    <= rsz_ip_bot_w;
                    rsz_rd_phase <= 3'd0;
                    state        <= S_RESIZE_INTERP2;
                end
                endcase
            end

            S_RESIZE_INTERP2: begin
                case (rsz_rd_phase)
                3'd0: begin
                    add_op_a_r[0] <= rsz_ip2_a0_w;
                    add_op_b_r[0] <= rsz_ip2_b0_w;
                    add_op_a_r[1] <= rsz_ip2_c0_w;
                    add_op_b_r[1] <= rsz_ip2_d0_w;
                    add_op_a_r[2] <= rsz_ip2_a1_w;
                    add_op_b_r[2] <= rsz_ip2_b1_w;
                    add_op_a_r[3] <= rsz_ip2_c1_w;
                    add_op_b_r[3] <= rsz_ip2_d1_w;
                    rsz_rd_phase  <= 3'd1;
                end
                3'd1: begin
                    rsz_rd_phase <= 3'd2;
                end
                default: begin
                    ppu_acc_in   <= {{(ACC_W-RSZ_RND_W){rsz_ip_rnd_w[RSZ_RND_W-1]}}, rsz_ip_rnd_w};
                    rsz_rd_phase <= 3'd0;
                    state        <= S_RESIZE_PPU;
                end
                endcase
            end

            S_RESIZE_PPU: begin
                if (!resize_mode)
                    ppu_acc_in <= rsz_v00;
                ppu_in_valid <= 1'b1;
                state <= S_RESIZE_PPU_WAIT;
            end

            S_RESIZE_PPU_WAIT: begin
                if (ppu_out_valid) begin
                    begin : rsz_wb_addr_calc
                        reg [31:0] elem_off;
                        reg [31:0] byte_off;
                        elem_off = shared_ofm_base_w + {16'd0, rsz_ch};
                        byte_off = cfg_int16 ? (elem_off << 1) : elem_off;
                        rsz_wb_addr    <= out_base + byte_off[ACT_ADDR_W+1:2];
                        rsz_wb_bytesel <= byte_off[1:0];
                    end
                    rsz_wb_byte  <= ppu_out_data;
                    rsz_wb_phase <= 2'd0;
                    state <= S_RESIZE_WB;
                end
            end

            S_RESIZE_WB: begin
                act_rd_ofm <= 1'b1;
                case (rsz_wb_phase)
                2'd0: begin
                    act_rd_en   <= 1'b1;
                    act_rd_addr <= rsz_wb_addr;
                    rsz_wb_phase <= 2'd1;
                end
                2'd1: begin
                    rsz_wb_phase <= 2'd2;
                end
                2'd2: begin
                    rsz_wb_phase <= 2'd3;
                end
                2'd3: begin
                    act_wr_en   <= 1'b1;
                    act_wr_addr <= rsz_wb_addr;
                    act_wr_data <= wb_sc_merged_w;
                    wr_end_byte <= 7'd4;
                    state <= S_RESIZE_PIX_NEXT;
                end
                default: rsz_wb_phase <= 2'd0;
                endcase
            end

            S_RESIZE_PIX_NEXT: begin
                rsz_rd_phase <= 0;
                if (rsz_wrap_r) begin
                    rsz_ow     <= 0;
                    rsz_wrap_r <= (out_tile_w <= 16'd1);
                    if (rsz_oh + 1 >= out_tile_h) begin
                        state <= S_RESIZE_CH_NEXT;
                    end else begin
                        rsz_oh        <= rsz_oh + 1;
                        rsz_cur_q40_w <= rsz_tile_q40_w;
                        rsz_cur_q40_h <= rsz_cur_q40_h + {8'd0, cfg_rsz_scale_h};
                        state         <= S_RESIZE_COORD;
                    end
                end else begin
                    rsz_ow        <= rsz_ow + 1;
                    rsz_wrap_r    <= (rsz_ow + 16'd2 >= out_tile_w);
                    rsz_cur_q40_w <= rsz_cur_q40_w + {8'd0, cfg_rsz_scale_w};
                    state         <= S_RESIZE_COORD;
                end
            end

            S_RESIZE_CH_NEXT: begin
                if (rsz_ch + 1 >= cfg_out_c) begin
                    state <= S_TILE_NEXT;
                end else begin
                    state <= S_OC_NEXT;
                end
            end

            default: state <= S_IDLE;

            endcase

            // Row Gather G1b & Vector Pool A1 SRAM issue placed after endcase
            // (mutually exclusive with case(state) act_rd_addr writers; cuts 6 LUTs!)
            if (ga_a1_vld) begin : ga_g1b_issue
                act_rd_en  <= 1'b1;
                act_rd_ofm <= 1'b0;
                if (ga_a1_cont) begin
                    act_rd_addr <= ga_addr[ACT_ADDR_W-1:0];
                    ga_addr     <= ga_addr + 32'd16;
                end else begin
                    act_rd_addr <= ifm_a1_waddr_w;
                    ga_addr     <= {{(32-ACT_ADDR_W){1'b0}}, ifm_a1_waddr_w} + 32'd16;
                end
            end
            if (pv_a1_vld) begin : pv_a1_issue
                act_rd_en   <= 1'b1;
                act_rd_addr <= ifm_a1_waddr_w;
            end

            // Vector Pool snapshot -> shared 16-lane PPU launch + 4-entry WB queue push
            if (pv_q_push_w) begin
                pv_q_oh[pv_q_wptr]  <= pv_snap_oh_w;
                pv_q_ow[pv_q_wptr]  <= pv_snap_ow_w;
                pv_q_bch[pv_q_wptr] <= (pv_snap_bytes_w >= 9'd64)
                                     ? 7'd64 : pv_snap_bytes_w[6:0];
                pv_q_nb[pv_q_wptr]  <= pv_snap_nb_w;
                pv_q_wptr           <= pv_q_wptr + 2'd1;
                ppu_nlane           <= pv_snap_tot_w;
                bg_push_tgt         <= pv_snap_nb_w;
                bg_push_sub         <= 3'd0;
                bg_push_on          <= 1'b1;
                bg_push_from_pv_r   <= pv_sh_we_w;
            end

            if (state == S_POOL_VEC_PARAM) begin
                pv_q_cnt        <= 3'd0;
                pv_inflight_cnt <= 3'd0;
            end else begin
                case ({pv_q_push_w, pv_q_pop_w})
                    2'b10: pv_q_cnt <= pv_q_cnt + 3'd1;
                    2'b01: pv_q_cnt <= pv_q_cnt - 3'd1;
                    default: ;
                endcase
                case ({pv_inf_inc_w, pv_q_pop_w})
                    2'b10: pv_inflight_cnt <= pv_inflight_cnt + 3'd1;
                    2'b01: pv_inflight_cnt <= pv_inflight_cnt - 3'd1;
                    default: ;
                endcase
            end

            // Vector Pool PPU output capture + single-cycle 512-bit OFM writeback.
            // obuf capture and act_wr_wide are driven by unified g_obuf_wb.
            if (!use_row && (pv_q_cnt != 3'd0) && ppu_vout_w[0]) begin : pv_cap_blk
                reg [3:0]    q_nb;
                reg [6:0]    q_bch;
                reg [31:0]   elem_off, byte_off;
                q_bch = pv_q_bch[pv_q_rptr];
                q_nb  = pv_q_nb[pv_q_rptr];
                if ({1'b0, vec_cap_sub} + 4'd1 < q_nb) begin
                    vec_cap_sub <= vec_cap_sub + 3'd1;
                end else begin
                    elem_off = pv_q_base[pv_q_rptr] + {16'd0, pool_vec_ch_base};
                    byte_off = cfg_int16 ? (elem_off << 1) : elem_off;
                    act_wr_en   <= 1'b1;
                    act_wr_addr <= out_base + byte_off[ACT_ADDR_W+1:2];
                    act_wr_data <= obuf_merged_lo_w[31:0];
                    wr_end_byte <= q_bch;
                    vec_cap_sub <= 3'd0;
                    pv_q_rptr   <= pv_q_rptr + 2'd1;
                end
            end

            // 16-lane PPU result, streamed over 1..4 beats into obuf (driven by g_obuf_wb).
            // Word-aligned groups take the wide port (including 2-beat 128B INT16 fast path!).
            if (row_ppu && !row_drain && ppu_vout_w[0]) begin : row_cap
                reg [8:0]  cnbytes;
                reg [31:0] celem, cbbase;
                if (!row_cap_last_w) begin
                    row_cap_sub <= row_cap_sub + 3'd1;
                end else begin
                    row_cap_sub <= 3'd0;
                    cnbytes     = row_cap_nbytes_w;
                    celem       = shared_ofm_base_w + ({16'd0, oc_group} << row_group_sh);
                    cbbase      = cfg_int16 ? (celem << 1) : celem;
                    if (row_cap_use_scatter_w) begin
                        ob_n <= cnbytes[7:0];
                        scatter_p <= 5'd0;
                        scatter_bi <= 8'd0;
                        scatter_srcb_r <= 7'd0;
                        scatter_slot_b_r <= 7'd0;
                        scatter_pix_b_r <= cbbase;
                        scatter_baddr_r <= cbbase;
                        scatter_rem_r   <= obuf_snbytes_w;
                        row_scatter <= 1'b1;
                        row_drain <= 1'b1;
                    end else if (row_cap_bbase_lo2_w == 2'b00 && cnbytes[1:0] == 2'b00
                            && cnbytes != 0 && cnbytes <= 9'd64) begin
                        act_wr_en   <= 1'b1;
                        act_wr_addr <= out_base + cbbase[ACT_ADDR_W+1:2];
                        act_wr_data <= obuf_merged_lo_w[31:0];
                        wr_end_byte <= cnbytes[6:0];
                        pk      <= 32'd0;
                        pk_pos  <= 2'd0;
                        pk_addr <= out_base + cbbase[ACT_ADDR_W+1:2]
                                 + {{(ACT_ADDR_W-7){1'b0}}, cnbytes[8:2]};
                        row_ppu <= 1'b0;
                    end else if (row_cap_bbase_lo2_w == 2'b00 && cnbytes[1:0] == 2'b00
                            && cnbytes > 9'd64) begin
                        // 2-beat 512-bit wide write for INT16 >32-ch single group (e.g. 64-ch = 128B):
                        // Beat 0 writes first 64B now; Beat 1 writes remaining <=64B via row_scatter!
                        act_wr_en   <= 1'b1;
                        act_wr_addr <= out_base + cbbase[ACT_ADDR_W+1:2];
                        act_wr_data <= obuf_merged_lo_w[31:0];
                        wr_end_byte <= 7'd64;
                        ob_n        <= cnbytes[7:0];
                        scatter_p   <= 5'd0;
                        scatter_bi  <= 8'd64;
                        scatter_srcb_r <= 7'd64;
                        scatter_slot_b_r <= 7'd0;
                        scatter_pix_b_r <= cbbase;
                        scatter_baddr_r <= cbbase + 32'd64;
                        scatter_rem_r   <= obuf_snbytes_w - 9'd64;
                        row_scatter <= 1'b1;
                        row_drain   <= 1'b1;
                    end else begin
                        ob_n      <= cnbytes[7:0];
                        ob_rem    <= cnbytes[7:0];
                        ob_i      <= 8'd0;
                        row_drain <= 1'b1;
                    end
                end
            end else if (row_drain && row_scatter) begin : row_scatter_pack
                // act_wr_wide is driven by the shared 0..3B alignment shifter in g_obuf_wb.
                reg [31:0]  sbaddr, spix_step;
                reg [8:0]   sleft, schunk;
                reg [1:0]   sboff;
                reg [6:0]   end_b, end_pad;
                reg         s_over64, spad_last;
                sbaddr    = scatter_baddr_r;
                sboff     = sc_sboff_w;
                sleft     = scatter_rem_r;
                s_over64  = sc_s_over64_w;
                schunk    = sc_schunk_w;
                spad_last = ppu_last && (oc_group + 1 >= oc_groups_total)
                         && (scatter_p + 1 >= ppu_npix)
                         && !s_over64;
                end_b     = sleft[6:0] + {5'd0, sboff};
                end_pad   = spad_last ? ((end_b + 7'd3) & 7'h7C) : end_b;
                spix_step = cfg_int16 ? {15'd0, cfg_out_c, 1'b0} : {16'd0, cfg_out_c};
                act_wr_en   <= 1'b1;
                act_wr_addr <= out_base + sbaddr[ACT_ADDR_W+1:2];
                act_wr_data <= wb_sh_out_w[31:0];
                wr_first_byte <= sboff;
                wr_end_byte   <= s_over64 ? 7'd64 : end_pad;
                if (!s_over64) begin
                    scatter_bi <= 8'd0;
                    if (scatter_p + 1 >= ppu_npix) begin
                        scatter_p <= 5'd0;
                        scatter_srcb_r <= 7'd0;
                        scatter_slot_b_r <= 7'd0;
                        row_scatter <= 1'b0;
                        row_drain <= 1'b0;
                        row_ppu <= 1'b0;
                    end else begin
                        scatter_p        <= scatter_p + 1'b1;
                        scatter_slot_b_r <= scatter_slot_b_r + ppu_slot_bytes_w;
                        scatter_srcb_r   <= scatter_slot_b_r + ppu_slot_bytes_w;
                        scatter_pix_b_r  <= scatter_pix_b_r + spix_step;
                        scatter_baddr_r  <= scatter_pix_b_r + spix_step;
                        scatter_rem_r    <= obuf_snbytes_w;
                    end
                end else begin
                    scatter_bi      <= scatter_bi + schunk[7:0];
                    scatter_srcb_r  <= scatter_srcb_r + schunk[6:0];
                    scatter_baddr_r <= scatter_baddr_r + {23'd0, schunk};
                    scatter_rem_r   <= scatter_rem_r - schunk;
                end
            end else if (row_drain) begin : row_pack
                // Combinational word builder and act_wr_wide[31:0] are driven by g_obuf_wb.
                pk     <= pk_pnword_w;
                pk_pos <= pk_pnpos_w;
                ob_i   <= ob_i + {5'd0, pk_ptake_w};
                ob_rem <= ob_rem - {5'd0, pk_ptake_w};
                if (pk_pwrote_w) begin
                    act_wr_en   <= 1'b1;
                    act_wr_addr <= pk_addr;
                    act_wr_data <= pk_pmword_w;
                    wr_end_byte <= 7'd4;
                    pk_addr     <= pk_addr + 1'b1;
                end
                if (pk_pdone_w) begin
                    row_drain <= 1'b0;
                    row_ppu   <= 1'b0;
                    if (!pk_pwrote_w && ppu_last && (pk_pnpos_w != 2'd0)) begin
                        act_wr_en   <= 1'b1;
                        act_wr_addr <= pk_addr;
                        act_wr_data <= pk_pnword_w;
                        wr_end_byte <= 7'd4;
                        pk          <= 32'd0;
                        pk_pos      <= 2'd0;
                        pk_addr     <= pk_addr + 1'b1;
                    end
                end
            end

        end
    end

`endif
endmodule
