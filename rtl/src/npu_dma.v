// Open-NPU RTL — DMA Engine (Configurable 32 / 64 / 128-bit Master)
// SPDX-License-Identifier: Apache-2.0
//
// Transfers data between external memory (Wishbone-B4 master, or AXI4 via
// npu_wb_to_axi4) and internal scratchpad SRAMs.
//
// Features:
//   - Parameterized external bus width DATA_W in {32, 64, 128} bits
//   - Arbitrary 4-byte-aligned external start addresses and 2D row strides:
//     automatically aligns bus address and applies head/tail lane masks
//   - 1D contiguous / strided and 2D (row_len x row_count) NHWC tile modes
//   - Incrementing-burst loads and 1-beat-prefetched wide-SRAM stores
//   - Exports 4KB-safe contiguous beat count (wb_burst_beats_o) for AXI4 ARLEN

`include "npu_defines.vh"

module npu_dma #(
    parameter ADDR_W      = 32,              // External memory byte address width
    parameter DATA_W      = `DMA_BUS_WIDTH,  // External data bus width: 32, 64, or 128
    parameter SRAM_ADDR_W = 16,              // Internal SRAM 32-bit word address width
    parameter SRAM_RD_LAT = 1,               // Wide Port B read latency in cycles (1 or 2)
    parameter PRE_ROT_A   = 0,               // 1 = pre-rotate sram_wdata by r_sram_addr[1:0] before output FF
    parameter ALIGN_16B   = `DMA_ALIGN_16B,  // 1 = S4: 128b DMA DDR/SRAM/row are 16B (4-word) aligned
    parameter RAW_WIDE_Q  = 0                // 1 = sram_rdata_wide is raw 4x128b sub-bank order (no rotr512_q)
)(
    input  wire                     clk,
    input  wire                     rst_n,

    // ─── Control Interface (from CSR/Controller) ───
    input  wire                     start,          // Pulse to begin transfer
    input  wire                     abort,          // Pulse to abort
    input  wire                     dir,            // 0=MEM->SRAM (load), 1=SRAM->MEM (store)
    input  wire [ADDR_W-1:0]        ext_addr,       // External memory start byte address (4B-aligned)
    input  wire [SRAM_ADDR_W-1:0]   sram_addr,      // Internal SRAM start word address
    input  wire [15:0]              xfer_len,       // Transfer length (32-bit words)
    input  wire [1:0]               burst_cfg,      // Burst hint (reserved)
    input  wire [31:0]              cfg_in_stride,  // Unused in 1D (kept for port compatibility)
    input  wire [31:0]              cfg_out_stride, // 2D external row pitch (bytes)
    input  wire [15:0]              cfg_row_len,    // 2D words per row in DDR (0 = 1D mode)
    input  wire [15:0]              cfg_row_count,  // 2D number of rows (0 = 1D mode)
    input  wire [15:0]              cfg_src_row_len,// 2D words per row in SRAM (0 = same as row_len)

    // ─── Status Outputs ───
    output reg                      busy,
    output reg                      done_pulse,     // 1-cycle pulse on completion
    output reg  [15:0]              xfer_count,     // 32-bit words transferred so far

    // ─── Wishbone-B4 Master Interface (to external memory or AXI4 bridge) ───
    output reg                      wb_cyc_o,
    output reg                      wb_stb_o,
    output reg                      wb_we_o,
    output reg  [ADDR_W-1:0]        wb_adr_o,
    output reg  [DATA_W-1:0]        wb_dat_o,
    output reg  [(DATA_W/8)-1:0]    wb_sel_o,
    output wire [2:0]               wb_cti_o,
    output wire [4:0]               wb_burst_beats_o,
    input  wire                     wb_ack_i,
    input  wire [DATA_W-1:0]        wb_dat_i,

    // ─── SRAM Port A Interface (wide write for loads) ───
    output reg                      sram_en,
    output reg  [(DATA_W/32)-1:0]   sram_we,
    output reg  [SRAM_ADDR_W-1:0]   sram_addr_o,
    output reg  [DATA_W-1:0]        sram_wdata,
    input  wire [31:0]              sram_rdata,

    // ─── Wide OFM Port B Read Interface (512-bit read for stores) ───
    output reg                      sram_wide_en,
    output reg  [SRAM_ADDR_W-1:0]   sram_wide_addr,
    input  wire [`SRAM_B_WIDTH-1:0] sram_rdata_wide,
    input  wire                     sram_wide_wait,
    input  wire                     sram_wide_pipe_wait,

    // ─── Lookahead / Prefetch Interface (4-Outstanding AXI4 + Multi-Bank DDR) ───
    output wire                     la_valid_o,
    output wire [ADDR_W-1:0]        la_addr_o,
    output wire [4:0]               la_beats_o,
    input  wire                     la_ready_i,
    output wire                     pf_valid_o,
    output wire [ADDR_W-1:0]        pf_addr_o,
    output wire                     pf_we_o
);

    localparam BUS_WORDS = DATA_W / 32;  // 1, 2, or 4
    localparam BUS_BYTES = DATA_W / 8;   // 4, 8, or 16
    localparam SEL_W     = DATA_W / 8;

    wire _unused_ok = &{1'b0, burst_cfg, cfg_in_stride, sram_rdata};

    // ─── Helper functions for bus alignment & lane steering ───
    function [ADDR_W-1:0] align_ext_addr;
        input [ADDR_W-1:0] a;
        begin
            if (BUS_WORDS == 4)
                align_ext_addr = {a[ADDR_W-1:4], 4'b0000};
            else if (BUS_WORDS == 2)
                align_ext_addr = {a[ADDR_W-1:3], 3'b000};
            else
                align_ext_addr = a;
        end
    endfunction

    function [2:0] addr_lane_off;
        input [1:0] word_lsbs;
        begin
            if (BUS_WORDS == 4)
                addr_lane_off = {1'b0, word_lsbs};
            else if (BUS_WORDS == 2)
                addr_lane_off = {2'b00, word_lsbs[0]};
            else
                addr_lane_off = 3'd0;
        end
    endfunction

    function [SEL_W-1:0] make_write_sel;
        input [2:0] loff;
        input [2:0] nwords;
        integer ln;
        begin
            make_write_sel = {SEL_W{1'b0}};
            for (ln = 0; ln < BUS_WORDS; ln = ln + 1) begin
                if ((ln[2:0] >= loff) && (ln[2:0] < (loff + nwords)))
                    make_write_sel[4*ln +: 4] = 4'hF;
            end
        end
    endfunction

    function [BUS_WORDS-1:0] make_sram_we;
        input [2:0] nwords;
        integer ln;
        begin
            make_sram_we = {BUS_WORDS{1'b0}};
            for (ln = 0; ln < BUS_WORDS; ln = ln + 1) begin
                if (ln[2:0] < nwords)
                    make_sram_we[ln] = 1'b1;
            end
        end
    endfunction

    function [DATA_W-1:0] unpack_load_beat;
        input [DATA_W-1:0] raw;
        input [2:0]        loff;
        integer dst_ln;
        reg [2:0] src_ln;
        begin
            unpack_load_beat = {DATA_W{1'b0}};
            for (dst_ln = 0; dst_ln < BUS_WORDS; dst_ln = dst_ln + 1) begin
                src_ln = dst_ln[2:0] + loff;
                if (src_ln < BUS_WORDS[2:0])
                    unpack_load_beat[32*dst_ln +: 32] = raw[32*src_ln +: 32];
            end
        end
    endfunction

    // Initial beat in S_STORE_REQ (defined below once r_sram_addr is declared)
    wire [DATA_W-1:0] req_dat_comb;

    // ─── FSM States ───
    localparam S_IDLE        = 3'd0;
    localparam S_LOAD        = 3'd1;
    localparam S_STORE_LATCH = 3'd2;
    localparam S_STORE_RD    = 3'd3;
    localparam S_STORE       = 3'd4;
    localparam S_DONE        = 3'd5;
    localparam S_STORE_REQ   = 3'd6;
    localparam S_STORE_PIPE  = 3'd7;

    reg [2:0]               state;
    reg [ADDR_W-1:0]        r_ext_addr;
    reg [SRAM_ADDR_W-1:0]   r_sram_addr;
    reg [15:0]              r_xfer_len;
    reg [15:0]              r_rem_tot;
    reg [15:0]              r_rem_row;
    reg                     r_dir;
    reg [ADDR_W-1:0]        r_stride;
    reg [15:0]              r_row_len;
    reg [15:0]              r_row_count;
    reg [15:0]              r_row_word_count;
    reg [15:0]              r_src_row_len;
    reg [ADDR_W-1:0]        r_row_base;
    reg                     r_mode_2d;
    reg                     r_stride_non_contig;
    reg [`SRAM_B_WIDTH-1:0] store_wide_buf;
    reg [`SRAM_B_WIDTH-1:0] store_pf_buf;
    reg                     store_pf_valid;
    reg [1:0]               pf_state;
    reg [4:0]               store_wide_idx;
    reg [2:0]               r_cur_nwords;
    reg                     r_st_burst_end;

    // ─── 4-Outstanding Lookahead Read Walker Registers ───
    reg                     la_active;
    reg [ADDR_W-1:0]        la_ext_addr;
    reg [ADDR_W-1:0]        la_row_base;
    reg [15:0]              la_xfer_cnt;
    reg [15:0]              la_row_wcnt;
    reg [15:0]              la_rem_tot_r;
    reg [15:0]              la_rem_row_r;
    reg [2:0]               la_os_cnt;
    reg [4:0]               rd_burst_rem;

`ifdef SYNTHESIS
    wire la_ready_clean = la_ready_i;
`else
    wire la_ready_clean = (la_ready_i === 1'b1);
`endif

    wire        mode_2d        = r_mode_2d;
    wire        non_contig_1d  = (!r_mode_2d) && r_stride_non_contig;
    wire [15:0] effective_src_len = (r_src_row_len != 16'd0) ? r_src_row_len : r_row_len;
    wire [5:0]  rem_in_beat    = 6'd16 - {1'b0, store_wide_idx};

    // ─── Combinational LOAD beat sizing (countdown registers cut 16b sub/cmp chain) ───
    wire [ADDR_W-1:0] cur_aligned_addr = align_ext_addr(r_ext_addr);
    wire [2:0]  ld_loff     = addr_lane_off(r_ext_addr[3:2]);
    wire [2:0]  ld_max_bw   = non_contig_1d ? 3'd1 : (BUS_WORDS[2:0] - ld_loff);
    wire [15:0] ld_rem_tot  = r_rem_tot;
    wire [15:0] ld_rem_row  = r_rem_row;
    wire [15:0] ld_rem_req  = (mode_2d && (ld_rem_row < ld_rem_tot)) ? ld_rem_row : ld_rem_tot;
    wire [2:0]  rem_tot_sat = (r_rem_tot[15:3] != 13'd0) ? 3'd7 : r_rem_tot[2:0];
    wire [2:0]  rem_row_sat = (r_rem_row[15:3] != 13'd0) ? 3'd7 : r_rem_row[2:0];
    wire [2:0]  rem_req_sat = (mode_2d && (rem_row_sat < rem_tot_sat)) ? rem_row_sat : rem_tot_sat;
    wire [2:0]  ld_nwords   = (rem_req_sat < ld_max_bw) ? rem_req_sat : ld_max_bw;
    wire        ld_xfer_end = (r_rem_tot[15:3] == 13'd0) && (r_rem_tot[2:0] <= ld_nwords);
    wire        ld_row_end  = mode_2d && (r_rem_row[15:3] == 13'd0) && (r_rem_row[2:0] <= ld_nwords);
    wire        ld_burst_end = ld_xfer_end || ld_row_end || non_contig_1d;
    wire [BUS_WORDS-1:0] ld_sram_we_comb = make_sram_we(ld_nwords);
    wire [DATA_W-1:0]    ld_wdata_comb   = unpack_load_beat(wb_dat_i, ld_loff);
    wire [DATA_W-1:0]    ld_wdata_pre;
    generate
        if ((ALIGN_16B != 0) && (BUS_WORDS == 4)) begin : g_ld_align4
            // S4: ld_loff == 0 and r_sram_addr[1:0] == 0 -> zero rotation needed
            assign ld_wdata_pre = wb_dat_i;
        end else if ((PRE_ROT_A != 0) && (BUS_WORDS == 4)) begin : g_ld_prerot4
            // Combine wb_dat_i lane unpack (right-rotate by ld_loff) and SRAM
            // Port-A sub-bank alignment (left-rotate by r_sram_addr[1:0]) into a
            // single 4:1 cyclic right-rotate BEFORE sram_wdata FF so downstream
            // BRAM DIBDI pins see zero combinational logic.
            wire [1:0]   ld_rot_r = ld_loff[1:0] - r_sram_addr[1:0];
            wire [127:0] ld_r0    = ld_rot_r[0] ? {wb_dat_i[31:0], wb_dat_i[127:32]} : wb_dat_i;
            assign ld_wdata_pre   = ld_rot_r[1] ? {ld_r0[63:0],    ld_r0[127:64]}    : ld_r0;
        end else if ((PRE_ROT_A != 0) && (BUS_WORDS == 2)) begin : g_ld_prerot2
            assign ld_wdata_pre = (ld_loff[0] ^ r_sram_addr[0])
                                ? {wb_dat_i[31:0], wb_dat_i[63:32]}
                                : wb_dat_i;
        end else begin : g_ld_noprerot
            assign ld_wdata_pre = ld_wdata_comb;
        end
    endgenerate

    // ─── Combinational AXI4-friendly contiguous burst beat count (1..16, 4KB-safe) ───
    // Any single burst transfers at most 16 beats <= 64 words, so saturating
    // remaining-word counts to 7 bits (127) and 4KB distance to 5 bits (16)
    // is mathematically identical while cutting 28-level 17-bit arithmetic to ~6 LUTs.
    wire [6:0]  ld_tot_s       = (|r_rem_tot[15:7]) ? 7'd127 : r_rem_tot[6:0];
    wire [6:0]  ld_row_s       = (|r_rem_row[15:7]) ? 7'd127 : r_rem_row[6:0];
    wire [6:0]  ld_req_s       = (mode_2d && (ld_row_s < ld_tot_s)) ? ld_row_s : ld_tot_s;
    wire [7:0]  ld_b_raw       = (BUS_WORDS == 4) ? (({5'd0, ld_loff} + {1'b0, ld_req_s} + 8'd3) >> 2) :
                                 (BUS_WORDS == 2) ? (({5'd0, ld_loff} + {1'b0, ld_req_s} + 8'd1) >> 1) :
                                                    {1'b0, ld_req_s};
    wire [4:0]  ld_tot_b_s     = non_contig_1d     ? 5'd1  :
                                 (ld_b_raw > 8'd16) ? 5'd16 : ld_b_raw[4:0];
    wire [4:0]  ld_bt_4k_s     = (BUS_BYTES == 16)
                                 ? ((cur_aligned_addr[11:8] != 4'hF) ? 5'd16 : (5'd16 - {1'b0, cur_aligned_addr[7:4]}))
                               : (BUS_BYTES == 8)
                                 ? ((cur_aligned_addr[11:7] != 5'h1F) ? 5'd16 : (5'd16 - {1'b0, cur_aligned_addr[6:3]}))
                                 : ((cur_aligned_addr[11:6] != 6'h3F) ? 5'd16 : (5'd16 - {1'b0, cur_aligned_addr[5:2]}));
    wire [4:0]  ld_clamped_4k  = (ld_tot_b_s < ld_bt_4k_s) ? ld_tot_b_s : ld_bt_4k_s;
    assign wb_burst_beats_o    = (ld_clamped_4k == 5'd0) ? 5'd1 : ld_clamped_4k;

    // ─── 4-Outstanding Lookahead Read Burst Descriptor Generator ───
    wire [ADDR_W-1:0] la_aligned_addr = align_ext_addr(la_ext_addr);
    wire [2:0]  la_loff      = addr_lane_off(la_ext_addr[3:2]);
    wire [6:0]  la_tot_s     = (|la_rem_tot_r[15:7]) ? 7'd127 : la_rem_tot_r[6:0];
    wire [6:0]  la_row_s     = (|la_rem_row_r[15:7]) ? 7'd127 : la_rem_row_r[6:0];
    wire [6:0]  la_req_s     = (mode_2d && (la_row_s < la_tot_s)) ? la_row_s : la_tot_s;
    wire [7:0]  la_b_raw     = (BUS_WORDS == 4) ? (({5'd0, la_loff} + {1'b0, la_req_s} + 8'd3) >> 2) :
                               (BUS_WORDS == 2) ? (({5'd0, la_loff} + {1'b0, la_req_s} + 8'd1) >> 1) :
                                                  {1'b0, la_req_s};
    wire [4:0]  la_tot_b_s   = non_contig_1d      ? 5'd1  :
                               (la_b_raw > 8'd16) ? 5'd16 : la_b_raw[4:0];
    wire [4:0]  la_bt_4k_s   = (BUS_BYTES == 16)
                               ? ((la_aligned_addr[11:8] != 4'hF) ? 5'd16 : (5'd16 - {1'b0, la_aligned_addr[7:4]}))
                             : (BUS_BYTES == 8)
                               ? ((la_aligned_addr[11:7] != 5'h1F) ? 5'd16 : (5'd16 - {1'b0, la_aligned_addr[6:3]}))
                               : ((la_aligned_addr[11:6] != 6'h3F) ? 5'd16 : (5'd16 - {1'b0, la_aligned_addr[5:2]}));
    wire [4:0]  la_clamp_4k  = (la_tot_b_s < la_bt_4k_s) ? la_tot_b_s : la_bt_4k_s;
    wire [4:0]  la_beats_c   = (la_clamp_4k == 5'd0) ? 5'd1 : la_clamp_4k;
    wire [6:0]  la_beats_w   = (BUS_WORDS == 4) ? {la_beats_c, 2'b00} :
                               (BUS_WORDS == 2) ? {1'b0, la_beats_c, 1'b0} :
                                                  {2'b00, la_beats_c};
    wire [6:0]  la_cap_w     = non_contig_1d ? 7'd1 : (la_beats_w - {4'd0, la_loff});
    wire [6:0]  la_burst_w7  = (la_req_s < la_cap_w) ? la_req_s : la_cap_w;
    wire [7:0]  la_burst_w   = {1'b0, la_burst_w7};
    wire        la_xfer_end  = (la_tot_s <= la_burst_w7);
    wire        la_row_end   = mode_2d && (la_row_s <= la_burst_w7);

    assign la_valid_o = (state == S_LOAD) && wb_cyc_o && wb_stb_o && !abort
                      && la_active && (la_os_cnt < 3'd4);
    assign la_addr_o  = la_aligned_addr;
    assign la_beats_o = la_beats_c;

    wire [4:0] cur_rd_rem   = (rd_burst_rem == 5'd0) ? wb_burst_beats_o : rd_burst_rem;
    wire       rd_beat_ack  = (state == S_LOAD) && !abort && wb_cyc_o && wb_stb_o && wb_ack_i;
    wire       rd_burst_ret = rd_beat_ack && ((cur_rd_rem <= 5'd1) || ld_xfer_end);
    wire       la_push      = la_valid_o && la_ready_clean;

    // ─── Multi-Bank DRAM Page / Next-2D-Row Prefetch Hint (Load & Store) ───
    wire [15:0] pf_seg_rem_w  = ld_rem_req;
    wire [17:0] pf_seg_rem_b  = {pf_seg_rem_w, 2'b00};
    wire [11:0] pf_page_rem_b = 12'h800 - {1'b0, r_ext_addr[10:0]};
    wire        pf_cross_2k   = (!non_contig_1d) && (pf_seg_rem_b > {6'd0, pf_page_rem_b});
    wire        pf_next_row   = mode_2d && (r_row_count > 16'd1) && (r_rem_row < r_rem_tot);
    wire        pf_state_ok   = ((state == S_LOAD) || (state == S_STORE))
                              && wb_cyc_o && wb_stb_o && !abort;

    assign pf_valid_o = pf_state_ok && (pf_cross_2k || pf_next_row);
    assign pf_addr_o  = pf_cross_2k
                      ? {r_ext_addr[ADDR_W-1:11] + 21'd1, 11'd0}
                      : align_ext_addr(r_row_base + r_stride);
    assign pf_we_o    = r_dir;

    // ─── Combinational STORE beat / next-beat sizing ───
    wire [ADDR_W-1:0] st_step_bytes = non_contig_1d ? r_stride : ({27'd0, r_cur_nwords, 2'b00});
    wire [ADDR_W-1:0] st_next_ext_contig = r_ext_addr + st_step_bytes;
    wire        st_xfer_end = (r_rem_tot[15:3] == 13'd0) && (r_rem_tot[2:0] <= r_cur_nwords);
    wire        st_row_end  = mode_2d && (r_rem_row[15:3] == 13'd0) && (r_rem_row[2:0] <= r_cur_nwords);
    wire [5:0]  st_next_wide_raw = {1'b0, store_wide_idx} + {3'd0, r_cur_nwords};
    wire        st_wide_wrap = (st_next_wide_raw >= 6'd16);

    // Initial beat setup in S_STORE_REQ (uses remaining row/xfer words so mid-row
    // burst restarts after a 512-bit wrap clamp the final beat accurately)
    wire [2:0]  req_loff     = addr_lane_off(r_ext_addr[3:2]);
    wire [2:0]  req_max_bw   = non_contig_1d ? 3'd1 : (BUS_WORDS[2:0] - req_loff);
    wire [2:0]  req_nwords   = (rem_req_sat < req_max_bw) ? rem_req_sat : req_max_bw;
    wire [ADDR_W-1:0] req_step_b   = non_contig_1d ? r_stride : {27'd0, req_nwords, 2'b00};
    wire [ADDR_W-1:0] req_next_ext = r_ext_addr + req_step_b;
    wire        req_xfer_end = (r_rem_tot[15:3] == 13'd0) && (r_rem_tot[2:0] <= req_nwords);
    wire        req_row_end  = mode_2d && (r_rem_row[15:3] == 13'd0) && (r_rem_row[2:0] <= req_nwords);
    wire        req_burst_end = req_xfer_end || req_row_end || non_contig_1d
                              || (addr_lane_off(req_next_ext[3:2]) != 3'd0);
    wire [SEL_W-1:0]  req_sel_comb = make_write_sel(req_loff, req_nwords);

    // Next-beat setup in S_STORE when continuing burst (!r_st_burst_end)
    wire [2:0]  nxt_loff    = addr_lane_off(st_next_ext_contig[3:2]);
    wire [2:0]  nxt_max_bw  = BUS_WORDS[2:0] - nxt_loff;
    wire [15:0] nxt_rem_tot = r_rem_tot - {13'd0, r_cur_nwords};
    wire [15:0] nxt_rem_row = r_rem_row - {13'd0, r_cur_nwords};
    wire [2:0]  nxt_tot_sat = (nxt_rem_tot[15:3] != 13'd0) ? 3'd7 : nxt_rem_tot[2:0];
    wire [2:0]  nxt_row_sat = (nxt_rem_row[15:3] != 13'd0) ? 3'd7 : nxt_rem_row[2:0];
    wire [2:0]  nxt_req_sat = (mode_2d && (nxt_row_sat < nxt_tot_sat)) ? nxt_row_sat : nxt_tot_sat;
    wire [4:0]  nxt_wide_idx = st_wide_wrap ? (st_next_wide_raw[4:0] - 5'd16) : st_next_wide_raw[4:0];
    // Note: if st_wide_wrap is true here, store_pf_valid was 1 and gets consumed, so
    // the newly promoted buffer has (16 - nxt_wide_idx) words available without pf.
    wire [5:0]  nxt_avail_wide = (!st_wide_wrap && store_pf_valid)
                               ? 6'd16
                               : (6'd16 - {1'b0, nxt_wide_idx});
    wire [2:0]  nxt_cap     = (nxt_avail_wide < {3'd0, nxt_max_bw}) ? nxt_avail_wide[2:0] : nxt_max_bw;
    wire [2:0]  nxt_nwords  = (nxt_req_sat < nxt_cap) ? nxt_req_sat : nxt_cap;
    wire [ADDR_W-1:0] nxt2_ext      = st_next_ext_contig + {27'd0, nxt_nwords, 2'b00};
    wire        nxt_xfer_end  = (nxt_rem_tot[15:3] == 13'd0) && (nxt_rem_tot[2:0] <= nxt_nwords);
    wire        nxt_row_end   = mode_2d && (nxt_rem_row[15:3] == 13'd0) && (nxt_rem_row[2:0] <= nxt_nwords);
    wire [5:0]  nxt2_wide_raw = {1'b0, nxt_wide_idx} + {3'd0, nxt_nwords};
    wire        nxt2_wrap     = (nxt2_wide_raw >= 6'd16);
    wire        nxt_pf_vld    = (!st_wide_wrap) && (store_pf_valid || (pf_state == ((SRAM_RD_LAT > 1) ? 2'd3 : 2'd2)));
    wire        nxt_burst_end = nxt_xfer_end || nxt_row_end || non_contig_1d
                              || (addr_lane_off(nxt2_ext[3:2]) != 3'd0)
                              || (nxt2_wrap && !nxt_pf_vld);
    // Constant-stride shifted store_wide_buf invariant:
    //   When !st_wide_wrap, store_wide_buf holds chunk words starting at
    //   BUS_WORDS * (st_next_wide_raw / BUS_WORDS), so nxt_dat_comb only needs a
    //   tiny 4:1 (BUS_WORDS=4), 2:1 (BUS_WORDS=2), or 1:1 (BUS_WORDS=1) mux on
    //   nxt_wide_idx[1:0] instead of a 16:1 mux across 608 bits.
    wire [DATA_W-1:0] nxt_dat_comb;
    reg raw_bank;
    generate
        if ((RAW_WIDE_Q != 0) && (ALIGN_16B != 0) && (BUS_WORDS == 4)) begin : g_req_raw4
            // S4 + raw 4x128b sub-bank order from u_act_pool: select starting 128b sub-bank directly
            assign req_dat_comb = (r_sram_addr[3:2] == 2'd0) ? sram_rdata_wide[127:  0]
                                : (r_sram_addr[3:2] == 2'd1) ? sram_rdata_wide[255:128]
                                : (r_sram_addr[3:2] == 2'd2) ? sram_rdata_wide[383:256]
                                                             : sram_rdata_wide[511:384];
        end else if (BUS_WORDS == 4) begin : g_req_sh4
            assign req_dat_comb = (req_loff[1:0] == 2'd0) ? sram_rdata_wide[127:0]
                                : (req_loff[1:0] == 2'd1) ? {sram_rdata_wide[95:0], 32'd0}
                                : (req_loff[1:0] == 2'd2) ? {sram_rdata_wide[63:0], 64'd0}
                                                          : {sram_rdata_wide[31:0], 96'd0};
        end else if (BUS_WORDS == 2) begin : g_req_sh2
            assign req_dat_comb = req_loff[0] ? {sram_rdata_wide[31:0], 32'd0}
                                              : sram_rdata_wide[63:0];
        end else begin : g_req_sh1
            assign req_dat_comb = sram_rdata_wide[31:0];
        end

        if ((RAW_WIDE_Q != 0) && (ALIGN_16B != 0) && (BUS_WORDS == 4)) begin : g_nxt_dat4_raw
            // S4 + raw 4x128b sub-bank order: index 128b chunk directly without shifting store_wide_buf
            wire [1:0]   nxt_sram_q_w = r_sram_addr[3:2] + 2'd1;
            wire [127:0] st_q_w = (nxt_sram_q_w == 2'd0) ? store_wide_buf[127:  0]
                                : (nxt_sram_q_w == 2'd1) ? store_wide_buf[255:128]
                                : (nxt_sram_q_w == 2'd2) ? store_wide_buf[383:256]
                                                         : store_wide_buf[511:384];
            wire [127:0] pf_q_w = (nxt_sram_q_w == 2'd0) ? store_pf_buf[127:  0]
                                : (nxt_sram_q_w == 2'd1) ? store_pf_buf[255:128]
                                : (nxt_sram_q_w == 2'd2) ? store_pf_buf[383:256]
                                                         : store_pf_buf[511:384];
            assign nxt_dat_comb = (raw_bank ^ st_wide_wrap) ? pf_q_w : st_q_w;
        end else if ((ALIGN_16B != 0) && (BUS_WORDS == 4)) begin : g_nxt_dat4_aligned
            // S4: every 128b store beat is 4-word aligned inside the 16-word SRAM beat
            assign nxt_dat_comb = st_wide_wrap ? store_pf_buf[127:0] : store_wide_buf[127:0];
        end else if (BUS_WORDS == 4) begin : g_nxt_dat4
            wire [95:0]  pf_head96  = store_pf_valid ? store_pf_buf[95:0] : 96'd0;
            wire [223:0] nxt_win224 = st_wide_wrap
                ? store_pf_buf[223:0]
                : (st_next_wide_raw[3:2] == 2'd3)
                    ? {pf_head96, store_wide_buf[127:0]}
                    : store_wide_buf[223:0];
            assign nxt_dat_comb = (nxt_wide_idx[1:0] == 2'd0) ? nxt_win224[127:0]  :
                                  (nxt_wide_idx[1:0] == 2'd1) ? nxt_win224[159:32] :
                                  (nxt_wide_idx[1:0] == 2'd2) ? nxt_win224[191:64] :
                                                                nxt_win224[223:96];
        end else if (BUS_WORDS == 2) begin : g_nxt_dat2
            wire [31:0] pf_head32 = store_pf_valid ? store_pf_buf[31:0] : 32'd0;
            wire [95:0] nxt_win96 = st_wide_wrap
                ? store_pf_buf[95:0]
                : (st_next_wide_raw[3:1] == 3'd7)
                    ? {pf_head32, store_wide_buf[63:0]}
                    : store_wide_buf[95:0];
            assign nxt_dat_comb = nxt_wide_idx[0] ? nxt_win96[95:32] : nxt_win96[63:0];
        end else begin : g_nxt_dat1
            assign nxt_dat_comb = st_wide_wrap ? store_pf_buf[31:0] : store_wide_buf[31:0];
        end
    endgenerate
    wire [SEL_W-1:0]  nxt_sel_comb = make_write_sel(nxt_loff, nxt_nwords);

    // Wishbone-B4 Rule 3.20: wb_cti_o is registered per beat via r_st_burst_end /
    // ld_burst_end so CTI never mutates mid-phase while waiting for wb_ack_i.
    assign wb_cti_o = (wb_cyc_o && wb_stb_o)
                    ? ((r_dir ? r_st_burst_end : ld_burst_end) ? 3'b111 : 3'b010)
                    : 3'b000;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            busy             <= 1'b0;
            done_pulse       <= 1'b0;
            xfer_count       <= 16'd0;
            wb_cyc_o         <= 1'b0;
            wb_stb_o         <= 1'b0;
            wb_we_o          <= 1'b0;
            wb_adr_o         <= {ADDR_W{1'b0}};
            wb_dat_o         <= {DATA_W{1'b0}};
            wb_sel_o         <= {SEL_W{1'b0}};
            sram_en          <= 1'b0;
            sram_we          <= {BUS_WORDS{1'b0}};
            sram_addr_o      <= {SRAM_ADDR_W{1'b0}};
            sram_wdata       <= {DATA_W{1'b0}};
            sram_wide_en     <= 1'b0;
            sram_wide_addr   <= {SRAM_ADDR_W{1'b0}};
            r_ext_addr       <= {ADDR_W{1'b0}};
            r_sram_addr      <= {SRAM_ADDR_W{1'b0}};
            r_xfer_len       <= 16'd0;
            r_rem_tot        <= 16'd0;
            r_rem_row        <= 16'd0;
            r_dir            <= 1'b0;
            r_stride         <= {ADDR_W{1'b0}};
            r_row_len        <= 16'd0;
            r_row_count      <= 16'd0;
            r_row_word_count    <= 16'd0;
            r_src_row_len       <= 16'd0;
            r_row_base          <= {ADDR_W{1'b0}};
            r_mode_2d           <= 1'b0;
            r_stride_non_contig <= 1'b0;
            store_pf_valid      <= 1'b0;
            pf_state         <= 2'd0;
            store_wide_idx   <= 5'd0;
            r_cur_nwords     <= 3'd1;
            r_st_burst_end   <= 1'b1;
            la_active        <= 1'b0;
            la_ext_addr      <= {ADDR_W{1'b0}};
            la_row_base      <= {ADDR_W{1'b0}};
            la_xfer_cnt      <= 16'd0;
            la_row_wcnt      <= 16'd0;
            la_rem_tot_r     <= 16'd0;
            la_rem_row_r     <= 16'd0;
            la_os_cnt        <= 3'd0;
            rd_burst_rem     <= 5'd0;
        end else begin
            done_pulse   <= 1'b0;
            sram_en      <= 1'b0;
            sram_we      <= {BUS_WORDS{1'b0}};
            sram_wide_en <= 1'b0;

            case (state)
                S_IDLE: begin
                    store_pf_valid <= 1'b0;
                    pf_state       <= 2'd0;
                    la_active      <= 1'b0;
                    la_os_cnt      <= 3'd0;
                    rd_burst_rem   <= 5'd0;
                    if (start && xfer_len != 16'd0) begin
                        busy             <= 1'b1;
                        r_ext_addr       <= ext_addr;
                        r_sram_addr      <= sram_addr;
                        r_xfer_len       <= xfer_len;
                        r_rem_tot        <= xfer_len;
                        r_rem_row        <= cfg_row_len;
                        r_dir               <= dir;
                        r_stride            <= (cfg_row_len != 16'd0) ? cfg_out_stride : 32'd0;
                        r_row_len           <= cfg_row_len;
                        r_row_count         <= cfg_row_count;
                        r_mode_2d           <= (cfg_row_len != 16'd0) && (cfg_row_count != 16'd0);
                        r_stride_non_contig <= (cfg_row_len != 16'd0) && (cfg_out_stride != 32'd0) && (cfg_out_stride != 32'd4);
                        r_src_row_len       <= cfg_src_row_len;
                        r_row_word_count <= 16'd0;
                        r_row_base       <= ext_addr;
                        xfer_count       <= 16'd0;
                        if (!dir) begin
                            wb_adr_o     <= align_ext_addr(ext_addr);
                            la_active    <= 1'b1;
                            la_ext_addr  <= ext_addr;
                            la_row_base  <= ext_addr;
                            la_xfer_cnt  <= 16'd0;
                            la_row_wcnt  <= 16'd0;
                            la_rem_tot_r <= xfer_len;
                            la_rem_row_r <= cfg_row_len;
                            state        <= S_LOAD;
                        end else begin
                            state <= S_STORE_RD;
                        end
                    end
                end

                // ─── LOAD path: MEM -> SRAM Port A ───
                S_LOAD: begin
                    if (abort) begin
                        wb_cyc_o     <= 1'b0;
                        wb_stb_o     <= 1'b0;
                        la_active    <= 1'b0;
                        la_os_cnt    <= 3'd0;
                        rd_burst_rem <= 5'd0;
                        state        <= S_DONE;
                    end else begin
                        wb_cyc_o <= 1'b1;
                        wb_stb_o <= 1'b1;
                        wb_we_o  <= 1'b0;
                        wb_sel_o <= {SEL_W{1'b1}};
                        wb_adr_o <= cur_aligned_addr;

                        // Step 4-Outstanding Lookahead Read Descriptor Walker
                        if (la_push) begin
                            la_xfer_cnt  <= la_xfer_cnt + {8'd0, la_burst_w};
                            la_rem_tot_r <= la_rem_tot_r - {8'd0, la_burst_w};
                            if (la_xfer_end) begin
                                la_active <= 1'b0;
                            end else if (la_row_end) begin
                                la_ext_addr  <= la_row_base + r_stride;
                                la_row_base  <= la_row_base + r_stride;
                                la_row_wcnt  <= 16'd0;
                                la_rem_row_r <= r_row_len;
                            end else if (non_contig_1d) begin
                                la_ext_addr  <= la_ext_addr + r_stride;
                                la_row_wcnt  <= la_row_wcnt + {8'd0, la_burst_w};
                                la_rem_row_r <= la_rem_row_r - {8'd0, la_burst_w};
                            end else begin
                                la_ext_addr  <= la_ext_addr + {22'd0, la_burst_w, 2'b00};
                                la_row_wcnt  <= la_row_wcnt + {8'd0, la_burst_w};
                                la_rem_row_r <= la_rem_row_r - {8'd0, la_burst_w};
                            end
                        end

                        case ({la_push, rd_burst_ret})
                            2'b10: la_os_cnt <= la_os_cnt + 3'd1;
                            2'b01: if (la_os_cnt != 3'd0) la_os_cnt <= la_os_cnt - 3'd1;
                            default: ;
                        endcase

                        if (wb_cyc_o && wb_stb_o && wb_ack_i) begin
                            rd_burst_rem <= rd_burst_ret ? 5'd0 : (cur_rd_rem - 5'd1);
                            sram_en      <= 1'b1;
                            sram_we      <= ld_sram_we_comb;
                            sram_addr_o  <= r_sram_addr;
                            sram_wdata   <= ld_wdata_pre;
                            r_sram_addr  <= r_sram_addr + {{(SRAM_ADDR_W-3){1'b0}}, ld_nwords};
                            xfer_count   <= xfer_count + {13'd0, ld_nwords};
                            r_rem_tot    <= r_rem_tot - {13'd0, ld_nwords};
                            r_row_word_count <= r_row_word_count + {13'd0, ld_nwords};
                            r_rem_row    <= r_rem_row - {13'd0, ld_nwords};

                            if (ld_row_end) begin
                                if (effective_src_len > r_row_len)
                                    r_sram_addr <= r_sram_addr
                                                 + {{(SRAM_ADDR_W-3){1'b0}}, ld_nwords}
                                                 + (effective_src_len - r_row_len);
                                r_ext_addr       <= r_row_base + r_stride;
                                r_row_base       <= r_row_base + r_stride;
                                r_row_count      <= r_row_count - 16'd1;
                                if (r_row_count == 16'd1)
                                    r_mode_2d    <= 1'b0;
                                r_row_word_count <= 16'd0;
                                r_rem_row        <= r_row_len;
                                wb_adr_o         <= align_ext_addr(r_row_base + r_stride);
                            end else if (non_contig_1d) begin
                                r_ext_addr <= r_ext_addr + r_stride;
                                wb_adr_o   <= align_ext_addr(r_ext_addr + r_stride);
                            end else begin
                                r_ext_addr <= r_ext_addr + {27'd0, ld_nwords, 2'b00};
                                wb_adr_o   <= align_ext_addr(r_ext_addr + {27'd0, ld_nwords, 2'b00});
                            end

                            if (ld_xfer_end) begin
                                wb_cyc_o     <= 1'b0;
                                wb_stb_o     <= 1'b0;
                                la_active    <= 1'b0;
                                la_os_cnt    <= 3'd0;
                                rd_burst_rem <= 5'd0;
                                state        <= S_DONE;
                            end else begin
                                wb_cyc_o <= 1'b1;
                                wb_stb_o <= 1'b1;
                                state    <= S_LOAD;
                            end
                        end
                    end
                end

                // ─── STORE path: OFM Wide Port B -> MEM ───
                S_STORE_RD: begin
                    store_pf_valid <= 1'b0;
                    pf_state       <= 2'd0;
                    if (abort) begin
                        state <= S_DONE;
                    end else begin
                        sram_wide_en   <= 1'b1;
                        sram_wide_addr <= r_sram_addr;
                        state          <= S_STORE_LATCH;
                    end
                end

                S_STORE_LATCH: begin
                    if (abort) begin
                        wb_cyc_o <= 1'b0;
                        wb_stb_o <= 1'b0;
                        state    <= S_DONE;
                    end else if (sram_wide_wait) begin
                        sram_wide_en <= 1'b1;
                    end else begin
                        state <= (SRAM_RD_LAT > 1) ? S_STORE_PIPE : S_STORE_REQ;
                    end
                end

                S_STORE_PIPE: begin
                    if (abort) begin
                        wb_cyc_o <= 1'b0;
                        wb_stb_o <= 1'b0;
                        state    <= S_DONE;
                    end else if (!sram_wide_pipe_wait) begin
                        state <= S_STORE_REQ;
                    end
                end

                S_STORE_REQ: begin
                    if (abort) begin
                        wb_cyc_o <= 1'b0;
                        wb_stb_o <= 1'b0;
                        state    <= S_DONE;
                    end else begin
                        store_wide_idx <= 5'd0;
                        r_cur_nwords   <= req_nwords;
                        r_st_burst_end <= req_burst_end;
                        wb_cyc_o       <= 1'b1;
                        wb_stb_o       <= 1'b1;
                        wb_we_o        <= 1'b1;
                        wb_adr_o       <= align_ext_addr(r_ext_addr);
                        wb_dat_o       <= req_dat_comb;
                        wb_sel_o       <= req_sel_comb;
                        state          <= S_STORE;
                    end
                end

                S_STORE: begin
                    if (abort) begin
                        wb_cyc_o       <= 1'b0;
                        wb_stb_o       <= 1'b0;
                        store_pf_valid <= 1'b0;
                        pf_state       <= 2'd0;
                        state          <= S_DONE;
                    end else begin
                        // Early 1-beat-ahead 512-bit prefetch (completes in 3-4 cycles,
                        // sustaining 0-bubble streaming even on 128-bit 4-word/cyc buses).
                        if (pf_state == 2'd0) begin
                            if (!store_pf_valid
                                && (store_wide_idx <= 5'd12)
                                && ({10'd0, rem_in_beat} < r_rem_tot)
                                && (!mode_2d || ({10'd0, rem_in_beat} < r_rem_row))) begin
                                sram_wide_en   <= 1'b1;
                                sram_wide_addr <= r_sram_addr + {{(SRAM_ADDR_W-6){1'b0}}, rem_in_beat};
                                pf_state       <= 2'd1;
                            end
                        end else if (pf_state == 2'd1) begin
                            if (sram_wide_wait)
                                sram_wide_en <= 1'b1;
                            else
                                pf_state <= 2'd2;
                        end else if ((SRAM_RD_LAT > 1) && (pf_state == 2'd2)) begin
                            if (!sram_wide_pipe_wait)
                                pf_state <= 2'd3;
                        end else begin
                            pf_state       <= 2'd0;
                            store_pf_valid <= 1'b1;
                        end

                        wb_cyc_o <= 1'b1;
                        wb_stb_o <= 1'b1;
                        wb_we_o  <= 1'b1;
                        wb_adr_o <= align_ext_addr(r_ext_addr);

                        if (wb_cyc_o && wb_stb_o && wb_ack_i) begin
                            r_sram_addr      <= r_sram_addr + {{(SRAM_ADDR_W-3){1'b0}}, r_cur_nwords};
                            xfer_count       <= xfer_count + {13'd0, r_cur_nwords};
                            r_rem_tot        <= r_rem_tot - {13'd0, r_cur_nwords};
                            r_row_word_count <= r_row_word_count + {13'd0, r_cur_nwords};
                            r_rem_row        <= r_rem_row - {13'd0, r_cur_nwords};

                            if (st_row_end) begin
                                if (effective_src_len > r_row_len)
                                    r_sram_addr <= r_sram_addr
                                                 + {{(SRAM_ADDR_W-3){1'b0}}, r_cur_nwords}
                                                 + (effective_src_len - r_row_len);
                                r_ext_addr       <= r_row_base + r_stride;
                                r_row_base       <= r_row_base + r_stride;
                                r_row_count      <= r_row_count - 16'd1;
                                if (r_row_count == 16'd1)
                                    r_mode_2d    <= 1'b0;
                                r_row_word_count <= 16'd0;
                                r_rem_row        <= r_row_len;
                            end else begin
                                r_ext_addr <= st_next_ext_contig;
                            end

                            if (st_xfer_end) begin
                                wb_cyc_o       <= 1'b0;
                                wb_stb_o       <= 1'b0;
                                store_pf_valid <= 1'b0;
                                pf_state       <= 2'd0;
                                state          <= S_DONE;
                            end else if (r_st_burst_end) begin
                                wb_cyc_o       <= 1'b0;
                                wb_stb_o       <= 1'b0;
                                store_pf_valid <= 1'b0;
                                pf_state       <= 2'd0;
                                state          <= S_STORE_RD;
                            end else begin
                                if (st_wide_wrap) begin
                                    store_pf_valid <= 1'b0;
                                end
                                store_wide_idx <= nxt_wide_idx;
                                r_cur_nwords   <= nxt_nwords;
                                r_st_burst_end <= nxt_burst_end;
                                wb_cyc_o       <= 1'b1;
                                wb_stb_o       <= 1'b1;
                                wb_adr_o       <= align_ext_addr(st_next_ext_contig);
                                wb_dat_o       <= nxt_dat_comb;
                                wb_sel_o       <= nxt_sel_comb;
                                state          <= S_STORE;
                            end
                        end
                    end
                end

                S_DONE: begin
                    busy       <= 1'b0;
                    done_pulse <= 1'b1;
                    wb_cyc_o   <= 1'b0;
                    wb_stb_o   <= 1'b0;
                    state      <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // Wide 512-bit store data buffers: intentionally omit async reset to keep
    // 1,024 pure-data FFs off the reset recovery tree (always written before read).
    // Constant BUS_WORDS-word right shift per S_STORE beat keeps nxt_dat_comb a
    // 4:1/2:1/1:1 mux without adding a variable shifter on the 512-bit register.
    wire store_buf_load_sram = (state == S_STORE_REQ) && !abort;
    wire store_buf_step      = (state == S_STORE) && !abort
                             && wb_cyc_o && wb_stb_o && wb_ack_i
                             && !st_xfer_end && !r_st_burst_end;
    wire store_pf_cap_en     = (state == S_STORE) && !abort
                             && ((SRAM_RD_LAT > 1) ? (pf_state == 2'd3) : pf_state[1]);
    generate
        if ((RAW_WIDE_Q != 0) && (ALIGN_16B != 0) && (BUS_WORDS == 4)) begin : g_st_buf_raw
            // Both banks load directly from SRAM. On wrap promote the
            // prefetched bank by swapping roles, not by copying 512 bits.
            // S_STORE_REQ always initializes bank 0 before the first ACK.
            always @(posedge clk) begin
                if (store_buf_load_sram)
                    raw_bank <= 1'b0;
                else if (store_buf_step && st_wide_wrap)
                    raw_bank <= ~raw_bank;
                if (store_buf_load_sram || (store_pf_cap_en && raw_bank))
                    store_wide_buf <= sram_rdata_wide;
                if (store_pf_cap_en && !raw_bank)
                    store_pf_buf <= sram_rdata_wide;
            end
        end else begin : g_st_buf_shift
            always @(posedge clk) begin
                if (store_buf_load_sram) begin
                    if (req_nwords == BUS_WORDS[2:0])
                        store_wide_buf <= {{DATA_W{1'b0}}, sram_rdata_wide[`SRAM_B_WIDTH-1:DATA_W]};
                    else
                        store_wide_buf <= sram_rdata_wide;
                end else if (store_buf_step) begin
                    if (st_wide_wrap)
                        store_wide_buf <= {{DATA_W{1'b0}}, store_pf_buf[`SRAM_B_WIDTH-1:DATA_W]};
                    else
                        store_wide_buf <= {{DATA_W{1'b0}}, store_wide_buf[`SRAM_B_WIDTH-1:DATA_W]};
                end
                if (store_pf_cap_en)
                    store_pf_buf <= sram_rdata_wide;
            end
        end
    endgenerate

endmodule
