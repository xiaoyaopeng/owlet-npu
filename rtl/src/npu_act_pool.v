// Open-NPU RTL — Unified Elastic Multi-Bank IFM / OFM / Weight SRAM Pool
// SPDX-License-Identifier: Apache-2.0
//
// Pools NUM_BANKS physical dual-port wide SRAM macros (default 5 x 32 KB =
// 160 KB, BANK_DEPTH = 8192 32-bit words each) into three dynamically sized,
// strictly disjoint, contiguous logical partitions:
//   - Partition 0 (p0, logical phys0): physical banks [0 .. p0_banks - 1]
//   - Partition 1 (p1, logical phys1): physical banks [p0_banks .. p2_base - 1]
//   - Partition 2 (p2, logical wgt):   physical banks [p2_base .. NUM_BANKS - 1]
//     where p2_base = NUM_BANKS - wgt_banks (p1_banks = p2_base - p0_banks).
//
// Per-layer software selects (p0_banks, wgt_banks) at zero stall cost:
//   - Default (p0_banks=1, wgt_banks=2): 32 KB IFM + 64 KB OFM + 64 KB WGT.
//   - Shallow activation-heavy layers shrink wgt_banks to 1 (32 KB),
//     donating 32 KB extra SRAM to IFM/OFM (up to 128 KB total act: 32:96, 64:64, 96:32).
//   - Deep weight-heavy layers expand wgt_banks to 3 (96 KB) with 32+32 KB act.
//
// Cross-bank straddle handling:
//   Port A (up to 4-word 128-bit DMA writes on p0/p1/p2) and Port B (16-word
//   512-bit reads on p0/p1/p2 plus byte-masked wide writes on p0/p1) split
//   accesses that straddle a BANK_DEPTH-word bank boundary across physical banks
//   k and k+1 within the same partition in a single clock cycle.

`include "npu_defines.vh"

module npu_act_pool #(
    parameter BANK_DEPTH  = 8192,
    parameter NUM_BANKS   = 5,
    parameter ADDR_W      = $clog2(NUM_BANKS * BANK_DEPTH),
    parameter BEAT_W      = `SRAM_B_WIDTH,
    parameter PORT_A_W    = 32,
    parameter RD_PIPE        = 0, // 1 = add 1-cycle registered Port B read output (2-cycle read latency for 200 MHz)
    parameter SHARED_B_WR    = 0, // 1 = p0_b_we and p1_b_we are mutually exclusive and share p0_b_wdata* (cuts 1x 512b rotator + 10x 512b mux)
    parameter SHARED_A_WR    = 0, // 1 = p0/p1/p2 Port A writes are mutually exclusive and share p0_a_wdata (hoists 1x 128b rotator for all NUM_BANKS x 4 sub-banks)
    parameter PRE_ROT_A      = 0, // 1 = p0_a_wdata is already pre-rotated by a_addr[1:0] at DMA FF output (0 LUTs before 160 BRAM DIBDI pins)
    parameter NO_SCALAR_B_WR = 0, // 1 = all Port B writes use non-zero b_wmask + b_wdata_wide (drops 512b wr_scalar mux)
    parameter WGT_ALIGN_64B  = `WGT_ALIGN_64B, // 1 = S1: p2 Port-B reads are 64B (16-word) aligned (drops p2 rotr512_w + p2 straddle)
    parameter CH_ALIGN_16B   = `CH_ALIGN_16B,  // 1 = 16B (4-word) aligned Port-B act/ofm (drops 2-cycle split + halves 512b rotators)
    parameter DMA_ALIGN_16B  = `DMA_ALIGN_16B, // 1 = S4: Port-A 128b accesses are 16B (4-word) aligned (drops Port-A straddle + sub-bank adders)
    parameter PORT_A_WR_ONLY = 0,              // 1 = Port A write-only (drops p*_a_rdata muxes; top bank always WGT-only -> 1W1R SDP)
    parameter MERGE_ACT_RD   = 0               // 1 = fold act_role_swap/act_rd_ofm inside pool: p0_b_rdata=comp (1x rotr512+p1buf), p1_b_rdata=dma (128b chunk rot only under S4)
)(
    input  wire                     clk,
    input  wire                     rst_n,

    // Dynamic partition split:
    //   p0 owns [0 .. p0_banks-1]
    //   p1 owns [p0_banks .. NUM_BANKS-wgt_banks-1]
    //   p2 owns [NUM_BANKS-wgt_banks .. NUM_BANKS-1]
    input  wire [3:0]               p0_banks,
    input  wire [3:0]               wgt_banks,

    // ─── Partition 0 (Logical phys0) ───
    input  wire                     p0_a_en,
    input  wire [(PORT_A_W/32)-1:0] p0_a_we,
    input  wire [ADDR_W-1:0]        p0_a_addr,
    input  wire [PORT_A_W-1:0]      p0_a_wdata,
    output wire [31:0]              p0_a_rdata,

    input  wire                     p0_b_en,
    input  wire                     p0_b_we,
    input  wire [ADDR_W-1:0]        p0_b_addr,
    input  wire [31:0]              p0_b_wdata,
    input  wire [BEAT_W/8-1:0]      p0_b_wmask,
    input  wire [BEAT_W-1:0]        p0_b_wdata_wide,
    output wire [BEAT_W-1:0]        p0_b_rdata,

    // ─── Partition 1 (Logical phys1) ───
    input  wire                     p1_a_en,
    input  wire [(PORT_A_W/32)-1:0] p1_a_we,
    input  wire [ADDR_W-1:0]        p1_a_addr,
    input  wire [PORT_A_W-1:0]      p1_a_wdata,
    output wire [31:0]              p1_a_rdata,

    input  wire                     p1_b_en,
    input  wire                     p1_b_we,
    input  wire [ADDR_W-1:0]        p1_b_addr,
    input  wire [31:0]              p1_b_wdata,
    input  wire [BEAT_W/8-1:0]      p1_b_wmask,
    input  wire [BEAT_W-1:0]        p1_b_wdata_wide,
    output wire [BEAT_W-1:0]        p1_b_rdata,

    // ─── Partition 2 (Logical Weight SRAM: Port A R/W + Port B 512b Read) ───
    input  wire                     p2_a_en,
    input  wire [(PORT_A_W/32)-1:0] p2_a_we,
    input  wire [ADDR_W-1:0]        p2_a_addr,
    input  wire [PORT_A_W-1:0]      p2_a_wdata,
    output wire [31:0]              p2_a_rdata,

    input  wire                     p2_b_en,
    input  wire [ADDR_W-1:0]        p2_b_addr,
    output wire [BEAT_W-1:0]        p2_b_rdata,

    // ─── 4x128-bit Non-16B-Aligned 2-Cycle Split Handshake ───
    // When `ifdef SYNTHESIS, a non-16B-aligned Port-B read (or >52B write) asserts
    // p*_b_busy for 1 cycle while Pass 2 fetches/commits the tail 1..3 words.
    // Callers assert p*_b_freeze on the other partitions to hold their pipelines
    // in lockstep for that single cycle.
    input  wire                     p0_b_freeze,
    input  wire                     p1_b_freeze,
    input  wire                     p2_b_freeze,
    output wire                     p0_b_busy,
    output wire                     p1_b_busy,
    output wire                     p2_b_busy,

    // ─── Merged Compute/DMA Port-B Read Control (used when MERGE_ACT_RD=1) ───
    input  wire                     act_role_swap,
    input  wire                     comp_rd_en,
    input  wire                     comp_rd_ofm,
    input  wire                     dma_rd_en
);

    localparam BANK_OFF_W   = $clog2(BANK_DEPTH); // 13 for 8192 words
    localparam PORT_A_WORDS = PORT_A_W / 32;
    localparam BEAT_WORDS   = BEAT_W / 32;        // 16 for 512-bit Port B
    localparam BEAT_BYTES   = BEAT_W / 8;         // 64
`ifdef SYNTHESIS
    localparam USE_EXT_ROT  = (BEAT_WORDS == 16) && ((BANK_DEPTH % 16) == 0) && (BANK_DEPTH >= 32);
`else
    localparam USE_EXT_ROT  = 0;
`endif
    localparam USE_WGT_A64  = USE_EXT_ROT && (WGT_ALIGN_64B != 0);
    localparam USE_ACT_A16  = USE_EXT_ROT && (CH_ALIGN_16B  != 0);
    localparam USE_ALIGN_A4 = USE_EXT_ROT && (DMA_ALIGN_16B != 0) && (PORT_A_WORDS == 4);
    localparam USE_MERGE_RD = USE_EXT_ROT && (MERGE_ACT_RD != 0) && USE_ALIGN_A4;
    wire _unused_merge_rd = &{1'b0, act_role_swap, comp_rd_en, comp_rd_ofm, dma_rd_en};

    // 4-stage barrel rotators (16-word 512-bit data / 16-nibble 64-bit byte mask)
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

    function [63:0] rotl64_n;
        input [63:0] din;
        input [3:0]  sh;
        reg   [63:0] s0, s1, s2;
        begin
            s0       = sh[0] ? {din[59:0], din[63:60]} : din;
            s1       = sh[1] ? { s0[55:0],  s0[63:56]} : s0;
            s2       = sh[2] ? { s1[47:0],  s1[63:48]} : s1;
            rotl64_n = sh[3] ? { s2[31:0],  s2[63:32]} : s2;
        end
    endfunction

    function [511:0] rotr512_w;
        input [511:0] din;
        input [3:0]   sh;
        reg   [511:0] s0, s1, s2;
        begin
            s0        = sh[0] ? {din[31:0],  din[511:32]}  : din;
            s1        = sh[1] ? { s0[63:0],   s0[511:64]}  : s0;
            s2        = sh[2] ? { s1[127:0],  s1[511:128]} : s1;
            rotr512_w = sh[3] ? { s2[255:0],  s2[511:256]} : s2;
        end
    endfunction

    // 128-bit chunk-only rotators (2 stages instead of 4; used by S4 DMA and CH_ALIGN_16B)
    function [511:0] rotr512_q;
        input [511:0] din;
        input [1:0]   qsh;
        reg   [511:0] s0;
        begin
            s0        = qsh[0] ? {din[127:0], din[511:128]} : din;
            rotr512_q = qsh[1] ? { s0[255:0],  s0[511:256]} : s0;
        end
    endfunction

    function [511:0] rotl512_q;
        input [511:0] din;
        input [1:0]   qsh;
        reg   [511:0] s0;
        begin
            s0        = qsh[0] ? {din[383:0], din[511:384]} : din;
            rotl512_q = qsh[1] ? { s0[255:0],  s0[511:256]} : s0;
        end
    endfunction

    function [63:0] rotl64_q;
        input [63:0] din;
        input [1:0]  qsh;
        reg   [63:0] s0;
        begin
            s0       = qsh[0] ? {din[47:0], din[63:48]} : din;
            rotl64_q = qsh[1] ? { s0[31:0],  s0[63:32]} : s0;
        end
    endfunction

    // 4x128-bit Pass-1 / Pass-2 split helpers for non-16B-aligned Port-B writes
    function [63:0] split_keep_wm;
        input [63:0] wm;
        input [1:0]  k;
        begin
            case (k)
                2'd1:    split_keep_wm = {4'h0,    wm[59:0]};
                2'd2:    split_keep_wm = {8'h00,   wm[55:0]};
                2'd3:    split_keep_wm = {12'h000, wm[51:0]};
                default: split_keep_wm = wm;
            endcase
        end
    endfunction

    function [11:0] split_tail_wm;
        input [63:0] wm;
        input [1:0]  k;
        begin
            case (k)
                2'd1:    split_tail_wm = {8'd0, wm[63:60]};
                2'd2:    split_tail_wm = {4'd0, wm[63:56]};
                2'd3:    split_tail_wm =        wm[63:52];
                default: split_tail_wm = 12'd0;
            endcase
        end
    endfunction

    function [95:0] split_tail_wd;
        input [511:0] wd;
        input [1:0]   k;
        begin
            case (k)
                2'd1:    split_tail_wd = {64'd0, wd[511:480]};
                2'd2:    split_tail_wd = {32'd0, wd[511:448]};
                2'd3:    split_tail_wd =         wd[511:416];
                default: split_tail_wd = 96'd0;
            endcase
        end
    endfunction

    function [511:0] merge_p1_p2;
        input [479:0] p1;
        input [95:0]  p2;
        input [1:0]   k;
        begin
            case (k)
                2'd1:    merge_p1_p2 = {p2[31:0], p1[479:0]};
                2'd2:    merge_p1_p2 = {p2[63:0], p1[447:0]};
                2'd3:    merge_p1_p2 = {p2[95:0], p1[415:0]};
                default: merge_p1_p2 = {32'd0,    p1[479:0]};
            endcase
        end
    endfunction

    wire [3:0] p2_banks = wgt_banks;
    wire [3:0] p2_base  = NUM_BANKS[3:0] - p2_banks;
    wire [3:0] p1_banks = p2_base - p0_banks;

    // ─── 4x128-bit Port-B Pass-1 / Pass-2 Split State Machines ───
    reg               r_p0_p2_act,   r_p1_p2_act,   r_p2_p2_act;
    reg               r_p0_p2_we,    r_p1_p2_we;
    reg               r_p0_p2_oob,   r_p1_p2_oob,   r_p2_p2_oob;
    reg [ADDR_W-1:0]  r_p0_p2_addr,  r_p1_p2_addr,  r_p2_p2_addr;
    reg [1:0]         r_p0_p2_k,     r_p1_p2_k,     r_p2_p2_k;
    reg [11:0]        r_p0_p2_wm,    r_p1_p2_wm;
    reg [95:0]        r_p0_p2_wd,    r_p1_p2_wd;
    reg               r_p0_p2_merge, r_p1_p2_merge, r_p2_p2_merge;
    reg [1:0]         r_p0_p2_mk,    r_p1_p2_mk,    r_p2_p2_mk;

    wire [BEAT_W-1:0] p0_wd_src = p0_b_wdata_wide;
    wire [BEAT_W-1:0] p1_wd_src = SHARED_B_WR ? p0_b_wdata_wide : p1_b_wdata_wide;

    wire [11:0]       p0_tail_wm_w = split_tail_wm(p0_b_wmask, p0_b_addr[1:0]);
    wire [11:0]       p1_tail_wm_w = split_tail_wm(p1_b_wmask, p1_b_addr[1:0]);
    wire [ADDR_W:0]   p0_p2_ext_w  = {1'b0, p0_b_addr[ADDR_W-1:2], 2'b00} + {{(ADDR_W-4){1'b0}}, 5'd16};
    wire [ADDR_W:0]   p1_p2_ext_w  = {1'b0, p1_b_addr[ADDR_W-1:2], 2'b00} + {{(ADDR_W-4){1'b0}}, 5'd16};
    wire [ADDR_W:0]   p2_p2_ext_w  = {1'b0, p2_b_addr[ADDR_W-1:2], 2'b00} + {{(ADDR_W-4){1'b0}}, 5'd16};

    wire p0_start_p2_w = USE_EXT_ROT && (!USE_ACT_A16) && (!r_p0_p2_act) && (!p0_b_freeze) && p0_b_en
                      && (p0_b_addr[1:0] != 2'b00)
                      && (p0_b_we ? (|p0_tail_wm_w) : 1'b1);
    wire p1_start_p2_w = USE_EXT_ROT && (!USE_ACT_A16) && (!r_p1_p2_act) && (!p1_b_freeze) && p1_b_en
                      && (p1_b_addr[1:0] != 2'b00)
                      && (p1_b_we ? (|p1_tail_wm_w) : 1'b1);
    wire p2_start_p2_w = USE_EXT_ROT && (!USE_WGT_A64) && (!r_p2_p2_act) && (!p2_b_freeze) && p2_b_en
                      && (p2_b_addr[1:0] != 2'b00);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_p0_p2_act   <= 1'b0;
            r_p0_p2_we    <= 1'b0;
            r_p0_p2_oob   <= 1'b0;
            r_p0_p2_addr  <= {ADDR_W{1'b0}};
            r_p0_p2_k     <= 2'd0;
            r_p0_p2_wm    <= 12'd0;
            r_p0_p2_wd    <= 96'd0;
            r_p0_p2_merge <= 1'b0;
            r_p0_p2_mk    <= 2'd0;
            r_p1_p2_act   <= 1'b0;
            r_p1_p2_we    <= 1'b0;
            r_p1_p2_oob   <= 1'b0;
            r_p1_p2_addr  <= {ADDR_W{1'b0}};
            r_p1_p2_k     <= 2'd0;
            r_p1_p2_wm    <= 12'd0;
            r_p1_p2_wd    <= 96'd0;
            r_p1_p2_merge <= 1'b0;
            r_p1_p2_mk    <= 2'd0;
            r_p2_p2_act   <= 1'b0;
            r_p2_p2_oob   <= 1'b0;
            r_p2_p2_addr  <= {ADDR_W{1'b0}};
            r_p2_p2_k     <= 2'd0;
            r_p2_p2_merge <= 1'b0;
            r_p2_p2_mk    <= 2'd0;
        end else if (USE_EXT_ROT) begin
            if (r_p0_p2_act) begin
                r_p0_p2_act   <= 1'b0;
                r_p0_p2_merge <= !r_p0_p2_we;
                r_p0_p2_mk    <= r_p0_p2_k;
            end else if (!p0_b_freeze) begin
                r_p0_p2_merge <= 1'b0;
                if (p0_start_p2_w) begin
                    r_p0_p2_act  <= 1'b1;
                    r_p0_p2_we   <= p0_b_we;
                    r_p0_p2_oob  <= p0_p2_ext_w[ADDR_W];
                    r_p0_p2_addr <= p0_p2_ext_w[ADDR_W-1:0];
                    r_p0_p2_k    <= p0_b_addr[1:0];
                    r_p0_p2_wm   <= p0_tail_wm_w;
                    r_p0_p2_wd   <= split_tail_wd(p0_wd_src, p0_b_addr[1:0]);
                end
            end

            if (r_p1_p2_act) begin
                r_p1_p2_act   <= 1'b0;
                r_p1_p2_merge <= !r_p1_p2_we;
                r_p1_p2_mk    <= r_p1_p2_k;
            end else if (!p1_b_freeze) begin
                r_p1_p2_merge <= 1'b0;
                if (p1_start_p2_w) begin
                    r_p1_p2_act  <= 1'b1;
                    r_p1_p2_we   <= p1_b_we;
                    r_p1_p2_oob  <= p1_p2_ext_w[ADDR_W];
                    r_p1_p2_addr <= p1_p2_ext_w[ADDR_W-1:0];
                    r_p1_p2_k    <= p1_b_addr[1:0];
                    r_p1_p2_wm   <= p1_tail_wm_w;
                    r_p1_p2_wd   <= split_tail_wd(p1_wd_src, p1_b_addr[1:0]);
                end
            end

            if (!USE_WGT_A64) begin
                if (r_p2_p2_act) begin
                    r_p2_p2_act   <= 1'b0;
                    r_p2_p2_merge <= 1'b1;
                    r_p2_p2_mk    <= r_p2_p2_k;
                end else if (!p2_b_freeze) begin
                    r_p2_p2_merge <= 1'b0;
                    if (p2_start_p2_w) begin
                        r_p2_p2_act  <= 1'b1;
                        r_p2_p2_oob  <= p2_p2_ext_w[ADDR_W];
                        r_p2_p2_addr <= p2_p2_ext_w[ADDR_W-1:0];
                        r_p2_p2_k    <= p2_b_addr[1:0];
                    end
                end
            end
        end
    end

    assign p0_b_busy = (USE_EXT_ROT && !USE_ACT_A16) ? r_p0_p2_act : 1'b0;
    assign p1_b_busy = (USE_EXT_ROT && !USE_ACT_A16) ? r_p1_p2_act : 1'b0;
    assign p2_b_busy = (USE_EXT_ROT && !USE_WGT_A64) ? r_p2_p2_act : 1'b0;

    // Effective Port-B inputs after Pass-2 mux & freeze gating
    wire                  p0_b_en_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? 1'b1 : (p0_b_en && !p0_b_freeze);
    wire                  p0_b_we_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? r_p0_p2_we : (p0_b_we && !p0_b_freeze);
    wire [ADDR_W-1:0]     p0_b_addr_eff = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? r_p0_p2_addr : p0_b_addr;
    wire                  p0_b_oob_eff  = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? r_p0_p2_oob  : 1'b0;
    wire [BEAT_BYTES-1:0] p0_b_wm_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? (r_p0_p2_we ? {52'd0, r_p0_p2_wm} : {BEAT_BYTES{1'b0}})
                                        : (USE_EXT_ROT && !USE_ACT_A16) ? split_keep_wm(p0_b_wmask, p0_b_addr[1:0])
                                        : p0_b_wmask;
    wire [BEAT_W-1:0]     p0_b_wd_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? {416'd0, r_p0_p2_wd} : p0_wd_src;
    wire                  p0_b_sc_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p0_p2_act) ? 1'b0 : (p0_b_we && !p0_b_freeze && (p0_b_wmask == {BEAT_BYTES{1'b0}}));

    wire                  p1_b_en_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? 1'b1 : (p1_b_en && !p1_b_freeze);
    wire                  p1_b_we_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? r_p1_p2_we : (p1_b_we && !p1_b_freeze);
    wire [ADDR_W-1:0]     p1_b_addr_eff = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? r_p1_p2_addr : p1_b_addr;
    wire                  p1_b_oob_eff  = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? r_p1_p2_oob  : 1'b0;
    wire [BEAT_BYTES-1:0] p1_b_wm_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? (r_p1_p2_we ? {52'd0, r_p1_p2_wm} : {BEAT_BYTES{1'b0}})
                                        : (USE_EXT_ROT && !USE_ACT_A16) ? split_keep_wm(p1_b_wmask, p1_b_addr[1:0])
                                        : p1_b_wmask;
    wire [BEAT_W-1:0]     p1_b_wd_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? {416'd0, r_p1_p2_wd} : p1_wd_src;
    wire                  p1_b_sc_eff   = (USE_EXT_ROT && !USE_ACT_A16 && r_p1_p2_act) ? 1'b0 : (p1_b_we && !p1_b_freeze && (p1_b_wmask == {BEAT_BYTES{1'b0}}));

    wire                  p2_b_en_eff   = (USE_EXT_ROT && !USE_WGT_A64 && r_p2_p2_act) ? 1'b1 : (p2_b_en && !p2_b_freeze);
    wire [ADDR_W-1:0]     p2_b_addr_eff = (USE_EXT_ROT && !USE_WGT_A64 && r_p2_p2_act) ? r_p2_p2_addr : p2_b_addr;
    wire                  p2_b_oob_eff  = (USE_EXT_ROT && !USE_WGT_A64 && r_p2_p2_act) ? r_p2_p2_oob  : 1'b0;

    // Zero-extended 32-bit addresses avoid zero-width replication for any ADDR_W
    wire [31:0] p0_a_addr32 = {{(32-ADDR_W){1'b0}}, p0_a_addr};
    wire [31:0] p1_a_addr32 = {{(32-ADDR_W){1'b0}}, p1_a_addr};
    wire [31:0] p2_a_addr32 = {{(32-ADDR_W){1'b0}}, p2_a_addr};
    wire [31:0] p0_b_addr32 = {{(32-ADDR_W){1'b0}}, p0_b_addr_eff};
    wire [31:0] p1_b_addr32 = {{(32-ADDR_W){1'b0}}, p1_b_addr_eff};
    wire [31:0] p2_b_addr32 = {{(32-ADDR_W){1'b0}}, p2_b_addr_eff};

    // ─── Partition 0 Port A address decode & straddle ───
    wire [BANK_OFF_W-1:0] p0_a_off      = p0_a_addr[BANK_OFF_W-1:0];
    wire [3:0]            p0_a_lbank    = p0_a_addr32[BANK_OFF_W +: 4];
    wire                  p0_a_valid    = (p0_a_lbank < p0_banks);
    wire                  p0_a_nxt_ok   = ((p0_a_lbank + 4'd1) < p0_banks);
    wire [3:0]            p0_a_phys     = p0_a_lbank;
    wire [3:0]            p0_a_phys_nxt = p0_a_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p0_a_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p0_a_off};
    wire                  p0_a_straddle = (!USE_ALIGN_A4) && (PORT_A_WORDS > 1)
                                       && p0_a_en && (|p0_a_we) && p0_a_valid && p0_a_nxt_ok
                                       && ({1'b0, p0_a_off} + PORT_A_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [2:0]            p0_a_head_n   = p0_a_rem[2:0];
    wire [(PORT_A_W/32)-1:0] p0_a_we_tail = p0_a_we >> p0_a_head_n;
    wire [PORT_A_W-1:0]      p0_a_wd_tail = p0_a_wdata >> {p0_a_head_n, 5'd0};

    // ─── Partition 1 Port A address decode & straddle ───
    wire [BANK_OFF_W-1:0] p1_a_off      = p1_a_addr[BANK_OFF_W-1:0];
    wire [3:0]            p1_a_lbank    = p1_a_addr32[BANK_OFF_W +: 4];
    wire                  p1_a_valid    = (p1_a_lbank < p1_banks);
    wire                  p1_a_nxt_ok   = ((p1_a_lbank + 4'd1) < p1_banks);
    wire [3:0]            p1_a_phys     = p0_banks + p1_a_lbank;
    wire [3:0]            p1_a_phys_nxt = p0_banks + p1_a_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p1_a_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p1_a_off};
    wire                  p1_a_straddle = (!USE_ALIGN_A4) && (PORT_A_WORDS > 1)
                                       && p1_a_en && (|p1_a_we) && p1_a_valid && p1_a_nxt_ok
                                       && ({1'b0, p1_a_off} + PORT_A_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [2:0]            p1_a_head_n   = p1_a_rem[2:0];
    wire [(PORT_A_W/32)-1:0] p1_a_we_tail = p1_a_we >> p1_a_head_n;
    wire [PORT_A_W-1:0]      p1_a_wd_tail = p1_a_wdata >> {p1_a_head_n, 5'd0};

    // ─── Partition 2 (Weight) Port A address decode & straddle ───
    wire [BANK_OFF_W-1:0] p2_a_off      = p2_a_addr[BANK_OFF_W-1:0];
    wire [3:0]            p2_a_lbank    = p2_a_addr32[BANK_OFF_W +: 4];
    wire                  p2_a_valid    = (p2_a_lbank < p2_banks);
    wire                  p2_a_nxt_ok   = ((p2_a_lbank + 4'd1) < p2_banks);
    wire [3:0]            p2_a_phys     = p2_base + p2_a_lbank;
    wire [3:0]            p2_a_phys_nxt = p2_base + p2_a_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p2_a_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p2_a_off};
    wire                  p2_a_straddle = (!USE_ALIGN_A4) && (PORT_A_WORDS > 1)
                                       && p2_a_en && (|p2_a_we) && p2_a_valid && p2_a_nxt_ok
                                       && ({1'b0, p2_a_off} + PORT_A_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [2:0]            p2_a_head_n   = p2_a_rem[2:0];
    wire [(PORT_A_W/32)-1:0] p2_a_we_tail = p2_a_we >> p2_a_head_n;
    wire [PORT_A_W-1:0]      p2_a_wd_tail = p2_a_wdata >> {p2_a_head_n, 5'd0};

    // Hoisted single Port-A word-rotator shared across all NUM_BANKS x 4 sub-banks.
    // Because BANK_DEPTH is a multiple of PORT_A_WORDS, (sb - off) mod PORT_A_WORDS
    // is identical for both the primary bank and the straddled secondary bank.
    localparam USE_EXT_ROT_A = USE_EXT_ROT && (SHARED_A_WR != 0) && ((BANK_DEPTH % PORT_A_WORDS) == 0);
    wire [PORT_A_W-1:0] shared_a_wd_rot;
    generate
        if (USE_EXT_ROT_A) begin : gen_ext_rot_a
            if ((PRE_ROT_A != 0) || USE_ALIGN_A4) begin : g_rota_pre
                assign shared_a_wd_rot = p0_a_wdata;
            end else begin : g_rota_int
                wire [1:0] wr_a_rot = p0_a_en ? p0_a_off[1:0]
                                    : p1_a_en ? p1_a_off[1:0]
                                              : p2_a_off[1:0];
                if (PORT_A_WORDS == 4) begin : g_rota4
                    wire [127:0] ra_s0 = wr_a_rot[0] ? {p0_a_wdata[95:0], p0_a_wdata[127:96]} : p0_a_wdata;
                    assign shared_a_wd_rot = wr_a_rot[1] ? {ra_s0[63:0], ra_s0[127:64]} : ra_s0;
                end else if (PORT_A_WORDS == 2) begin : g_rota2
                    assign shared_a_wd_rot = wr_a_rot[0] ? {p0_a_wdata[31:0], p0_a_wdata[63:32]} : p0_a_wdata;
                end else begin : g_rota1
                    assign shared_a_wd_rot = p0_a_wdata;
                end
            end
        end else begin : gen_no_ext_rot_a
            assign shared_a_wd_rot = {PORT_A_W{1'b0}};
        end
    endgenerate

    localparam BANK_IS_POW2 = (BANK_DEPTH == (1 << BANK_OFF_W));

    // ─── Partition 0 Port B address decode & straddle ───
    wire [BANK_OFF_W-1:0] p0_b_off      = p0_b_addr_eff[BANK_OFF_W-1:0];
    wire [3:0]            p0_b_lbank    = p0_b_addr32[BANK_OFF_W +: 4];
    wire                  p0_b_valid    = (!p0_b_oob_eff) && (p0_b_lbank < p0_banks);
    wire                  p0_b_nxt_ok   = (!p0_b_oob_eff) && ((p0_b_lbank + 4'd1) < p0_banks);
    wire [3:0]            p0_b_phys     = p0_b_lbank;
    wire [3:0]            p0_b_phys_nxt = p0_b_lbank + 4'd1;
    // Under 4x128-bit (USE_EXT_ROT), sub-bank sb_4 carries into bank k+1 iff sb_4 < off[3:2].
    wire                  p0_b_tail_hit = USE_EXT_ROT
                                       ? (BANK_IS_POW2
                                          ? ((&p0_b_off[BANK_OFF_W-1:4]) && (|p0_b_off[3:2]))
                                          : ({1'b0, p0_b_off[BANK_OFF_W-1:2], 2'b00} + BEAT_WORDS[BANK_OFF_W:0]
                                             > BANK_DEPTH[BANK_OFF_W:0]))
                                       : (BANK_IS_POW2
                                          ? ((&p0_b_off[BANK_OFF_W-1:4]) && (|p0_b_off[3:0]))
                                          : ({1'b0, p0_b_off} + BEAT_WORDS[BANK_OFF_W:0]
                                             > BANK_DEPTH[BANK_OFF_W:0]));
    wire                  p0_b_straddle = p0_b_en_eff && p0_b_valid && p0_b_nxt_ok && p0_b_tail_hit;

    // ─── Partition 1 Port B address decode & straddle ───
    wire [BANK_OFF_W-1:0] p1_b_off      = p1_b_addr_eff[BANK_OFF_W-1:0];
    wire [3:0]            p1_b_lbank    = p1_b_addr32[BANK_OFF_W +: 4];
    wire                  p1_b_valid    = (!p1_b_oob_eff) && (p1_b_lbank < p1_banks);
    wire                  p1_b_nxt_ok   = (!p1_b_oob_eff) && ((p1_b_lbank + 4'd1) < p1_banks);
    wire [3:0]            p1_b_phys     = p0_banks + p1_b_lbank;
    wire [3:0]            p1_b_phys_nxt = p0_banks + p1_b_lbank + 4'd1;
    wire                  p1_b_tail_hit = USE_EXT_ROT
                                       ? (BANK_IS_POW2
                                          ? ((&p1_b_off[BANK_OFF_W-1:4]) && (|p1_b_off[3:2]))
                                          : ({1'b0, p1_b_off[BANK_OFF_W-1:2], 2'b00} + BEAT_WORDS[BANK_OFF_W:0]
                                             > BANK_DEPTH[BANK_OFF_W:0]))
                                       : (BANK_IS_POW2
                                          ? ((&p1_b_off[BANK_OFF_W-1:4]) && (|p1_b_off[3:0]))
                                          : ({1'b0, p1_b_off} + BEAT_WORDS[BANK_OFF_W:0]
                                             > BANK_DEPTH[BANK_OFF_W:0]));
    wire                  p1_b_straddle = p1_b_en_eff && p1_b_valid && p1_b_nxt_ok && p1_b_tail_hit;

    // ─── Partition 2 (Weight) Port B read-only decode & straddle ───
    wire [BANK_OFF_W-1:0] p2_b_off      = p2_b_addr_eff[BANK_OFF_W-1:0];
    wire [3:0]            p2_b_lbank    = p2_b_addr32[BANK_OFF_W +: 4];
    wire                  p2_b_valid    = (!p2_b_oob_eff) && (p2_b_lbank < p2_banks);
    wire                  p2_b_nxt_ok   = (!p2_b_oob_eff) && ((p2_b_lbank + 4'd1) < p2_banks);
    wire [3:0]            p2_b_phys     = p2_base + p2_b_lbank;
    wire [3:0]            p2_b_phys_nxt = p2_base + p2_b_lbank + 4'd1;
    wire                  p2_b_tail_hit = USE_WGT_A64 ? 1'b0
                                       : USE_EXT_ROT
                                       ? (BANK_IS_POW2
                                          ? ((&p2_b_off[BANK_OFF_W-1:4]) && (|p2_b_off[3:2]))
                                          : ({1'b0, p2_b_off[BANK_OFF_W-1:2], 2'b00} + BEAT_WORDS[BANK_OFF_W:0]
                                             > BANK_DEPTH[BANK_OFF_W:0]))
                                       : (BANK_IS_POW2
                                          ? ((&p2_b_off[BANK_OFF_W-1:4]) && (|p2_b_off[3:0]))
                                          : ({1'b0, p2_b_off} + BEAT_WORDS[BANK_OFF_W:0]
                                             > BANK_DEPTH[BANK_OFF_W:0]));
    wire                  p2_b_straddle = (!USE_WGT_A64) && p2_b_en_eff && p2_b_valid && p2_b_nxt_ok && p2_b_tail_hit;

    // Port B pre-prepared write data & masks (hoisted rotation in SYNTHESIS mode)
    wire [BEAT_BYTES-1:0] p0_b_wm_pri, p0_b_wm_sec;
    wire [BEAT_W-1:0]     p0_b_wd_pri, p0_b_wd_sec;
    wire [BEAT_BYTES-1:0] p1_b_wm_pri, p1_b_wm_sec;
    wire [BEAT_W-1:0]     p1_b_wd_pri, p1_b_wd_sec;
    wire [3:0]            p0_b_meta, p1_b_meta, p2_b_meta;

    generate
        if (USE_EXT_ROT && SHARED_B_WR) begin : gen_ext_rot_prep_shared
            wire [3:0]   p0_b_rot   = p0_b_off[3:0];
            wire [3:0]   p1_b_rot   = p1_b_off[3:0];
            wire [3:0]   p2_b_rot   = p2_b_off[3:0];
            wire [3:0]   wr_b_rot   = p0_b_we_eff ? p0_b_rot    : p1_b_rot;
            wire [63:0]  wr_b_wm_in = p0_b_we_eff ? p0_b_wm_eff : p1_b_wm_eff;
            // Both ports use p0_wd_src. A split's second pass enables at
            // most the low 12 bytes before rotation; the rest are masked.
            wire [511:0] wr_b_wd_in = {p0_wd_src[511:96],
                                       p0_b_we_eff ? p0_b_wd_eff[95:0] : p1_b_wd_eff[95:0]};

            wire [511:0] wr_wd_rot  = USE_ACT_A16 ? rotl512_q(wr_b_wd_in, wr_b_rot[3:2])
                                                  : rotl512_w(wr_b_wd_in, wr_b_rot);
            wire [63:0]  wr_wm_rot  = USE_ACT_A16 ? rotl64_q(wr_b_wm_in,  wr_b_rot[3:2])
                                                  : rotl64_n(wr_b_wm_in,  wr_b_rot);
            wire         wr_scalar  = (NO_SCALAR_B_WR != 0)
                                    ? 1'b0
                                    : (p0_b_sc_eff || p1_b_sc_eff);

            assign p0_b_wd_sec = wr_wd_rot;
            assign p1_b_wd_sec = wr_wd_rot;

            genvar sb_m;
            for (sb_m = 0; sb_m < 16; sb_m = sb_m + 1) begin : g_sec_mask
                wire [31:0] wd_m = wr_scalar ? p0_b_wdata : wr_wd_rot[32*sb_m +: 32];
                wire [3:0]  wm_p = wr_scalar
                                 ? ((sb_m[3:0] == wr_b_rot) ? 4'hF : 4'd0)
                                 : wr_wm_rot[4*sb_m +: 4];
                assign p0_b_wd_pri[32*sb_m +: 32] = wd_m;
                assign p1_b_wd_pri[32*sb_m +: 32] = wd_m;
                assign p0_b_wm_pri[4*sb_m +: 4]   = wm_p;
                assign p1_b_wm_pri[4*sb_m +: 4]   = wm_p;
                if (sb_m >= 12) begin : g_sm_hi
                    assign p0_b_wm_sec[4*sb_m +: 4] = 4'd0;
                    assign p1_b_wm_sec[4*sb_m +: 4] = 4'd0;
                end else begin : g_smn
                    wire [3:0] wm_s = (sb_m[3:2] < wr_b_rot[3:2]) ? wr_wm_rot[4*sb_m +: 4] : 4'd0;
                    assign p0_b_wm_sec[4*sb_m +: 4] = wm_s;
                    assign p1_b_wm_sec[4*sb_m +: 4] = wm_s;
                end
            end

            assign p0_b_meta = p0_b_rot;
            assign p1_b_meta = p1_b_rot;
            assign p2_b_meta = p2_b_rot;
        end else if (USE_EXT_ROT) begin : gen_ext_rot_prep
            wire [3:0] p0_b_rot = p0_b_off[3:0];
            wire [3:0] p1_b_rot = p1_b_off[3:0];
            wire [3:0] p2_b_rot = p2_b_off[3:0];

            wire [511:0] p0_wd_rot = USE_ACT_A16 ? rotl512_q(p0_b_wd_eff, p0_b_rot[3:2])
                                                 : rotl512_w(p0_b_wd_eff, p0_b_rot);
            wire [63:0]  p0_wm_rot = USE_ACT_A16 ? rotl64_q(p0_b_wm_eff,  p0_b_rot[3:2])
                                                 : rotl64_n(p0_b_wm_eff,  p0_b_rot);
            wire [511:0] p1_wd_rot = USE_ACT_A16 ? rotl512_q(p1_b_wd_eff, p1_b_rot[3:2])
                                                 : rotl512_w(p1_b_wd_eff, p1_b_rot);
            wire [63:0]  p1_wm_rot = USE_ACT_A16 ? rotl64_q(p1_b_wm_eff,  p1_b_rot[3:2])
                                                 : rotl64_n(p1_b_wm_eff,  p1_b_rot);

            wire p0_b_scalar_we = p0_b_sc_eff;
            wire p1_b_scalar_we = p1_b_sc_eff;

            assign p0_b_wd_sec = p0_wd_rot;
            assign p1_b_wd_sec = p1_wd_rot;

            genvar sb_m;
            for (sb_m = 0; sb_m < 16; sb_m = sb_m + 1) begin : g_sec_mask
                assign p0_b_wd_pri[32*sb_m +: 32] = p0_b_scalar_we ? p0_b_wdata : p0_wd_rot[32*sb_m +: 32];
                assign p1_b_wd_pri[32*sb_m +: 32] = p1_b_scalar_we ? p1_b_wdata : p1_wd_rot[32*sb_m +: 32];
                assign p0_b_wm_pri[4*sb_m +: 4]   = p0_b_scalar_we
                                                  ? ((sb_m[3:0] == p0_b_rot) ? 4'hF : 4'd0)
                                                  : p0_wm_rot[4*sb_m +: 4];
                assign p1_b_wm_pri[4*sb_m +: 4]   = p1_b_scalar_we
                                                  ? ((sb_m[3:0] == p1_b_rot) ? 4'hF : 4'd0)
                                                  : p1_wm_rot[4*sb_m +: 4];
                if (sb_m >= 12) begin : g_sm_hi
                    assign p0_b_wm_sec[4*sb_m +: 4] = 4'd0;
                    assign p1_b_wm_sec[4*sb_m +: 4] = 4'd0;
                end else begin : g_smn
                    assign p0_b_wm_sec[4*sb_m +: 4] = (sb_m[3:2] < p0_b_rot[3:2]) ? p0_wm_rot[4*sb_m +: 4] : 4'd0;
                    assign p1_b_wm_sec[4*sb_m +: 4] = (sb_m[3:2] < p1_b_rot[3:2]) ? p1_wm_rot[4*sb_m +: 4] : 4'd0;
                end
            end

            assign p0_b_meta = p0_b_rot;
            assign p1_b_meta = p1_b_rot;
            assign p2_b_meta = p2_b_rot;
        end else begin : gen_behav_prep
            wire [BANK_OFF_W:0]   p0_b_rem     = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p0_b_off};
            wire [3:0]            p0_b_head_n  = p0_b_rem[3:0];
            wire [5:0]            p0_b_head_by = {p0_b_head_n, 2'd0};
            wire [8:0]            p0_b_head_bi = {p0_b_head_n, 5'd0};
            assign p0_b_wm_pri = p0_b_straddle
                               ? (p0_b_wmask & ((64'h1 << p0_b_head_by) - 64'd1))
                               : p0_b_wmask;
            assign p0_b_wm_sec = p0_b_wmask >> p0_b_head_by;
            assign p0_b_wd_pri = p0_b_wdata_wide;
            assign p0_b_wd_sec = p0_b_wdata_wide >> p0_b_head_bi;
            assign p0_b_meta   = p0_b_head_n;

            wire [BANK_OFF_W:0]   p1_b_rem     = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p1_b_off};
            wire [3:0]            p1_b_head_n  = p1_b_rem[3:0];
            wire [5:0]            p1_b_head_by = {p1_b_head_n, 2'd0};
            wire [8:0]            p1_b_head_bi = {p1_b_head_n, 5'd0};
            assign p1_b_wm_pri = p1_b_straddle
                               ? (p1_b_wmask & ((64'h1 << p1_b_head_by) - 64'd1))
                               : p1_b_wmask;
            assign p1_b_wm_sec = p1_b_wmask >> p1_b_head_by;
            assign p1_b_wd_pri = p1_b_wdata_wide;
            assign p1_b_wd_sec = p1_b_wdata_wide >> p1_b_head_bi;
            assign p1_b_meta   = p1_b_head_n;

            wire [BANK_OFF_W:0]   p2_b_rem     = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p2_b_off};
            assign p2_b_meta   = p2_b_rem[3:0];
        end
    endgenerate

    wire [4:0]            p1_b_phys5    = {1'b0, p0_banks} + {1'b0, p1_b_lbank};
    wire [4:0]            p2_b_phys5    = {1'b0, p2_base}  + {1'b0, p2_b_lbank};

    // ─── Per-bank physical signals ───
    wire [31:0]         bank_a_rdata [0:NUM_BANKS-1];
    wire [BEAT_W-1:0]   bank_b_rdata [0:NUM_BANKS-1];

    genvar bk;
    generate
        for (bk = 0; bk < NUM_BANKS; bk = bk + 1) begin : gen_bank
            localparam [3:0] BK_IDX     = bk[3:0];
            localparam [4:0] BK_IDX5    = {1'b0, BK_IDX};
            localparam [4:0] BK_PREV5   = {1'b0, BK_IDX} - 5'd1;

            wire bk_in_p0 = (BK_IDX < p0_banks);
            wire bk_in_p2 = (BK_IDX >= p2_base);
            wire bk_in_p1 = (!bk_in_p0) && (!bk_in_p2);

            // Port A routing (strictly disjoint p0 / p1 / p2 ownership)
            wire a_is_p0_pri = bk_in_p0 && p0_a_en && p0_a_valid && (p0_a_phys == BK_IDX);
            wire a_is_p0_sec = bk_in_p0 && p0_a_straddle && (p0_a_phys_nxt == BK_IDX);
            wire a_is_p1_pri = bk_in_p1 && p1_a_en && p1_a_valid && (p1_a_phys == BK_IDX);
            wire a_is_p1_sec = bk_in_p1 && p1_a_straddle && (p1_a_phys_nxt == BK_IDX);
            wire a_is_p2_pri = bk_in_p2 && p2_a_en && p2_a_valid && (p2_a_phys == BK_IDX);
            wire a_is_p2_sec = bk_in_p2 && p2_a_straddle && (p2_a_phys_nxt == BK_IDX);

            wire                     bk_a_en    = a_is_p0_pri || a_is_p0_sec
                                               || a_is_p1_pri || a_is_p1_sec
                                               || a_is_p2_pri || a_is_p2_sec;
            wire [(PORT_A_W/32)-1:0] bk_a_we    = a_is_p0_pri ? p0_a_we
                                                : a_is_p0_sec ? p0_a_we_tail
                                                : a_is_p1_pri ? p1_a_we
                                                : a_is_p1_sec ? p1_a_we_tail
                                                : a_is_p2_pri ? p2_a_we
                                                : a_is_p2_sec ? p2_a_we_tail
                                                : {(PORT_A_W/32){1'b0}};
            wire [BANK_OFF_W-1:0]    bk_a_addr  = a_is_p0_pri ? p0_a_off
                                                : a_is_p1_pri ? p1_a_off
                                                : a_is_p2_pri ? p2_a_off
                                                : {BANK_OFF_W{1'b0}};
            wire [PORT_A_W-1:0]      bk_a_wdata;
            if (USE_EXT_ROT_A) begin : g_wda_ext_shared
                assign bk_a_wdata = shared_a_wd_rot;
            end else begin : g_wda_mux
                assign bk_a_wdata = a_is_p0_pri ? p0_a_wdata
                                  : a_is_p0_sec ? p0_a_wd_tail
                                  : a_is_p1_pri ? p1_a_wdata
                                  : a_is_p1_sec ? p1_a_wd_tail
                                  : a_is_p2_pri ? p2_a_wdata
                                  : p2_a_wd_tail;
            end

            // Port B routing (strictly disjoint p0 / p1 / p2 ownership; p2 read-only).
            // Because bk_in_p* bounds BK_IDX within the partition and 5-bit phys5
            // cannot wrap, matching BK_IDX5 / BK_PREV5 mathematically implies
            // p*_b_valid && p*_b_nxt_ok — eliminating 4 LUT levels from every bank!
            wire b_p0_hit_pri = (!p0_b_oob_eff) && bk_in_p0 && (p0_b_lbank == BK_IDX);
            wire b_p0_hit_sec = (!p0_b_oob_eff) && bk_in_p0 && (bk > 0) && (p0_b_lbank == BK_PREV5[3:0]) && p0_b_tail_hit;
            wire b_p1_hit_pri = (!p1_b_oob_eff) && bk_in_p1 && (p1_b_phys5 == BK_IDX5);
            wire b_p1_hit_sec = (!p1_b_oob_eff) && bk_in_p1 && (bk > 0) && (p1_b_phys5 == BK_PREV5) && p1_b_tail_hit;
            wire b_p2_hit_pri = (!p2_b_oob_eff) && bk_in_p2 && (p2_b_phys5 == BK_IDX5);
            wire b_p2_hit_sec = (!p2_b_oob_eff) && bk_in_p2 && (bk > 0) && (p2_b_phys5 == BK_PREV5) && p2_b_tail_hit;

            wire b_is_p0_pri = b_p0_hit_pri && p0_b_en_eff;
            wire b_is_p0_sec = b_p0_hit_sec && p0_b_en_eff;
            wire b_is_p1_pri = b_p1_hit_pri && p1_b_en_eff;
            wire b_is_p1_sec = b_p1_hit_sec && p1_b_en_eff;
            wire b_is_p2_pri = b_p2_hit_pri && p2_b_en_eff;
            wire b_is_p2_sec = b_p2_hit_sec && p2_b_en_eff;

            // Write-only bank selects gate bk_b_wmask directly on p*_b_we_eff (decouples
            // BRAM WEA/DIADI write data path from read-only p*_b_en / act_rd_ofm).
            wire b_wr_p0_pri = b_p0_hit_pri && p0_b_we_eff;
            wire b_wr_p0_sec = b_p0_hit_sec && p0_b_we_eff;
            wire b_wr_p1_pri = b_p1_hit_pri && p1_b_we_eff;
            wire b_wr_p1_sec = b_p1_hit_sec && p1_b_we_eff;

            wire                  bk_b_en     = b_is_p0_pri || b_is_p0_sec
                                             || b_is_p1_pri || b_is_p1_sec
                                             || b_is_p2_pri || b_is_p2_sec;
            wire                  bk_b_we     = b_wr_p0_pri || b_wr_p1_pri;
            wire [BANK_OFF_W-1:0] bk_b_addr   = b_p0_hit_pri ? p0_b_off
                                              : b_p1_hit_pri ? p1_b_off
                                              : b_p2_hit_pri ? (USE_WGT_A64 ? {p2_b_off[BANK_OFF_W-1:4], 4'd0} : p2_b_off)
                                              : {BANK_OFF_W{1'b0}};
            wire [31:0]           bk_b_wdata  = SHARED_B_WR ? p0_b_wdata
                                              : (bk_in_p0 ? p0_b_wdata
                                               : bk_in_p1 ? p1_b_wdata
                                               : 32'd0);
            wire [BEAT_BYTES-1:0] bk_b_wmask  = (USE_EXT_ROT && SHARED_B_WR)
                                              ? ((b_wr_p0_pri || b_wr_p1_pri) ? p0_b_wm_pri
                                               : (b_wr_p0_sec || b_wr_p1_sec) ? p0_b_wm_sec
                                               : {BEAT_BYTES{1'b0}})
                                              : (b_wr_p0_pri ? p0_b_wm_pri
                                               : b_wr_p0_sec ? p0_b_wm_sec
                                               : b_wr_p1_pri ? p1_b_wm_pri
                                               : b_wr_p1_sec ? p1_b_wm_sec
                                               : {BEAT_BYTES{1'b0}});
            wire [BEAT_W-1:0]     bk_b_wdwide;
            if (USE_EXT_ROT && SHARED_B_WR) begin : g_wd_ext_shared
                // All banks share the single pre-rotated write bus (zero per-bank 512b muxes)
                assign bk_b_wdwide = p0_b_wd_pri;
            end else if (USE_EXT_ROT) begin : g_wd_ext
                // p0 pri/sec share p0_b_wd_pri; p1 pri/sec share p1_b_wd_pri; p2 is read-only
                assign bk_b_wdwide = bk_in_p0 ? p0_b_wd_pri : p1_b_wd_pri;
            end else begin : g_wd_behav
                assign bk_b_wdwide = b_is_p0_pri ? p0_b_wd_pri
                                   : b_is_p0_sec ? p0_b_wd_sec
                                   : b_is_p1_pri ? p1_b_wd_pri
                                   : b_is_p1_sec ? p1_b_wd_sec
                                   : {BEAT_W{1'b0}};
            end

            npu_sram_wide #(
                .DEPTH          (BANK_DEPTH),
                .BEAT_W         (BEAT_W),
                .PORT_A_W       (PORT_A_W),
                .EXTERNAL_ROT   (USE_EXT_ROT),
                .EXTERNAL_ROT_A (USE_EXT_ROT_A),
                .NO_B_OOB_RD    (USE_EXT_ROT),
                .ALIGN_A_4W     (USE_ALIGN_A4),
                .PORT_A_WR_ONLY (PORT_A_WR_ONLY),
                .PORT_B_RD_ONLY ((PORT_A_WR_ONLY != 0) && (bk == NUM_BANKS - 1) ? 1 : 0)
            ) u_bank (
                .clk          (clk),
                .a_en         (bk_a_en),
                .a_we         (bk_a_we),
                .a_addr       (bk_a_addr),
                .a_wdata      (bk_a_wdata),
                .a_rdata      (bank_a_rdata[bk]),
                .b_en         (bk_b_en),
                .b_we         (bk_b_we),
                .b_addr       (bk_b_addr),
                .b_wdata      (bk_b_wdata),
                .b_wmask      (bk_b_wmask),
                .b_wdata_wide (bk_b_wdwide),
                .b_rdata      (bank_b_rdata[bk])
            );
        end
    endgenerate

    // ─── 1-cycle synchronous read mux tracking (matches npu_sram_wide) ───
    reg        r_p0_a_valid, r_p1_a_valid, r_p2_a_valid;
    reg [3:0]  r_p0_a_phys,  r_p1_a_phys,  r_p2_a_phys;

    reg        r_p0_b_valid,    r_p1_b_valid,    r_p2_b_valid;
    reg [3:0]  r_p0_b_phys,     r_p1_b_phys,     r_p2_b_phys;
    reg [3:0]  r_p0_b_phys_nxt, r_p1_b_phys_nxt, r_p2_b_phys_nxt;
    reg        r_p0_b_straddle, r_p1_b_straddle, r_p2_b_straddle;
    reg        r_p0_b_tail_oob, r_p1_b_tail_oob, r_p2_b_tail_oob;
    reg [3:0]  r_p0_b_meta,     r_p1_b_meta,     r_p2_b_meta;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_p0_a_valid    <= 1'b0;
            r_p0_a_phys     <= 4'd0;
            r_p1_a_valid    <= 1'b0;
            r_p1_a_phys     <= 4'd0;
            r_p2_a_valid    <= 1'b0;
            r_p2_a_phys     <= 4'd0;
            r_p0_b_valid    <= 1'b0;
            r_p0_b_phys     <= 4'd0;
            r_p0_b_phys_nxt <= 4'd0;
            r_p0_b_straddle <= 1'b0;
            r_p0_b_tail_oob <= 1'b0;
            r_p0_b_meta     <= 4'd0;
            r_p1_b_valid    <= 1'b0;
            r_p1_b_phys     <= 4'd0;
            r_p1_b_phys_nxt <= 4'd0;
            r_p1_b_straddle <= 1'b0;
            r_p1_b_tail_oob <= 1'b0;
            r_p1_b_meta     <= 4'd0;
            r_p2_b_valid    <= 1'b0;
            r_p2_b_phys     <= 4'd0;
            r_p2_b_phys_nxt <= 4'd0;
            r_p2_b_straddle <= 1'b0;
            r_p2_b_tail_oob <= 1'b0;
            r_p2_b_meta     <= 4'd0;
        end else begin
            if (p0_a_en) begin
                r_p0_a_valid <= p0_a_valid;
                r_p0_a_phys  <= p0_a_phys;
            end
            if (p1_a_en) begin
                r_p1_a_valid <= p1_a_valid;
                r_p1_a_phys  <= p1_a_phys;
            end
            if (p2_a_en) begin
                r_p2_a_valid <= p2_a_valid;
                r_p2_a_phys  <= p2_a_phys;
            end
            if (p0_b_en_eff) begin
                r_p0_b_valid    <= p0_b_valid;
                r_p0_b_phys     <= p0_b_phys;
                r_p0_b_phys_nxt <= p0_b_phys_nxt;
                r_p0_b_straddle <= p0_b_straddle;
                r_p0_b_tail_oob <= p0_b_tail_hit && !p0_b_nxt_ok;
                r_p0_b_meta     <= p0_b_meta;
            end
            if (p1_b_en_eff) begin
                r_p1_b_valid    <= p1_b_valid;
                r_p1_b_phys     <= p1_b_phys;
                r_p1_b_phys_nxt <= p1_b_phys_nxt;
                r_p1_b_straddle <= p1_b_straddle;
                r_p1_b_tail_oob <= p1_b_tail_hit && !p1_b_nxt_ok;
                r_p1_b_meta     <= p1_b_meta;
            end
            if (p2_b_en_eff) begin
                r_p2_b_valid    <= p2_b_valid;
                r_p2_b_phys     <= p2_b_phys;
                r_p2_b_phys_nxt <= p2_b_phys_nxt;
                r_p2_b_straddle <= p2_b_straddle;
                r_p2_b_tail_oob <= p2_b_tail_hit && !p2_b_nxt_ok;
                r_p2_b_meta     <= p2_b_meta;
            end
        end
    end

    // Port A read mux (omitted when PORT_A_WR_ONLY=1; DMA Store reads OFM via Port B)
    generate
        if (PORT_A_WR_ONLY != 0) begin : g_pa_wo_rdata
            assign p0_a_rdata = 32'd0;
            assign p1_a_rdata = 32'd0;
            assign p2_a_rdata = 32'd0;
        end else begin : g_pa_rd_mux
            wire [31:0] a_bk_w [0:15];
            genvar ak;
            for (ak = 0; ak < 16; ak = ak + 1) begin : g_a_pad
                if (ak < NUM_BANKS) begin : g_a_v
                    assign a_bk_w[ak] = bank_a_rdata[ak];
                end else begin : g_a_z
                    assign a_bk_w[ak] = 32'd0;
                end
            end
            assign p0_a_rdata = r_p0_a_valid ? a_bk_w[r_p0_a_phys] : 32'd0;
            assign p1_a_rdata = r_p1_a_valid ? a_bk_w[r_p1_a_phys] : 32'd0;
            assign p2_a_rdata = r_p2_a_valid ? a_bk_w[r_p2_a_phys] : 32'd0;
        end
    endgenerate

    // Port B read mux & rotation + Pass-1/2 merge + optional RD_PIPE
    generate
        if (USE_MERGE_RD) begin : gen_merged_rd
            // Merged logical Compute + Store-DMA Port-B read datapath (S4: DMA is 16B-aligned):
            //   - p0_b_rdata -> u_compute (1x 4:1 bank mux, 1x rotr512_w, 1x 480b p1_buf, 1x merge_p1_p2)
            //   - p1_b_rdata -> u_dma_wr  (1x 4:1 bank mux, 1x 2-stage rotr512_q, 0 p1_buf, 0 merge)
            //   - Eliminates 2nd rotr512_w, 2nd 480b p1_buf, 2nd merge_p1_p2, and 3x 512b top muxes.
            wire comp_on_p1_w    = act_role_swap ^ comp_rd_ofm;
            wire dma_on_p1_w     = ~act_role_swap;
            wire comp_p2_p0_w    = r_p0_p2_act && !r_p0_p2_we;
            wire comp_p2_p1_w    = r_p1_p2_act && !r_p1_p2_we;
            wire comp_rd_p2_w    = comp_p2_p0_w || comp_p2_p1_w;
            wire comp_rd_p1_sel  = comp_rd_p2_w ? comp_p2_p1_w : comp_on_p1_w;
            wire comp_rd_frz_w   = comp_rd_p1_sel ? p1_b_freeze : p0_b_freeze;
            wire comp_rd_en_eff  = comp_rd_p2_w ? 1'b1 : (comp_rd_en && !comp_rd_frz_w);

            wire dma_rd_frz_w    = dma_on_p1_w ? p1_b_freeze : p0_b_freeze;
            wire dma_rd_en_eff   = dma_rd_en && !dma_rd_frz_w;

            reg        r_comp_rd_p1;
            reg        r_comp_b_valid, r_comp_b_straddle, r_comp_b_tail_oob;
            reg [3:0]  r_comp_b_phys, r_comp_b_phys_nxt, r_comp_b_meta;
            reg        r_comp_p2_merge;
            reg [1:0]  r_comp_p2_mk;

            reg        r_dma_rd_p1;
            reg        r_dma_b_valid, r_dma_b_straddle, r_dma_b_tail_oob;
            reg [3:0]  r_dma_b_phys, r_dma_b_phys_nxt;
            reg [1:0]  r_dma_b_qmeta;

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    r_comp_rd_p1      <= 1'b0;
                    r_comp_b_valid    <= 1'b0;
                    r_comp_b_phys     <= 4'd0;
                    r_comp_b_phys_nxt <= 4'd0;
                    r_comp_b_straddle <= 1'b0;
                    r_comp_b_tail_oob <= 1'b0;
                    r_comp_b_meta     <= 4'd0;
                    r_comp_p2_merge   <= 1'b0;
                    r_comp_p2_mk      <= 2'd0;
                    r_dma_rd_p1       <= 1'b0;
                    r_dma_b_valid     <= 1'b0;
                    r_dma_b_phys      <= 4'd0;
                    r_dma_b_phys_nxt  <= 4'd0;
                    r_dma_b_straddle  <= 1'b0;
                    r_dma_b_tail_oob  <= 1'b0;
                    r_dma_b_qmeta     <= 2'd0;
                end else begin
                    if (comp_rd_p2_w) begin
                        r_comp_p2_merge <= 1'b1;
                        r_comp_p2_mk    <= comp_p2_p1_w ? r_p1_p2_k : r_p0_p2_k;
                    end else if (!comp_rd_frz_w) begin
                        r_comp_p2_merge <= 1'b0;
                    end
                    if (comp_rd_en_eff) begin
                        r_comp_rd_p1      <= comp_rd_p1_sel;
                        r_comp_b_valid    <= comp_rd_p1_sel ? p1_b_valid    : p0_b_valid;
                        r_comp_b_phys     <= comp_rd_p1_sel ? p1_b_phys     : p0_b_phys;
                        r_comp_b_phys_nxt <= comp_rd_p1_sel ? p1_b_phys_nxt : p0_b_phys_nxt;
                        r_comp_b_straddle <= comp_rd_p1_sel ? p1_b_straddle : p0_b_straddle;
                        r_comp_b_tail_oob <= comp_rd_p1_sel ? (p1_b_tail_hit && !p1_b_nxt_ok)
                                                            : (p0_b_tail_hit && !p0_b_nxt_ok);
                        r_comp_b_meta     <= comp_rd_p1_sel ? p1_b_meta     : p0_b_meta;
                    end
                    if (dma_rd_en_eff) begin
                        r_dma_rd_p1      <= dma_on_p1_w;
                        r_dma_b_valid    <= dma_on_p1_w ? p1_b_valid    : p0_b_valid;
                        r_dma_b_phys     <= dma_on_p1_w ? p1_b_phys     : p0_b_phys;
                        r_dma_b_phys_nxt <= dma_on_p1_w ? p1_b_phys_nxt : p0_b_phys_nxt;
                        r_dma_b_straddle <= dma_on_p1_w ? p1_b_straddle : p0_b_straddle;
                        r_dma_b_tail_oob <= dma_on_p1_w ? (p1_b_tail_hit && !p1_b_nxt_ok)
                                                        : (p0_b_tail_hit && !p0_b_nxt_ok);
                        r_dma_b_qmeta    <= dma_on_p1_w ? p1_b_meta[3:2] : p0_b_meta[3:2];
                    end
                end
            end

            wire [511:0] comp_b_raw, dma_b_raw, p2_b_raw;
            genvar sb_r, bk_r;
            for (sb_r = 0; sb_r < 4; sb_r = sb_r + 1) begin : g_mrd_sb
                wire [3:0] comp_sb_sel, dma_sb_sel, p2_sb_sel;
                if (sb_r == 3) begin : g_msel3
                    assign comp_sb_sel = r_comp_b_phys;
                    assign dma_sb_sel  = r_dma_b_phys;
                    assign p2_sb_sel   = r_p2_b_phys;
                end else begin : g_mseln
                    assign comp_sb_sel = (r_comp_b_straddle && (sb_r[1:0] < r_comp_b_meta[3:2]))
                                       ? r_comp_b_phys_nxt : r_comp_b_phys;
                    assign dma_sb_sel  = (r_dma_b_straddle  && (sb_r[1:0] < r_dma_b_qmeta))
                                       ? r_dma_b_phys_nxt  : r_dma_b_phys;
                    assign p2_sb_sel   = (r_p2_b_straddle   && (sb_r[1:0] < r_p2_b_meta[3:2]))
                                       ? r_p2_b_phys_nxt   : r_p2_b_phys;
                end
                if (NUM_BANKS == 5) begin : g_mrd_5b
                    wire [127:0] sb_b0 = bank_b_rdata[0][128*sb_r +: 128];
                    wire [127:0] sb_b1 = bank_b_rdata[1][128*sb_r +: 128];
                    wire [127:0] sb_b2 = bank_b_rdata[2][128*sb_r +: 128];
                    wire [127:0] sb_b3 = bank_b_rdata[3][128*sb_r +: 128];
                    wire [127:0] sb_b4 = bank_b_rdata[4][128*sb_r +: 128];
                    // Both comp and dma range over banks [0..3] (exact 4:1 mux = 1 LUT6/bit)
                    assign comp_b_raw[128*sb_r +: 128] = (comp_sb_sel[1:0] == 2'd0) ? sb_b0
                                                       : (comp_sb_sel[1:0] == 2'd1) ? sb_b1
                                                       : (comp_sb_sel[1:0] == 2'd2) ? sb_b2
                                                                                    : sb_b3;
                    assign dma_b_raw[128*sb_r +: 128]  = (dma_sb_sel[1:0]  == 2'd0) ? sb_b0
                                                       : (dma_sb_sel[1:0]  == 2'd1) ? sb_b1
                                                       : (dma_sb_sel[1:0]  == 2'd2) ? sb_b2
                                                                                    : sb_b3;
                    assign p2_b_raw[128*sb_r +: 128]   = (p2_sb_sel == 4'd2) ? sb_b2
                                                       : (p2_sb_sel == 4'd3) ? sb_b3
                                                                             : sb_b4;
                end else begin : g_mrd_gen
                    wire [127:0] sb_bk_w [0:15];
                    for (bk_r = 0; bk_r < 16; bk_r = bk_r + 1) begin : g_mbk_pad
                        if (bk_r < NUM_BANKS) begin : g_mbk_v
                            assign sb_bk_w[bk_r] = bank_b_rdata[bk_r][128*sb_r +: 128];
                        end else begin : g_mbk_z
                            assign sb_bk_w[bk_r] = 128'd0;
                        end
                    end
                    assign comp_b_raw[128*sb_r +: 128] = sb_bk_w[comp_sb_sel];
                    assign dma_b_raw[128*sb_r +: 128]  = sb_bk_w[dma_sb_sel];
                    assign p2_b_raw[128*sb_r +: 128]   = sb_bk_w[p2_sb_sel];
                end
            end

            wire [511:0] comp_b_rot = USE_ACT_A16 ? rotr512_q(comp_b_raw, r_comp_b_meta[3:2])
                                                  : rotr512_w(comp_b_raw, r_comp_b_meta);
            wire [511:0] p2_b_rot   = USE_WGT_A64 ? p2_b_raw : rotr512_w(p2_b_raw, r_p2_b_meta);

            wire [511:0] comp_rdata_oob, dma_rdata_oob, p2_rdata_oob;
            wire [3:0] dma_zero;
            genvar mwz, mqz;
            if (USE_ACT_A16) begin : g_moob_c_a16
                for (mqz = 0; mqz < 4; mqz = mqz + 1) begin : g_cqz
                    wire cwz_q = (!r_comp_b_valid)
                              || (r_comp_b_tail_oob && (({1'b0, mqz[1:0]} + {1'b0, r_comp_b_meta[3:2]}) >= 3'd4));
                    assign comp_rdata_oob[128*mqz +: 128] = cwz_q ? 128'd0 : comp_b_rot[128*mqz +: 128];
                end
            end else begin : g_moob_c_a4
                for (mwz = 0; mwz < 16; mwz = mwz + 1) begin : g_moob_c
                    wire cwz = (!r_comp_b_valid)
                            || (r_comp_b_tail_oob && (({1'b0, mwz[3:0]} + {1'b0, r_comp_b_meta}) >= 5'd16));
                    assign comp_rdata_oob[32*mwz +: 32] = cwz ? 32'd0 : comp_b_rot[32*mwz +: 32];
                end
            end
            for (mwz = 0; mwz < 16; mwz = mwz + 1) begin : g_moob_p2
                wire pwz = (!r_p2_b_valid)
                        || (r_p2_b_tail_oob && (({1'b0, mwz[3:0]} + {1'b0, r_p2_b_meta}) >= 5'd16));
                assign p2_rdata_oob[32*mwz +: 32]   = pwz ? 32'd0 : p2_b_rot[32*mwz +: 32];
            end
            // Raw 4x128b sub-bank order for u_dma_wr (RAW_WIDE_Q=1): drops 512b rotr512_q
            // completely; wrapped sub-banks (< qmeta) are masked when tail_oob is set.
            for (mqz = 0; mqz < 4; mqz = mqz + 1) begin : g_moob_d
                if (mqz == 3) begin : g_dqz3
                    assign dma_zero[mqz] = !r_dma_b_valid;
                end else begin : g_dqzn
                    assign dma_zero[mqz] = (!r_dma_b_valid)
                              || (r_dma_b_tail_oob && (mqz[1:0] < r_dma_b_qmeta));
                end
                assign dma_rdata_oob[128*mqz +: 128] = dma_zero[mqz] ? 128'd0 : dma_b_raw[128*mqz +: 128];
            end

            // Single 480-bit Pass-1 buffer + merge_p1_p2 for Compute only (omitted under CH_ALIGN_16B)
            wire [511:0] comp_rdata_final;
            if (!USE_ACT_A16) begin : g_mcomp_merge
                reg [479:0] r_comp_p1_buf;
                always @(posedge clk) begin
                    if (comp_rd_p2_w)
                        r_comp_p1_buf <= comp_rdata_oob[479:0];
                end
                assign comp_rdata_final = r_comp_p2_merge
                                        ? merge_p1_p2(r_comp_p1_buf, comp_rdata_oob[95:0], r_comp_p2_mk)
                                        : comp_rdata_oob;
            end else begin : g_mcomp_nomerge
                assign comp_rdata_final = comp_rdata_oob;
            end

            wire [511:0] p2_rdata_final;
            if (!USE_WGT_A64) begin : g_mp2_merge
                reg [479:0] r_p2_p1_buf;
                always @(posedge clk) begin
                    if (r_p2_p2_act)
                        r_p2_p1_buf <= p2_rdata_oob[479:0];
                end
                assign p2_rdata_final = r_p2_p2_merge
                                      ? merge_p1_p2(r_p2_p1_buf, p2_rdata_oob[95:0], r_p2_p2_mk)
                                      : p2_rdata_oob;
            end else begin : g_mp2_nomerge
                assign p2_rdata_final = p2_rdata_oob;
            end

            if (RD_PIPE) begin : gen_mrd_pipe
                reg         r_comp_b_rd_en, r_dma_b_rd_en, r_p2_b_rd_en;
                reg [511:0] r_comp_b_rdata, r_dma_b_rdata, r_p2_b_rdata;
                wire comp_cap_frz = r_comp_rd_p1 ? p1_b_freeze : p0_b_freeze;
                wire dma_cap_frz  = r_dma_rd_p1  ? p1_b_freeze : p0_b_freeze;
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        r_comp_b_rd_en <= 1'b0;
                        r_dma_b_rd_en  <= 1'b0;
                        r_p2_b_rd_en   <= 1'b0;
                    end else begin
                        if (comp_rd_p2_w)
                            r_comp_b_rd_en <= 1'b1;
                        else if (!comp_rd_frz_w)
                            r_comp_b_rd_en <= comp_rd_en;

                        if (!dma_rd_frz_w)
                            r_dma_b_rd_en <= dma_rd_en;

                        if (!USE_WGT_A64 && r_p2_p2_act)
                            r_p2_b_rd_en <= 1'b1;
                        else if (!p2_b_freeze)
                            r_p2_b_rd_en <= p2_b_en;
                    end
                end
                always @(posedge clk) begin
                    if (r_comp_b_rd_en && !comp_rd_p2_w && !comp_cap_frz)
                        r_comp_b_rdata <= comp_rdata_final;
                    if (r_p2_b_rd_en && !(!USE_WGT_A64 && r_p2_p2_act) && !p2_b_freeze)
                        r_p2_b_rdata <= p2_rdata_final;
                end
                // Separate slice clears keep the 4:1 bank mux on the D path;
                // a frozen response must not be cleared by the next request.
                wire dma_capture = r_dma_b_rd_en && !dma_cap_frz;
                for (mqz = 0; mqz < 4; mqz = mqz + 1) begin : g_dma_capture
                    always @(posedge clk) begin
                        if (dma_capture && dma_zero[mqz])
                            r_dma_b_rdata[128*mqz +: 128] <= 128'd0;
                        else if (dma_capture)
                            r_dma_b_rdata[128*mqz +: 128] <= dma_b_raw[128*mqz +: 128];
                    end
                end
                assign p0_b_rdata = r_comp_b_rdata;
                assign p1_b_rdata = r_dma_b_rdata;
                assign p2_b_rdata = r_p2_b_rdata;
            end else begin : gen_mrd_nopipe
                assign p0_b_rdata = comp_rdata_final;
                assign p1_b_rdata = dma_rdata_oob;
                assign p2_b_rdata = p2_rdata_final;
            end
        end else begin : gen_std_rd
    // Port B read mux & rotation
    wire [BEAT_W-1:0] p0_b_rdata_c, p1_b_rdata_c, p2_b_rdata_c;
        if (USE_EXT_ROT) begin : gen_ext_rot_rd
            // Merge primary/secondary bank selection per 128-bit sub-bank (sb_r = 0..3)
            // BEFORE a single shared 4-stage barrel right-rotator per port.
            // Under 4x128-bit, sub-bank sb_r carries to phys_nxt iff sb_r < r_p*_b_meta[3:2].
            wire [511:0] p0_b_raw, p1_b_raw, p2_b_raw;
            genvar sb_r, bk_r;
            for (sb_r = 0; sb_r < 4; sb_r = sb_r + 1) begin : g_rd_sb
                wire [3:0] p0_sb_sel, p1_sb_sel, p2_sb_sel;
                if (sb_r == 3) begin : g_sel3
                    assign p0_sb_sel = r_p0_b_phys;
                    assign p1_sb_sel = r_p1_b_phys;
                    assign p2_sb_sel = r_p2_b_phys;
                end else begin : g_seln
                    assign p0_sb_sel = (r_p0_b_straddle && (sb_r[1:0] < r_p0_b_meta[3:2]))
                                     ? r_p0_b_phys_nxt : r_p0_b_phys;
                    assign p1_sb_sel = (r_p1_b_straddle && (sb_r[1:0] < r_p1_b_meta[3:2]))
                                     ? r_p1_b_phys_nxt : r_p1_b_phys;
                    assign p2_sb_sel = (r_p2_b_straddle && (sb_r[1:0] < r_p2_b_meta[3:2]))
                                     ? r_p2_b_phys_nxt : r_p2_b_phys;
                end
                if (NUM_BANKS == 5) begin : g_rd_3to1
                    // Every partition owns >= 1 bank:
                    //   p0 in [0..2], p1 in [1..3], p2 in [2..4] -> exact 3:1 muxes
                    //   (1 LUT6 per bit on FPGA, single MUX3 on ASIC).
                    wire [127:0] sb_b0 = bank_b_rdata[0][128*sb_r +: 128];
                    wire [127:0] sb_b1 = bank_b_rdata[1][128*sb_r +: 128];
                    wire [127:0] sb_b2 = bank_b_rdata[2][128*sb_r +: 128];
                    wire [127:0] sb_b3 = bank_b_rdata[3][128*sb_r +: 128];
                    wire [127:0] sb_b4 = bank_b_rdata[4][128*sb_r +: 128];
                    assign p0_b_raw[128*sb_r +: 128] = (p0_sb_sel == 4'd0) ? sb_b0
                                                     : (p0_sb_sel == 4'd1) ? sb_b1
                                                     :                       sb_b2;
                    assign p1_b_raw[128*sb_r +: 128] = (p1_sb_sel == 4'd1) ? sb_b1
                                                     : (p1_sb_sel == 4'd2) ? sb_b2
                                                     :                       sb_b3;
                    assign p2_b_raw[128*sb_r +: 128] = (p2_sb_sel == 4'd2) ? sb_b2
                                                     : (p2_sb_sel == 4'd3) ? sb_b3
                                                     :                       sb_b4;
                end else if (NUM_BANKS == 10) begin : g_rd_8to1
                    wire [127:0] p0_bk8 [0:7];
                    wire [127:0] p1_bk8 [0:7];
                    wire [127:0] p2_bk8 [0:7];
                    for (bk_r = 0; bk_r < 8; bk_r = bk_r + 1) begin : g_bk8
                        assign p0_bk8[bk_r] = bank_b_rdata[bk_r    ][128*sb_r +: 128];
                        assign p1_bk8[bk_r] = bank_b_rdata[bk_r + 1][128*sb_r +: 128];
                        assign p2_bk8[bk_r] = bank_b_rdata[bk_r + 2][128*sb_r +: 128];
                    end
                    wire [2:0] p1_idx8 = p1_sb_sel[2:0] - 3'd1;
                    wire [2:0] p2_idx8 = p2_sb_sel[2:0] - 3'd2;
                    assign p0_b_raw[128*sb_r +: 128] = p0_bk8[p0_sb_sel[2:0]];
                    assign p1_b_raw[128*sb_r +: 128] = p1_bk8[p1_idx8];
                    assign p2_b_raw[128*sb_r +: 128] = p2_bk8[p2_idx8];
                end else begin : g_rd_generic
                    wire [127:0] sb_bk_w [0:15];
                    for (bk_r = 0; bk_r < 16; bk_r = bk_r + 1) begin : g_bk_pad
                        if (bk_r < NUM_BANKS) begin : g_bk_v
                            assign sb_bk_w[bk_r] = bank_b_rdata[bk_r][128*sb_r +: 128];
                        end else begin : g_bk_z
                            assign sb_bk_w[bk_r] = 128'd0;
                        end
                    end
                    assign p0_b_raw[128*sb_r +: 128] = sb_bk_w[p0_sb_sel];
                    assign p1_b_raw[128*sb_r +: 128] = sb_bk_w[p1_sb_sel];
                    assign p2_b_raw[128*sb_r +: 128] = sb_bk_w[p2_sb_sel];
                end
            end
            assign p0_b_rdata_c = rotr512_w(p0_b_raw, r_p0_b_meta);
            assign p1_b_rdata_c = rotr512_w(p1_b_raw, r_p1_b_meta);
            assign p2_b_rdata_c = USE_WGT_A64 ? p2_b_raw : rotr512_w(p2_b_raw, r_p2_b_meta);
        end else begin : gen_behav_rd
            reg [BEAT_W-1:0] p0_b_pri_rmux, p0_b_sec_rmux;
            reg [BEAT_W-1:0] p1_b_pri_rmux, p1_b_sec_rmux;
            reg [BEAT_W-1:0] p2_b_pri_rmux, p2_b_sec_rmux;
            integer mi;
            always @(*) begin
                p0_b_pri_rmux = {BEAT_W{1'b0}};
                p0_b_sec_rmux = {BEAT_W{1'b0}};
                p1_b_pri_rmux = {BEAT_W{1'b0}};
                p1_b_sec_rmux = {BEAT_W{1'b0}};
                p2_b_pri_rmux = {BEAT_W{1'b0}};
                p2_b_sec_rmux = {BEAT_W{1'b0}};
                for (mi = 0; mi < NUM_BANKS; mi = mi + 1) begin
                    if (r_p0_b_phys     == mi[3:0]) p0_b_pri_rmux = bank_b_rdata[mi];
                    if (r_p0_b_phys_nxt == mi[3:0]) p0_b_sec_rmux = bank_b_rdata[mi];
                    if (r_p1_b_phys     == mi[3:0]) p1_b_pri_rmux = bank_b_rdata[mi];
                    if (r_p1_b_phys_nxt == mi[3:0]) p1_b_sec_rmux = bank_b_rdata[mi];
                    if (r_p2_b_phys     == mi[3:0]) p2_b_pri_rmux = bank_b_rdata[mi];
                    if (r_p2_b_phys_nxt == mi[3:0]) p2_b_sec_rmux = bank_b_rdata[mi];
                end
            end

            reg [BEAT_W-1:0] p0_b_merged, p1_b_merged, p2_b_merged;
            wire [BEAT_W-1:0] p0_b_sec_shifted = p0_b_sec_rmux << {r_p0_b_meta, 5'd0};
            wire [BEAT_W-1:0] p1_b_sec_shifted = p1_b_sec_rmux << {r_p1_b_meta, 5'd0};
            wire [BEAT_W-1:0] p2_b_sec_shifted = p2_b_sec_rmux << {r_p2_b_meta, 5'd0};

            integer wi;
            always @(*) begin
                for (wi = 0; wi < BEAT_WORDS; wi = wi + 1) begin
                    if (!r_p0_b_valid)
                        p0_b_merged[32*wi +: 32] = 32'd0;
                    else if (r_p0_b_straddle && (wi[3:0] >= r_p0_b_meta))
                        p0_b_merged[32*wi +: 32] = p0_b_sec_shifted[32*wi +: 32];
                    else
                        p0_b_merged[32*wi +: 32] = p0_b_pri_rmux[32*wi +: 32];

                    if (!r_p1_b_valid)
                        p1_b_merged[32*wi +: 32] = 32'd0;
                    else if (r_p1_b_straddle && (wi[3:0] >= r_p1_b_meta))
                        p1_b_merged[32*wi +: 32] = p1_b_sec_shifted[32*wi +: 32];
                    else
                        p1_b_merged[32*wi +: 32] = p1_b_pri_rmux[32*wi +: 32];

                    if (!r_p2_b_valid)
                        p2_b_merged[32*wi +: 32] = 32'd0;
                    else if (r_p2_b_straddle && (wi[3:0] >= r_p2_b_meta))
                        p2_b_merged[32*wi +: 32] = p2_b_sec_shifted[32*wi +: 32];
                    else
                        p2_b_merged[32*wi +: 32] = p2_b_pri_rmux[32*wi +: 32];
                end
            end

            assign p0_b_rdata_c = p0_b_merged;
            assign p1_b_rdata_c = p1_b_merged;
            assign p2_b_rdata_c = p2_b_merged;
        end

    // Optional Port-B output pipeline register (RD_PIPE=1: 2-cycle read latency,
    // isolates BRAM+10-bank-mux+rotator from downstream compute/DMA for 200 MHz).
    // When USE_EXT_ROT=1, per-bank r_b_oob zeroing is hoisted here onto the 3
    // outputs (free FDRE synchronous reset in RD_PIPE=1), eliminating 10x512b
    // pre-mux OOB gates across all NUM_BANKS x 4 BRAM sub-banks.
    wire [15:0] p0_w_zero, p1_w_zero, p2_w_zero;
    wire [BEAT_W-1:0] p0_rdata_oob, p1_rdata_oob, p2_rdata_oob;
    genvar wz;
        for (wz = 0; wz < 16; wz = wz + 1) begin : g_oob_mask
            assign p0_w_zero[wz] = (!r_p0_b_valid)
                || (USE_EXT_ROT && r_p0_b_tail_oob && (({1'b0, wz[3:0]} + {1'b0, r_p0_b_meta}) >= 5'd16));
            assign p1_w_zero[wz] = (!r_p1_b_valid)
                || (USE_EXT_ROT && r_p1_b_tail_oob && (({1'b0, wz[3:0]} + {1'b0, r_p1_b_meta}) >= 5'd16));
            assign p2_w_zero[wz] = (!r_p2_b_valid)
                || (USE_EXT_ROT && r_p2_b_tail_oob && (({1'b0, wz[3:0]} + {1'b0, r_p2_b_meta}) >= 5'd16));
            assign p0_rdata_oob[32*wz +: 32] = p0_w_zero[wz] ? 32'd0 : p0_b_rdata_c[32*wz +: 32];
            assign p1_rdata_oob[32*wz +: 32] = p1_w_zero[wz] ? 32'd0 : p1_b_rdata_c[32*wz +: 32];
            assign p2_rdata_oob[32*wz +: 32] = p2_w_zero[wz] ? 32'd0 : p2_b_rdata_c[32*wz +: 32];
        end

    // Pass-1 read holding registers (words 0..14) + Pass-2 tail merge for 4x128-bit
    wire [BEAT_W-1:0] p0_rdata_final, p1_rdata_final, p2_rdata_final;
        if (USE_EXT_ROT) begin : gen_p1_merge
            reg [479:0] r_p0_p1_buf, r_p1_p1_buf;
            always @(posedge clk) begin
                if (r_p0_p2_act && !r_p0_p2_we)
                    r_p0_p1_buf <= p0_rdata_oob[479:0];
                if (r_p1_p2_act && !r_p1_p2_we)
                    r_p1_p1_buf <= p1_rdata_oob[479:0];
            end
            assign p0_rdata_final = r_p0_p2_merge
                                  ? merge_p1_p2(r_p0_p1_buf, p0_rdata_oob[95:0], r_p0_p2_mk)
                                  : p0_rdata_oob;
            assign p1_rdata_final = r_p1_p2_merge
                                  ? merge_p1_p2(r_p1_p1_buf, p1_rdata_oob[95:0], r_p1_p2_mk)
                                  : p1_rdata_oob;
            if (!USE_WGT_A64) begin : g_p2_merge
                reg [479:0] r_p2_p1_buf;
                always @(posedge clk) begin
                    if (r_p2_p2_act)
                        r_p2_p1_buf <= p2_rdata_oob[479:0];
                end
                assign p2_rdata_final = r_p2_p2_merge
                                      ? merge_p1_p2(r_p2_p1_buf, p2_rdata_oob[95:0], r_p2_p2_mk)
                                      : p2_rdata_oob;
            end else begin : g_p2_nomerge
                assign p2_rdata_final = p2_rdata_oob;
            end
        end else begin : gen_no_p1_merge
            assign p0_rdata_final = p0_rdata_oob;
            assign p1_rdata_final = p1_rdata_oob;
            assign p2_rdata_final = p2_rdata_oob;
        end

        if (RD_PIPE) begin : gen_rd_pipe
            reg              r_p0_b_rd_en, r_p1_b_rd_en, r_p2_b_rd_en;
            reg [BEAT_W-1:0] r_p0_b_rdata, r_p1_b_rdata, r_p2_b_rdata;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    r_p0_b_rd_en <= 1'b0;
                    r_p1_b_rd_en <= 1'b0;
                    r_p2_b_rd_en <= 1'b0;
                end else begin
                    if (USE_EXT_ROT && r_p0_p2_act)
                        r_p0_b_rd_en <= !r_p0_p2_we;
                    else if (!p0_b_freeze)
                        r_p0_b_rd_en <= p0_b_en && !p0_b_we;

                    if (USE_EXT_ROT && r_p1_p2_act)
                        r_p1_b_rd_en <= !r_p1_p2_we;
                    else if (!p1_b_freeze)
                        r_p1_b_rd_en <= p1_b_en && !p1_b_we;

                    if (USE_EXT_ROT && !USE_WGT_A64 && r_p2_p2_act)
                        r_p2_b_rd_en <= 1'b1;
                    else if (!p2_b_freeze)
                        r_p2_b_rd_en <= p2_b_en;
                end
            end
            always @(posedge clk) begin
                if (r_p0_b_rd_en && !(USE_EXT_ROT && r_p0_p2_act) && !p0_b_freeze)
                    r_p0_b_rdata <= p0_rdata_final;
                if (r_p1_b_rd_en && !(USE_EXT_ROT && r_p1_p2_act) && !p1_b_freeze)
                    r_p1_b_rdata <= p1_rdata_final;
                if (r_p2_b_rd_en && !(USE_EXT_ROT && !USE_WGT_A64 && r_p2_p2_act) && !p2_b_freeze)
                    r_p2_b_rdata <= p2_rdata_final;
            end
            assign p0_b_rdata = r_p0_b_rdata;
            assign p1_b_rdata = r_p1_b_rdata;
            assign p2_b_rdata = r_p2_b_rdata;
        end else begin : gen_rd_nopipe
            assign p0_b_rdata = p0_rdata_final;
            assign p1_b_rdata = p1_rdata_final;
            assign p2_b_rdata = p2_rdata_final;
        end
        end
    endgenerate

endmodule
