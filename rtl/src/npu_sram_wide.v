// Open-NPU RTL — Asymmetric Dual-Port Wide SRAM (4x128-bit Physical Architecture)
// SPDX-License-Identifier: Apache-2.0
//
// Same logical capacity (DEPTH x 32-bit words):
//   Port A: 32/64/128-bit write, 32-bit read — DMA / Wishbone
//   Port B: 32-bit write or 64-byte-masked 512-bit write, 512-bit read
//
// Physical Synthesis Architecture (`ifdef SYNTHESIS, BEAT_W=512, DEPTH%16==0):
//   Decomposed into 4 independent 128-bit dual-port SRAM sub-banks
//   (DEPTH/16 x 128-bit each, e.g. 512 x 128-bit = 8 KiB per macro for a 32 KiB
//   pool bank). Cuts physical ASIC macro count by 4x vs 16x32-bit (96 -> 24
//   total macros for the 172 KiB scratchpad) with 16-bit byte write-enables
//   (BWEB) on Port B and 4-bit word write-enables on Port A. Non-16B-aligned
//   Port-B accesses exceeding 52B are split cleanly into 2 cycles by npu_act_pool.
//
// Behavioral Simulation Mode (`ifndef SYNTHESIS):
//   Preserves linear `reg [31:0] mem [0:DEPTH-1]` storage for cocotb unit tests
//   that directly inspect `.mem[addr]`.

`include "npu_defines.vh"

module npu_sram_wide #(
    parameter DEPTH          = 1024,
    parameter ADDR_W         = $clog2(DEPTH),
    parameter BEAT_W         = `SRAM_B_WIDTH,
    parameter PORT_A_W       = 32,
    parameter EXTERNAL_ROT   = 0,  // 1: caller pre-rotates b_wdata_wide/b_wmask and post-rotates b_rdata
    parameter EXTERNAL_ROT_A = 0,  // 1: caller pre-rotates a_wdata by a_addr[1:0] words (zero per-subbank mux)
    parameter NO_B_OOB_RD    = 0,  // 1: caller masks out-of-range Port-B tail words (drops 512b r_b_oob gate per bank)
    parameter ALIGN_A_4W     = 0,  // 1: S4 — Port-A 128b accesses are 4-word (16B) aligned (no carry/oob/subtractor)
    parameter PORT_A_WR_ONLY = 0,  // 1: Port A write-only (drops a_rdata path)
    parameter PORT_B_RD_ONLY = 0   // 1: Port B read-only (with PORT_A_WR_ONLY=1 -> pure 1W1R SDP)
)(
    input  wire                     clk,

    // ─── Port A (DMA 32/64/128-bit write, 32-bit read) ───
    input  wire                     a_en,
    input  wire [(PORT_A_W/32)-1:0] a_we,
    input  wire [ADDR_W-1:0]        a_addr,
    input  wire [PORT_A_W-1:0]      a_wdata,
    output reg  [31:0]              a_rdata,

    // ─── Port B (32-bit or byte-masked wide write, BEAT_W-bit read) ───
    input  wire                     b_en,
    input  wire                     b_we,
    input  wire [ADDR_W-1:0]        b_addr,
    input  wire [31:0]              b_wdata,
    input  wire [BEAT_W/8-1:0]      b_wmask,
    input  wire [BEAT_W-1:0]        b_wdata_wide,
    output reg  [BEAT_W-1:0]        b_rdata
);

    localparam PORT_A_WORDS = PORT_A_W / 32;
    localparam BEAT_WORDS   = BEAT_W / 32;

`ifdef SYNTHESIS
    generate
        if ((BEAT_WORDS == 16) && ((DEPTH % 16) == 0) && (DEPTH >= 32)) begin : gen_phys_4x128
            localparam SUB_DEPTH  = DEPTH / 16;
            localparam SUB_ADDR_W = $clog2(SUB_DEPTH);
            localparam [SUB_ADDR_W:0] SUB_DEPTH_U = SUB_DEPTH[SUB_ADDR_W:0];
            localparam IS_POW2    = (SUB_DEPTH == (1 << SUB_ADDR_W));

            wire [3:0]            a_rot     = a_addr[3:0];
            wire [1:0]            a_sb      = a_addr[3:2];
            wire [SUB_ADDR_W-1:0] a_row     = a_addr[ADDR_W-1:4];
            wire [3:0]            b_rot     = b_addr[3:0];
            wire [1:0]            b_sb      = b_addr[3:2];
            wire [SUB_ADDR_W-1:0] b_row     = b_addr[ADDR_W-1:4];

            wire [127:0] sb_a_rdata [0:3];
            wire [127:0] sb_b_rdata [0:3];
            wire [3:0]   sb_b_oob_w;

            reg  [3:0]   r_a_rot;
            reg  [3:0]   r_b_oob;

            always @(posedge clk) begin
                if (a_en)
                    r_a_rot <= a_rot;
                if (b_en)
                    r_b_oob <= sb_b_oob_w;
            end

            genvar sb, wl;
            for (sb = 0; sb < 4; sb = sb + 1) begin : g_sb
                wire                  sb_a_oob;
                wire [SUB_ADDR_W-1:0] sb_a_addr;
                wire [3:0]            sb_a_we;
                wire [127:0]          sb_a_wd;

                if ((ALIGN_A_4W != 0) && (PORT_A_WORDS == 4)) begin : g_pa4_aligned
                    // S4: a_addr[1:0] == 2'b00 guaranteed; 128b beat maps 1:1 to one sub-bank
                    assign sb_a_oob  = 1'b0;
                    assign sb_a_addr = a_row;
                    assign sb_a_we   = (sb[1:0] == a_sb) ? {4{a_we[0]}} : 4'b0000;
                    assign sb_a_wd   = a_wdata;
                end else begin : g_pa_generic
                    wire a_carry;
                    if (sb == 3) begin : g_ac3
                        assign a_carry = 1'b0;
                    end else begin : g_acn
                        assign a_carry = (sb[1:0] < a_sb);
                    end
                    wire [SUB_ADDR_W:0] a_row_ext = {1'b0, a_row} + {{SUB_ADDR_W{1'b0}}, a_carry};
                    if (IS_POW2) begin : g_aoob_p2
                        assign sb_a_oob = a_row_ext[SUB_ADDR_W];
                    end else begin : g_aoob_np2
                        assign sb_a_oob = (a_row_ext >= SUB_DEPTH_U);
                    end
                    assign sb_a_addr = a_row_ext[SUB_ADDR_W-1:0];

                    for (wl = 0; wl < 4; wl = wl + 1) begin : g_aw
                        wire [3:0] slot = {sb[1:0], wl[1:0]};
                        wire [3:0] a_k  = slot - a_rot;
                        if (PORT_A_WORDS == 1) begin : g_pa1
                            assign sb_a_we[wl]          = (a_k == 4'd0) && a_we[0] && !sb_a_oob;
                            assign sb_a_wd[32*wl +: 32] = a_wdata[31:0];
                        end else if (PORT_A_WORDS == 2) begin : g_pa2
                            assign sb_a_we[wl]          = (a_k < 4'd2) && a_we[a_k[0]] && !sb_a_oob;
                            assign sb_a_wd[32*wl +: 32] = EXTERNAL_ROT_A ? a_wdata[32*wl[0]   +: 32]
                                                                         : a_wdata[32*a_k[0]  +: 32];
                        end else begin : g_pa4
                            assign sb_a_we[wl]          = (a_k < 4'd4) && a_we[a_k[1:0]] && !sb_a_oob;
                            assign sb_a_wd[32*wl +: 32] = EXTERNAL_ROT_A ? a_wdata[32*wl[1:0]  +: 32]
                                                                         : a_wdata[32*a_k[1:0] +: 32];
                        end
                    end
                end

                wire b_carry;
                if (sb == 3) begin : g_bc3
                    assign b_carry = 1'b0;
                end else begin : g_bcn
                    assign b_carry = (sb[1:0] < b_sb);
                end
                wire [SUB_ADDR_W:0]   b_row_ext = {1'b0, b_row} + {{SUB_ADDR_W{1'b0}}, b_carry};
                wire                  sb_b_oob;
                if (IS_POW2) begin : g_boob_p2
                    assign sb_b_oob = b_row_ext[SUB_ADDR_W];
                end else begin : g_boob_np2
                    assign sb_b_oob = (b_row_ext >= SUB_DEPTH_U);
                end
                wire [SUB_ADDR_W-1:0] sb_b_addr = b_row_ext[SUB_ADDR_W-1:0];
                wire [15:0]           sb_b_bwe;
                wire [127:0]          sb_b_wd;
                if (EXTERNAL_ROT) begin : g_b_ext_rot
                    // Parent (npu_act_pool) pre-rotates b_wmask/b_wdata_wide, masks wrapped
                    // non-16B tail words into Pass 2, and folds scalar b_we into b_wmask.
                    assign sb_b_bwe = b_wmask[16*sb +: 16];
                    assign sb_b_wd  = b_wdata_wide[128*sb +: 128];
                end else begin : g_b_int_rot
                    wire b_wide_we = (b_wmask != {BEAT_W/8{1'b0}});
                    for (wl = 0; wl < 4; wl = wl + 1) begin : g_bw
                        wire [3:0] slot = {sb[1:0], wl[1:0]};
                        wire [3:0] b_k  = slot - b_rot;
                        assign sb_b_bwe[4*wl +: 4] = sb_b_oob ? 4'd0
                                                   : b_wide_we ? b_wmask[4*b_k +: 4]
                                                   : ((b_we && (slot == b_rot)) ? 4'hF : 4'd0);
                        assign sb_b_wd[32*wl +: 32] = b_wide_we ? b_wdata_wide[32*b_k +: 32] : b_wdata;
                    end
                end

                assign sb_b_oob_w[sb] = sb_b_oob;

                npu_sram_dp_bank #(
                    .DATA_W         (128),
                    .DEPTH          (SUB_DEPTH),
                    .ADDR_W         (SUB_ADDR_W),
                    .BYTE_WE_B      (1),
                    .WORD_WE_A      (1),
                    .PORT_A_WR_ONLY (PORT_A_WR_ONLY),
                    .PORT_B_RD_ONLY (PORT_B_RD_ONLY)
                ) u_sub_bank (
                    .clk     (clk),
                    .a_en    (a_en && !sb_a_oob),
                    .a_we    (sb_a_we),
                    .a_addr  (sb_a_addr),
                    .a_wdata (sb_a_wd),
                    .a_rdata (sb_a_rdata[sb]),
                    .b_en    (b_en && !sb_b_oob),
                    .b_bwe   (sb_b_bwe),
                    .b_addr  (sb_b_addr),
                    .b_wdata (sb_b_wd),
                    .b_rdata (sb_b_rdata[sb])
                );
            end

            if (EXTERNAL_ROT && (NO_B_OOB_RD != 0)) begin : g_rd_ext_no_oob
                always @(*) begin
                    a_rdata = (PORT_A_WR_ONLY != 0) ? 32'd0
                            : sb_a_rdata[r_a_rot[3:2]][32*r_a_rot[1:0] +: 32];
                    b_rdata = {sb_b_rdata[3], sb_b_rdata[2], sb_b_rdata[1], sb_b_rdata[0]};
                end
            end else if (EXTERNAL_ROT) begin : g_rd_ext_rot
                always @(*) begin
                    a_rdata = (PORT_A_WR_ONLY != 0) ? 32'd0
                            : sb_a_rdata[r_a_rot[3:2]][32*r_a_rot[1:0] +: 32];
                    b_rdata = {
                        r_b_oob[3] ? 128'd0 : sb_b_rdata[3],
                        r_b_oob[2] ? 128'd0 : sb_b_rdata[2],
                        r_b_oob[1] ? 128'd0 : sb_b_rdata[1],
                        r_b_oob[0] ? 128'd0 : sb_b_rdata[0]
                    };
                end
            end else begin : g_rd_int_rot
                reg [3:0] r_b_rot;
                always @(posedge clk) begin
                    if (b_en)
                        r_b_rot <= b_rot;
                end
                wire [511:0] b_rd_s1;
                genvar qi;
                for (qi = 0; qi < 4; qi = qi + 1) begin : g_b_rot128
                    wire [1:0] src_q = r_b_rot[3:2] + qi[1:0];
                    assign b_rd_s1[128*qi +: 128] = r_b_oob[src_q] ? 128'd0 : sb_b_rdata[src_q];
                end
                wire [511:0] b_rd_s2 = r_b_rot[0] ? {b_rd_s1[31:0], b_rd_s1[511:32]} : b_rd_s1;
                wire [511:0] b_rd_s3 = r_b_rot[1] ? {b_rd_s2[63:0], b_rd_s2[511:64]} : b_rd_s2;
                always @(*) begin
                    a_rdata = (PORT_A_WR_ONLY != 0) ? 32'd0
                            : sb_a_rdata[r_a_rot[3:2]][32*r_a_rot[1:0] +: 32];
                    b_rdata = b_rd_s3;
                end
            end
        end else begin : gen_synth_fallback
            reg [31:0] mem [0:DEPTH-1];
            integer aw, wb, bb, ii;
            always @(posedge clk) begin
                if (a_en) begin
                    for (aw = 0; aw < PORT_A_WORDS; aw = aw + 1)
                        if (a_we[aw] && ({1'b0, a_addr} + aw[ADDR_W:0] < DEPTH[ADDR_W:0]))
                            mem[a_addr + aw[ADDR_W-1:0]] <= a_wdata[32*aw +: 32];
                    a_rdata <= mem[a_addr];
                end
                if (b_en) begin
                    if (b_wmask != {BEAT_W/8{1'b0}}) begin
                        for (wb = 0; wb < BEAT_WORDS; wb = wb + 1)
                            if ({1'b0, b_addr} + wb[ADDR_W:0] < DEPTH[ADDR_W:0])
                                for (bb = 0; bb < 4; bb = bb + 1)
                                    if (b_wmask[4*wb + bb])
                                        mem[b_addr + wb[ADDR_W-1:0]][8*bb +: 8]
                                            <= b_wdata_wide[32*wb + 8*bb +: 8];
                    end else if (b_we)
                        mem[b_addr] <= b_wdata;
                    for (ii = 0; ii < BEAT_WORDS; ii = ii + 1)
                        if ({1'b0, b_addr} + ii[ADDR_W:0] < DEPTH[ADDR_W:0])
                            b_rdata[32*ii +: 32] <= mem[b_addr + ii[ADDR_W-1:0]];
                        else
                            b_rdata[32*ii +: 32] <= 32'd0;
                end
            end
        end
    endgenerate
`else
    reg [31:0] mem [0:DEPTH-1];

    integer ii;
    integer wb;
    integer bb;
    initial begin
        for (ii = 0; ii < DEPTH; ii = ii + 1)
            mem[ii] = 32'd0;
    end

    generate
        if (PORT_A_WORDS == 1) begin : gen_porta_narrow
            always @(posedge clk) begin
                if (a_en) begin
                    if (a_we[0])
                        mem[a_addr] <= a_wdata;
                    a_rdata <= mem[a_addr];
                end
            end
        end else begin : gen_porta_wide
            integer aw;
            always @(posedge clk) begin
                if (a_en) begin
                    for (aw = 0; aw < PORT_A_WORDS; aw = aw + 1)
                        if (a_we[aw] && ({1'b0, a_addr} + aw[ADDR_W:0] < DEPTH[ADDR_W:0]))
                            mem[a_addr + aw[ADDR_W-1:0]] <= a_wdata[32*aw +: 32];
                end
            end
            always @(posedge clk) begin
                if (a_en)
                    a_rdata <= mem[a_addr];
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (b_en && (b_wmask != {BEAT_W/8{1'b0}})) begin
            for (wb = 0; wb < BEAT_WORDS; wb = wb + 1)
                if ({1'b0, b_addr} + wb[ADDR_W:0] < DEPTH[ADDR_W:0])
                    for (bb = 0; bb < 4; bb = bb + 1)
                        if (b_wmask[4*wb + bb])
                            mem[b_addr + wb[ADDR_W-1:0]][8*bb +: 8]
                                <= b_wdata_wide[32*wb + 8*bb +: 8];
        end else if (b_en && b_we)
            mem[b_addr] <= b_wdata;
    end

    always @(posedge clk) begin
        if (b_en) begin
            for (ii = 0; ii < BEAT_WORDS; ii = ii + 1)
                if ({1'b0, b_addr} + ii[ADDR_W:0] < DEPTH[ADDR_W:0])
                    b_rdata[32*ii +: 32] <= mem[b_addr + ii[ADDR_W-1:0]];
                else
                    b_rdata[32*ii +: 32] <= 32'd0;
        end
    end
`endif

endmodule
