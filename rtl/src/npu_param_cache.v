// Open-NPU RTL — 64-Channel Per-Channel Parameter Cache Wrapper
// SPDX-License-Identifier: Apache-2.0
//
// Stores 64 per-channel quantization parameter entries (PC_W bits each, e.g.
// 81 bits = mult[14:0] + shift[5:0] + zp[15:0] + bias[ACC_W-1:0]), written
// 4 channels/cycle (sub-banks 0..3 at word address wgrp[3:0]).
//
// Read ports (zero-cycle combinational read, contiguous 16-channel block):
//   - PPU_N (16) lanes reading contiguous block {rblk[1:0], 4'd0..15}; when
//     rdup8 is asserted (8-pixel packed row mode, row_pix_sh == 3), lanes
//     8..15 mirror lanes 0..7 so both 8-channel halves share channels 0..7.
//   - 16 contiguous ZP-only read ports for {zp_cap_sub[1:0], 4'd0..15}
//     (used by halo_output_pad in row_cap).
//
// Storage organization (16 lane banks x 4 entries):
//   Because every NPU mode reads a 16-channel aligned block, each PPU lane l
//   (0..15) owns a fixed 4-entry bank storing channels {2'd0..3, l[3:0]}.
//   - Zero cross-lane 4:1 MUXes and zero LUTRAM replication (vs. 24 replicas).
//   - Splitting ZP (1W+2R) from mult/shift/bias (1W+1R) maps the 65-bit
//     non-ZP payload onto simple dual-port LUTRAM (RAM32M SDP on Xilinx,
//     MLAB on Altera) with zero unused-bit warnings.

`include "npu_defines.vh"

module npu_param_cache #(
    parameter PC_W   = 37 + `ACC_WIDTH,
    parameter PPU_N  = `PPU_LANES,
    parameter ZP_LSB = 21,
    parameter ZP_W   = 16
)(
    input  wire                  clk,
    input  wire                  we,
    input  wire [3:0]            wgrp,
    input  wire [4*PC_W-1:0]     wdata_flat,
    input  wire [2:0]            rblk,
    input  wire                  rdup8,
    input  wire [2:0]            zp_cap_sub,
    output wire [PC_W*PPU_N-1:0] rdata_flat,
    output wire [ZP_W*PPU_N-1:0] zp_cap_flat
);

    localparam LO_W   = ZP_LSB;                    // 21 bits: mult[14:0] + shift[5:0]
    localparam HI_LSB = ZP_LSB + ZP_W;             // 37
    localparam HI_W   = PC_W - HI_LSB;             // ACC_W bits: bias
    localparam REST_W = LO_W + HI_W;               // 65 bits (1W+1R SDP)

    wire [PC_W-1:0]   pc_wd      [0:3];
    wire [REST_W-1:0] pc_wd_rest [0:3];
    wire [ZP_W-1:0]   pc_wd_zp   [0:3];

    genvar gp_sb, gp_l;
    generate
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_wd
            assign pc_wd[gp_sb]      = wdata_flat[PC_W*gp_sb +: PC_W];
            assign pc_wd_rest[gp_sb] = { pc_wd[gp_sb][HI_LSB +: HI_W],
                                         pc_wd[gp_sb][0      +: LO_W] };
            assign pc_wd_zp[gp_sb]   = pc_wd[gp_sb][ZP_LSB +: ZP_W];
        end

        if (PPU_N == 8) begin : g_banks8
            // 8 fixed lane banks x 8 entries = 64 channels total (half LUTRAM).
            // Write channel {wgrp[3:0], sb[1:0]} lands in bank {wgrp[0], sb[1:0]}
            // at entry address wgrp[3:1].
            for (gp_l = 0; gp_l < 8; gp_l = gp_l + 1) begin : g_pc_lane
                wire lane_we = we && (wgrp[0] == gp_l[2]);

`ifdef TARGET_FPGA_XILINX
                (* ram_style = "distributed" *) reg [REST_W-1:0] mem_rest [0:7];
                (* ram_style = "distributed" *) reg [ZP_W-1:0]   mem_zp   [0:7];
`elsif TARGET_FPGA_ALTERA
                (* ramstyle = "MLAB, no_rw_check" *) reg [REST_W-1:0] mem_rest [0:7];
                (* ramstyle = "MLAB, no_rw_check" *) reg [ZP_W-1:0]   mem_zp   [0:7];
`else
                reg [REST_W-1:0] mem_rest [0:7];
                reg [ZP_W-1:0]   mem_zp   [0:7];
`endif
                // synopsys translate_off
                integer mi;
                initial begin
                    for (mi = 0; mi < 8; mi = mi + 1) begin
                        mem_rest[mi] = {REST_W{1'b0}};
                        mem_zp[mi]   = {ZP_W{1'b0}};
                    end
                end
                // synopsys translate_on

                always @(posedge clk) begin
                    if (lane_we) begin
                        mem_rest[wgrp[3:1]] <= pc_wd_rest[gp_l[1:0]];
                        mem_zp[wgrp[3:1]]   <= pc_wd_zp[gp_l[1:0]];
                    end
                end

                wire [REST_W-1:0] r_rest = mem_rest[rblk];
                wire [ZP_W-1:0]   r_zp   = mem_zp[rblk];
                assign rdata_flat[PC_W*gp_l +: PC_W]  = { r_rest[LO_W +: HI_W], r_zp, r_rest[0 +: LO_W] };
                assign zp_cap_flat[ZP_W*gp_l +: ZP_W] = mem_zp[zp_cap_sub];
            end
        end else begin : g_banks16
            // 16 fixed lane banks x 4 entries = 64 channels total.
            // Write channel {wgrp[3:0], sb[1:0]} lands in bank {wgrp[1:0], sb[1:0]}
            // at entry address wgrp[3:2].
            wire [PC_W-1:0] lane_rd [0:15];

            for (gp_l = 0; gp_l < 16; gp_l = gp_l + 1) begin : g_pc_lane
                wire lane_we = we && (wgrp[1:0] == gp_l[3:2]);

`ifdef TARGET_FPGA_XILINX
                (* ram_style = "distributed" *) reg [REST_W-1:0] mem_rest [0:3];
                (* ram_style = "distributed" *) reg [ZP_W-1:0]   mem_zp   [0:3];
`elsif TARGET_FPGA_ALTERA
                (* ramstyle = "MLAB, no_rw_check" *) reg [REST_W-1:0] mem_rest [0:3];
                (* ramstyle = "MLAB, no_rw_check" *) reg [ZP_W-1:0]   mem_zp   [0:3];
`else
                reg [REST_W-1:0] mem_rest [0:3];
                reg [ZP_W-1:0]   mem_zp   [0:3];
`endif
                // synopsys translate_off
                integer mi;
                initial begin
                    for (mi = 0; mi < 4; mi = mi + 1) begin
                        mem_rest[mi] = {REST_W{1'b0}};
                        mem_zp[mi]   = {ZP_W{1'b0}};
                    end
                end
                // synopsys translate_on

                always @(posedge clk) begin
                    if (lane_we) begin
                        mem_rest[wgrp[3:2]] <= pc_wd_rest[gp_l[1:0]];
                        mem_zp[wgrp[3:2]]   <= pc_wd_zp[gp_l[1:0]];
                    end
                end

                wire [REST_W-1:0] r_rest = mem_rest[rblk[1:0]];
                wire [ZP_W-1:0]   r_zp   = mem_zp[rblk[1:0]];
                assign lane_rd[gp_l] = { r_rest[LO_W +: HI_W], r_zp, r_rest[0 +: LO_W] };
                assign zp_cap_flat[ZP_W*gp_l +: ZP_W] = mem_zp[zp_cap_sub[1:0]];
            end

            for (gp_l = 0; gp_l < PPU_N; gp_l = gp_l + 1) begin : g_pc_out
                if ((gp_l >= 8) && (gp_l < 16)) begin : g_hi8
                    assign rdata_flat[PC_W*gp_l +: PC_W] = rdup8 ? lane_rd[gp_l - 8] : lane_rd[gp_l];
                end else begin : g_lo
                    assign rdata_flat[PC_W*gp_l +: PC_W] = lane_rd[gp_l[3:0]];
                end
            end
        end
    endgenerate

endmodule
