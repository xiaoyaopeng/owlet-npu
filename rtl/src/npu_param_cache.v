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
    input  wire                  stall,
    input  wire                  we,
    input  wire [3:0]            wgrp,
    input  wire [4*PC_W-1:0]     wdata_flat,
    input  wire [2:0]            rblk,
    input  wire [2:0]            rblk_nxt,
    input  wire                  rdup8,
    input  wire                  rdup8_nxt,
    input  wire [2:0]            zp_cap_sub,
    input  wire [2:0]            zp_cap_sub_nxt,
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

    genvar gp_sb, gp_l, gp_g;
    generate
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_wd
            assign pc_wd[gp_sb]      = wdata_flat[PC_W*gp_sb +: PC_W];
            assign pc_wd_rest[gp_sb] = { pc_wd[gp_sb][HI_LSB +: HI_W],
                                         pc_wd[gp_sb][0      +: LO_W] };
            assign pc_wd_zp[gp_sb]   = pc_wd[gp_sb][ZP_LSB +: ZP_W];
        end

`ifdef TARGET_FPGA_XILINX
        // ─── Xilinx FPGA-targeted SDP Block RAM implementation ───
        // Replaces 928 LUTRAMs (132 RAM32M16 wasting 28/32 entries) with idle
        // RAMB36E2 SDP tiles using 1-cycle lookahead read addresses (rblk_nxt /
        // zp_cap_sub_nxt) for zero-cycle-overhead functional equivalence to ASIC.
        // Every group of 4 lanes shares identical write-enable (wgrp[1:0] or wgrp[0]),
        // packing 4 lanes into 1 wide SDP BRAM bank (5 RAMB36 + 1 RAMB36/18 per group).
        wire _unused_pc_fpga = &{1'b0, rblk, rdup8, zp_cap_sub,
                                 pc_wd_rest[0], pc_wd_rest[1], pc_wd_rest[2], pc_wd_rest[3]};
        localparam NUM_GRP    = (PPU_N == 8) ? 2 : 4;
        localparam GRP_DEPTH  = (PPU_N == 8) ? 8 : 4;
        localparam GRP_AW     = (PPU_N == 8) ? 3 : 2;
        wire [4*ZP_W-1:0] pc_wd_zp4 = {pc_wd_zp[3], pc_wd_zp[2], pc_wd_zp[1], pc_wd_zp[0]};
        for (gp_g = 0; gp_g < NUM_GRP; gp_g = gp_g + 1) begin : g_bram_grp
            wire grp_we = we && ((PPU_N == 8) ? (wgrp[0] == gp_g[0]) : (wgrp[1:0] == gp_g[1:0]));
            wire [GRP_AW-1:0] grp_wa = wgrp[3 -: GRP_AW];
            wire [GRP_AW-1:0] grp_ra = rblk_nxt[GRP_AW-1:0];
            wire [GRP_AW-1:0] grp_za = zp_cap_sub_nxt[GRP_AW-1:0];

            // In 16-lane mode banks 2/3 mirror banks 0/1 in spare BRAM rows.
            // A write targets either a native or a mirror row, never both
            // within one bank. The independent halo ZP port is not mirrored.
            localparam MIRROR = (PPU_N == 16) && (gp_g >= 2);
            localparam ALL_AW = GRP_AW + (MIRROR ? 1 : 0);
            wire mirror_we = MIRROR && we && (wgrp[1:0] == {1'b0, gp_g[0]});
            wire [ALL_AW-1:0] all_wa, all_ra;
            if (MIRROR) begin : g_mirror
                assign all_wa = {~wgrp[1], grp_wa};
                assign all_ra = {rdup8_nxt, grp_ra};
            end else begin : g_native
                assign all_wa = grp_wa;
                assign all_ra = grp_ra;
            end
            (* ram_style = "block" *) reg [4*PC_W-1:0] mem_all [0:(1<<ALL_AW)-1];
            (* ram_style = "block" *) reg [4*ZP_W-1:0] mem_zp  [0:GRP_DEPTH-1];
            reg [4*PC_W-1:0] q_all_r;
            reg [4*ZP_W-1:0] q_zp_r;

            // synopsys translate_off
            integer mi;
            initial begin
                q_all_r = {(4*PC_W){1'b0}};
                q_zp_r  = {(4*ZP_W){1'b0}};
                for (mi = 0; mi < (1<<ALL_AW); mi = mi + 1)
                    mem_all[mi] = {(4*PC_W){1'b0}};
                for (mi = 0; mi < GRP_DEPTH; mi = mi + 1)
                    mem_zp[mi]  = {(4*ZP_W){1'b0}};
            end
            // synopsys translate_on

            always @(posedge clk) begin
                if (grp_we || mirror_we)
                    mem_all[all_wa] <= wdata_flat;
                if (grp_we)
                    mem_zp[grp_wa]  <= pc_wd_zp4;
                if (!stall) begin
                    q_all_r <= mem_all[all_ra];
                    q_zp_r  <= mem_zp[grp_za];
                end
            end

            assign rdata_flat[4*PC_W*gp_g +: 4*PC_W] = q_all_r;
            assign zp_cap_flat[4*ZP_W*gp_g +: 4*ZP_W] = q_zp_r;
        end
`else
        // ─── ASIC / Altera MLAB zero-cycle single-copy RF implementation ───
        wire _unused_pc_asic = &{1'b0, stall, rblk_nxt, rdup8_nxt, zp_cap_sub_nxt};

        if (PPU_N == 8) begin : g_banks8
            // 8 fixed lane banks x 8 entries = 64 channels total (half LUTRAM).
            // Write channel {wgrp[3:0], sb[1:0]} lands in bank {wgrp[0], sb[1:0]}
            // at entry address wgrp[3:1].
            for (gp_l = 0; gp_l < 8; gp_l = gp_l + 1) begin : g_pc_lane
                wire lane_we = we && (wgrp[0] == gp_l[2]);

`ifdef TARGET_FPGA_ALTERA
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

`ifdef TARGET_FPGA_ALTERA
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
`endif
    endgenerate

endmodule
