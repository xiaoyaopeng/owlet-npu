// Open-NPU RTL — 64-Channel Per-Channel Parameter Cache Wrapper
// SPDX-License-Identifier: Apache-2.0
//
// Stores 64 per-channel quantization parameter entries (PC_W bits each, e.g.
// 81 bits = mult[14:0] + shift[5:0] + zp[15:0] + bias[ACC_W-1:0]), written
// 4 channels/cycle (sub-banks 0..3 at word address wgrp[3:0]).
//
// Read ports (zero-cycle combinational read):
//   - PPU_N (16) arbitrary channel read ports indexed by ridx_flat[6*lane +: 6]
//   - 16 contiguous ZP-only read ports for channel group {zp_cap_sub[1:0], 4'd0..15}
//
// Target platform selection (via `npu_defines.vh` / -D flags):
//   TARGET_FPGA_XILINX : 4 sub-banks x explicit 1W+3R LUTRAM replicas (maps
//                        1:1 to Xilinx RAM32M without FF fallback)
//   TARGET_FPGA_ALTERA : 4 sub-banks x explicit 1W+1R MLAB-friendly replicas
//                        (`ramstyle = "MLAB, no_rw_check"`)
//   TARGET_ASIC        : Single physical copy (4 sub-banks x 16 x PC_W, zero
//                        replication) + combinational read muxes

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
    input  wire [6*PPU_N-1:0]    ridx_flat,
    input  wire [1:0]            zp_cap_sub,
    output wire [PC_W*PPU_N-1:0] rdata_flat,
    output wire [ZP_W*16-1:0]    zp_cap_flat
);

    wire [PC_W-1:0]       pc_wd [0:3];
    wire [PC_W*PPU_N-1:0] pc_sb_rd_flat [0:3];

    genvar gp_sb, gp_r, gp_bl;
    generate
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_wd
            assign pc_wd[gp_sb] = wdata_flat[PC_W*gp_sb +: PC_W];
        end

`ifdef TARGET_FPGA_XILINX
        // ─── Xilinx FPGA: 4 sub-banks x 1W+3R LUTRAM (RAM32M) replication ───
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_pc_sb
            if (PPU_N == 16) begin : g_ppu16
                // 5 replicated 1W+3R LUTRAM blocks serving read lanes 0..14
                for (gp_r = 0; gp_r < 5; gp_r = gp_r + 1) begin : g_rep3
                    (* ram_style = "distributed" *)
                    reg [PC_W-1:0] mem [0:15];
                    // synopsys translate_off
                    integer mi;
                    initial begin
                        for (mi = 0; mi < 16; mi = mi + 1)
                            mem[mi] = {PC_W{1'b0}};
                    end
                    // synopsys translate_on
                    always @(posedge clk) begin
                        if (we)
                            mem[wgrp] <= pc_wd[gp_sb];
                    end
                    wire [3:0] a0 = ridx_flat[6*(3*gp_r+0) + 2 +: 4];
                    wire [3:0] a1 = ridx_flat[6*(3*gp_r+1) + 2 +: 4];
                    wire [3:0] a2 = ridx_flat[6*(3*gp_r+2) + 2 +: 4];
                    assign pc_sb_rd_flat[gp_sb][PC_W*(3*gp_r+0) +: PC_W] = mem[a0];
                    assign pc_sb_rd_flat[gp_sb][PC_W*(3*gp_r+1) +: PC_W] = mem[a1];
                    assign pc_sb_rd_flat[gp_sb][PC_W*(3*gp_r+2) +: PC_W] = mem[a2];
                end
                // 6th 1W+3R block: read lane 15 + 2 of the 4 halo_output_pad zp ports
                if (1) begin : g_rep5
                    (* ram_style = "distributed" *)
                    reg [PC_W-1:0] mem [0:15];
                    // synopsys translate_off
                    integer mi;
                    initial begin
                        for (mi = 0; mi < 16; mi = mi + 1)
                            mem[mi] = {PC_W{1'b0}};
                    end
                    // synopsys translate_on
                    always @(posedge clk) begin
                        if (we)
                            mem[wgrp] <= pc_wd[gp_sb];
                    end
                    wire [3:0] a15 = ridx_flat[6*15 + 2 +: 4];
                    /* verilator lint_off UNUSEDSIGNAL */
                    wire [PC_W-1:0] z0 = mem[{zp_cap_sub, 2'd0}];
                    wire [PC_W-1:0] z1 = mem[{zp_cap_sub, 2'd1}];
                    /* verilator lint_on UNUSEDSIGNAL */
                    assign pc_sb_rd_flat[gp_sb][PC_W*15 +: PC_W]     = mem[a15];
                    assign zp_cap_flat[ZP_W*(gp_sb + 0) +: ZP_W]     = z0[ZP_LSB +: ZP_W];
                    assign zp_cap_flat[ZP_W*(gp_sb + 4) +: ZP_W]     = z1[ZP_LSB +: ZP_W];
                end
                // Small 16 x ZP_W 1W+2R block for remaining 2 halo_output_pad zp ports
                if (1) begin : g_zp_extra
                    (* ram_style = "distributed" *)
                    reg [ZP_W-1:0] zmem [0:15];
                    // synopsys translate_off
                    integer mi;
                    initial begin
                        for (mi = 0; mi < 16; mi = mi + 1)
                            zmem[mi] = {ZP_W{1'b0}};
                    end
                    // synopsys translate_on
                    always @(posedge clk) begin
                        if (we)
                            zmem[wgrp] <= pc_wd[gp_sb][ZP_LSB +: ZP_W];
                    end
                    assign zp_cap_flat[ZP_W*(gp_sb +  8) +: ZP_W] = zmem[{zp_cap_sub, 2'd2}];
                    assign zp_cap_flat[ZP_W*(gp_sb + 12) +: ZP_W] = zmem[{zp_cap_sub, 2'd3}];
                end
            end else begin : g_ppu_gen
                // Generic PPU_N fallback: 1W+1R LUTRAM per lane + 2x 1W+2R ZP blocks
                for (gp_r = 0; gp_r < PPU_N; gp_r = gp_r + 1) begin : g_rep1
                    (* ram_style = "distributed" *)
                    reg [PC_W-1:0] mem [0:15];
                    // synopsys translate_off
                    integer mi;
                    initial begin
                        for (mi = 0; mi < 16; mi = mi + 1)
                            mem[mi] = {PC_W{1'b0}};
                    end
                    // synopsys translate_on
                    always @(posedge clk) begin
                        if (we)
                            mem[wgrp] <= pc_wd[gp_sb];
                    end
                    wire [3:0] raddr = ridx_flat[6*gp_r + 2 +: 4];
                    assign pc_sb_rd_flat[gp_sb][PC_W*gp_r +: PC_W] = mem[raddr];
                end
                for (gp_r = 0; gp_r < 2; gp_r = gp_r + 1) begin : g_zp2
                    (* ram_style = "distributed" *)
                    reg [ZP_W-1:0] zmem [0:15];
                    // synopsys translate_off
                    integer mi;
                    initial begin
                        for (mi = 0; mi < 16; mi = mi + 1)
                            zmem[mi] = {ZP_W{1'b0}};
                    end
                    // synopsys translate_on
                    always @(posedge clk) begin
                        if (we)
                            zmem[wgrp] <= pc_wd[gp_sb][ZP_LSB +: ZP_W];
                    end
                    wire [1:0] z_lo = {gp_r[0], 1'b0};
                    wire [1:0] z_hi = {gp_r[0], 1'b1};
                    assign zp_cap_flat[ZP_W*(gp_sb + 8*gp_r + 0) +: ZP_W] = zmem[{zp_cap_sub, z_lo}];
                    assign zp_cap_flat[ZP_W*(gp_sb + 8*gp_r + 4) +: ZP_W] = zmem[{zp_cap_sub, z_hi}];
                end
            end
        end

`elsif TARGET_FPGA_ALTERA
        // ─── Altera/Intel FPGA: 4 sub-banks x 1W+1R MLAB-friendly replicas ───
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_pc_sb
            for (gp_r = 0; gp_r < PPU_N; gp_r = gp_r + 1) begin : g_rep1
                (* ramstyle = "MLAB, no_rw_check" *)
                reg [PC_W-1:0] mem [0:15];
                // synopsys translate_off
                integer mi;
                initial begin
                    for (mi = 0; mi < 16; mi = mi + 1)
                        mem[mi] = {PC_W{1'b0}};
                end
                // synopsys translate_on
                always @(posedge clk) begin
                    if (we)
                        mem[wgrp] <= pc_wd[gp_sb];
                end
                wire [3:0] raddr = ridx_flat[6*gp_r + 2 +: 4];
                assign pc_sb_rd_flat[gp_sb][PC_W*gp_r +: PC_W] = mem[raddr];
            end
            for (gp_r = 0; gp_r < 4; gp_r = gp_r + 1) begin : g_zp1
                (* ramstyle = "MLAB, no_rw_check" *)
                reg [ZP_W-1:0] zmem [0:15];
                // synopsys translate_off
                integer mi;
                initial begin
                    for (mi = 0; mi < 16; mi = mi + 1)
                        zmem[mi] = {ZP_W{1'b0}};
                end
                // synopsys translate_on
                always @(posedge clk) begin
                    if (we)
                        zmem[wgrp] <= pc_wd[gp_sb][ZP_LSB +: ZP_W];
                end
                assign zp_cap_flat[ZP_W*(gp_sb + 4*gp_r) +: ZP_W] = zmem[{zp_cap_sub, gp_r[1:0]}];
            end
        end

`else
        // ─── ASIC / Generic: Single physical copy (4 x 16 x PC_W), zero replication ───
        for (gp_sb = 0; gp_sb < 4; gp_sb = gp_sb + 1) begin : g_pc_sb
            reg [PC_W-1:0] mem [0:15];
            // synopsys translate_off
            integer mi;
            initial begin
                for (mi = 0; mi < 16; mi = mi + 1)
                    mem[mi] = {PC_W{1'b0}};
            end
            // synopsys translate_on
            always @(posedge clk) begin
                if (we)
                    mem[wgrp] <= pc_wd[gp_sb];
            end
            for (gp_r = 0; gp_r < PPU_N; gp_r = gp_r + 1) begin : g_rd
                wire [3:0] raddr = ridx_flat[6*gp_r + 2 +: 4];
                assign pc_sb_rd_flat[gp_sb][PC_W*gp_r +: PC_W] = mem[raddr];
            end
            for (gp_r = 0; gp_r < 4; gp_r = gp_r + 1) begin : g_zp
                /* verilator lint_off UNUSEDSIGNAL */
                wire [PC_W-1:0] zp_entry = mem[{zp_cap_sub, gp_r[1:0]}];
                /* verilator lint_on UNUSEDSIGNAL */
                assign zp_cap_flat[ZP_W*(gp_sb + 4*gp_r) +: ZP_W] = zp_entry[ZP_LSB +: ZP_W];
            end
        end
`endif

        // 4:1 sub-bank selection per read lane (shared across all targets)
        for (gp_bl = 0; gp_bl < PPU_N; gp_bl = gp_bl + 1) begin : g_pc_mux
            wire [1:0] bsel = ridx_flat[6*gp_bl +: 2];
            assign rdata_flat[PC_W*gp_bl +: PC_W] =
                (bsel == 2'd0) ? pc_sb_rd_flat[0][PC_W*gp_bl +: PC_W] :
                (bsel == 2'd1) ? pc_sb_rd_flat[1][PC_W*gp_bl +: PC_W] :
                (bsel == 2'd2) ? pc_sb_rd_flat[2][PC_W*gp_bl +: PC_W] :
                                 pc_sb_rd_flat[3][PC_W*gp_bl +: PC_W];
        end
    endgenerate

endmodule
