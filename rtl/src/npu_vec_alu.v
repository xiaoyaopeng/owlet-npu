// Open-NPU RTL — Shared Auxiliary Vector ALU (Add/Mul/Concat/Resize/AvgPool-Div)
// SPDX-License-Identifier: Apache-2.0
//
// Encapsulates all auxiliary non-Conv/DW vector arithmetic datapaths:
//   1. PPU_N-lane (default 16-lane) shared 2x 17x17 registered DSP48E1 multiplier bank
//      serving Eltwise Add, Eltwise Mul, Concat requantize, and Bilinear Resize taps.
//   2. PPU_N-lane 33-bit 5-stage time-shared rounding right-shifter (av_ra34 / av_rb34)
//      with phase-A / phase-B muxing.
//   3. Bilinear Resize 2-stage interpolation combiners (rsz_ip_top / bot / rnd).
//   4. 5-stage pipelined 32x32 AvgPool reciprocal divider (4x 16x16 DSP48E1 + pow2 bypass).

`include "npu_defines.vh"

module npu_vec_alu #(
    parameter PPU_N = `PPU_LANES,
    parameter ACC_W = `ACC_WIDTH
)(
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     stall,

    // ─── Shared PPU_N-lane 17x17 DSP Multiplier Bank (Add/Mul/Concat/Resize) ───
    input  wire [17*PPU_N-1:0]      op_a_flat,
    input  wire [17*PPU_N-1:0]      op_b_flat,
    input  wire [17*PPU_N-1:0]      op_c_flat,
    input  wire [17*PPU_N-1:0]      op_d_flat,

    // ─── Shared PPU_N-lane 33-bit Rounding Right-Shifter Control ───
    input  wire                     sh_active,     // state == S_ADD_VEC_COMPUTE
    input  wire                     sh_s2_vld,     // av_s2_vld
    input  wire                     sh_sel_b,      // av_s2_b_r (0=phase A, 1=phase B)
    input  wire                     sh_need_b,     // !(is_mul || is_concat)
    input  wire                     is_mul,
    input  wire [5:0]               add_S_A,
    input  wire [5:0]               add_S_B,
    input  wire signed [32:0]       add_rnd_a,
    input  wire signed [32:0]       add_rnd_b,
    output wire [34*PPU_N-1:0]      av_ra34_flat,
    output wire [34*PPU_N-1:0]      av_rb34_flat,

    // ─── Bilinear Resize Combiner Outputs (lanes 0..1 of multiplier bank) ───
    output wire signed [25:0]       rsz_ip_top,
    output wire signed [25:0]       rsz_ip_bot,
    output wire signed [36:0]       rsz_ip_rnd,

    // ─── 5-Stage Pipelined AvgPool Reciprocal Divider (S0..S4) ───
    input  wire                     pd_active,     // state == S_POOL_VEC_DIV
    input  wire                     pd_s0_vld,
    input  wire                     pd_s0_last,
    input  wire [5:0]               pd_s0_lane,
    input  wire signed [ACC_W-1:0]  pd_s0_src,
    input  wire [15:0]              pool_count,
    input  wire [31:0]              pool_div_rcp_u32,
    output reg                      pd_s4_vld,
    output reg                      pd_s4_last,
    output reg  [5:0]               pd_s4_lane,
    output reg  signed [ACC_W-1:0]  pd_s4_res
);

    // ─── 1. Shared PPU_N-lane 2x 17x17 DSP48E1 Multiplier Bank ───
    reg signed [33:0] mul_p0_r [0:PPU_N-1];
    reg signed [33:0] mul_p1_r [0:PPU_N-1];
    reg signed [33:0] ra34_r   [0:PPU_N-1];
    reg signed [33:0] rb34_r   [0:PPU_N-1];

    wire [5:0]        sh_amt_w   = sh_sel_b ? add_S_B   : add_S_A;
    wire signed [32:0] sh_rnd33_w = sh_sel_b ? add_rnd_b : add_rnd_a;
    wire              sh_ra_en   = sh_active && sh_s2_vld && !sh_sel_b;
    wire              sh_rb_en   = sh_active && sh_s2_vld &&  sh_sel_b;
    wire              sh_rb_clr  = sh_ra_en && !sh_need_b;

    genvar ml;
    generate
        for (ml = 0; ml < PPU_N; ml = ml + 1) begin : g_vec_lane
            wire signed [16:0] op_a_l = $signed(op_a_flat[17*ml +: 17]);
            wire signed [16:0] op_b_l = $signed(op_b_flat[17*ml +: 17]);
            wire signed [16:0] op_c_l = $signed(op_c_flat[17*ml +: 17]);
            wire signed [16:0] op_d_l = $signed(op_d_flat[17*ml +: 17]);

            wire signed [33:0] p0_w   = op_a_l * op_b_l;
            wire signed [33:0] p1_w   = op_c_l * op_d_l;

            always @(posedge clk) begin
                if (!stall) begin
                    mul_p0_r[ml] <= p0_w;
                    mul_p1_r[ml] <= p1_w;
                end
            end

            // ─── 2. Time-Shared 33-bit 5-Stage Rounding Right-Shifter ───
            wire [31:0]        sh_p32_w   = sh_sel_b ? mul_p1_r[ml][31:0]
                                                     : mul_p0_r[ml][31:0];
            wire signed [32:0] sh_p33_w   = $signed({sh_p32_w[31], sh_p32_w});
            wire signed [32:0] sh_sum33_w = sh_p33_w + sh_rnd33_w;
            wire signed [32:0] sh_s5_w    = sh_sum33_w >>> sh_amt_w[4:0];
            wire signed [32:0] sh_res33_w = (sh_amt_w == 6'd0) ? sh_p33_w
                                          : sh_amt_w[5] ? ((sh_amt_w == 6'd32) ? 33'sd0 : {33{sh_p33_w[32]}})
                                                        : sh_s5_w;

            always @(posedge clk) begin
                if (!stall) begin
                    if (sh_ra_en)
                        ra34_r[ml] <= is_mul ? mul_p0_r[ml] : {sh_res33_w[32], sh_res33_w};
                    if (sh_rb_clr)
                        rb34_r[ml] <= 34'sd0;
                    else if (sh_rb_en)
                        rb34_r[ml] <= {sh_res33_w[32], sh_res33_w};
                end
            end

            assign av_ra34_flat[34*ml +: 34] = ra34_r[ml];
            assign av_rb34_flat[34*ml +: 34] = rb34_r[ml];
        end
    endgenerate

    // ─── 3. Bilinear Resize Interpolation Combiners ───
    assign rsz_ip_top = mul_p0_r[0][25:0] + mul_p1_r[0][25:0];
    assign rsz_ip_bot = mul_p0_r[1][25:0] + mul_p1_r[1][25:0];
    wire signed [36:0] rsz_ip2_t_w = ($signed({{3{mul_p0_r[0][33]}}, mul_p0_r[0]}) <<< 15)
                                   + $signed({{3{mul_p1_r[0][33]}}, mul_p1_r[0]});
    wire signed [36:0] rsz_ip2_b_w = ($signed({{3{mul_p0_r[1][33]}}, mul_p0_r[1]}) <<< 15)
                                   + $signed({{3{mul_p1_r[1][33]}}, mul_p1_r[1]});
    assign rsz_ip_rnd = (rsz_ip2_t_w + rsz_ip2_b_w + 37'sd32768) >>> 16;

    // ─── 4. 5-Stage Pipelined AvgPool Reciprocal Divider (S1..S4) ───
    reg                    pd_s1_vld, pd_s2_vld, pd_s3_vld;
    reg                    pd_s1_last, pd_s2_last, pd_s3_last;
    reg [5:0]              pd_s1_lane, pd_s2_lane, pd_s3_lane;
    reg                    pd_s1_neg, pd_s2_neg, pd_s3_neg;
    reg                    pd_s1_is1, pd_s2_is1, pd_s3_is1;
    reg signed [ACC_W-1:0] pd_s1_src, pd_s2_src, pd_s3_src;
    reg [31:0]             pd_s1_rnd, pd_s2_rnd;
    reg [31:0]             pd_s1_rcp;
    reg [31:0]             pd_s2_p00, pd_s2_p01, pd_s2_p10, pd_s2_p11;
    reg [31:0]             pd_s3_quot;

    wire                   pd_s0_neg_w = pd_s0_src[ACC_W-1];
    wire [ACC_W-1:0]       pd_s0_abs_w = pd_s0_neg_w ? (-pd_s0_src) : pd_s0_src;
    wire [31:0]            pd_s0_rnd_w = pd_s0_abs_w[31:0] + {17'd0, pool_count[15:1]};

    wire [63:0] pd_s2_prod64_w = ({32'd0, pd_s2_p00} << 32)
                               + (({31'd0, pd_s2_p01} + {31'd0, pd_s2_p10}) << 16)
                               + {32'd0, pd_s2_p11};
    wire [31:0] pd_s2_quot_w =
        (pool_count == 16'd2)  ? (pd_s2_rnd >> 1) :
        (pool_count == 16'd4)  ? (pd_s2_rnd >> 2) :
        (pool_count == 16'd8)  ? (pd_s2_rnd >> 3) :
        (pool_count == 16'd16) ? (pd_s2_rnd >> 4) :
        (pool_count == 16'd32) ? (pd_s2_rnd >> 5) :
        (pool_count == 16'd64) ? (pd_s2_rnd >> 6) :
                                 pd_s2_prod64_w[63:32];
    wire signed [ACC_W-1:0] pd_s3_quot_s = $signed({{(ACC_W-32){1'b0}}, pd_s3_quot});
    wire signed [ACC_W-1:0] pd_s3_res_w  = pd_s3_is1 ? pd_s3_src
                                         : (pd_s3_neg ? (-pd_s3_quot_s) : pd_s3_quot_s);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pd_s1_vld  <= 1'b0; pd_s2_vld  <= 1'b0; pd_s3_vld  <= 1'b0; pd_s4_vld  <= 1'b0;
            pd_s1_last <= 1'b0; pd_s2_last <= 1'b0; pd_s3_last <= 1'b0; pd_s4_last <= 1'b0;
            pd_s1_lane <= 6'd0; pd_s2_lane <= 6'd0; pd_s3_lane <= 6'd0; pd_s4_lane <= 6'd0;
            pd_s1_src  <= {ACC_W{1'b0}}; pd_s2_src <= {ACC_W{1'b0}}; pd_s3_src <= {ACC_W{1'b0}};
            pd_s1_neg  <= 1'b0; pd_s2_neg  <= 1'b0; pd_s3_neg  <= 1'b0;
            pd_s1_is1  <= 1'b0; pd_s2_is1  <= 1'b0; pd_s3_is1  <= 1'b0;
            pd_s1_rnd  <= 32'd0; pd_s2_rnd <= 32'd0; pd_s1_rcp <= 32'd0;
            pd_s2_p00  <= 32'd0; pd_s2_p01 <= 32'd0; pd_s2_p10 <= 32'd0; pd_s2_p11 <= 32'd0;
            pd_s3_quot <= 32'd0; pd_s4_res <= {ACC_W{1'b0}};
        end else if (stall) begin
            // Freeze divider pipeline in lockstep with compute_stall
        end else if (pd_active) begin
            pd_s1_vld <= pd_s0_vld;
            if (pd_s0_vld) begin
                pd_s1_last <= pd_s0_last;
                pd_s1_lane <= pd_s0_lane;
                pd_s1_neg  <= pd_s0_neg_w;
                pd_s1_is1  <= (pool_count == 16'd1);
                pd_s1_src  <= pd_s0_src;
                pd_s1_rnd  <= pd_s0_rnd_w;
                pd_s1_rcp  <= pool_div_rcp_u32;
            end
            pd_s2_vld <= pd_s1_vld;
            if (pd_s1_vld) begin
                pd_s2_last <= pd_s1_last;
                pd_s2_lane <= pd_s1_lane;
                pd_s2_neg  <= pd_s1_neg;
                pd_s2_is1  <= pd_s1_is1;
                pd_s2_src  <= pd_s1_src;
                pd_s2_rnd  <= pd_s1_rnd;
                pd_s2_p00  <= pd_s1_rnd[31:16] * pd_s1_rcp[31:16];
                pd_s2_p01  <= pd_s1_rnd[31:16] * pd_s1_rcp[15:0];
                pd_s2_p10  <= pd_s1_rnd[15:0]  * pd_s1_rcp[31:16];
                pd_s2_p11  <= pd_s1_rnd[15:0]  * pd_s1_rcp[15:0];
            end
            pd_s3_vld <= pd_s2_vld;
            if (pd_s2_vld) begin
                pd_s3_last <= pd_s2_last;
                pd_s3_lane <= pd_s2_lane;
                pd_s3_neg  <= pd_s2_neg;
                pd_s3_is1  <= pd_s2_is1;
                pd_s3_src  <= pd_s2_src;
                pd_s3_quot <= pd_s2_quot_w;
            end
            pd_s4_vld <= pd_s3_vld;
            if (pd_s3_vld) begin
                pd_s4_last <= pd_s3_last;
                pd_s4_lane <= pd_s3_lane;
                pd_s4_res  <= pd_s3_res_w;
            end
        end else begin
            pd_s1_vld <= 1'b0;
            pd_s2_vld <= 1'b0;
            pd_s3_vld <= 1'b0;
            pd_s4_vld <= 1'b0;
        end
    end

endmodule
