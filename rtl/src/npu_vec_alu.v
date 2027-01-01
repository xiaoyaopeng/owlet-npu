// Open-NPU RTL — Shared Auxiliary Vector ALU (Add/Mul/Concat/Resize/AvgPool-Div)
// SPDX-License-Identifier: Apache-2.0
//
// Encapsulates all auxiliary non-Conv/DW vector arithmetic datapaths using a
// compact 4-lane time-shared single multiplier + rounding right-shifter bank:
//   1. VEC_N-lane (4-lane) shared single 17x17 (INT16) / 9x16 (pure INT8)
//      registered DSP multiplier bank serving Eltwise Add (Phase A/B), Eltwise
//      Mul, Concat requantize, Bilinear Resize (4 parallel taps), and—when
//      HAS_INT16=1—the 4x 16x16 AvgPool reciprocal divider (saving 32+ DSPs).
//   2. VEC_N-lane (4-lane) 33-bit (INT16) / 25-bit (pure INT8) 5-stage rounding
//      right-shifter with in-place Phase-B accumulation into PPU_N-lane output
//      buffer vec_acc_r (eliminating rb34_r and 16x 34-bit downstream adders).
//   3. Bilinear Resize 2-stage interpolation combiners (using lanes 0..3).
//   4. 5-stage pipelined 32x32 AvgPool reciprocal divider (pow2 bypass + 4x 16x16).

`include "npu_defines.vh"

module npu_vec_alu #(
    parameter PPU_N               = `PPU_LANES,
    parameter VEC_N               = 4,
    parameter ACC_W               = `ACC_WIDTH,
    parameter HAS_INT16           = `HAS_INT16,
    parameter HAS_BILINEAR_RESIZE = `HAS_BILINEAR_RESIZE,
    parameter HAS_MUL             = `HAS_MUL,
    parameter OP_AC_W             = (HAS_INT16 != 0) ? 17 : 9,
    parameter OP_BD_W    = (HAS_INT16 != 0) ? 17 : 16,
    parameter VEC_PROD_W = OP_AC_W + OP_BD_W,
    parameter VEC_SH_W   = (HAS_INT16 != 0) ? 33 : 25,
    parameter RSZ_TOP_W  = (HAS_INT16 != 0) ? 26 : 16,
    parameter RSZ_RND_W  = (HAS_INT16 != 0) ? 37 : 26
)(
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        stall,

    // ─── Shared VEC_N-lane (4-lane) Single DSP Multiplier Bank ───
    input  wire [OP_AC_W*VEC_N-1:0]    op_a_flat,
    input  wire [OP_BD_W*VEC_N-1:0]    op_b_flat,

    // ─── Shared VEC_N-lane (4-lane) Slot Buffer Control (OP_MUL only) ───
    // Eltwise Add and Concat rescale run directly on the 16-lane u_ppu_bank,
    // eliminating all rounding right-shifters and Phase-B adders from u_vec_alu.
    input  wire                        mul_we,        // (state == S_ADD_VEC_COMPUTE) && is_mul && av_s2_vld
    input  wire [1:0]                  mul_slot,      // av_s2_slot (0..PPU_N/VEC_N-1)
    output wire [VEC_PROD_W*PPU_N-1:0] av_acc_flat,

    // ─── Bilinear Resize Combiner Outputs (lanes 0..3 of multiplier bank) ───
    output wire signed [RSZ_TOP_W-1:0] rsz_ip_top,
    output wire signed [RSZ_TOP_W-1:0] rsz_ip_bot,
    output wire signed [RSZ_RND_W-1:0] rsz_ip_rnd,

    // ─── 5-Stage Pipelined AvgPool Reciprocal Divider (S0..S4) ───
    input  wire                        pd_active,     // state == S_POOL_VEC_DIV
    input  wire                        pd_s0_vld,
    input  wire                        pd_s0_last,
    input  wire [5:0]                  pd_s0_lane,
    input  wire signed [ACC_W-1:0]     pd_s0_src,
    input  wire [15:0]                 pool_count,
    input  wire [31:0]                 pool_div_rcp_u32,
    output reg                         pd_s4_vld,
    output reg                         pd_s4_last,
    output reg  [5:0]                  pd_s4_lane,
    output reg  signed [ACC_W-1:0]     pd_s4_res
);

    localparam SLOTS = PPU_N / VEC_N; // 4 (PPU_N=16) or 2 (PPU_N=8)

    // ─── Forward declarations for AvgPool divider S1 operands (shared in INT16) ───
    reg        pd_s1_vld, pd_s2_vld, pd_s3_vld;
    reg        pd_s1_last, pd_s2_last, pd_s3_last;
    reg [5:0]  pd_s1_lane, pd_s2_lane, pd_s3_lane;
    reg        pd_s1_neg, pd_s2_neg, pd_s3_neg;
    reg        pd_s1_is1, pd_s2_is1, pd_s3_is1;
    reg signed [ACC_W-1:0] pd_s1_src, pd_s2_src, pd_s3_src;
    reg [31:0] pd_s1_rnd, pd_s2_rnd;
    reg [31:0] pd_s1_rcp;
    reg [31:0] pd_s3_quot;

    // ─── 1. Shared VEC_N-lane (4-lane) Single Multiplier Bank ───
    reg signed [VEC_PROD_W-1:0] mul_p_r   [0:VEC_N-1];

    genvar ml, sl, al;
    generate
        if ((HAS_MUL != 0) || (HAS_BILINEAR_RESIZE != 0) || (HAS_INT16 != 0)) begin : g_vec_bank
            for (ml = 0; ml < VEC_N; ml = ml + 1) begin : g_vec_lane
                wire signed [OP_AC_W-1:0] op_a_l = $signed(op_a_flat[OP_AC_W*ml +: OP_AC_W]);
                wire signed [OP_BD_W-1:0] op_b_l = $signed(op_b_flat[OP_BD_W*ml +: OP_BD_W]);

                wire signed [OP_AC_W-1:0] mul_a_l;
                wire signed [OP_BD_W-1:0] mul_b_l;
                if (HAS_INT16 != 0) begin : g_mul_mux_i16
                    // Time-share the 4x 17x17 DSPs with AvgPool's 4x 16x16 reciprocal multiply.
                    wire [15:0] pd_a16_l = (ml < 2) ? pd_s1_rnd[31:16] : pd_s1_rnd[15:0];
                    wire [15:0] pd_b16_l = ((ml == 0) || (ml == 2)) ? pd_s1_rcp[31:16] : pd_s1_rcp[15:0];
                    if ((HAS_MUL != 0) || (HAS_BILINEAR_RESIZE != 0)) begin : g_mul_mux_both
                        assign mul_a_l = pd_active ? $signed({1'b0, pd_a16_l}) : op_a_l;
                        assign mul_b_l = pd_active ? $signed({1'b0, pd_b16_l}) : op_b_l;
                    end else begin : g_mul_pd_only
                        wire _unused_op = (&{1'b0, op_a_l, op_b_l});
                        assign mul_a_l = $signed({1'b0, pd_a16_l});
                        assign mul_b_l = $signed({1'b0, pd_b16_l});
                    end
                end else begin : g_mul_mux_i8
                    assign mul_a_l = op_a_l;
                    assign mul_b_l = op_b_l;
                end

                wire signed [VEC_PROD_W-1:0] p_w = mul_a_l * mul_b_l;

                always @(posedge clk) begin
                    if (!stall)
                        mul_p_r[ml] <= p_w;
                end
            end
        end else begin : g_vec_bank_off
            wire _unused_vec_ops = (&{1'b0, op_a_flat, op_b_flat});
            for (ml = 0; ml < VEC_N; ml = ml + 1) begin : g_vec_zero
                always @(posedge clk) begin
                    if (!stall)
                        mul_p_r[ml] <= {VEC_PROD_W{1'b0}};
                end
            end
        end

        if (HAS_MUL != 0) begin : g_mul_acc
            reg signed [VEC_PROD_W-1:0] vec_acc_r [0:PPU_N-1];
            for (sl = 0; sl < SLOTS; sl = sl + 1) begin : g_acc_slot
                wire slot_hit_w = (SLOTS == 2) ? (mul_slot[0] == sl[0]) : (mul_slot == sl[1:0]);
                for (al = 0; al < VEC_N; al = al + 1) begin : g_acc_lane
                    always @(posedge clk) begin
                        if (!stall && mul_we && slot_hit_w)
                            vec_acc_r[sl*VEC_N + al] <= mul_p_r[al];
                    end
                    assign av_acc_flat[VEC_PROD_W*(sl*VEC_N + al) +: VEC_PROD_W] = vec_acc_r[sl*VEC_N + al];
                end
            end
        end else begin : g_mul_acc_off
            wire _unused_mul_ctl = (&{1'b0, mul_we, mul_slot});
            assign av_acc_flat = {(VEC_PROD_W*PPU_N){1'b0}};
        end
    endgenerate

    // ─── 3. Bilinear Resize Interpolation Combiners (lanes 0..3) ───
    // Force fabric adders so Vivado does not duplicate the 4 multiplier DSPs.
    generate
        if ((HAS_BILINEAR_RESIZE != 0) && (HAS_INT16 != 0)) begin : g_rsz_i16
`ifdef TARGET_FPGA_XILINX
            (* use_dsp = "no" *) wire signed [25:0] rsz_top_w = mul_p_r[0][25:0] + mul_p_r[1][25:0];
            (* use_dsp = "no" *) wire signed [25:0] rsz_bot_w = mul_p_r[2][25:0] + mul_p_r[3][25:0];
            (* use_dsp = "no" *) wire signed [36:0] rsz_ip2_t_w = ($signed({{3{mul_p_r[0][33]}}, mul_p_r[0]}) <<< 15)
                                                                + $signed({{3{mul_p_r[1][33]}}, mul_p_r[1]});
            (* use_dsp = "no" *) wire signed [36:0] rsz_ip2_b_w = ($signed({{3{mul_p_r[2][33]}}, mul_p_r[2]}) <<< 15)
                                                                + $signed({{3{mul_p_r[3][33]}}, mul_p_r[3]});
            (* use_dsp = "no" *) wire signed [36:0] rsz_sum_w = (rsz_ip2_t_w + rsz_ip2_b_w + 37'sd32768) >>> 16;
`else
            wire signed [25:0] rsz_top_w = mul_p_r[0][25:0] + mul_p_r[1][25:0];
            wire signed [25:0] rsz_bot_w = mul_p_r[2][25:0] + mul_p_r[3][25:0];
            wire signed [36:0] rsz_ip2_t_w = ($signed({{3{mul_p_r[0][33]}}, mul_p_r[0]}) <<< 15)
                                           + $signed({{3{mul_p_r[1][33]}}, mul_p_r[1]});
            wire signed [36:0] rsz_ip2_b_w = ($signed({{3{mul_p_r[2][33]}}, mul_p_r[2]}) <<< 15)
                                           + $signed({{3{mul_p_r[3][33]}}, mul_p_r[3]});
            wire signed [36:0] rsz_sum_w = (rsz_ip2_t_w + rsz_ip2_b_w + 37'sd32768) >>> 16;
`endif
            assign rsz_ip_top = rsz_top_w;
            assign rsz_ip_bot = rsz_bot_w;
            assign rsz_ip_rnd = rsz_sum_w;
        end else if (HAS_BILINEAR_RESIZE != 0) begin : g_rsz_i8
`ifdef TARGET_FPGA_XILINX
            (* use_dsp = "no" *) wire signed [15:0] rsz_top_w = mul_p_r[0][15:0] + mul_p_r[1][15:0];
            (* use_dsp = "no" *) wire signed [15:0] rsz_bot_w = mul_p_r[2][15:0] + mul_p_r[3][15:0];
            (* use_dsp = "no" *) wire signed [25:0] rsz_ip2_t_w = ($signed({mul_p_r[0][24], mul_p_r[0]}) <<< 8)
                                                                + $signed({mul_p_r[1][24], mul_p_r[1]});
            (* use_dsp = "no" *) wire signed [25:0] rsz_ip2_b_w = ($signed({mul_p_r[2][24], mul_p_r[2]}) <<< 8)
                                                                + $signed({mul_p_r[3][24], mul_p_r[3]});
            (* use_dsp = "no" *) wire signed [25:0] rsz_sum_w = (rsz_ip2_t_w + rsz_ip2_b_w + 26'sd32768) >>> 16;
`else
            wire signed [15:0] rsz_top_w = mul_p_r[0][15:0] + mul_p_r[1][15:0];
            wire signed [15:0] rsz_bot_w = mul_p_r[2][15:0] + mul_p_r[3][15:0];
            wire signed [25:0] rsz_ip2_t_w = ($signed({mul_p_r[0][24], mul_p_r[0]}) <<< 8)
                                           + $signed({mul_p_r[1][24], mul_p_r[1]});
            wire signed [25:0] rsz_ip2_b_w = ($signed({mul_p_r[2][24], mul_p_r[2]}) <<< 8)
                                           + $signed({mul_p_r[3][24], mul_p_r[3]});
            wire signed [25:0] rsz_sum_w = (rsz_ip2_t_w + rsz_ip2_b_w + 26'sd32768) >>> 16;
`endif
            assign rsz_ip_top = rsz_top_w;
            assign rsz_ip_bot = rsz_bot_w;
            assign rsz_ip_rnd = rsz_sum_w;
        end else begin : g_rsz_off
            assign rsz_ip_top = {RSZ_TOP_W{1'b0}};
            assign rsz_ip_bot = {RSZ_TOP_W{1'b0}};
            assign rsz_ip_rnd = {RSZ_RND_W{1'b0}};
        end
    endgenerate

    // ─── 4. 5-Stage Pipelined AvgPool Reciprocal Divider (S1..S4) ───
    wire [31:0] pd_s2_p00_w, pd_s2_p01_w, pd_s2_p10_w, pd_s2_p11_w;
    generate
        if (HAS_INT16 != 0) begin : g_pd_mul_shared
            // Reuses mul_p_r[0..3] directly (zero extra DSPs, zero extra FFs).
            assign pd_s2_p00_w = mul_p_r[0][31:0];
            assign pd_s2_p01_w = mul_p_r[1][31:0];
            assign pd_s2_p10_w = mul_p_r[2][31:0];
            assign pd_s2_p11_w = mul_p_r[3][31:0];
        end else begin : g_pd_mul_ded
            reg [31:0] pd_s2_p00, pd_s2_p01, pd_s2_p10, pd_s2_p11;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pd_s2_p00 <= 32'd0; pd_s2_p01 <= 32'd0;
                    pd_s2_p10 <= 32'd0; pd_s2_p11 <= 32'd0;
                end else if (!stall && pd_active && pd_s1_vld) begin
                    pd_s2_p00 <= pd_s1_rnd[31:16] * pd_s1_rcp[31:16];
                    pd_s2_p01 <= pd_s1_rnd[31:16] * pd_s1_rcp[15:0];
                    pd_s2_p10 <= pd_s1_rnd[15:0]  * pd_s1_rcp[31:16];
                    pd_s2_p11 <= pd_s1_rnd[15:0]  * pd_s1_rcp[15:0];
                end
            end
            assign pd_s2_p00_w = pd_s2_p00;
            assign pd_s2_p01_w = pd_s2_p01;
            assign pd_s2_p10_w = pd_s2_p10;
            assign pd_s2_p11_w = pd_s2_p11;
        end
    endgenerate

    wire             pd_s0_neg_w = pd_s0_src[ACC_W-1];
    wire [ACC_W-1:0] pd_s0_abs_w = pd_s0_neg_w ? (-pd_s0_src) : pd_s0_src;
    wire [31:0]      pd_s0_rnd_w = pd_s0_abs_w[31:0] + {17'd0, pool_count[15:1]};

    wire [63:0] pd_s2_prod64_w = ({32'd0, pd_s2_p00_w} << 32)
                               + (({31'd0, pd_s2_p01_w} + {31'd0, pd_s2_p10_w}) << 16)
                               + {32'd0, pd_s2_p11_w};
    wire [31:0] pd_s2_quot_w =
        (pool_count == 16'd2)  ? (pd_s2_rnd >> 1) :
        (pool_count == 16'd4)  ? (pd_s2_rnd >> 2) :
        (pool_count == 16'd8)  ? (pd_s2_rnd >> 3) :
        (pool_count == 16'd16) ? (pd_s2_rnd >> 4) :
        (pool_count == 16'd32) ? (pd_s2_rnd >> 5) :
        (pool_count == 16'd64) ? (pd_s2_rnd >> 6) :
                                 pd_s2_prod64_w[63:32];
    wire signed [ACC_W-1:0] pd_s3_quot_s;
    generate
        if (ACC_W > 32) begin : g_pd_q_ext
            assign pd_s3_quot_s = $signed({{(ACC_W-32){1'b0}}, pd_s3_quot});
        end else begin : g_pd_q_eq
            assign pd_s3_quot_s = $signed(pd_s3_quot[ACC_W-1:0]);
        end
    endgenerate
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
