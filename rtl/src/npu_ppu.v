// Open-NPU RTL — Post-Processing Unit (PPU) — Single Lane & Shared-Ctrl Core
// SPDX-License-Identifier: Apache-2.0
//
// Pipelined per-channel requantization:
//   acc(40/44b) -> +bias_q[ch] -> *M[ch] -> >>S[ch](+round) -> +zp[ch] -> clamp -> ReLU -> out
//
// Pipeline: 5 register stages, 5-cycle latency, 1 result/cycle throughput.
//   S1:  bias add
//   S2a: split 25x18 parallel DSP partial products (lo[23:0]*M, hi[ACC_W-1:24]*M)
//   S2b: partial-product recombine + rounding bit add
//   S3:  narrowing 60->17-bit arithmetic right shift + overflow-reduce saturation
//   S4:  zero-point add + unified [clamp_lo, clamp_hi] clamp + sign-extend
//
// Modes:
//   CONV_REQ (2'b00):    Full pipeline — bias, mul, shift, zp, clamp, relu
//   ADD      (2'b01):    Bypass bias/mul/shift/zp, apply clamp+relu only
//   RELU_ONLY (2'b10):   Bypass bias/mul/shift/zp, apply clamp+relu only
//   PASSTHROUGH (2'b11): Bypass bias/mul/shift/zp, apply clamp+relu only
//
// npu_ppu_lane receives the layer-static control pipeline (mode/relu/zp_en/
// int16/clamp_max) from npu_ppu_bank (1 shared pipe for all 16 lanes, saving
// 1,320 FFs vs 16x duplication). npu_ppu wraps a single lane with its own
// local control pipeline for standalone unit tests.

`include "npu_defines.vh"

/* verilator lint_off DECLFILENAME */
module npu_ppu_lane #(
    parameter ACC_W     = `ACC_WIDTH,    // 44-bit (INT16) or 32-bit (pure INT8)
    parameter DATA_W    = `DATA_WIDTH,   // 16-bit (INT16) or 8-bit (pure INT8)
    parameter BIAS_W    = `BIAS_WIDTH,   // 64-bit bias (use lower ACC_W bits)
    parameter MULT_W    = `PARAM_M_BITS, // 15-bit M
    parameter SHIFT_W   = `PARAM_S_BITS, // 6-bit S
    parameter ZP_W      = `PARAM_ZP_BITS,// 16-bit (INT16) or 8-bit (pure INT8)
    parameter HAS_INT16 = `HAS_INT16     // 1: INT8+INT16, 0: pure INT8
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         stall,

    // ─── Shared layer-static control pipeline (hoisted in npu_ppu_bank / npu_ppu) ───
    input  wire [1:0]                   mode_s0,
    input  wire                         bias_en_s0,
    input  wire [1:0]                   mode_s2a,
    input  wire [1:0]                   mode_s2,
    input  wire [1:0]                   mode_s3,
    input  wire [1:0]                   add_ph_s0,    // 0=normal, 1=Add-A, 2=Add-B, 3=Concat
    input  wire [1:0]                   add_ph_s2a,
    input  wire [1:0]                   add_ph_s2,
    input  wire [1:0]                   add_ph_s3,
    input  wire                         relu_en_s3,
    input  wire                         relu6_en_s3,
    input  wire                         zp_en_s3,
    input  wire                         int16_s3,
    input  wire signed [ZP_W-1:0]       clamp_max_s3,

    // ─── Per-lane Input & Parameters ───
    input  wire signed [ACC_W-1:0]      acc_in,
    input  wire                         in_valid,
    input  wire signed [ACC_W-1:0]      bias,
    input  wire [MULT_W-1:0]            mult_m,
    input  wire [SHIFT_W-1:0]           shift_s,
    input  wire signed [ZP_W-1:0]       zero_point,

    // ─── Output ───
    output reg  signed [DATA_W-1:0]     out_data,
    output reg                          out_valid
);

    localparam [1:0] MODE_CONV_REQ = 2'b00;

    // ─── Product width: ACC_W + MULT_W + 1 (sign bit from signed x unsigned) ───
    localparam PROD_W  = ACC_W + MULT_W + 1'b1; // 56 (ACC_W=40) or 60 (ACC_W=44)
    localparam LO_BITS = 24;
    localparam HI_BITS = ACC_W - LO_BITS;       // 16..24 (fits 1 DSP48E1)
    localparam PLO_W   = LO_BITS + MULT_W + 2;  // 41-bit signed (non-negative)
    localparam PHI_W   = HI_BITS + MULT_W + 1;  // 32..40-bit signed
    localparam ADD_W   = (HAS_INT16 != 0) ? 32 : 24;

    wire _unused_ppu_lane = &{1'b0, mode_s3, int16_s3};

    // ─── Per-lane Pipeline Registers ───
    reg                         s1_valid, s2a_valid, s2_valid, s3_valid;

    reg signed [ACC_W-1:0]      s1_biased;
    reg [MULT_W-1:0]            s1_mult_m;
    reg [SHIFT_W-1:0]           s1_shift_s;
    reg signed [ZP_W-1:0]       s1_zp;

    reg signed [PLO_W-1:0]      s2a_plo;
    reg signed [PHI_W-1:0]      s2a_phi;
    reg signed [ACC_W-1:0]      s2a_bypass;
    reg [SHIFT_W-1:0]           s2a_shift_s;
    reg signed [ZP_W-1:0]       s2a_zp;

    reg signed [PROD_W-1:0]     s2_product;
    reg [SHIFT_W-1:0]           s2_shift_s;
    reg signed [ZP_W-1:0]       s2_zp;

    reg signed [ADD_W-1:0]      s3_shifted; // 32b (INT16) / 24b (INT8) for exact Add/Concat + Conv
    reg signed [ADD_W-1:0]      s4_add_a_r; // Phase-A scaled operand latch for 2-beat Eltwise Add
    reg signed [ZP_W-1:0]       s3_zp;

    // Valid-flag pipeline (only 5 FFs per lane need async reset)
    always @(posedge clk or negedge rst_n) begin : pipeline_valid
        if (!rst_n) begin
            s1_valid  <= 1'b0;
            s2a_valid <= 1'b0;
            s2_valid  <= 1'b0;
            s3_valid  <= 1'b0;
            out_valid <= 1'b0;
        end else if (!stall) begin
            s1_valid  <= in_valid;
            s2a_valid <= s1_valid;
            s2_valid  <= s2a_valid;
            s3_valid  <= s2_valid;
            // Suppress output pulse on Add Phase A (latched into s4_add_a_r)
            out_valid <= s3_valid && (add_ph_s3 != 2'd1);
        end
    end

    // Stages 1, 2a, 2b (shared across INT16 and pure-INT8 builds)
    always @(posedge clk) begin : pipeline_s12
        reg signed [ACC_W-1:0]  biased_v;
        reg signed [PROD_W-1:0] product_v;

        if (!stall) begin
        // ─── Stage 2b: recombine partial products + rounding bit ───
        if ((mode_s2a == MODE_CONV_REQ) || (add_ph_s2a != 2'd0)) begin
            product_v = $signed({{(PROD_W-PLO_W){s2a_plo[PLO_W-1]}}, s2a_plo})
                      + $signed({s2a_phi, {LO_BITS{1'b0}}});
            if (s2a_shift_s > 0 && s2a_shift_s < PROD_W[SHIFT_W-1:0])
                product_v = product_v + ($signed({{(PROD_W-1){1'b0}}, 1'b1}) << (s2a_shift_s - 1'b1));
        end else begin
            product_v = {{(PROD_W-ACC_W){s2a_bypass[ACC_W-1]}}, s2a_bypass};
        end

        s2_product <= product_v;
        s2_shift_s <= s2a_shift_s;
        s2_zp      <= s2a_zp;

        // ─── Stage 2a: parallel single-DSP partial products ───
        s2a_plo     <= $signed({1'b0, s1_biased[LO_BITS-1:0]}) * $signed({1'b0, s1_mult_m});
        s2a_phi     <= $signed(s1_biased[ACC_W-1:LO_BITS])     * $signed({1'b0, s1_mult_m});
        s2a_bypass  <= s1_biased;
        s2a_shift_s <= s1_shift_s;
        s2a_zp      <= s1_zp;

        // ─── Stage 1: bias addition (bypassed in Add/Concat mode) ───
        if (bias_en_s0 && (mode_s0 == MODE_CONV_REQ) && (add_ph_s0 == 2'd0))
            biased_v = acc_in + bias;
        else
            biased_v = acc_in;

        s1_biased  <= biased_v;
        s1_mult_m  <= mult_m;
        s1_shift_s <= shift_s;
        s1_zp      <= zero_point;
        end
    end

    // Stages 3 & 4: width-specialized right-shifter + unified ZP/Add-B + clamp
    generate
    if (HAS_INT16 != 0) begin : g_s34_int16
        always @(posedge clk) begin : pipeline_s34
            reg [SHIFT_W-1:0]       eff_sh;
            reg                     sgn;
            reg [47:0]              sh5;
            reg [31:0]              sh4;
            reg [31:0]              sh3;
            reg [31:0]              sh2;
            reg [31:0]              sh1;
            reg [31:0]              sh0;
            reg                     ovf5, ovf4, ovf3, ovf2, ovf1, ovf0, ovf_all;
            reg signed [31:0]       shifted_v;
            reg signed [32:0]       op2_v;
            reg signed [32:0]       zp_result;
            reg signed [32:0]       clamp_lo;
            reg signed [32:0]       clamp_hi;
            reg signed [DATA_W-1:0] clamped_v;

            if (!stall) begin
            // ─── Stage 4: Phase-A latch / ZP-or-Add-B sum + unified clamp ───
            if (s3_valid && (add_ph_s3 == 2'd1))
                s4_add_a_r <= s3_shifted;

            clamp_hi = relu6_en_s3 ? $signed({17'd0, clamp_max_s3})
                     : int16_s3    ? 33'sd32767
                                   : 33'sd127;
            clamp_lo = (relu_en_s3 || relu6_en_s3) ? 33'sd0
                     : int16_s3                    ? -33'sd32768
                                                   : -33'sd128;

            if (add_ph_s3 == 2'd2)
                op2_v = $signed({s4_add_a_r[31], s4_add_a_r});
            else if ((add_ph_s3 == 2'd0) && zp_en_s3 && (mode_s3 == MODE_CONV_REQ))
                op2_v = $signed({{17{s3_zp[ZP_W-1]}}, s3_zp});
            else
                op2_v = 33'sd0;

            zp_result = $signed({s3_shifted[31], s3_shifted}) + op2_v;

            if (zp_result < clamp_lo)
                clamped_v = clamp_lo[DATA_W-1:0];
            else if (zp_result > clamp_hi)
                clamped_v = clamp_hi[DATA_W-1:0];
            else
                clamped_v = zp_result[DATA_W-1:0];

            out_data <= int16_s3 ? clamped_v : {{8{clamped_v[7]}}, clamped_v[7:0]};

            // ─── Stage 3: PROD_W->32b right-shifter (exact 32b for Add/Concat, 17b+ovf for Conv) ───
            eff_sh = ((mode_s2 == MODE_CONV_REQ) || (add_ph_s2 != 2'd0)) ? s2_shift_s : {SHIFT_W{1'b0}};
            sgn    = s2_product[PROD_W-1];

            if (eff_sh[5]) begin
                sh5  = {{(48-(PROD_W-32)){sgn}}, s2_product[PROD_W-1:32]};
                ovf5 = 1'b0;
            end else begin
                sh5  = s2_product[47:0];
                ovf5 = |(s2_product[PROD_W-1:48] ^ {(PROD_W-48){sgn}});
            end

            if (eff_sh[4]) begin
                sh4  = sh5[47:16];
                ovf4 = ovf5;
            end else begin
                sh4  = sh5[31:0];
                ovf4 = ovf5 | (|(sh5[47:32] ^ {16{sgn}}));
            end

            if (eff_sh[3]) begin
                sh3  = {{8{sgn}}, sh4[31:8]};
                ovf3 = ovf4;
            end else begin
                sh3  = sh4;
                ovf3 = ovf4 | (|(sh4[31:24] ^ {8{sgn}}));
            end

            if (eff_sh[2]) begin
                sh2  = {{4{sgn}}, sh3[31:4]};
                ovf2 = ovf3;
            end else begin
                sh2  = sh3;
                ovf2 = ovf3 | (|(sh3[23:20] ^ {4{sgn}}));
            end

            if (eff_sh[1]) begin
                sh1  = {{2{sgn}}, sh2[31:2]};
                ovf1 = ovf2;
            end else begin
                sh1  = sh2;
                ovf1 = ovf2 | (|(sh2[19:18] ^ {2{sgn}}));
            end

            if (eff_sh[0]) begin
                sh0  = {sgn, sh1[31:1]};
                ovf0 = ovf1;
            end else begin
                sh0  = sh1;
                ovf0 = ovf1 | (sh1[17] ^ sgn);
            end

            ovf_all = ovf0 | (sh0[16] ^ sgn);

            if (eff_sh >= PROD_W[SHIFT_W-1:0])
                shifted_v = $signed({32{sgn}});
            else if (add_ph_s2 != 2'd0)
                shifted_v = $signed(sh0);
            else if (ovf_all)
                shifted_v = sgn ? -32'sd65536 : 32'sd65535;
            else
                shifted_v = $signed({{15{sh0[16]}}, sh0[16:0]});

            s3_shifted <= shifted_v;
            s3_zp      <= s2_zp;
            end
        end
    end else begin : g_s34_int8
        // Pure INT8 path: PROD_W(48) -> 24-bit signed (exact for Add/Concat;
        // 9-bit saturated [-256, +255] for Conv/DW/Mul).
        always @(posedge clk) begin : pipeline_s34_i8
            reg [SHIFT_W-1:0]       eff_sh;
            reg                     sgn;
            reg [39:0]              sh5;
            reg [23:0]              sh4;
            reg [23:0]              sh3;
            reg [23:0]              sh2;
            reg [23:0]              sh1;
            reg [23:0]              sh0;
            reg                     ovf5, ovf4, ovf3, ovf2, ovf1, ovf0, ovf_all;
            reg signed [23:0]       shifted_v;
            reg signed [24:0]       op2_v;
            reg signed [24:0]       zp_result;
            reg signed [24:0]       clamp_lo;
            reg signed [24:0]       clamp_hi;
            reg signed [7:0]        clamped_v;

            if (!stall) begin
            // ─── Stage 4 (INT8-only): Phase-A latch / ZP-or-Add-B sum + clamp ───
            if (s3_valid && (add_ph_s3 == 2'd1))
                s4_add_a_r <= s3_shifted;

            clamp_hi = relu6_en_s3 ? $signed({{17{clamp_max_s3[ZP_W-1]}}, clamp_max_s3[7:0]})
                                   : 25'sd127;
            clamp_lo = (relu_en_s3 || relu6_en_s3) ? 25'sd0 : -25'sd128;

            if (add_ph_s3 == 2'd2)
                op2_v = $signed({s4_add_a_r[23], s4_add_a_r});
            else if ((add_ph_s3 == 2'd0) && zp_en_s3 && (mode_s3 == MODE_CONV_REQ))
                op2_v = $signed({{17{s3_zp[7]}}, s3_zp[7:0]});
            else
                op2_v = 25'sd0;

            zp_result = $signed({s3_shifted[23], s3_shifted}) + op2_v;

            if (zp_result < clamp_lo)
                clamped_v = clamp_lo[7:0];
            else if (zp_result > clamp_hi)
                clamped_v = clamp_hi[7:0];
            else
                clamped_v = zp_result[7:0];

            out_data <= clamped_v;

            // ─── Stage 3 (INT8-only): PROD_W->24b right-shifter ───
            eff_sh = ((mode_s2 == MODE_CONV_REQ) || (add_ph_s2 != 2'd0)) ? s2_shift_s : {SHIFT_W{1'b0}};
            sgn    = s2_product[PROD_W-1];

            if (eff_sh[5]) begin
                sh5  = {{(40-(PROD_W-32)){sgn}}, s2_product[PROD_W-1:32]};
                ovf5 = 1'b0;
            end else begin
                sh5  = s2_product[39:0];
                ovf5 = |(s2_product[PROD_W-1:40] ^ {(PROD_W-40){sgn}});
            end

            if (eff_sh[4]) begin
                sh4  = sh5[39:16];
                ovf4 = ovf5;
            end else begin
                sh4  = sh5[23:0];
                ovf4 = ovf5 | (|(sh5[39:24] ^ {16{sgn}}));
            end

            if (eff_sh[3]) begin
                sh3  = {{8{sgn}}, sh4[23:8]};
                ovf3 = ovf4;
            end else begin
                sh3  = sh4;
                ovf3 = ovf4 | (|(sh4[23:16] ^ {8{sgn}}));
            end

            if (eff_sh[2]) begin
                sh2  = {{4{sgn}}, sh3[23:4]};
                ovf2 = ovf3;
            end else begin
                sh2  = sh3;
                ovf2 = ovf3 | (|(sh3[15:12] ^ {4{sgn}}));
            end

            if (eff_sh[1]) begin
                sh1  = {{2{sgn}}, sh2[23:2]};
                ovf1 = ovf2;
            end else begin
                sh1  = sh2;
                ovf1 = ovf2 | (|(sh2[11:10] ^ {2{sgn}}));
            end

            if (eff_sh[0]) begin
                sh0  = {sgn, sh1[23:1]};
                ovf0 = ovf1;
            end else begin
                sh0  = sh1;
                ovf0 = ovf1 | (sh1[9] ^ sgn);
            end

            ovf_all = ovf0 | (sh0[8] ^ sgn);

            if (eff_sh >= PROD_W[SHIFT_W-1:0])
                shifted_v = $signed({24{sgn}});
            else if (add_ph_s2 != 2'd0)
                shifted_v = $signed(sh0);
            else if (ovf_all)
                shifted_v = sgn ? -24'sd256 : 24'sd255;
            else
                shifted_v = $signed({{15{sh0[8]}}, sh0[8:0]});

            s3_shifted <= shifted_v;
            s3_zp      <= s2_zp;
            end
        end
    end
    endgenerate

endmodule
/* verilator lint_on DECLFILENAME */

// Standalone single-lane wrapper (preserves exact port interface for unit tests)
module npu_ppu #(
    parameter ACC_W     = `ACC_WIDTH,
    parameter DATA_W    = `DATA_WIDTH,
    parameter BIAS_W    = `BIAS_WIDTH,
    parameter MULT_W    = `PARAM_M_BITS,
    parameter SHIFT_W   = `PARAM_S_BITS,
    parameter ZP_W      = `PARAM_ZP_BITS,
    parameter HAS_INT16 = `HAS_INT16
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire [1:0]                   mode,
    input  wire                         relu_en,
    input  wire                         relu6_en,
    input  wire                         bias_en,
    input  wire                         zp_en,
    input  wire                         int16_mode,
    input  wire signed [ZP_W-1:0]       clamp_max,
    input  wire signed [ACC_W-1:0]      acc_in,
    input  wire                         in_valid,
    input  wire signed [ACC_W-1:0]      bias,
    input  wire [MULT_W-1:0]            mult_m,
    input  wire [SHIFT_W-1:0]           shift_s,
    input  wire signed [ZP_W-1:0]       zero_point,
    output wire signed [DATA_W-1:0]     out_data,
    output wire                         out_valid
);
    wire                  eff_int16_mode = (HAS_INT16 != 0) ? int16_mode : 1'b0;
    reg [1:0]             s1_mode, s2a_mode, s2_mode, s3_mode;
    reg                   s1_relu_en, s2a_relu_en, s2_relu_en, s3_relu_en;
    reg                   s1_relu6_en, s2a_relu6_en, s2_relu6_en, s3_relu6_en;
    reg                   s1_zp_en, s2a_zp_en, s2_zp_en, s3_zp_en;
    reg                   s1_int16, s2a_int16, s2_int16, s3_int16;
    reg signed [ZP_W-1:0] s1_clamp_max, s2a_clamp_max, s2_clamp_max, s3_clamp_max;

    always @(posedge clk) begin
        s1_mode <= mode;       s2a_mode <= s1_mode;       s2_mode <= s2a_mode;       s3_mode <= s2_mode;
        s1_relu_en <= relu_en; s2a_relu_en <= s1_relu_en; s2_relu_en <= s2a_relu_en; s3_relu_en <= s2_relu_en;
        s1_relu6_en <= relu6_en; s2a_relu6_en <= s1_relu6_en; s2_relu6_en <= s2a_relu6_en; s3_relu6_en <= s2_relu6_en;
        s1_zp_en <= zp_en;     s2a_zp_en <= s1_zp_en;     s2_zp_en <= s2a_zp_en;     s3_zp_en <= s2_zp_en;
        s1_int16 <= eff_int16_mode; s2a_int16 <= s1_int16; s2_int16 <= s2a_int16;    s3_int16 <= s2_int16;
        s1_clamp_max <= clamp_max; s2a_clamp_max <= s1_clamp_max;
        s2_clamp_max <= s2a_clamp_max; s3_clamp_max <= s2_clamp_max;
    end

    npu_ppu_lane #(
        .ACC_W(ACC_W), .DATA_W(DATA_W), .BIAS_W(BIAS_W),
        .MULT_W(MULT_W), .SHIFT_W(SHIFT_W), .ZP_W(ZP_W),
        .HAS_INT16(HAS_INT16)
    ) u_lane (
        .clk(clk), .rst_n(rst_n), .stall(1'b0),
        .mode_s0(mode), .bias_en_s0(bias_en),
        .mode_s2a(s2a_mode), .mode_s2(s2_mode), .mode_s3(s3_mode),
        .add_ph_s0(2'd0), .add_ph_s2a(2'd0), .add_ph_s2(2'd0), .add_ph_s3(2'd0),
        .relu_en_s3(s3_relu_en), .relu6_en_s3(s3_relu6_en),
        .zp_en_s3(s3_zp_en), .int16_s3(s3_int16), .clamp_max_s3(s3_clamp_max),
        .acc_in(acc_in), .in_valid(in_valid),
        .bias(bias), .mult_m(mult_m), .shift_s(shift_s), .zero_point(zero_point),
        .out_data(out_data), .out_valid(out_valid)
    );
endmodule
