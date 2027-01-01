// Open-NPU RTL — Post-Processing Unit (PPU) — Single Lane & Shared-Ctrl Core
// SPDX-License-Identifier: Apache-2.0
//
// Pipelined per-channel requantization:
//   acc(40/44b) -> +bias_q[ch] -> *M[ch] -> >>S[ch](+round) -> +zp[ch] -> clamp -> ReLU -> out
//
// Pipeline: 5 register stages, 5-cycle latency, 1 result/cycle throughput.
//   S1:  bias add
//   S2a: partial products — FPGA Xilinx uses 17+27b DSP48E2 PCIN>>17 cascade
//        (0 fabric adders, 0 extra DSPs); ASIC/generic uses balanced 24+20b split
//   S2b: partial-product recombine (cascade PREG on Xilinx) + narrow bypass sat
//   S3:  narrowing 60->32/17b arithmetic right shift by (S-1) extracting rnd_bit
//   S4:  zero-point/Add-B sum with rnd_bit carry-in + constant-bound clamp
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
    localparam PROD_W = ACC_W + MULT_W + 1'b1; // 60 (ACC_W=44) or 48 (ACC_W=32)
    localparam ADD_W  = (HAS_INT16 != 0) ? 32 : 24;
    localparam SAT_W  = (HAS_INT16 != 0) ? 17 : 9;

    wire _unused_ppu_lane = &{1'b0, mode_s2, mode_s3, int16_s3};

    // ─── Per-lane Pipeline Registers ───
    reg                         s1_valid, s2a_valid, s2_valid, s3_valid;

`ifdef TARGET_FPGA_XILINX
    // FPGA-targeted: offload 44-bit Stage-1 bias add onto idle DSP48E2 48-bit ALU
    // (16 DSPs out of 254 free on Ultra96-V2; saves 96 CARRY8 + ~1,000 LUTs).
    (* use_dsp = "yes" *) reg signed [ACC_W-1:0] s1_biased;
`else
    reg signed [ACC_W-1:0]      s1_biased;
`endif
    reg [MULT_W-1:0]            s1_mult_m;
    reg [SHIFT_W-1:0]           s1_shift_s;
    reg signed [ZP_W-1:0]       s1_zp;

    reg signed [ACC_W-1:0]      s2a_bypass;
    reg [SHIFT_W-1:0]           s2a_shift_s;
    reg signed [ZP_W-1:0]       s2a_zp;

    reg                         s2_is_bypass;
    reg signed [SAT_W-1:0]      s2_bypass_sat;
    reg [SHIFT_W-1:0]           s2_shift_s;
    reg signed [ZP_W-1:0]       s2_zp;

    reg signed [ADD_W-1:0]      s3_shifted; // 32b (INT16) / 24b (INT8) for exact Add/Concat + Conv
    reg                         s3_rnd;     // 1-bit rounding carry-in folded into Stage 4 adder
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

    // ─── Stage 2a/2b Multiplier: FPGA DSP48E2 PCIN>>17 cascade vs ASIC balanced split ───
    wire signed [PROD_W-1:0] s2_product_w;

`ifdef TARGET_FPGA_XILINX
    // FPGA-targeted DSP48E2 cascade (LO_BITS=17, HI_BITS=ACC_W-17 = 27b for INT16 / 15b for INT8):
    //   DSP0 (S2a): P0 = {1'b0, lo[16:0]} * {1'b0, M[14:0]} -> PREG (PCOUT)
    //   DSP1 (S2b): P1 = hi * {1'b0, M[14:0]} + (P0 >>> 17) -> PREG (uses hardwired PCIN >> 17)
    // Eliminates the 60-bit fabric partial-product recombine adder with 0 extra DSPs and 0 extra latency.
    localparam LO_BITS   = 17;
    localparam HI_BITS   = ACC_W - LO_BITS;      // 27 (INT16) or 15 (INT8)
    localparam PLO_W     = LO_BITS + MULT_W + 2; // 34-bit signed (non-negative)
    localparam PHI_ACC_W = PROD_W - LO_BITS;     // 43-bit (INT16) or 31-bit (INT8)

    (* use_dsp = "yes" *) reg signed [PLO_W-1:0]     s2a_plo;
    reg signed [HI_BITS-1:0]                         s2a_hi;
    reg [MULT_W-1:0]                                 s2a_mult_m;
    (* use_dsp = "yes" *) reg signed [PHI_ACC_W-1:0] s2_phi_acc;
    reg [LO_BITS-1:0]                                s2_plo_lo;

    always @(posedge clk) begin : pipeline_s2_fpga_cascade
        if (!stall) begin
            s2_phi_acc <= s2a_hi * $signed({1'b0, s2a_mult_m})
                        + (s2a_plo >>> LO_BITS);
            s2_plo_lo  <= s2a_plo[LO_BITS-1:0];

            s2a_plo    <= $signed({1'b0, s1_biased[LO_BITS-1:0]})
                        * $signed({1'b0, s1_mult_m});
            s2a_hi     <= $signed(s1_biased[ACC_W-1:LO_BITS]);
            s2a_mult_m <= s1_mult_m;
        end
    end

    assign s2_product_w = $signed({s2_phi_acc, s2_plo_lo});
`else
    // ASIC / generic balanced parallel partial products (24+20b for INT16, 24+8b for INT8):
    // Rounding is performed post-shift in Stages 3/4, removing the 60-bit barrel
    // left-shifter and 60-bit rounding adder on both ASIC and FPGA.
    localparam LO_BITS = 24;
    localparam HI_BITS = ACC_W - LO_BITS;        // 20 (INT16) or 8 (INT8)
    localparam PLO_W   = LO_BITS + MULT_W + 2;   // 41-bit signed (non-negative)
    localparam PHI_W   = HI_BITS + MULT_W + 1;   // 36-bit (INT16) or 24-bit (INT8)

    reg signed [PLO_W-1:0]  s2a_plo;
    reg signed [PHI_W-1:0]  s2a_phi;
    reg signed [PROD_W-1:0] s2_product_r;

    always @(posedge clk) begin : pipeline_s2_asic
        if (!stall) begin
            s2_product_r <= $signed({{(PROD_W-PLO_W){s2a_plo[PLO_W-1]}}, s2a_plo})
                          + $signed({s2a_phi, {LO_BITS{1'b0}}});
            s2a_plo      <= $signed({1'b0, s1_biased[LO_BITS-1:0]})
                          * $signed({1'b0, s1_mult_m});
            s2a_phi      <= $signed(s1_biased[ACC_W-1:LO_BITS])
                          * $signed({1'b0, s1_mult_m});
        end
    end

    assign s2_product_w = s2_product_r;
`endif

    // Stages 1 & 2 metadata + narrow bypass saturation (shared across FPGA & ASIC)
    wire bp_sgn_w = s2a_bypass[ACC_W-1];
    wire bp_ovf_w = |(s2a_bypass[ACC_W-1:SAT_W-1] ^ {(ACC_W-SAT_W+1){bp_sgn_w}});

    // ─── Stage 1: bias addition (bypassed in Add/Concat mode) ───
    // Single unconditional add inside if (!stall) guarantees Xilinx DSP48E2 maps
    // !stall directly onto CEP (0 stall-mux LUTs) and packs s1_do_bias_w masking
    // into 2-per-LUT6 LUT2s (~22 CLB LUTs/lane instead of 89 LUTs/lane).
    wire s1_do_bias_w = bias_en_s0 && (mode_s0 == MODE_CONV_REQ) && (add_ph_s0 == 2'd0);
    wire signed [ACC_W-1:0] s1_bias_m_w = s1_do_bias_w ? bias : {ACC_W{1'b0}};
    always @(posedge clk) begin : pipeline_s1_bias
        if (!stall)
            s1_biased <= acc_in + s1_bias_m_w;
    end

    always @(posedge clk) begin : pipeline_s12_ctrl
        if (!stall) begin
            // ─── Stage 2b metadata & bypass saturation (keeps DSP PREG mux-free) ───
            s2_is_bypass  <= !((mode_s2a == MODE_CONV_REQ) || (add_ph_s2a != 2'd0));
            s2_bypass_sat <= bp_ovf_w
                           ? (bp_sgn_w ? {1'b1, {(SAT_W-1){1'b0}}}
                                       : {1'b0, {(SAT_W-1){1'b1}}})
                           : s2a_bypass[SAT_W-1:0];
            s2_shift_s    <= s2a_shift_s;
            s2_zp         <= s2a_zp;

            // ─── Stage 2a metadata ───
            s2a_bypass  <= s1_biased;
            s2a_shift_s <= s1_shift_s;
            s2a_zp      <= s1_zp;

            // ─── Stage 1 metadata ───
            s1_mult_m  <= mult_m;
            s1_shift_s <= shift_s;
            s1_zp      <= zero_point;
        end
    end

    // Stages 3 & 4: post-shift rounding right-shifter + constant-bound clamp (FPGA & ASIC)
    // Mathematical identity for 1 <= S < PROD_W:
    //   (P + 2^(S-1)) >>> S == (P >>> S) + P[S-1]
    // Shifting {P, 1'b0} right by S through the 6-stage 2:1 right-shifter (only +1 LSB)
    // produces BOTH (P >>> S)[ADD_W-1:0] in sh0[ADD_W:1] AND the exact rounding bit
    // P[S-1] (0 when S==0) in sh0[0], deleting the separate 60:1 dynamic bit-select
    // tree (~784 LUTs) while preserving Vivado's optimal 2:1->LUT6 stage merging.
    generate
    if (HAS_INT16 != 0) begin : g_s34_int16
        wire signed [32:0] s4_op2_w = (add_ph_s3 == 2'd2)
                                    ? $signed({s4_add_a_r[31], s4_add_a_r})
                                    : ((add_ph_s3 == 2'd0) && zp_en_s3 && (mode_s3 == MODE_CONV_REQ))
                                    ? $signed({{17{s3_zp[ZP_W-1]}}, s3_zp})
                                    : 33'sd0;
`ifdef TARGET_FPGA_XILINX
        // FPGA-only: offload 33-bit Stage-4 add (+s3_rnd CIN) to idle DSP48E2 ALU
        (* use_dsp = "yes" *)
`endif
        wire signed [32:0] s4_zp_res_w = $signed({s3_shifted[31], s3_shifted}) + s4_op2_w
                                       + $signed({32'd0, s3_rnd});

        always @(posedge clk) begin : pipeline_s34
            reg [SHIFT_W-1:0]       eff_sh;
            reg                     sgn;
            reg [PROD_W:0]          ext_p;
            reg [48:0]              sh5;
            reg [32:0]              sh4;
            reg [32:0]              sh3;
            reg [32:0]              sh2;
            reg [32:0]              sh1;
            reg [32:0]              sh0;
            reg                     ovf5, ovf4, ovf3, ovf2, ovf1, ovf0, ovf_all;
            reg signed [31:0]       shifted_v;
            reg                     s3_rnd_v;
            reg signed [32:0]       zp_result;
            reg                     zp_all1_15, zp_all1_7;
            reg                     zp_any1_16, zp_any1_15, zp_any1_7;
            reg                     lt_lo, gt_hi;
            reg signed [DATA_W-1:0] clamped_v;

            if (!stall) begin
            // ─── Stage 4: Phase-A latch / ZP-or-Add-B sum (+s3_rnd CIN) + constant-bound clamp ───
            zp_result = s4_zp_res_w;

            if (s3_valid && (add_ph_s3 == 2'd1))
                s4_add_a_r <= zp_result[31:0];

            zp_all1_15 = &zp_result[31:15];
            zp_all1_7  = zp_all1_15 & (&zp_result[14:7]);
            zp_any1_16 = |zp_result[31:16];
            zp_any1_15 = zp_any1_16 | zp_result[15];
            zp_any1_7  = zp_any1_15 | (|zp_result[14:7]);

            lt_lo = (relu_en_s3 || relu6_en_s3) ? zp_result[32]
                  : int16_s3                    ? (zp_result[32] && !zp_all1_15)
                                                : (zp_result[32] && !zp_all1_7);
            gt_hi = !zp_result[32] && (
                      relu6_en_s3 ? (zp_any1_16 || (zp_result[15:0] > clamp_max_s3[15:0]))
                    : int16_s3    ? zp_any1_15
                                  : zp_any1_7);

            if (lt_lo)
                clamped_v = (relu_en_s3 || relu6_en_s3) ? 16'sd0
                          : int16_s3                    ? -16'sd32768
                                                        : -16'sd128;
            else if (gt_hi)
                clamped_v = relu6_en_s3 ? clamp_max_s3
                          : int16_s3    ? 16'sd32767
                                        : 16'sd127;
            else
                clamped_v = zp_result[DATA_W-1:0];

            out_data <= int16_s3 ? clamped_v : {{8{clamped_v[7]}}, clamped_v[7:0]};

            // ─── Stage 3: PROD_W->32b+1b_rnd 6-stage right-shifter ───
            eff_sh = s2_shift_s;
            sgn    = s2_product_w[PROD_W-1];
            ext_p  = {s2_product_w, 1'b0};

            if (eff_sh[5]) begin
                sh5  = {{(49-(PROD_W+1-32)){sgn}}, ext_p[PROD_W:32]};
                ovf5 = 1'b0;
            end else begin
                sh5  = ext_p[48:0];
                ovf5 = |(s2_product_w[PROD_W-1:48] ^ {(PROD_W-48){sgn}});
            end

            if (eff_sh[4]) begin
                sh4  = sh5[48:16];
                ovf4 = ovf5;
            end else begin
                sh4  = sh5[32:0];
                ovf4 = ovf5 | (|(sh5[48:33] ^ {16{sgn}}));
            end

            if (eff_sh[3]) begin
                sh3  = {{8{sgn}}, sh4[32:8]};
                ovf3 = ovf4;
            end else begin
                sh3  = sh4;
                ovf3 = ovf4 | (|(sh4[32:25] ^ {8{sgn}}));
            end

            if (eff_sh[2]) begin
                sh2  = {{4{sgn}}, sh3[32:4]};
                ovf2 = ovf3;
            end else begin
                sh2  = sh3;
                ovf2 = ovf3 | (|(sh3[24:21] ^ {4{sgn}}));
            end

            if (eff_sh[1]) begin
                sh1  = {{2{sgn}}, sh2[32:2]};
                ovf1 = ovf2;
            end else begin
                sh1  = sh2;
                ovf1 = ovf2 | (|(sh2[20:19] ^ {2{sgn}}));
            end

            if (eff_sh[0]) begin
                sh0  = {sgn, sh1[32:1]};
                ovf0 = ovf1;
            end else begin
                sh0  = sh1;
                ovf0 = ovf1 | (sh1[18] ^ sgn);
            end

            ovf_all = ovf0 | (sh0[17] ^ sgn);

            if (s2_is_bypass) begin
                shifted_v = $signed({{15{s2_bypass_sat[16]}}, s2_bypass_sat});
                s3_rnd_v  = 1'b0;
            end else if (eff_sh >= PROD_W[SHIFT_W-1:0]) begin
                shifted_v = $signed({32{sgn}});
                s3_rnd_v  = 1'b0;
            end else if (add_ph_s2 != 2'd0) begin
                shifted_v = $signed(sh0[32:1]);
                s3_rnd_v  = sh0[0];
            end else if (ovf_all) begin
                shifted_v = sgn ? -32'sd65536 : 32'sd65535;
                s3_rnd_v  = 1'b0;
            end else begin
                shifted_v = $signed({{15{sh0[17]}}, sh0[17:1]});
                s3_rnd_v  = sh0[0];
            end

            s3_shifted <= shifted_v;
            s3_rnd     <= s3_rnd_v;
            s3_zp      <= s2_zp;
            end
        end
    end else begin : g_s34_int8
        // Pure INT8 path: PROD_W(48) -> 24-bit signed (exact for Add/Concat;
        // 9-bit saturated [-256, +255] for Conv/DW/Mul).
        wire signed [24:0] s4_op2_w = (add_ph_s3 == 2'd2)
                                    ? $signed({s4_add_a_r[23], s4_add_a_r})
                                    : ((add_ph_s3 == 2'd0) && zp_en_s3 && (mode_s3 == MODE_CONV_REQ))
                                    ? $signed({{17{s3_zp[7]}}, s3_zp[7:0]})
                                    : 25'sd0;
`ifdef TARGET_FPGA_XILINX
        (* use_dsp = "yes" *)
`endif
        wire signed [24:0] s4_zp_res_w = $signed({s3_shifted[23], s3_shifted}) + s4_op2_w
                                       + $signed({24'd0, s3_rnd});

        always @(posedge clk) begin : pipeline_s34_i8
            reg [SHIFT_W-1:0]       eff_sh;
            reg                     sgn;
            reg [PROD_W:0]          ext_p;
            reg [40:0]              sh5;
            reg [24:0]              sh4;
            reg [24:0]              sh3;
            reg [24:0]              sh2;
            reg [24:0]              sh1;
            reg [24:0]              sh0;
            reg                     ovf5, ovf4, ovf3, ovf2, ovf1, ovf0, ovf_all;
            reg signed [23:0]       shifted_v;
            reg                     s3_rnd_v;
            reg signed [24:0]       zp_result;
            reg                     zp_all1_7, zp_any1_7;
            reg                     lt_lo, gt_hi;
            reg signed [7:0]        clamped_v;

            if (!stall) begin
            // ─── Stage 4 (INT8-only): Phase-A latch / ZP-or-Add-B sum (+s3_rnd CIN) + clamp ───
            zp_result = s4_zp_res_w;

            if (s3_valid && (add_ph_s3 == 2'd1))
                s4_add_a_r <= zp_result[23:0];

            zp_all1_7 = &zp_result[23:7];
            zp_any1_7 = |zp_result[23:7];

            lt_lo = (relu_en_s3 || relu6_en_s3) ? zp_result[24]
                                                : (zp_result[24] && !zp_all1_7);
            gt_hi = !zp_result[24] && (
                      relu6_en_s3 ? (clamp_max_s3[7] || zp_any1_7
                                     || ($signed(zp_result[7:0]) > $signed(clamp_max_s3[7:0])))
                                  : zp_any1_7);

            if (lt_lo)
                clamped_v = (relu_en_s3 || relu6_en_s3) ? 8'sd0 : -8'sd128;
            else if (gt_hi)
                clamped_v = relu6_en_s3 ? clamp_max_s3[7:0] : 8'sd127;
            else
                clamped_v = zp_result[7:0];

            out_data <= clamped_v;

            // ─── Stage 3 (INT8-only): PROD_W->24b+1b_rnd 6-stage right-shifter ───
            eff_sh = s2_shift_s;
            sgn    = s2_product_w[PROD_W-1];
            ext_p  = {s2_product_w, 1'b0};

            if (eff_sh[5]) begin
                sh5  = {{(41-(PROD_W+1-32)){sgn}}, ext_p[PROD_W:32]};
                ovf5 = 1'b0;
            end else begin
                sh5  = ext_p[40:0];
                ovf5 = |(s2_product_w[PROD_W-1:40] ^ {(PROD_W-40){sgn}});
            end

            if (eff_sh[4]) begin
                sh4  = sh5[40:16];
                ovf4 = ovf5;
            end else begin
                sh4  = sh5[24:0];
                ovf4 = ovf5 | (|(sh5[40:25] ^ {16{sgn}}));
            end

            if (eff_sh[3]) begin
                sh3  = {{8{sgn}}, sh4[24:8]};
                ovf3 = ovf4;
            end else begin
                sh3  = sh4;
                ovf3 = ovf4 | (|(sh4[24:17] ^ {8{sgn}}));
            end

            if (eff_sh[2]) begin
                sh2  = {{4{sgn}}, sh3[24:4]};
                ovf2 = ovf3;
            end else begin
                sh2  = sh3;
                ovf2 = ovf3 | (|(sh3[16:13] ^ {4{sgn}}));
            end

            if (eff_sh[1]) begin
                sh1  = {{2{sgn}}, sh2[24:2]};
                ovf1 = ovf2;
            end else begin
                sh1  = sh2;
                ovf1 = ovf2 | (|(sh2[12:11] ^ {2{sgn}}));
            end

            if (eff_sh[0]) begin
                sh0  = {sgn, sh1[24:1]};
                ovf0 = ovf1;
            end else begin
                sh0  = sh1;
                ovf0 = ovf1 | (sh1[10] ^ sgn);
            end

            ovf_all = ovf0 | (sh0[9] ^ sgn);

            if (s2_is_bypass) begin
                shifted_v = $signed({{15{s2_bypass_sat[8]}}, s2_bypass_sat});
                s3_rnd_v  = 1'b0;
            end else if (eff_sh >= PROD_W[SHIFT_W-1:0]) begin
                shifted_v = $signed({24{sgn}});
                s3_rnd_v  = 1'b0;
            end else if (add_ph_s2 != 2'd0) begin
                shifted_v = $signed(sh0[24:1]);
                s3_rnd_v  = sh0[0];
            end else if (ovf_all) begin
                shifted_v = sgn ? -24'sd256 : 24'sd255;
                s3_rnd_v  = 1'b0;
            end else begin
                shifted_v = $signed({{15{sh0[9]}}, sh0[9:1]});
                s3_rnd_v  = sh0[0];
            end

            s3_shifted <= shifted_v;
            s3_rnd     <= s3_rnd_v;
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
