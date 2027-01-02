// Open-NPU RTL — ARRAY_SIZE-wide PPU bank
// SPDX-License-Identifier: Apache-2.0
//
// Instantiates N single-lane npu_ppu units. Lane 0 also accepts the legacy
// scalar ports so DW / Pool / Add / Resize keep their existing 1-wide feed.

`include "npu_defines.vh"

module npu_ppu_bank #(
    parameter N         = `ARRAY_SIZE,
    parameter ACC_W     = `ACC_WIDTH,
    parameter DATA_W    = `DATA_WIDTH,
    parameter BIAS_W    = `BIAS_WIDTH,
    parameter MULT_W    = `PARAM_M_BITS,
    parameter SHIFT_W             = `PARAM_S_BITS,
    parameter ZP_W                = `PARAM_ZP_BITS,
    parameter HAS_INT16           = `HAS_INT16,
    parameter HAS_BILINEAR_RESIZE = `HAS_BILINEAR_RESIZE
)(
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         stall,

    input  wire [1:0]                   mode,
    input  wire [1:0]                   add_phase, // 0=normal, 1=Add-A, 2=Add-B, 3=Concat
    input  wire                         relu_en,
    input  wire                         relu6_en,
    input  wire                         bias_en,
    input  wire                         zp_en,
    input  wire                         int16_mode,
    input  wire signed [ZP_W-1:0]       clamp_max,

    // Wide feed from the 64-lane row accumulator
    input  wire [ACC_W*N-1:0]           acc_wide,
    input  wire [N-1:0]                 valid_wide,
    input  wire [ACC_W*N-1:0]           bias_wide,
    input  wire [15*N-1:0]              mult_wide,
    input  wire [6*N-1:0]               shift_wide,
    input  wire [ZP_W*N-1:0]            zp_wide,

    // Legacy scalar feed (lane 0), used when valid_wide == 0
    input  wire signed [ACC_W-1:0]      acc_s,
    input  wire                         valid_s,
    input  wire signed [ACC_W-1:0]      bias_s,
    input  wire [14:0]                  mult_s,
    input  wire [5:0]                   shift_s,
    input  wire signed [ZP_W-1:0]       zp_s,

    output wire [DATA_W*N-1:0]          out_wide,
    output wire [N-1:0]                 vout_wide,
    output wire signed [DATA_W-1:0]     out_s,
    output wire                         vout_s
);

    assign out_s  = out_wide[DATA_W-1:0];
    assign vout_s = vout_wide[0];

    wire eff_int16_mode = (HAS_INT16 != 0) ? int16_mode : 1'b0;

    // Single shared 4-stage layer-static control pipeline across all N lanes
    // (saves 22b x 4 x (N-1) = 1,320 FFs / ~150 SRLs in 16-lane bank).
    reg [1:0]             s1_mode, s2a_mode, s2_mode, s3_mode;
    reg [1:0]             s1_add_ph, s2a_add_ph, s2_add_ph, s3_add_ph;
    reg                   s1_relu_en, s2a_relu_en, s2_relu_en, s3_relu_en;
    reg                   s1_relu6_en, s2a_relu6_en, s2_relu6_en, s3_relu6_en;
    reg                   s1_zp_en, s2a_zp_en, s2_zp_en, s3_zp_en;
    reg                   s1_int16, s2a_int16, s2_int16, s3_int16;
    reg signed [ZP_W-1:0] s1_clamp_max, s2a_clamp_max, s2_clamp_max, s3_clamp_max;

    always @(posedge clk) begin
        if (!stall) begin
            s1_mode      <= mode;           s2a_mode      <= s1_mode;      s2_mode      <= s2a_mode;      s3_mode      <= s2_mode;
            s1_add_ph    <= add_phase;      s2a_add_ph    <= s1_add_ph;    s2_add_ph    <= s2a_add_ph;    s3_add_ph    <= s2_add_ph;
            s1_relu_en   <= relu_en;        s2a_relu_en   <= s1_relu_en;   s2_relu_en   <= s2a_relu_en;   s3_relu_en   <= s2_relu_en;
            s1_relu6_en  <= relu6_en;       s2a_relu6_en  <= s1_relu6_en;  s2_relu6_en  <= s2a_relu6_en;  s3_relu6_en  <= s2_relu6_en;
            s1_zp_en     <= zp_en;          s2a_zp_en     <= s1_zp_en;     s2_zp_en     <= s2a_zp_en;     s3_zp_en     <= s2_zp_en;
            s1_int16     <= eff_int16_mode; s2a_int16     <= s1_int16;     s2_int16     <= s2a_int16;     s3_int16     <= s2_int16;
            s1_clamp_max <= clamp_max;      s2a_clamp_max <= s1_clamp_max; s2_clamp_max <= s2a_clamp_max; s3_clamp_max <= s2_clamp_max;
        end
    end

    genvar gi;
    generate
        for (gi = 0; gi < N; gi = gi + 1) begin : lanes
            wire signed [ACC_W-1:0] acc_i;
            wire                    val_i;
            wire signed [ACC_W-1:0] bias_i;
            wire [14:0]             m_i;
            wire [5:0]              s_i;
            wire signed [ZP_W-1:0]  zp_i;

            if ((gi == 0) && (HAS_BILINEAR_RESIZE != 0)) begin : lane0
                assign val_i  = valid_wide[0] | valid_s;
                assign acc_i  = valid_wide[0] ? acc_wide[ACC_W-1:0] : acc_s;
                assign bias_i = valid_wide[0] ? bias_wide[ACC_W-1:0] : bias_s;
                assign m_i    = valid_wide[0] ? mult_wide[14:0] : mult_s;
                assign s_i    = valid_wide[0] ? shift_wide[5:0] : shift_s;
                assign zp_i   = valid_wide[0] ? zp_wide[ZP_W-1:0] : zp_s;
            end else begin : lanen
                if (gi == 0) begin : g_unused_sc
                    wire _unused_s = &{1'b0, valid_s, acc_s, bias_s, mult_s, shift_s, zp_s};
                end
                assign val_i  = valid_wide[gi];
                assign acc_i  = acc_wide[ACC_W*gi +: ACC_W];
                assign bias_i = bias_wide[ACC_W*gi +: ACC_W];
                assign m_i    = mult_wide[15*gi +: 15];
                assign s_i    = shift_wide[6*gi +: 6];
                assign zp_i   = zp_wide[ZP_W*gi +: ZP_W];
            end

            npu_ppu_lane #(
                .ACC_W(ACC_W), .DATA_W(DATA_W), .BIAS_W(BIAS_W),
                .MULT_W(MULT_W), .SHIFT_W(SHIFT_W), .ZP_W(ZP_W),
                .HAS_INT16(HAS_INT16)
            ) u_ppu (
                .clk(clk), .rst_n(rst_n), .stall(stall),
                .mode_s0(mode), .bias_en_s0(bias_en),
                .mode_s2a(s2a_mode), .mode_s2(s2_mode), .mode_s3(s3_mode),
                .add_ph_s0(add_phase), .add_ph_s2a(s2a_add_ph),
                .add_ph_s2(s2_add_ph), .add_ph_s3(s3_add_ph),
                .relu_en_s3(s3_relu_en), .relu6_en_s3(s3_relu6_en),
                .zp_en_s3(s3_zp_en), .int16_s3(s3_int16), .clamp_max_s3(s3_clamp_max),
                .acc_in(acc_i), .in_valid(val_i),
                .bias(bias_i), .mult_m(m_i), .shift_s(s_i), .zero_point(zp_i),
                .out_data(out_wide[DATA_W*gi +: DATA_W]),
                .out_valid(vout_wide[gi])
            );
        end
    endgenerate

endmodule
