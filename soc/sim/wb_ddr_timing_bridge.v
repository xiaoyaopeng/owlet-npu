// Open-NPU SoC Simulation — Realistic 8-Bank DDR4/LPDDR4 Wishbone Timing Model
// SPDX-License-Identifier: Apache-2.0
//
// Sits between npu_top's Wishbone-B4 DMA master and LiteX main_ram to model
// realistic external DRAM controller timing at 200 MHz NPU clock:
//   - 8 independent DRAM banks (bank = byte_addr[13:11], 2 KB page size,
//     row = byte_addr[31:14]) with open-page row-buffer tracking
//   - Read burst CAS + controller FIFO latency (default: 18 cycles = 90 ns)
//   - Write burst CWL + write-buffer latency   (default:  8 cycles = 40 ns)
//   - Row-buffer miss precharge + activate     (default: +14 cycles = 70 ns,
//     yielding 32 cycles = 160 ns total on a read row-miss)
//   - Read <-> Write bus turnaround penalty    (default: +6 cycles = 30 ns)
//   - Periodic DRAM auto-refresh               (default: tREFI=1560 cyc [7.8 us],
//     tRFC=52 cyc [260 ns], precharging all open banks)
//   - Runtime plusargs override without recompiling Verilator:
//       +ddr_ideal=1        -> bypass all DRAM delays (0-wait ideal SRAM)
//       +ddr_rd_lat=<N>     -> override open-row read startup cycles
//       +ddr_wr_lat=<N>     -> override open-row write startup cycles
//       +ddr_row_miss=<N>   -> override row-miss (tRP+tRCD) cycles
//       +ddr_turn=<N>       -> override R/W turnaround cycles
//       +ddr_trefi=<N>      -> override refresh interval cycles (0=disable)
//       +ddr_trfc=<N>       -> override refresh stall cycles

`ifndef DDR_TIMING_DEFAULT
`define DDR_TIMING_DEFAULT 1
`endif

module wb_ddr_timing_bridge #(
    parameter DATA_W       = 32,
    parameter WORD_SHIFT   = 2,
    parameter DEFAULT_REAL = `DDR_TIMING_DEFAULT
)(
    input  wire                        clk,
    input  wire                        rst,

    // Slave side (from npu_top Wishbone Master, 32-bit byte address)
    input  wire                        s_cyc_i,
    input  wire                        s_stb_i,
    input  wire                        s_we_i,
    input  wire [31:0]                 s_adr_byte_i,
    input  wire [DATA_W-1:0]           s_dat_i,
    input  wire [(DATA_W/8)-1:0]       s_sel_i,
    input  wire [2:0]                  s_cti_i,
    output wire                        s_ack_o,
    output wire [DATA_W-1:0]           s_dat_o,

    // Master side (to LiteX Wishbone bus, word-shifted address)
    output wire                        m_cyc_o,
    output wire                        m_stb_o,
    output wire                        m_we_o,
    output wire [31-WORD_SHIFT:0]      m_adr_o,
    output wire [DATA_W-1:0]           m_dat_o,
    output wire [(DATA_W/8)-1:0]       m_sel_o,
    output wire [2:0]                  m_cti_o,
    input  wire                        m_ack_i,
    input  wire [DATA_W-1:0]           m_dat_i
);

    localparam [31:0] BUS_BYTES = DATA_W / 8;

    localparam [1:0] ST_IDLE    = 2'd0;
    localparam [1:0] ST_LATENCY = 2'd1;
    localparam [1:0] ST_ACCESS  = 2'd2;

    // Runtime-configurable timing parameters
    integer cfg_ideal;
    integer cfg_rd_lat;
    integer cfg_wr_lat;
    integer cfg_row_miss;
    integer cfg_turn_lat;
    integer cfg_trefi;
    integer cfg_trfc;

    initial begin
        cfg_ideal    = (DEFAULT_REAL != 0) ? 0 : 1;
        cfg_rd_lat   = 18;
        cfg_wr_lat   = 8;
        cfg_row_miss = 14;
        cfg_turn_lat = 6;
        cfg_trefi    = 1560;
        cfg_trfc     = 52;
`ifdef VERILATOR
        void'($value$plusargs("ddr_ideal=%d",    cfg_ideal));
        void'($value$plusargs("ddr_rd_lat=%d",   cfg_rd_lat));
        void'($value$plusargs("ddr_wr_lat=%d",   cfg_wr_lat));
        void'($value$plusargs("ddr_row_miss=%d", cfg_row_miss));
        void'($value$plusargs("ddr_turn=%d",     cfg_turn_lat));
        void'($value$plusargs("ddr_trefi=%d",    cfg_trefi));
        void'($value$plusargs("ddr_trfc=%d",     cfg_trfc));
        if (cfg_ideal != 0)
            $display("[DDR Sim] Mode: IDEAL 0-wait SRAM (%0d-bit bus)", DATA_W);
        else
            $display("[DDR Sim] Mode: REALISTIC 8-Bank DDR4 (%0d-bit, rd=%0d, wr=%0d, row_miss=+%0d, turn=+%0d, tREFI=%0d, tRFC=%0d cyc)",
                     DATA_W, cfg_rd_lat, cfg_wr_lat, cfg_row_miss, cfg_turn_lat, cfg_trefi, cfg_trfc);
`endif
    end

    wire ideal_mode = (cfg_ideal != 0);

    // 8-bank open-page row tracker (2 KB page: col=[10:0], bank=[13:11], row=[31:14])
    wire [2:0]  req_bank = s_adr_byte_i[13:11];
    wire [17:0] req_row  = s_adr_byte_i[31:14];
    wire [20:0] req_page = s_adr_byte_i[31:11];

    reg  [7:0]  bank_valid;
    reg  [17:0] bank_row [0:7];

    reg  [1:0]  state;
    reg  [15:0] lat_cnt;
    reg         burst_open;
    reg  [31:0] expect_addr;
    reg  [20:0] open_page;
    reg         has_last_dir;
    reg         last_we;

    reg  [15:0] ref_timer;
    reg         refresh_pending;

    wire req_valid = s_cyc_i && s_stb_i;

    wire contig_burst_hit = burst_open
                         && (s_we_i == last_we)
                         && (s_adr_byte_i == expect_addr)
                         && (req_page == open_page)
                         && !refresh_pending;

    wire bank_is_hit = (!refresh_pending) && bank_valid[req_bank] && (bank_row[req_bank] == req_row);
    wire dir_switch  = has_last_dir && (s_we_i != last_we);

    wire [15:0] base_lat = s_we_i ? cfg_wr_lat[15:0] : cfg_rd_lat[15:0];
    wire [15:0] miss_lat = bank_is_hit ? 16'd0 : cfg_row_miss[15:0];
    wire [15:0] turn_lat = dir_switch  ? cfg_turn_lat[15:0] : 16'd0;
    wire [15:0] ref_lat  = refresh_pending ? cfg_trfc[15:0] : 16'd0;
    wire [15:0] total_startup_lat = base_lat + miss_lat + turn_lat + ref_lat;

    integer bi;
    always @(posedge clk) begin
        if (rst) begin
            state           <= ST_IDLE;
            lat_cnt         <= 16'd0;
            burst_open      <= 1'b0;
            expect_addr     <= 32'd0;
            open_page       <= 21'd0;
            has_last_dir    <= 1'b0;
            last_we         <= 1'b0;
            bank_valid      <= 8'd0;
            ref_timer       <= 16'd0;
            refresh_pending <= 1'b0;
            for (bi = 0; bi < 8; bi = bi + 1)
                bank_row[bi] <= 18'd0;
        end else if (!ideal_mode) begin
            // Periodic auto-refresh timer
            if (cfg_trefi > 0) begin
                if (ref_timer + 16'd1 >= cfg_trefi[15:0]) begin
                    ref_timer       <= 16'd0;
                    refresh_pending <= 1'b1;
                end else begin
                    ref_timer <= ref_timer + 16'd1;
                end
            end

            case (state)
                ST_IDLE: begin
                    if (!req_valid) begin
                        burst_open <= 1'b0;
                    end else if (contig_burst_hit) begin
                        state <= ST_ACCESS;
                    end else begin
                        if (refresh_pending) begin
                            bank_valid      <= 8'd0;
                            refresh_pending <= 1'b0;
                        end
                        bank_valid[req_bank] <= 1'b1;
                        bank_row[req_bank]   <= req_row;
                        has_last_dir         <= 1'b1;
                        last_we              <= s_we_i;
                        if (total_startup_lat <= 16'd1) begin
                            lat_cnt <= 16'd0;
                            state   <= ST_ACCESS;
                        end else begin
                            lat_cnt <= total_startup_lat - 16'd1;
                            state   <= ST_LATENCY;
                        end
                    end
                end

                ST_LATENCY: begin
                    if (!req_valid) begin
                        burst_open <= 1'b0;
                        state      <= ST_IDLE;
                    end else if (lat_cnt > 16'd1) begin
                        lat_cnt <= lat_cnt - 16'd1;
                    end else begin
                        lat_cnt <= 16'd0;
                        state   <= ST_ACCESS;
                    end
                end

                ST_ACCESS: begin
                    if (!req_valid) begin
                        burst_open <= 1'b0;
                        state      <= ST_IDLE;
                    end else if (m_ack_i) begin
                        expect_addr <= s_adr_byte_i + BUS_BYTES;
                        open_page   <= req_page;
                        burst_open  <= (s_cti_i == 3'b010);
                        state       <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

    wire pass_req = ideal_mode
                  ? req_valid
                  : ((state == ST_ACCESS) ? req_valid : ((state == ST_IDLE) && req_valid && contig_burst_hit));

    assign m_cyc_o = pass_req;
    assign m_stb_o = pass_req;
    assign m_we_o  = s_we_i;
    assign m_adr_o = s_adr_byte_i[31:WORD_SHIFT];
    assign m_dat_o = s_dat_i;
    assign m_sel_o = s_sel_i;
    assign m_cti_o = s_cti_i;

    assign s_ack_o = pass_req ? m_ack_i : 1'b0;
    assign s_dat_o = m_dat_i;

endmodule
