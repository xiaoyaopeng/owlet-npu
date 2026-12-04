// Minimal Verilator testbench for Open-NPU SoC
// Drives clock, captures UART output from BIOS boot

#include <verilated.h>
#include "Vsim.h"
#include <cstdio>
#include <cstdlib>

#ifdef VCD_TRACE
#include <verilated_vcd_c.h>
#endif

#ifdef PROFILE_TRACE
#include "soc_trace_collector.h"
#ifndef PROFILE_DMA_BUS_WIDTH
#define PROFILE_DMA_BUS_WIDTH 128
#endif
#endif

#define MAX_SIM_TIME 20000000000  // 20B cycles — model_e (31 layers) needs >5B
// sim_time counts half-cycles (2 per clock), so 12B here = 6B cycles of
// UART silence. model_c int16 L2 (390 tiles) needs ~1.4B cycles with no
// UART output — the old 3B (1.5B cycles) marginally killed it mid-layer.
#define UART_TIMEOUT  12000000000

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

#ifdef VCD_TRACE
    Verilated::traceEverOn(true);
#endif

    Vsim* top = new Vsim;

#ifdef PROFILE_TRACE
    owlet::SocTraceCollector owlet_tracer(PROFILE_DMA_BUS_WIDTH, 200);
#endif

#ifdef VCD_TRACE
    VerilatedVcdC* tfp = new VerilatedVcdC;
    top->trace(tfp, 99);
    tfp->open("sim.vcd");
    printf("[SoC Sim] VCD tracing enabled → sim.vcd\n");
    bool vcd_active = false;
    uint64_t vcd_start = 0;
    uint64_t vcd_duration = 0;
    const char* vcd_env = getenv("VCD_WINDOW");
    if (vcd_env) vcd_duration = strtoull(vcd_env, NULL, 10);
    else vcd_duration = 5000000;  // Default: 5M cycles window
#endif

    // Initialize signals
    top->sys_clk = 0;
    top->sys_rst = 1;  // Assert reset
    top->serial_sink_valid = 0;
    top->serial_sink_data = 0;
    top->serial_source_ready = 1;  // Always ready to receive UART data
    top->sim_trace = 0;

    // Hold reset for 10 clock cycles
    for (int i = 0; i < 20; i++) {
        top->sys_clk = !top->sys_clk;
        top->eval();
    }
    top->sys_rst = 0;  // Deassert reset

    uint64_t sim_time = 0;
    uint64_t last_uart_time = 0;
    int uart_bytes = 0;
    int dma_wr_count = 0;  // Track DMA writes for debug
    bool layer0_started = false;
    int result_code = -1;  // -1 running, 0 PASS, 1 FAIL

    printf("[SoC Sim] Starting VexRiscv + NPU SoC simulation...\n");
    printf("[SoC Sim] Reset deasserted, waiting for BIOS UART output...\n");
    printf("---UART OUTPUT BEGIN---\n");

    while (sim_time < MAX_SIM_TIME && !Verilated::gotFinish()) {
        // Toggle clock
        top->sys_clk = !top->sys_clk;
        top->eval();
        sim_time++;

        // Check UART output on rising edge
        if (top->sys_clk) {
#ifdef PROFILE_TRACE
            owlet_tracer.sample(sim_time / 2, top);
#endif
#ifdef VCD_TRACE
            // Start VCD when NPU becomes busy (layer 0 starts)
            // Detect by monitoring NPU interrupt or UART "Layers:" message
            if (!vcd_active && uart_bytes > 100) {
                // UART has printed the header, NPU should be starting soon
                vcd_active = true;
                vcd_start = sim_time;
                printf("[SoC Sim] VCD recording started at cycle %lu (window=%lu)\n",
                       sim_time / 2, vcd_duration / 2);
            }
            if (vcd_active) {
                tfp->dump(sim_time);
                if (sim_time - vcd_start > vcd_duration) {
                    vcd_active = false;
                    printf("[SoC Sim] VCD recording stopped at cycle %lu\n", sim_time / 2);
                }
            }
#endif
            if (top->serial_source_valid) {
                char c = (char)(top->serial_source_data & 0xFF);
                putchar(c);
                fflush(stdout);
                uart_bytes++;
                last_uart_time = sim_time;

                // Perf: timestamp completed layer-result UART lines
                static char linebuf[256];
                static int linepos = 0;
                if (c == '\n' || linepos >= 250) {
                    linebuf[linepos] = 0;
                    if ((linepos > 4 && linebuf[0] == ' ' && linebuf[1] == ' '
                         && linebuf[2] == 'L' && strchr(linebuf, ':'))
                        || strstr(linebuf, "RESULT")
                        || strstr(linebuf, "STL")
                        || strstr(linebuf, "PERF_")) {
                        printf("[PERF] cyc=%lu | %s\n", sim_time / 2, linebuf);
                    }
                    if (strstr(linebuf, "RESULT: PASS"))
                        result_code = 0;
                    else if (strstr(linebuf, "RESULT: FAIL"))
                        result_code = 1;
                    linepos = 0;
                } else if (c != '\r') {
                    linebuf[linepos++] = c;
                }
            }

            if (result_code >= 0 && (sim_time - last_uart_time) > 100000) {
                break;
            }

            // Early termination: if we've received UART data and then
            // nothing for UART_TIMEOUT cycles, BIOS has finished printing
            if (uart_bytes > 100 && (sim_time - last_uart_time) > UART_TIMEOUT) {
                break;
            }
        }
    }

    printf("\n---UART OUTPUT END---\n");
    printf("[SoC Sim] Simulation ended at cycle %lu, %d UART bytes received\n",
           sim_time / 2, uart_bytes);

#ifdef PROFILE_TRACE
    owlet_tracer.flush_and_save();
#endif
#ifdef VCD_TRACE
    tfp->close();
    delete tfp;
#endif
    top->final();
    delete top;
    if (result_code == 0)
        return 0;
    if (result_code == 1)
        fprintf(stderr, "[SoC Sim] FAIL: RESULT: FAIL\n");
    else if (sim_time >= MAX_SIM_TIME)
        fprintf(stderr, "[SoC Sim] FAIL: hit MAX_SIM_TIME without RESULT: PASS\n");
    else
        fprintf(stderr,
                "[SoC Sim] FAIL: no RESULT: PASS (uart_bytes=%d)\n",
                uart_bytes);
    return 1;
}
