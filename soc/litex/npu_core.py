"""
Owlet NPU Core LiteX Wrapper
Instantiates npu_top.v as a Wishbone peripheral with DMA master and IRQ.
"""

import os
from migen import *
from migen.genlib.cdc import MultiReg
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.axi import AXIInterface
from litex.soc.interconnect.csr_eventmanager import EventManager, EventSourceLevel

# Path to NPU RTL sources
NPU_RTL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../rtl/src"))
NPU_INC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../rtl/include"))
SOC_SIM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../sim"))


class NPUCore(Module):
    def __init__(self, platform, dma_bus_width=32, dma_bus_proto="wb", sim_ddr_bridge=True, clk_domain="sys"):
        if dma_bus_width not in (32, 64, 128):
            raise ValueError(f"Unsupported dma_bus_width={dma_bus_width}; must be 32, 64, or 128")
        if dma_bus_proto not in ("wb", "axi4"):
            raise ValueError(f"Unsupported dma_bus_proto={dma_bus_proto}; must be 'wb' or 'axi4'")
        if dma_bus_proto == "axi4" and sim_ddr_bridge:
            raise ValueError("sim_ddr_bridge=True is only supported with dma_bus_proto='wb'")
        word_shift = {32: 2, 64: 3, 128: 4}[dma_bus_width]

        # --- Wishbone Slave (CPU -> NPU CSR, 12-bit byte addr = 4KB) ---
        # LiteX WB adr is word-addressed; NPU uses 12-bit byte address
        self.wb_slave = wb_slv = wishbone.Interface(data_width=32, adr_width=30)

        # --- DMA Master (NPU DMA -> main memory, parameterized 32/64/128-bit) ---
        if dma_bus_proto == "axi4":
            self.axi_master = axi_mst = AXIInterface(
                data_width=dma_bus_width,
                address_width=32,
                id_width=1,
                version="axi4",
                clock_domain=clk_domain,
            )
            self.wb_master = None
        else:
            self.wb_master = wb_mst = wishbone.Interface(
                data_width=dma_bus_width,
                adr_width=32 - word_shift,
                bursting=True,
            )
            self.axi_master = None

        # --- IRQ via EventManager ---
        self.submodules.ev = EventManager()
        self.ev.done = EventSourceLevel()
        self.ev.finalize()

        # Internal IRQ wire from NPU. When the NPU clock is not sys, synchronize
        # the level into the CPU domain before the event manager samples it.
        irq_signal = Signal()
        if clk_domain == "sys":
            self.comb += self.ev.done.trigger.eq(irq_signal)
        else:
            irq_sys = Signal()
            self.specials += MultiReg(irq_signal, irq_sys, odomain="sys")
            self.comb += self.ev.done.trigger.eq(irq_sys)

        # --- Address conversion ---
        # NPU slave: LiteX sends 30-bit word addr, NPU expects 12-bit byte addr
        # byte_addr[11:0] = word_addr[9:0] << 2
        npu_slv_adr = Signal(12)
        self.comb += npu_slv_adr[2:12].eq(wb_slv.adr[:10])
        # bits [1:0] are always 0 (word-aligned)

        # --- Instantiate npu_top ---
        npu_ports = dict(
            p_DMA_DATA_W = dma_bus_width,
            # Clock & Reset
            i_clk     = ClockSignal(clk_domain),
            i_rst_n   = ~ResetSignal(clk_domain),

            # Wishbone Slave (CSR)
            i_wb_slv_cyc_i = wb_slv.cyc,
            i_wb_slv_stb_i = wb_slv.stb,
            i_wb_slv_we_i  = wb_slv.we,
            i_wb_slv_adr_i = npu_slv_adr,
            i_wb_slv_dat_i = wb_slv.dat_w,
            i_wb_slv_sel_i = wb_slv.sel,
            o_wb_slv_dat_o = wb_slv.dat_r,
            o_wb_slv_ack_o = wb_slv.ack,

            # IRQ
            o_irq_o = irq_signal,
        )

        if dma_bus_proto == "axi4":
            # AXI4 Master (requires Verilog define DMA_AXI4=1 during synthesis/sim)
            npu_ports.update(
                o_m_axi_awaddr  = axi_mst.aw.addr,
                o_m_axi_awlen   = axi_mst.aw.len,
                o_m_axi_awsize  = axi_mst.aw.size,
                o_m_axi_awburst = axi_mst.aw.burst,
                o_m_axi_awvalid = axi_mst.aw.valid,
                i_m_axi_awready = axi_mst.aw.ready,

                o_m_axi_wdata   = axi_mst.w.data,
                o_m_axi_wstrb   = axi_mst.w.strb,
                o_m_axi_wlast   = axi_mst.w.last,
                o_m_axi_wvalid  = axi_mst.w.valid,
                i_m_axi_wready  = axi_mst.w.ready,

                i_m_axi_bresp   = axi_mst.b.resp,
                i_m_axi_bvalid  = axi_mst.b.valid,
                o_m_axi_bready  = axi_mst.b.ready,

                o_m_axi_araddr  = axi_mst.ar.addr,
                o_m_axi_arlen   = axi_mst.ar.len,
                o_m_axi_arsize  = axi_mst.ar.size,
                o_m_axi_arburst = axi_mst.ar.burst,
                o_m_axi_arvalid = axi_mst.ar.valid,
                i_m_axi_arready = axi_mst.ar.ready,

                i_m_axi_rdata   = axi_mst.r.data,
                i_m_axi_rresp   = axi_mst.r.resp,
                i_m_axi_rlast   = axi_mst.r.last,
                i_m_axi_rvalid  = axi_mst.r.valid,
                o_m_axi_rready  = axi_mst.r.ready,
            )
            self.comb += [
                axi_mst.aw.id.eq(0),
                axi_mst.aw.lock.eq(0),
                axi_mst.aw.prot.eq(0),
                axi_mst.aw.cache.eq(0),
                axi_mst.aw.qos.eq(0),
                axi_mst.aw.region.eq(0),
                axi_mst.ar.id.eq(0),
                axi_mst.ar.lock.eq(0),
                axi_mst.ar.prot.eq(0),
                axi_mst.ar.cache.eq(0),
                axi_mst.ar.qos.eq(0),
                axi_mst.ar.region.eq(0),
            ]
            self.specials += Instance("npu_top", **npu_ports)
        else:
            # NPU master -> realistic 8-bank DDR4/LPDDR4 Wishbone timing bridge -> LiteX bus
            npu_mst_cyc      = Signal()
            npu_mst_stb      = Signal()
            npu_mst_we       = Signal()
            npu_mst_adr_byte = Signal(32)
            npu_mst_dat_w    = Signal(dma_bus_width)
            npu_mst_sel      = Signal(dma_bus_width // 8)
            npu_mst_cti      = Signal(3)
            npu_mst_pf_valid = Signal()
            npu_mst_pf_adr   = Signal(32)
            npu_mst_pf_we    = Signal()
            npu_mst_ack      = Signal()
            npu_mst_dat_r    = Signal(dma_bus_width)

            npu_ports.update(
                # Wishbone Master (DMA -> DDR timing bridge / direct WB)
                o_wb_mst_cyc_o      = npu_mst_cyc,
                o_wb_mst_stb_o      = npu_mst_stb,
                o_wb_mst_we_o       = npu_mst_we,
                o_wb_mst_adr_o      = npu_mst_adr_byte,
                o_wb_mst_dat_o      = npu_mst_dat_w,
                o_wb_mst_sel_o      = npu_mst_sel,
                o_wb_mst_cti_o      = npu_mst_cti,
                o_wb_mst_pf_valid_o = npu_mst_pf_valid,
                o_wb_mst_pf_adr_o   = npu_mst_pf_adr,
                o_wb_mst_pf_we_o    = npu_mst_pf_we,
                i_wb_mst_ack_i      = npu_mst_ack,
                i_wb_mst_dat_i      = npu_mst_dat_r,
            )
            self.specials += Instance("npu_top", **npu_ports)

            if sim_ddr_bridge:
                # --- Instantiate Realistic DDR Timing Bridge (Verilator SoC sim) ---
                self.specials += Instance("wb_ddr_timing_bridge",
                    p_DATA_W     = dma_bus_width,
                    p_WORD_SHIFT = word_shift,
                    i_clk        = ClockSignal(),
                    i_rst        = ResetSignal(),

                    i_s_cyc_i         = npu_mst_cyc,
                    i_s_stb_i         = npu_mst_stb,
                    i_s_we_i          = npu_mst_we,
                    i_s_adr_byte_i    = npu_mst_adr_byte,
                    i_s_dat_i         = npu_mst_dat_w,
                    i_s_sel_i         = npu_mst_sel,
                    i_s_cti_i         = npu_mst_cti,
                    i_s_pf_valid_i    = npu_mst_pf_valid,
                    i_s_pf_adr_byte_i = npu_mst_pf_adr,
                    i_s_pf_we_i       = npu_mst_pf_we,
                    o_s_ack_o         = npu_mst_ack,
                    o_s_dat_o         = npu_mst_dat_r,

                    o_m_cyc_o = wb_mst.cyc,
                    o_m_stb_o = wb_mst.stb,
                    o_m_we_o  = wb_mst.we,
                    o_m_adr_o = wb_mst.adr,
                    o_m_dat_o = wb_mst.dat_w,
                    o_m_sel_o = wb_mst.sel,
                    o_m_cti_o = wb_mst.cti,
                    i_m_ack_i = wb_mst.ack,
                    i_m_dat_i = wb_mst.dat_r,
                )
            else:
                # --- Direct Synthesizable Wishbone Master Connection (FPGA / ASIC) ---
                self.comb += [
                    wb_mst.cyc.eq(npu_mst_cyc),
                    wb_mst.stb.eq(npu_mst_stb),
                    wb_mst.we.eq(npu_mst_we),
                    wb_mst.adr.eq(npu_mst_adr_byte[word_shift:]),
                    wb_mst.dat_w.eq(npu_mst_dat_w),
                    wb_mst.sel.eq(npu_mst_sel),
                    wb_mst.cti.eq(npu_mst_cti),
                    npu_mst_ack.eq(wb_mst.ack),
                    npu_mst_dat_r.eq(wb_mst.dat_r),
                ]

        # --- Add Synthesizable NPU RTL sources ---
        rtl_files = [
            "npu_ppu.v",
            "npu_ppu_bank.v",
            "npu_csr.v",
            "npu_cmdq.v",
            "npu_sram_dp_bank.v",
            "npu_sram.v",
            "npu_sram_wide.v",
            "npu_act_pool.v",
            "npu_dma.v",
            "npu_wb_to_axi4.v",
            "npu_ctrl.v",
            "npu_param_cache.v",
            "npu_vec_alu.v",
            "npu_compute.v",
            "npu_top.v",
        ]
        for f in rtl_files:
            platform.add_source(os.path.join(NPU_RTL_DIR, f))
        if sim_ddr_bridge:
            platform.add_source(os.path.join(SOC_SIM_DIR, "wb_ddr_timing_bridge.v"))

        # Add include directory for npu_defines.vh
        platform.add_verilog_include_path(NPU_INC_DIR)
