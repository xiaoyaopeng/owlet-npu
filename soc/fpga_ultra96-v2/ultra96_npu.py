#!/usr/bin/env python3
"""
Ultra96-V2 FPGA target for Owlet NPU.

The ZU3EG PS owns LPDDR4. The PL has no DRAM controller. Cortex-A53 reaches
NPU CSRs through HPM0. The NPU DMA master writes PS DDR through HP0.

    cd soc/fpga_ultra96-v2
    make ultra96-gen
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "litex"))

from migen import *
from litex.soc.interconnect import axi, wishbone
from litex.soc.integration.soc import SoCRegion
from litex.soc.integration.soc_core import SoCCore
from litex.soc.integration.builder import Builder

from xilinx_ultra96_v2 import Platform
from npu_core import NPUCore


# NPU CSR sits above the LiteX CSR window that starts at the HPM0 base.
NPU_CSR_ORIGIN = 0xA010_0000
NPU_CSR_SIZE   = 0x1000
PS_DDR_ORIGIN  = 0x0000_0000
PS_DDR_SIZE    = 2 * 1024 * 1024 * 1024


def add_hp0_slave(cpu, data_width=128):
    """Expose ZynqMP S_AXI_HP0_FPD (SAXIGP2) as a LiteX AXI slave.

    LiteX ZynqMP already provides GP masters. HP slaves are added here so the
    installed LiteX tree stays unmodified.
    """
    if data_width not in (32, 64, 128):
        raise ValueError(f"Unsupported HP0 data_width={data_width}")

    hp = axi.AXIInterface(
        data_width=data_width,
        address_width=49,
        id_width=6,
        version="axi4",
        clock_domain="sys",
    )
    cpu.config["PSU__USE__S_AXI_GP2"] = 1
    cpu.config["PSU__SAXIGP2__DATA_WIDTH"] = data_width
    cpu.cpu_params.update({
        "i_saxihp0_fpd_aclk": ClockSignal("sys"),

        "i_saxigp2_awid":    hp.aw.id,
        "i_saxigp2_awaddr":  hp.aw.addr,
        "i_saxigp2_awlen":   hp.aw.len,
        "i_saxigp2_awsize":  hp.aw.size,
        "i_saxigp2_awburst": hp.aw.burst,
        "i_saxigp2_awlock":  hp.aw.lock,
        "i_saxigp2_awcache": hp.aw.cache,
        "i_saxigp2_awprot":  hp.aw.prot,
        "i_saxigp2_awqos":   hp.aw.qos,
        "i_saxigp2_awuser":  hp.aw.user,
        "i_saxigp2_awvalid": hp.aw.valid,
        "o_saxigp2_awready": hp.aw.ready,

        "i_saxigp2_wdata":   hp.w.data,
        "i_saxigp2_wstrb":   hp.w.strb,
        "i_saxigp2_wlast":   hp.w.last,
        "i_saxigp2_wvalid":  hp.w.valid,
        "o_saxigp2_wready":  hp.w.ready,

        "o_saxigp2_bid":     hp.b.id,
        "o_saxigp2_bresp":   hp.b.resp,
        "o_saxigp2_bvalid":  hp.b.valid,
        "i_saxigp2_bready":  hp.b.ready,

        "i_saxigp2_arid":    hp.ar.id,
        "i_saxigp2_araddr":  hp.ar.addr,
        "i_saxigp2_arlen":   hp.ar.len,
        "i_saxigp2_arsize":  hp.ar.size,
        "i_saxigp2_arburst": hp.ar.burst,
        "i_saxigp2_arlock":  hp.ar.lock,
        "i_saxigp2_arcache": hp.ar.cache,
        "i_saxigp2_arprot":  hp.ar.prot,
        "i_saxigp2_arqos":   hp.ar.qos,
        "i_saxigp2_aruser":  hp.ar.user,
        "i_saxigp2_arvalid": hp.ar.valid,
        "o_saxigp2_arready": hp.ar.ready,

        "o_saxigp2_rid":     hp.r.id,
        "o_saxigp2_rdata":   hp.r.data,
        "o_saxigp2_rresp":   hp.r.resp,
        "o_saxigp2_rlast":   hp.r.last,
        "o_saxigp2_rvalid":  hp.r.valid,
        "i_saxigp2_rready":  hp.r.ready,
    })
    return hp


def connect_npu_to_hp(npu_axi, hp_axi):
    """Connect the 32-bit-address NPU AXI master to the 49-bit HP0 slave.

    Address and ID are zero-extended. AXI4 REGION is omitted: HP0 has no
    region pins.
    """
    return [
        # AW
        hp_axi.aw.valid.eq(npu_axi.aw.valid),
        npu_axi.aw.ready.eq(hp_axi.aw.ready),
        hp_axi.aw.addr.eq(npu_axi.aw.addr),
        hp_axi.aw.id.eq(npu_axi.aw.id),
        hp_axi.aw.len.eq(npu_axi.aw.len),
        hp_axi.aw.size.eq(npu_axi.aw.size),
        hp_axi.aw.burst.eq(npu_axi.aw.burst),
        hp_axi.aw.lock.eq(npu_axi.aw.lock),
        hp_axi.aw.cache.eq(npu_axi.aw.cache),
        hp_axi.aw.prot.eq(npu_axi.aw.prot),
        hp_axi.aw.qos.eq(npu_axi.aw.qos),
        hp_axi.aw.user.eq(0),
        # W
        hp_axi.w.valid.eq(npu_axi.w.valid),
        npu_axi.w.ready.eq(hp_axi.w.ready),
        hp_axi.w.data.eq(npu_axi.w.data),
        hp_axi.w.strb.eq(npu_axi.w.strb),
        hp_axi.w.last.eq(npu_axi.w.last),
        # B
        npu_axi.b.valid.eq(hp_axi.b.valid),
        hp_axi.b.ready.eq(npu_axi.b.ready),
        npu_axi.b.resp.eq(hp_axi.b.resp),
        npu_axi.b.id.eq(hp_axi.b.id),
        # AR
        hp_axi.ar.valid.eq(npu_axi.ar.valid),
        npu_axi.ar.ready.eq(hp_axi.ar.ready),
        hp_axi.ar.addr.eq(npu_axi.ar.addr),
        hp_axi.ar.id.eq(npu_axi.ar.id),
        hp_axi.ar.len.eq(npu_axi.ar.len),
        hp_axi.ar.size.eq(npu_axi.ar.size),
        hp_axi.ar.burst.eq(npu_axi.ar.burst),
        hp_axi.ar.lock.eq(npu_axi.ar.lock),
        hp_axi.ar.cache.eq(npu_axi.ar.cache),
        hp_axi.ar.prot.eq(npu_axi.ar.prot),
        hp_axi.ar.qos.eq(npu_axi.ar.qos),
        hp_axi.ar.user.eq(0),
        # R
        npu_axi.r.valid.eq(hp_axi.r.valid),
        hp_axi.r.ready.eq(npu_axi.r.ready),
        npu_axi.r.data.eq(hp_axi.r.data),
        npu_axi.r.resp.eq(hp_axi.r.resp),
        npu_axi.r.last.eq(hp_axi.r.last),
        npu_axi.r.id.eq(hp_axi.r.id),
    ]


# CRG: PS pl_clk0 -> sys ---------------------------------------------------------------------------

class CRG(Module):
    def __init__(self, platform):
        self.rst = Signal()
        self.clock_domains.cd_sys = ClockDomain()
        self.comb += [
            ClockSignal("sys").eq(ClockSignal("ps")),
            ResetSignal("sys").eq(ResetSignal("ps") | self.rst),
            platform.request("user_led", 0).eq(~ResetSignal("sys")),
            platform.request("user_led", 1).eq(0),
        ]


# SoC ----------------------------------------------------------------------------------------------

class Ultra96NPUSoC(SoCCore):
    mem_map = {"csr": 0xA000_0000}

    def __init__(self, platform, sys_clk_freq=100e6, dma_bus_width=128,
                 dma_bus_proto="axi4", ppu_lanes=8, has_int16=0,
                 has_bilinear_resize=1, has_deconv=1, has_mul=1, has_perf_hist=0,
                 has_super_block=1, has_hw_tiling=1,
                 wgt_align_64b=1, ch_align_4b=1, ch_align_16b=0, dma_align_16b=1, **kwargs):
        if dma_bus_width not in (32, 64, 128):
            raise ValueError(f"Unsupported dma_bus_width={dma_bus_width}; must be 32, 64, or 128")
        if dma_bus_proto != "axi4":
            raise ValueError("Ultra96-V2 DMA uses AXI4 into PS HP0")
        if ppu_lanes not in (8, 16):
            raise ValueError(f"Unsupported ppu_lanes={ppu_lanes}; must be 8 or 16")

        kwargs["cpu_type"] = "zynqmp"
        kwargs["integrated_rom_size"] = 0
        kwargs["integrated_sram_size"] = 0
        kwargs["integrated_main_ram_size"] = 0
        kwargs.setdefault("ident", "Owlet NPU Ultra96-V2 SoC")
        kwargs["uart_name"] = "crossover"

        SoCCore.__init__(self, platform, clk_freq=int(sys_clk_freq), **kwargs)

        self.submodules.crg = CRG(platform)

        # Ultra96-V2 PS: 33.333 MHz refclk, 32-bit LPDDR4, UART1 on MIO 0..1,
        # PL0 at 100 MHz. Values follow the Avnet Ultra96-V2 1.3 board preset.
        self.cpu.config.update({
            "PSU__PSS_REF_CLK__FREQMHZ":              "33.333333",
            "PSU__FPGA_PL0_ENABLE":                   1,
            "PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ":    100,
            "PSU__UART0__PERIPHERAL__ENABLE":         1,
            "PSU__UART0__PERIPHERAL__IO":             "MIO 2 .. 3",
            "PSU__UART1__PERIPHERAL__ENABLE":         1,
            "PSU__UART1__PERIPHERAL__IO":             "MIO 0 .. 1",
            "PSU__UART1__BAUD_RATE":                  115200,
            "PSU__DDRC__MEMORY_TYPE":                 "LPDDR 4",
            "PSU__DDRC__BUS_WIDTH":                   "32 Bit",
            "PSU__DDRC__DRAM_WIDTH":                  "32 Bits",
            "PSU__DDRC__SPEED_BIN":                   "LPDDR4_1066",
            "PSU__DDRC__DEVICE_CAPACITY":             "16384 MBits",
            "PSU__DDRC__BANK_ADDR_COUNT":             3,
            "PSU__DDRC__RANK_ADDR_COUNT":             0,
            "PSU__DDRC__ROW_ADDR_COUNT":              16,
            "PSU__DDRC__COL_ADDR_COUNT":              10,
            "PSU__DDRC__BG_ADDR_COUNT":               0,
            "PSU__DDRC__BRC_MAPPING":                 "ROW_BANK_COL",
            "PSU__DDRC__DM_DBI":                      "DM_NO_DBI",
            "PSU__DDRC__ECC":                         "Disabled",
            "PSU__DDRC__CL":                          14,
            "PSU__DDRC__CWL":                         12,
            "PSU__DDRC__T_RCD":                       10,
            "PSU__DDRC__T_RP":                        12,
            "PSU__DDRC__T_RC":                        63,
            "PSU__DDRC__T_RAS_MIN":                   42,
            "PSU__DDRC__T_FAW":                       "40.0",
            "PSU__DDRC__VREF":                        0,
            "PSU__DDRC__TRAIN_DATA_EYE":              1,
            "PSU__DDRC__TRAIN_READ_GATE":             1,
            "PSU__DDRC__TRAIN_WRITE_LEVEL":           1,
            "PSU__DDRC__CLOCK_STOP_EN":               0,
            "PSU__DDRC__PER_BANK_REFRESH":            0,
            "PSU__DDRC__STATIC_RD_MODE":              0,
            "PSU__DDRC__ADDR_MIRROR":                 1,
            "PSU__SD0__PERIPHERAL__ENABLE":           1,
            "PSU__SD0__PERIPHERAL__IO":               "MIO 13 .. 16 21 22",
            "PSU__SD0__DATA_TRANSFER_MODE":           "4Bit",
            "PSU__SD0__SLOT_TYPE":                    "SD 2.0",
            "PSU__SD0__GRP_CD__ENABLE":               1,
            "PSU__I2C1__PERIPHERAL__ENABLE":          1,
            "PSU__I2C1__PERIPHERAL__IO":              "MIO 4 .. 5",
            "PSU__USB0__PERIPHERAL__ENABLE":          1,
            "PSU__USB0__PERIPHERAL__IO":              "MIO 52 .. 63",
            "PSU__USB0__REF_CLK_SEL":                 "Ref Clk0",
            "PSU__USB0__REF_CLK_FREQ":                26,
        })

        # HPM0 -> LiteX Wishbone (CSRs, including the NPU slave).
        # SoCCore already exposes cpu.pbus as cpu_bus0. A second GP0 master
        # matches the LiteX KV260 ZynqMP target and subtracts the HPM0 base.
        wb_gp0 = wishbone.Interface(data_width=32, adr_width=30)
        self.submodules.axi2wb = axi.AXI2Wishbone(
            axi=self.cpu.add_axi_gp_master(),
            wishbone=wb_gp0,
            base_address=self.mem_map["csr"],
        )
        self.bus.add_master(master=wb_gp0)
        self.bus.add_region("sram", SoCRegion(
            origin=PS_DDR_ORIGIN, size=PS_DDR_SIZE, cached=True))
        self.bus.add_region("rom", SoCRegion(
            origin=self.cpu.mem_map["rom"],
            size=512 * 1024 * 1024 // 8,
            linker=True))

        verilog_defines = [
            "TARGET_FPGA_XILINX=1",
            f"HAS_INT16={has_int16}",
            f"HAS_BILINEAR_RESIZE={has_bilinear_resize}",
            f"HAS_DECONV={has_deconv}",
            f"HAS_MUL={has_mul}",
            f"HAS_PERF_HIST={has_perf_hist}",
            f"HAS_SUPER_BLOCK={has_super_block}",
            f"HAS_HW_TILING={has_hw_tiling}",
            f"DMA_BUS_WIDTH={dma_bus_width}",
            f"PPU_LANES={ppu_lanes}",
            f"WGT_ALIGN_64B={wgt_align_64b}",
            f"CH_ALIGN_4B={ch_align_4b}",
            f"CH_ALIGN_16B={ch_align_16b}",
            f"DMA_ALIGN_16B={dma_align_16b}",
            "DMA_AXI4=1",
            "DMA_BUS_PROTO=1",
        ]
        if hasattr(platform.toolchain, "pre_synthesis_commands"):
            defines_str = " ".join(verilog_defines)
            platform.toolchain.pre_synthesis_commands.append(
                f"set_property verilog_define {{{{{defines_str}}}}} [current_fileset]"
            )

        self.submodules.npu = npu = NPUCore(
            platform,
            dma_bus_width=dma_bus_width,
            dma_bus_proto="axi4",
            sim_ddr_bridge=False,
            clk_domain="sys",
        )
        self.bus.add_slave(
            "npu",
            npu.wb_slave,
            region=SoCRegion(origin=NPU_CSR_ORIGIN, size=NPU_CSR_SIZE, cached=False),
        )

        self.npu_hp0 = add_hp0_slave(self.cpu, data_width=dma_bus_width)
        self.comb += connect_npu_to_hp(npu.axi_master, self.npu_hp0)

        self.irq.add("npu")


def main():
    from litex.build.parser import LiteXArgumentParser

    parser = LiteXArgumentParser(
        platform=Platform,
        description="Owlet NPU on Avnet Ultra96-V2 (ZynqMP PS + HP0 DMA)",
    )
    parser.add_target_argument("--sys-clk-freq", default=100e6, type=float,
                               help="PL0 / NPU clock (default: 100e6)")
    parser.add_target_argument("--dma-bus-width", default=128, type=int, choices=[32, 64, 128],
                               help="NPU DMA data width in bits (default: 128)")
    parser.add_target_argument("--dma-bus-proto", default="axi4", type=str, choices=["axi4"],
                               help="NPU DMA master bus protocol (default: axi4)")
    parser.add_target_argument("--ppu-lanes", default=8, type=int, choices=[8, 16],
                               help="Parallel PPU/Eltwise lanes (default: 8)")
    parser.add_target_argument("--has-int16", default=0, type=int, choices=[0, 1],
                               help="Enable INT16 datapath (default: 0, compact pure-INT8)")
    parser.add_target_argument("--has-bilinear-resize", default=1, type=int, choices=[0, 1],
                               help="Enable Bilinear Resize datapath (default: 1)")
    parser.add_target_argument("--has-deconv", default=1, type=int, choices=[0, 1],
                               help="Enable Deconv2D op=6 datapath (default: 1)")
    parser.add_target_argument("--has-mul", default=1, type=int, choices=[0, 1],
                               help="Enable Eltwise Mul op=8 datapath (default: 1)")
    parser.add_target_argument("--has-perf-hist", default=0, type=int, choices=[0, 1],
                               help="Enable FSM cycle-histogram debug counters (default: 0)")
    parser.add_target_argument("--has-super-block", default=1, type=int, choices=[0, 1],
                               help="Enable hardware Super-Block scheduler (default: 1)")
    parser.add_target_argument("--has-hw-tiling", default=1, type=int, choices=[0, 1],
                               help="Enable hardware 2D tiling scheduler (default: 1)")
    parser.add_target_argument("--wgt-align-64b", default=1, type=int, choices=[0, 1],
                               help="S1: 64B-aligned weight groups (default: 1)")
    parser.add_target_argument("--ch-align-4b", default=1, type=int, choices=[0, 1],
                               help="S2: 4B-aligned tensor channels (default: 1)")
    parser.add_target_argument("--ch-align-16b", default=0, type=int, choices=[0, 1],
                               help="16B-aligned tensor channels (default: 0)")
    parser.add_target_argument("--dma-align-16b", default=1, type=int, choices=[0, 1],
                               help="S4: 16B-aligned 128-bit DMA transfers (default: 1)")
    parser.set_defaults(cpu_type="zynqmp")
    parser.set_defaults(no_uart=True)
    args = parser.parse_args()

    platform = Platform()
    soc = Ultra96NPUSoC(
        platform,
        sys_clk_freq=args.sys_clk_freq,
        dma_bus_width=args.dma_bus_width,
        dma_bus_proto=args.dma_bus_proto,
        ppu_lanes=args.ppu_lanes,
        has_int16=args.has_int16,
        has_bilinear_resize=args.has_bilinear_resize,
        has_deconv=args.has_deconv,
        has_mul=args.has_mul,
        has_perf_hist=args.has_perf_hist,
        has_super_block=args.has_super_block,
        has_hw_tiling=args.has_hw_tiling,
        wgt_align_64b=args.wgt_align_64b,
        ch_align_4b=args.ch_align_4b,
        ch_align_16b=args.ch_align_16b,
        dma_align_16b=args.dma_align_16b,
        **parser.soc_argdict,
    )
    builder = Builder(soc, **parser.builder_argdict)
    if args.build:
        builder.build(**parser.toolchain_argdict)
    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))


if __name__ == "__main__":
    main()
