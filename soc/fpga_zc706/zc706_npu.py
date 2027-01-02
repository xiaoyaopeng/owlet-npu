#!/usr/bin/env python3
"""
ZC706 FPGA target for Owlet NPU.

CPU, UART, JTAGBone and the DDR3 controller run at 100 MHz so the SODIMM
sees a 400 MHz CK (DDR3-800, the slowest rate whose DLL still locks).
The NPU stays in its own 50 MHz domain. NPU RTL is unchanged.

    cd soc/fpga_zc706
    make zc706-build

JTAG on the board PROG port is both the console and the path that writes
the model blob into DDR. See load_ddr.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "litex"))

from migen import *
from litex.soc.interconnect import wishbone
from litex.soc.integration.soc import SoCRegion
from litex.soc.integration.soc_core import SoCCore
from litex.soc.integration.builder import Builder
from litex.soc.cores.clock import S7MMCM, S7IDELAYCTRL

from litedram.modules import MT8JTF12864
from litedram.phy import s7ddrphy
from litedram.frontend.axi import LiteDRAMAXI2Native
from litedram.frontend.wishbone import LiteDRAMWishbone2Native

from xilinx_zc706 import Platform
from npu_core import NPUCore
from wb_cdc import WishboneCDC


# CRG: 200 MHz board clock -> 100 MHz sys, 400 MHz DDR PHY, 50 MHz NPU --------

class CRG(Module):
    def __init__(self, platform, sys_clk_freq, npu_clk_freq):
        self.rst = Signal()
        self.clock_domains.cd_sys = ClockDomain()
        self.clock_domains.cd_sys4x = ClockDomain()
        self.clock_domains.cd_idelay = ClockDomain()
        self.clock_domains.cd_npu = ClockDomain()

        clk200 = platform.request("clk200")
        # ZC706 SW13 is active-high: the pin is pulled down and goes high
        # while the button is pressed. PLL reset is active-high.
        rst = platform.request("cpu_reset")

        # MMCM, not the PLL: a PLL solution for these four clocks lands the
        # VCO at 1600 MHz, which is outside the -2 MMCM range and at the
        # edge of this Zynq speed grade. The MMCM solver stays at or below
        # 1440 MHz.
        self.submodules.pll = pll = S7MMCM(speedgrade=-2)
        self.comb += pll.reset.eq(rst | self.rst)
        pll.register_clkin(clk200, 200e6)
        pll.create_clkout(self.cd_sys, sys_clk_freq)
        pll.create_clkout(self.cd_sys4x, 4 * sys_clk_freq)
        pll.create_clkout(self.cd_idelay, 200e6)
        pll.create_clkout(self.cd_npu, npu_clk_freq)
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin)
        platform.add_false_path_constraints(self.cd_sys.clk, self.cd_npu.clk)

        self.submodules.idelayctrl = S7IDELAYCTRL(self.cd_idelay)

        # LED0 on while the PLL is locked.
        self.comb += platform.request("user_led", 0).eq(pll.locked)


# SoC ----------------------------------------------------------------------------------------------

class ZC706NPUSoC(SoCCore):
    def __init__(self, platform, sys_clk_freq=100e6, npu_clk_freq=80e6,
                 dma_bus_width=128, dma_bus_proto="axi4", ppu_lanes=16,
                 has_int16=1, has_bilinear_resize=1, has_deconv=1, has_mul=1,
                 has_perf_hist=0, has_super_block=1, has_hw_tiling=1,
                 wgt_align_64b=1, ch_align_4b=1, ch_align_16b=0, dma_align_16b=1, **kwargs):
        if dma_bus_width not in (32, 64, 128):
            raise ValueError(f"Unsupported dma_bus_width={dma_bus_width}; must be 32, 64, or 128")
        if dma_bus_proto not in ("wb", "axi4"):
            raise ValueError(f"Unsupported dma_bus_proto={dma_bus_proto}; must be 'wb' or 'axi4'")
        if ppu_lanes not in (8, 16):
            raise ValueError(f"Unsupported ppu_lanes={ppu_lanes}; must be 8 or 16")

        # JTAGBone is how the host writes the model blob into DDR.
        kwargs["with_jtagbone"] = True
        kwargs.setdefault("cpu_type", "vexriscv")
        kwargs.setdefault("cpu_variant", "standard")
        # BIOS trains the DDR PHY and has to fit in ROM. 128 KiB leaves room
        # for the LiteDRAM init code on top of the usual LiteX BIOS.
        kwargs.setdefault("integrated_rom_size", 128 * 1024)
        kwargs.setdefault("integrated_sram_size", 8 * 1024)
        kwargs["integrated_main_ram_size"] = 0
        kwargs.setdefault("ident", "Owlet NPU ZC706 SoC")
        # Console over the PROG JTAG bridge. Force this: the LiteX parser
        # otherwise passes uart_name="serial" and the JA pins stay the console.
        kwargs["uart_name"] = "crossover"
        kwargs.setdefault("uart_baudrate", 115200)

        SoCCore.__init__(
            self,
            platform,
            clk_freq=int(sys_clk_freq),
            **kwargs,
        )

        self.submodules.crg = CRG(platform, sys_clk_freq, npu_clk_freq)

        # DDR3-800: controller clock is sys (100 MHz), PHY clock is sys4x.
        # No L2 cache: JTAG writes and the NPU DMA port must both see DRAM,
        # not a line that is still sitting in a cache.
        self.submodules.ddrphy = s7ddrphy.K7DDRPHY(
            platform.request("ddram"),
            memtype="DDR3",
            nphases=4,
            sys_clk_freq=sys_clk_freq,
        )
        self.add_sdram(
            "sdram",
            phy=self.ddrphy,
            module=MT8JTF12864(sys_clk_freq, "1:4"),
            l2_cache_size=0,
        )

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
        ]
        if dma_bus_proto == "axi4":
            verilog_defines.extend(["DMA_AXI4=1", "DMA_BUS_PROTO=1"])
        if hasattr(platform.toolchain, "pre_synthesis_commands"):
            defines_str = " ".join(verilog_defines)
            platform.toolchain.pre_synthesis_commands.append(
                f"set_property verilog_define {{{{{defines_str}}}}} [current_fileset]"
            )
        self.submodules.npu = npu = NPUCore(
            platform,
            dma_bus_width=dma_bus_width,
            dma_bus_proto=dma_bus_proto,
            sim_ddr_bridge=False,
            clk_domain="npu",
        )

        # CPU CSR bus is in the sys domain. The NPU slave is in the npu domain.
        csr_bus = wishbone.Interface(data_width=32, adr_width=30)
        self.submodules.npu_csr_cdc = WishboneCDC(csr_bus, npu.wb_slave, "sys", "npu")
        self.bus.add_slave(
            "npu",
            csr_bus,
            region=SoCRegion(origin=0x8000_0000, size=0x1000, cached=False),
        )

        # NPU DMA master stays in the npu domain. LiteDRAM crosses into sys.
        dma_port = self.sdram.crossbar.get_port(
            data_width=dma_bus_width,
            clock_domain="npu",
        )
        if dma_bus_proto == "axi4":
            self.submodules.npu_dma = ClockDomainsRenamer("npu")(
                LiteDRAMAXI2Native(
                    axi=npu.axi_master,
                    port=dma_port,
                    w_buffer_depth=16,
                    r_buffer_depth=64,
                    base_address=self.bus.regions["main_ram"].origin,
                )
            )
        else:
            self.submodules.npu_dma = ClockDomainsRenamer("npu")(
                LiteDRAMWishbone2Native(
                    wishbone=npu.wb_master,
                    port=dma_port,
                    base_address=self.bus.regions["main_ram"].origin,
                )
            )

        self.irq.add("npu")


def main():
    from litex.build.parser import LiteXArgumentParser

    parser = LiteXArgumentParser(
        platform=Platform,
        description="Owlet NPU on Xilinx ZC706 (DDR3 + JTAGBone, 128-bit AXI4 NPU at 80 MHz)",
    )
    parser.add_target_argument("--sys-clk-freq", default=100e6, type=float,
                               help="CPU / DDR controller clock (default: 100e6, DDR3-800)")
    parser.add_target_argument("--npu-clk-freq", default=80e6, type=float,
                               help="NPU clock (default: 80e6)")
    parser.add_target_argument("--dma-bus-width", default=128, type=int, choices=[32, 64, 128],
                               help="NPU DMA data width in bits (default: 128)")
    parser.add_target_argument("--dma-bus-proto", default="axi4", type=str, choices=["wb", "axi4"],
                               help="NPU DMA master bus protocol (default: axi4)")
    parser.add_target_argument("--ppu-lanes", default=16, type=int, choices=[8, 16],
                               help="Parallel PPU/Eltwise lanes (default: 16; 8 for compact LUT/DSP)")
    parser.add_target_argument("--has-int16", default=1, type=int, choices=[0, 1],
                               help="Enable INT16 datapath (default: 1; 0 for compact pure-INT8)")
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
    args = parser.parse_args()

    platform = Platform()
    soc = ZC706NPUSoC(
        platform,
        sys_clk_freq=args.sys_clk_freq,
        npu_clk_freq=args.npu_clk_freq,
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
