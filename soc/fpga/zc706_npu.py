#!/usr/bin/env python3
"""
ZC706 FPGA target for Owlet NPU (M0: BRAM-only bring-up).

SoC: VexRiscv + Owlet NPU (CSR slave @ 0x8000_0000 + DMA master + IRQ) + UART + BRAM main RAM.

Generate Vivado project & synthesizable Verilog (no Vivado required):
    cd soc/fpga
    python3 zc706_npu.py --build --no-compile-gateware --no-compile-software

Full Vivado bitstream build & JTAG load (on a machine with Vivado >= 2020.1):
    cd soc/fpga
    python3 zc706_npu.py --build --load

M1 adds LiteDRAM DDR3 (see xilinx_zc706.py TODO-M1) for full-network runs.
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
from litex.soc.cores.clock import S7MMCM

from xilinx_zc706 import Platform
from npu_core import NPUCore


# CRG: 200 MHz LVDS in -> MMCM -> sys_clk_freq (default 100 MHz) ----------------------------------

class CRG(Module):
    def __init__(self, platform, sys_clk_freq=100e6):
        self.clock_domains.cd_sys = ClockDomain()
        clk200 = platform.request("clk200")
        self.submodules.mmcm = mmcm = S7MMCM(speedgrade=-2)
        mmcm.register_clkin(clk200, 200e6)
        mmcm.create_clkout(self.cd_sys, sys_clk_freq)
        platform.add_false_path_constraints(
            self.cd_sys.clk,
            platform.lookup_request("cpu_reset", loose=True),
        )


# SoC ----------------------------------------------------------------------------------------------

class ZC706NPUSoC(SoCCore):
    def __init__(self, platform, sys_clk_freq=100e6, dma_bus_width=32, **kwargs):
        if dma_bus_width not in (32, 64, 128):
            raise ValueError(f"Unsupported dma_bus_width={dma_bus_width}; must be 32, 64, or 128")

        # M0: 512 KiB BRAM main RAM for single-layer / small bring-up tests.
        # XC7Z045 provides 545 RAMB36E1 (~19.6 Mb); 512 KiB uses 128 RAMB36E1.
        main_ram_size = 512 * 1024

        kwargs.setdefault("cpu_type", "vexriscv")
        kwargs.setdefault("cpu_variant", "standard")
        kwargs.setdefault("integrated_rom_size", 64 * 1024)
        kwargs.setdefault("integrated_sram_size", 8 * 1024)
        if dma_bus_width == 32:
            kwargs.setdefault("integrated_main_ram_size", main_ram_size)
        else:
            kwargs["integrated_main_ram_size"] = 0
        kwargs.setdefault("ident", "Owlet NPU ZC706 SoC")

        SoCCore.__init__(
            self,
            platform,
            clk_freq = int(sys_clk_freq),
            **kwargs,
        )

        # Clock & Reset Generator
        self.submodules.crg = CRG(platform, sys_clk_freq)

        # Owlet NPU Peripheral (direct synthesizable Wishbone master, no sim DDR bridge)
        if hasattr(platform.toolchain, "pre_synthesis_commands"):
            platform.toolchain.pre_synthesis_commands.append(
                "set_property verilog_define {TARGET_FPGA_XILINX=1} [current_fileset]"
            )
        self.submodules.npu = npu = NPUCore(
            platform,
            dma_bus_width=dma_bus_width,
            sim_ddr_bridge=False,
        )

        # NPU CSR slave @ 0x8000_0000 (4 KiB)
        self.bus.add_slave(
            "npu",
            npu.wb_slave,
            region=SoCRegion(origin=0x8000_0000, size=0x1000, cached=False),
        )

        # NPU DMA master -> main RAM
        if dma_bus_width == 32:
            self.bus.add_master("npu_dma", master=npu.wb_master)
        else:
            # Dual-tier bus: 32-bit CPU control bus + wide (64/128-bit) memory bus
            word_shift = {64: 3, 128: 4}[dma_bus_width]
            wide_adr_w = 32 - word_shift

            cpu_ram_bus  = wishbone.Interface(data_width=32, adr_width=30)
            cpu_wide_raw = wishbone.Interface(data_width=dma_bus_width, adr_width=wide_adr_w)
            cpu_wide_bus = wishbone.Interface(data_width=dma_bus_width, adr_width=wide_adr_w, bursting=True)
            wide_ram_bus = wishbone.Interface(data_width=dma_bus_width, adr_width=wide_adr_w, bursting=True)

            self.submodules.cpu_ram_up = wishbone.UpConverter(cpu_ram_bus, cpu_wide_raw)
            self.comb += [
                cpu_wide_raw.connect(cpu_wide_bus, omit={"cti", "bte"}),
                cpu_wide_bus.cti.eq(0),
                cpu_wide_bus.bte.eq(0),
            ]
            self.submodules.main_ram = wishbone.SRAM(
                main_ram_size, bus=wide_ram_bus, init=[], name="main_ram"
            )
            self.submodules.main_ram_arb = wishbone.Arbiter(
                [cpu_wide_bus, npu.wb_master], wide_ram_bus
            )
            self.bus.add_slave(
                "main_ram",
                cpu_ram_bus,
                region=SoCRegion(origin=self.mem_map["main_ram"], size=main_ram_size, mode="rwx"),
            )

        # NPU IRQ
        self.irq.add("npu")


def main():
    from litex.build.parser import LiteXArgumentParser

    parser = LiteXArgumentParser(
        platform=Platform,
        description="Owlet NPU on Xilinx ZC706 (M0 BRAM-only bring-up)",
    )
    parser.add_target_argument("--sys-clk-freq", default=100e6, type=float,
                               help="System clock frequency in Hz (default: 100e6)")
    parser.add_target_argument("--dma-bus-width", default=32, type=int, choices=[32, 64, 128],
                               help="NPU DMA Wishbone data width in bits (default: 32)")
    args = parser.parse_args()

    platform = Platform()
    soc = ZC706NPUSoC(
        platform,
        sys_clk_freq=args.sys_clk_freq,
        dma_bus_width=args.dma_bus_width,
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
