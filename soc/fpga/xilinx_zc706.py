# ZC706 (XC7Z045-2FFG900) LiteX platform for Owlet NPU bring-up.
#
# M0 pinout matches the ZC706 fixed SYSCLK and the litex-boards ZC706 platform
# (litex_boards/platforms/xilinx_zc706.py). Bank 33 is the 1.5 V DDR bank, so
# the 200 MHz clock uses DIFF_SSTL15 on H9/G9 (Xilinx board constraints). The
# same pins are H9/G9 in litex-boards, which labels them LVDS.
#
# The on-board USB-UART bridge is wired to PS MIO, not the PL. M0 console is
# the JA Pmod: pin 2 is FPGA RX, pin 3 is FPGA TX (standard Pmod USBUART).

from litex.build.generic_platform import Pins, IOStandard, Subsignal, Misc
from litex.build.xilinx import Xilinx7SeriesPlatform

# IOs ----------------------------------------------------------------------------------------------

_io = [
    # Fixed 200 MHz oscillator, bank 33 (VCCO = 1.5 V). H9 = P, G9 = N.
    ("clk200", 0,
        Subsignal("p", Pins("H9"), IOStandard("DIFF_SSTL15"), Misc("DIFF_TERM=TRUE")),
        Subsignal("n", Pins("G9"), IOStandard("DIFF_SSTL15"), Misc("DIFF_TERM=TRUE")),
    ),

    # JA Pmod (LVCMOS25). Pin 2 = AK21 = FPGA rx, pin 3 = AB21 = FPGA tx.
    ("serial", 0,
        Subsignal("tx", Pins("AB21")),
        Subsignal("rx", Pins("AK21")),
        IOStandard("LVCMOS25"),
    ),

    # PL CPU_RESET pushbutton SW13, bank 33, active-high (external pull-down).
    ("cpu_reset", 0, Pins("A8"), IOStandard("LVCMOS15"), Misc("PULLDOWN=TRUE")),

    # GPIO LED 0, active-high. Driven by PLL locked in the CRG.
    ("user_led", 0, Pins("Y21"), IOStandard("LVCMOS25")),

    # PL DDR3 SODIMM, banks 33-35, 1 GiB MT8JTF12864. Pinout matches the
    # LiteX ZC706 platform (one CK, one CS). Bank 33 holds the DCI reference.
    ("ddram", 0,
        Subsignal("a", Pins(
            "E10 B9 E11 A9 D11 B6 F9 E8",
            "B10 J8 D6 B7 H12 A10 G11 C6"),
            IOStandard("SSTL15")),
        Subsignal("ba", Pins("F8 H7 A7"), IOStandard("SSTL15")),
        Subsignal("ras_n", Pins("H11"), IOStandard("SSTL15")),
        Subsignal("cas_n", Pins("E7"), IOStandard("SSTL15")),
        Subsignal("we_n", Pins("F7"), IOStandard("SSTL15")),
        Subsignal("cs_n", Pins("J11"), IOStandard("SSTL15")),
        Subsignal("dm", Pins(
            "J3 F2 E1 C2 L12 G14 C16 C11"),
            IOStandard("SSTL15")),
        Subsignal("dq", Pins(
            "L1 L2 K5 J4 K1 L3 J5 K6",
            "G6 H4 H6 H3 G1 H2 G5 G4",
            "E2 E3 D4 E5 F4 F3 D1 D3",
            "A2 B2 B4 B5 A3 B1 C1 C4",
            "K10 L9 K12 J9 K11 L10 J10 L7",
            "F14 F15 F13 G16 G15 E12 D13 E13",
            "D15 E15 D16 E16 C17 B16 D14 B17",
            "B12 C12 A12 A14 A13 B11 C14 B14"),
            IOStandard("SSTL15_T_DCI")),
        Subsignal("dqs_p", Pins("K3 J1 E6 A5 L8 G12 F17 B15"),
            IOStandard("DIFF_SSTL15")),
        Subsignal("dqs_n", Pins("K2 H1 D5 A4 K8 F12 E17 A15"),
            IOStandard("DIFF_SSTL15")),
        Subsignal("clk_p", Pins("G10"), IOStandard("DIFF_SSTL15")),
        Subsignal("clk_n", Pins("F10"), IOStandard("DIFF_SSTL15")),
        Subsignal("cke", Pins("D10"), IOStandard("SSTL15")),
        Subsignal("odt", Pins("G7"), IOStandard("SSTL15")),
        Subsignal("reset_n", Pins("G17"), IOStandard("LVCMOS15")),
        Misc("SLEW=FAST"),
        Misc("VCCAUX_IO=HIGH"),
    ),
]

# Platform -----------------------------------------------------------------------------------------

class Platform(Xilinx7SeriesPlatform):
    default_clk_name   = "clk200"
    default_clk_period = 1e9 / 200e6

    def __init__(self):
        Xilinx7SeriesPlatform.__init__(self, "xc7z045ffg900-2", _io,
                                       toolchain="vivado")

    def do_finalize(self, fragment):
        Xilinx7SeriesPlatform.do_finalize(self, fragment)
        self.add_period_constraint(self.lookup_request("clk200", loose=True), 1e9 / 200e6)
        # Bank 33 has the VRN/VRP reference. DQ banks 34 and 35 borrow it.
        self.add_platform_command("set_property INTERNAL_VREF 0.75 [get_iobanks 33]")
        self.add_platform_command("set_property INTERNAL_VREF 0.75 [get_iobanks 34]")
        self.add_platform_command("set_property INTERNAL_VREF 0.75 [get_iobanks 35]")
        self.add_platform_command("set_property DCI_CASCADE {{34 35}} [get_iobanks 33]")
        # JTAG SRAM programming (openFPGALoader) clocks startup via JSTART TCK.
        # Note: if building a PS/PCAP SD BOOT.BIN later, switch STARTUPCLK back to Cclk.
        self.add_platform_command("set_property BITSTREAM.STARTUP.STARTUPCLK JtagClk [current_design]")
        self.add_platform_command("set_property BITSTREAM.STARTUP.MATCH_CYCLE NoWait [current_design]")
