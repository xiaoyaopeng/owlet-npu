# Ultra96-V2 (XCZU3EG-SBVA484) LiteX platform for Owlet NPU.
#
# The board has no PL oscillator and no PL DRAM. PL fabric is clocked from
# PS pl_clk0. The two PL LEDs are RADIO_LED0/1 on A9/B9, bank 26, 1.8 V.
# User LEDs and the USB-UART console sit on PS MIO.

from litex.build.generic_platform import Pins, IOStandard
from litex.build.xilinx import XilinxUSPPlatform, VivadoProgrammer

# IOs ----------------------------------------------------------------------------------------------

_io = [
    # PL RADIO_LED0 / RADIO_LED1, bank 26, LVCMOS18.
    ("user_led", 0, Pins("A9"), IOStandard("LVCMOS18")),
    ("user_led", 1, Pins("B9"), IOStandard("LVCMOS18")),
]

# Platform -----------------------------------------------------------------------------------------

class Platform(XilinxUSPPlatform):
    default_clk_name   = None
    default_clk_period = 1e9 / 100e6

    def __init__(self, toolchain="vivado"):
        # Commercial Ultra96-V2 uses the -1E speed grade of XCZU3EG-SBVA484.
        XilinxUSPPlatform.__init__(self, "xczu3eg-sbva484-1-e", _io, toolchain=toolchain)
        self.toolchain.bitstream_commands = [
            "set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]",
        ]

    def create_programmer(self):
        return VivadoProgrammer()
