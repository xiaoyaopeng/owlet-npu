# Owlet NPU — Ultra96-V2 Board Project

This directory is the LiteX board project for Avnet Ultra96-V2 (`XCZU3EG-SBVA484`). The ZC706 project lives in [`../fpga_zc706`](../fpga_zc706).

Ultra96-V2 has no PL DRAM. The Cortex-A53 PS owns the 2 GiB 32-bit LPDDR4. This target therefore uses:

- PS `M_AXI_HPM0_FPD` as the CSR master, decoded at `0xA000_0000`
- NPU CSRs at `0xA010_0000`
- NPU 128-bit AXI4 DMA into PS `S_AXI_HP0_FPD`, which reaches LPDDR4
- PS UART1 on MIO 0..1 as the console
- PL0 / `pl_clk0` at 100 MHz for both the interconnect and the NPU

The default preset is `CONFIG=ultra96_int8`: pure INT8, 8 PPU lanes, 128-bit AXI4. That is the compact datapath intended for the 70,560-LUT ZU3EG PL.

## Quick Commands

```bash
cd soc/fpga_ultra96-v2

# Generate the LiteX / Vivado project. Vivado is not required for this step.
make ultra96-gen

# Vivado synthesis only
make ultra96-synth

# Full bitstream (needs Vivado)
make ultra96-build

# PS boot chain: XSA, FSBL/PMUFW, A53 bring-up ELF, BOOT.BIN
# Source Vitis settings64.sh first so empyro, sdtgen, mb-gcc and bootgen are on PATH.
# aarch64-none-elf-gcc must also be on PATH.
make ultra96-boot
```

Generated files land in `build/xilinx_ultra96_v2/` and `build/ps/`.

## Compile-Time Feature & Area Switches

All feature switches defined in [`configs/default.mk`](../../configs/default.mk) are forwarded by `Makefile` into `ultra96_npu.py` and `vivado_synth_only.py`, including:

- Optional operator gates (default `1`): `HAS_BILINEAR_RESIZE`, `HAS_DECONV`, `HAS_MUL`
- Offline control-plane switches (default `1`): `HAS_SUPER_BLOCK`, `HAS_HW_TILING` (when `HAS_HW_TILING=0`, unroll tiles offline into `npu_cmdq` via firmware `OFFLINE_TILE=1`)
- Optional 16B channel alignment (default `0`): `CH_ALIGN_16B` (`0` keeps the standard 4B-aligned S2 datapath; `1` enables area-optimized 16B alignment)
- Debug histogram gate: `HAS_PERF_HIST` (default `0` on Xilinx FPGA to save 13 DSP48E2s)

Reference Vivado 2025.2 OOC utilization on `xczu3eg-sbva484-1-e` (`HAS_INT16=1`, `PPU_LANES=16`, 128-bit AXI4, 80 MHz):

| Profile | Key Flags | LUTs (% of 70,560) | FFs | BRAM36 (equiv) | DSP48E2 |
|---|---|---:|---:|---:|---:|
| Full 4B (default) | All ops on, `CH_ALIGN_16B=0` | `51,607` (`73.1%`) | `29,325` | `154` | `178` |
| Trimmed ops (4B) | `BILINEAR/DECONV/MUL=0` | `48,262` (`68.4%`) | `27,106` | `154` | `176` |
| Offline control (4B) | + `HAS_SUPER_BLOCK=0 HAS_HW_TILING=0` | `44,021` (`62.4%`) | `23,305` | `148` | `173` |
| Offline + 16B align | + `CH_ALIGN_16B=1` | `39,621` (`56.2%`) | `22,528` | `148` | `173` |

## PS Boot

ZynqMP does not boot from the `.bit` file alone. FSBL and PMUFW initialize LPDDR4, clocks, UART1 and HP0, then load the PL bitstream and the A53 application.

`make ultra96-xsa` builds a PS block design with the same Ultra96-V2 preset as the LiteX bitstream and exports `ultra96_npu.xsa`. The LiteX project instantiates the PS as RTL, so its own `write_hw_platform` output has no hardware handoff.

`make ultra96-ps` builds `build/ps/ultra96_a53.elf`. That program:

- prints on PS UART1 (`0xFF01_0000`, MIO 0..1)
- reads NPU `VERSION` / `HW_CONFIG` at `0xA010_0000`
- runs D-cache clean/invalidate helpers used later for HP0 DMA buffers

`make ultra96-boot` generates the system device tree from that XSA, builds FSBL and PMUFW with the Vitis embedded software flow, and packs `build/ps/BOOT.BIN`. JTAG bring-up can use `xsdb ps/load_jtag.tcl` with the bitstream, `build/ps/psu_init.tcl`, and `build/ps/ultra96_a53.elf`.

The bare-metal driver default `NPU_BASE_ADDR` remains `0x8000_0000` for the ZC706 map. Ultra96-V2 software must compile with `-DNPU_BASE_ADDR=0xA0100000`.

## Address Map

| Region | Address | Notes |
|--------|---------|-------|
| PS LPDDR4 | `0x0000_0000` | 2 GiB, NPU DMA target through HP0 |
| LiteX CSRs | `0xA000_0000` | HPM0 window |
| NPU CSRs | `0xA010_0000` | 4 KiB Wishbone slave behind AXI2Wishbone |

## Pinout

| Signal | Pin | IOSTANDARD | Notes |
|--------|-----|------------|-------|
| `user_led0` | A9 | LVCMOS18 | RADIO_LED0, on while PL is out of reset |
| `user_led1` | B9 | LVCMOS18 | RADIO_LED1, reserved |

PS DDR, UART, SD and USB pins are configured inside the ZynqMP PS preset and do not appear as PL ports.
