# Ultra96-V2 PS hardware handoff for Vitis / FSBL.
# SPDX-License-Identifier: Apache-2.0
#
# The LiteX bitstream flow instantiates the ZynqMP PS as RTL, so
# write_hw_platform on that project produces an XSA without HWH/psu_init.
# This script builds a matching PS-only block design and exports a fixed XSA.
# The PL bitstream still comes from the LiteX implementation.
#
# Usage:
#   vivado -mode batch -source vivado_export_xsa.tcl -tclargs <out_dir> <xsa_path>

if {$argc < 2} {
    puts "ERROR: usage: vivado_export_xsa.tcl <out_dir> <xsa_path>"
    exit 1
}

set out_dir  [lindex $argv 0]
set xsa_path [lindex $argv 1]
file mkdir $out_dir

create_project -force ultra96_ps_handoff $out_dir/ultra96_ps_handoff -part xczu3eg-sbva484-1-e
set_property target_language Verilog [current_project]

create_bd_design ultra96_ps
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0

# Same PS preset as ultra96_npu.py / the LiteX bitstream.
set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__USE__IRQ1 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__PSS_REF_CLK__FREQMHZ {33.333333} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__UART0__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__UART0__PERIPHERAL__IO {MIO 2 .. 3} \
    CONFIG.PSU__UART1__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__UART1__PERIPHERAL__IO {MIO 0 .. 1} \
    CONFIG.PSU__UART1__BAUD_RATE {115200} \
    CONFIG.PSU__DDRC__MEMORY_TYPE {LPDDR 4} \
    CONFIG.PSU__DDRC__BUS_WIDTH {32 Bit} \
    CONFIG.PSU__DDRC__DRAM_WIDTH {32 Bits} \
    CONFIG.PSU__DDRC__SPEED_BIN {LPDDR4_1066} \
    CONFIG.PSU__DDRC__DEVICE_CAPACITY {16384 MBits} \
    CONFIG.PSU__DDRC__BANK_ADDR_COUNT {3} \
    CONFIG.PSU__DDRC__RANK_ADDR_COUNT {0} \
    CONFIG.PSU__DDRC__ROW_ADDR_COUNT {16} \
    CONFIG.PSU__DDRC__COL_ADDR_COUNT {10} \
    CONFIG.PSU__DDRC__BG_ADDR_COUNT {0} \
    CONFIG.PSU__DDRC__BRC_MAPPING {ROW_BANK_COL} \
    CONFIG.PSU__DDRC__DM_DBI {DM_NO_DBI} \
    CONFIG.PSU__DDRC__ECC {Disabled} \
    CONFIG.PSU__DDRC__CL {14} \
    CONFIG.PSU__DDRC__CWL {12} \
    CONFIG.PSU__DDRC__T_RCD {10} \
    CONFIG.PSU__DDRC__T_RP {12} \
    CONFIG.PSU__DDRC__T_RC {63} \
    CONFIG.PSU__DDRC__T_RAS_MIN {42} \
    CONFIG.PSU__DDRC__T_FAW {40.0} \
    CONFIG.PSU__DDRC__VREF {0} \
    CONFIG.PSU__DDRC__TRAIN_DATA_EYE {1} \
    CONFIG.PSU__DDRC__TRAIN_READ_GATE {1} \
    CONFIG.PSU__DDRC__TRAIN_WRITE_LEVEL {1} \
    CONFIG.PSU__DDRC__CLOCK_STOP_EN {0} \
    CONFIG.PSU__DDRC__PER_BANK_REFRESH {0} \
    CONFIG.PSU__DDRC__STATIC_RD_MODE {0} \
    CONFIG.PSU__DDRC__ADDR_MIRROR {1} \
    CONFIG.PSU__SD0__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__SD0__PERIPHERAL__IO {MIO 13 .. 16 21 22} \
    CONFIG.PSU__SD0__DATA_TRANSFER_MODE {4Bit} \
    CONFIG.PSU__SD0__SLOT_TYPE {SD 2.0} \
    CONFIG.PSU__SD0__GRP_CD__ENABLE {1} \
    CONFIG.PSU__I2C1__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__I2C1__PERIPHERAL__IO {MIO 4 .. 5} \
    CONFIG.PSU__USB0__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__USB0__PERIPHERAL__IO {MIO 52 .. 63} \
    CONFIG.PSU__USB0__REF_CLK_SEL {Ref Clk0} \
    CONFIG.PSU__USB0__REF_CLK_FREQ {26} \
] [get_bd_cells zynq_ultra_ps_e_0]

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk]

create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 irq0_zero
set_property -dict [list CONFIG.CONST_WIDTH {8} CONFIG.CONST_VAL {0}] [get_bd_cells irq0_zero]
connect_bd_net [get_bd_pins irq0_zero/dout] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 irq1_zero
set_property -dict [list CONFIG.CONST_WIDTH {8} CONFIG.CONST_VAL {0}] [get_bd_cells irq1_zero]
connect_bd_net [get_bd_pins irq1_zero/dout] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq1]

make_bd_pins_external -name pl_clk0 [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
make_bd_pins_external -name pl_resetn0 [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0]
make_bd_intf_pins_external -name m_axi_hpm0 [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD]
make_bd_intf_pins_external -name s_axi_hp0 [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
set clk_ports [get_bd_ports -quiet -filter {TYPE == clk}]
if {[llength $clk_ports] > 0} {
    set_property CONFIG.ASSOCIATED_BUSIF {m_axi_hpm0:s_axi_hp0} $clk_ports
}

# LiteX maps CSRs at 0xA000_0000 through HPM0. HP0 sees the 2 GiB PS DDR.
assign_bd_address
set hpm0_segs [get_bd_addr_segs -of_objects [get_bd_intf_ports m_axi_hpm0]]
if {[llength $hpm0_segs] == 0} {
    puts "ERROR: HPM0 external slave has no address segment"
    exit 1
}
assign_bd_address -offset 0xA0000000 -range 0x10000000 $hpm0_segs

validate_bd_design
save_bd_design

make_wrapper -files [get_files ultra96_ps.bd] -top
add_files -norecurse [glob $out_dir/ultra96_ps_handoff/ultra96_ps_handoff.gen/sources_1/bd/ultra96_ps/hdl/ultra96_ps_wrapper.v]
set_property top ultra96_ps_wrapper [current_fileset]
update_compile_order -fileset sources_1
generate_target all [get_files ultra96_ps.bd]

file mkdir [file dirname $xsa_path]
write_hw_platform -fixed -force -file $xsa_path
puts "INFO: wrote $xsa_path"
exit 0
