# JTAG bring-up for Ultra96-V2: program PL, init PS, run the A53 ELF.
# SPDX-License-Identifier: Apache-2.0
#
# Usage:
#   xsdb ps/load_jtag.tcl <bitstream.bit> <psu_init.tcl> <ultra96_a53.elf>
#
# Requires a powered Ultra96-V2 with the USB-JTAG cable attached.

if {$argc < 3} {
    puts "usage: xsdb load_jtag.tcl <bitstream.bit> <psu_init.tcl> <app.elf>"
    exit 1
}

set bit_file [lindex $argv 0]
set psu_init [lindex $argv 1]
set app_elf  [lindex $argv 2]

connect
targets -set -nocase -filter {name =~ "*PSU*"}
rst -system
after 1000
fpga -file $bit_file
targets -set -nocase -filter {name =~ "*A53*#0"}
source $psu_init
psu_init
psu_ps_pl_isolation_removal
psu_ps_pl_reset_config
dow $app_elf
con
puts "INFO: started $app_elf"
