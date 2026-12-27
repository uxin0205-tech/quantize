# Same standalone OOC recipe and pin timing for the three variants.
set part xcu50-fsvh2104-2-e
set_param general.maxThreads 2
create_project -in_memory -part $part
read_verilog -sv wrapper.sv
read_xdc lookup.xdc
synth_design -top lookup -part $part -mode out_of_context
report_utilization -file synthesis.rpt
opt_design
place_design
phys_opt_design -directive ExploreWithAggressiveHoldFix
route_design
if {[get_property SLACK [lindex [get_timing_paths -hold -max_paths 1] 0]] < 0} {
    phys_opt_design -aggressive_hold_fix
    route_design
}
report_utilization -file utilization.rpt
report_route_status -file route.rpt
report_timing_summary -delay_type min_max -max_paths 5 -file timing.rpt
report_drc -file drc.rpt
check_timing -verbose -file constraints.rpt
write_checkpoint -force route.dcp
write_verilog -mode funcsim -force mapped.v
set s [get_property SLACK [lindex [get_timing_paths -setup -max_paths 1] 0]]
set h [get_property SLACK [lindex [get_timing_paths -hold -max_paths 1] 0]]
set p [get_property PERIOD [get_clocks probe]]
set f [open implementation.tsv w]
puts $f "part\tversion\tperiod_ns\tsetup_ns\thold_ns\tbram36\tbram18\tcarry8\tdsp"
set b [llength [get_cells -hier -filter {REF_NAME == RAMB36E2}]]
set a [llength [get_cells -hier -filter {REF_NAME == RAMB18E2}]]
set c [llength [get_cells -hier -filter {REF_NAME == CARRY8}]]
set d [llength [get_cells -hier -filter {REF_NAME == DSP48E2}]]
puts $f "$part\t[version -short]\t$p\t$s\t$h\t$b\t$a\t$c\t$d"
close $f
puts "ROM_ROUTE setup=$s hold=$h BRAM36=$b BRAM18=$a CARRY8=$c DSP=$d"
if {$p != 4.0 || $b < 1} {error "Check lookup constraints or inferred memory"}
exit
