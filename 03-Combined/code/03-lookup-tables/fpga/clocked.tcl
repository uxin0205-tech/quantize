set part xcu50-fsvh2104-2-e
set_param general.maxThreads 2
create_project -in_memory -part $part
read_verilog -sv {wrapper.sv clocked.sv}
read_xdc clocked.xdc
synth_design -top clocked -part $part -mode out_of_context
if {[llength [get_sites BUFGCE_X0Y86]]!=1 || [get_property HD.CLK_SRC [get_ports clk]] ne "BUFGCE_X0Y86"} {
    error "Clock location not applied"
}
opt_design
place_design
phys_opt_design -directive ExploreWithAggressiveHoldFix
route_design
if {[get_property SLACK [lindex [get_timing_paths -hold -max_paths 1] 0]] < 0} {
    phys_opt_design -aggressive_hold_fix
    route_design
}
check_timing -verbose -file constraints.rpt
report_timing_summary -delay_type min_max -max_paths 5 -file timing.rpt
report_route_status -file route.rpt
report_utilization -file utilization.rpt
report_utilization -hierarchical -file hierarchy.rpt
report_drc -file drc.rpt
set from [all_registers]
set f [open clocks.tsv w]
puts $f "period_ns\tclock\tsetup_ns\thold_ns\tinternal_setup_ns\tinternal_hold_ns"
set s [get_property SLACK [lindex [get_timing_paths -setup -max_paths 1] 0]]
set h [get_property SLACK [lindex [get_timing_paths -hold -max_paths 1] 0]]
set a [get_property SLACK [lindex [get_timing_paths -from $from -to $from -setup -max_paths 1] 0]]
set b [get_property SLACK [lindex [get_timing_paths -from $from -to $from -hold -max_paths 1] 0]]
set clk [get_property HD.CLK_SRC [get_ports clk]]
puts $f "[get_property PERIOD [get_clocks probe]]\t$clk\t$s\t$h\t$a\t$b"
close $f
write_verilog -mode funcsim -force mapped.v
puts "CLOCKED_ROUTE clock=$clk setup=$s hold=$h internal=$a,$b"
exit
