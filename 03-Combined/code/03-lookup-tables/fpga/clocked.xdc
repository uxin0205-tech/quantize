create_clock -name probe -period 4.000 [get_ports clk]
set_property HD.CLK_SRC BUFGCE_X0Y86 [get_ports clk]
set_output_delay -clock probe -min 0.00 [all_outputs]
set_output_delay -clock probe -max 0.75 [all_outputs]
