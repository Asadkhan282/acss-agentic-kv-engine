create_clock -name clk_i -period $::env(CLOCK_PERIOD) [get_ports clk_i]
set_clock_uncertainty 0.25 [get_clocks clk_i]
set non_clk_inputs [all_inputs]
set clk_idx [lsearch $non_clk_inputs [get_ports clk_i]]
if { $clk_idx >= 0 } {
    set non_clk_inputs [lreplace $non_clk_inputs $clk_idx $clk_idx]
}
set_input_delay  2.0 -clock clk_i $non_clk_inputs
set_output_delay 2.0 -clock clk_i [all_outputs]
set_false_path -from [get_ports rst_ni]
