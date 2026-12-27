// This harness consists solely of synchronous, on-device stimulus and capture.
// It issues the complete table set exactly once after configuration.
`timescale 1ns/1ps
module clocked(input wire clk, output reg done=0, output reg good=0);
  reg [6:0] warm=0;
  reg [4:0] table_id=0;
  reg [15:0] index=0;
  reg [15:0] last;
  `include "walk.svh"
  wire reset = !warm[6];
  wire valid = !reset && (table_id < 25);
  wire out_valid;
  wire [31:0] word;
  (* KEEP_HIERARCHY="TRUE" *) lookup dut(
    .clk(clk),.reset(reset),.in_valid(valid),.table_id(table_id),.index(index),
    .out_valid(out_valid),.data(word));
  reg [4:0] expected=0;
  reg failed=0;
  reg [16:0] responses=0;
  reg [31:0] signature=0;
  always @(posedge clk) begin
    if (reset) warm <= warm+1'b1;
    if (valid) begin
      if (index==last) begin
        index <= 0;
        table_id <= table_id+1'b1;
      end else index <= index+1'b1;
    end
    `ifndef SYNTHESIS
    if (done) $display("walk responses=%d signature=%h",responses,signature);
    if (warm==65 && $isunknown(last)) $fatal(1,"Table bound uninitialized");
    `endif
    expected <= {expected[3:0],valid};
    if (!reset && !done && out_valid!=expected[4]) failed <= 1;
    if (!reset && out_valid && !done) begin
      signature <= {signature[24:0],signature[31:25]} ^ word;
      responses <= responses+1'b1;
    end
    if (table_id==25 && expected==0 && !done) begin
      done <= 1;
      good <= !failed && !out_valid && responses==TOTAL && signature==REFERENCE;
    end
  end
endmodule
