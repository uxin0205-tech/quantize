`timescale 1ns/1ps
`include "size.svh"
module tb;
  reg clk=0, reset=1, in_valid=0;
  reg [4:0] table_id=0;
  reg [15:0] index=0;
  wire out_valid;
  wire [31:0] data;
  reg [55:0] vectors [0:`ROWS-1];
  reg [32:0] expect_q [0:4];
  reg [32:0] expected;
  integer t, k, ok=0, streak=0, longest=0;
  lookup dut(.*);
  always #2 clk=~clk;
  initial begin
    $readmemh("vectors.mem",vectors);
    for(k=0;k<=4;k=k+1) expect_q[k]=0;
    // Wait for vendor simulation's global set/reset.
    repeat (36) @(negedge clk);
    for(t=0;t<`ROWS;t=t+1) begin
      {reset,in_valid,table_id,index,expected}=vectors[t];
      @(posedge clk);
      if (reset) begin
        for(k=0;k<=4;k=k+1) expect_q[k]=0;
      end else begin
        for(k=4;k>0;k=k-1) expect_q[k]=expect_q[k-1];
        expect_q[0]=expected;
      end
      @(negedge clk);
      if ((out_valid !== expect_q[4][32]) ||
          (out_valid && data !== expect_q[4][31:0])) begin
        $display("MISMATCH row=%0d got=%b:%h exp=%b:%h",t,out_valid,data,expect_q[4][32],expect_q[4][31:0]);
        $fatal(1);
      end
      if (out_valid) begin
        ok=ok+1;
        streak=streak+1;
        if (longest < streak) longest=streak;
      end else streak=0;
    end
    if (ok != `VALID || longest < `TOTAL) $fatal(1);
    $display("ROM_OK cycles=%0d valid=%0d continuous=%0d latency=4",t,ok,longest);
    $finish;
  end
endmodule
