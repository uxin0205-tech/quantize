// Exhaustive same-table traffic, addresses on opposite sides of endpoints,
// mixed simultaneous requests, invalid tags, bubbles and reset flushing.
`timescale 1ns/1ps
`include "ports.svh"
module clocked_tb;
  localparam integer LAT = `DELAY+2;
  reg clk=0,reset=1;
  wire active,clear;
  wire [22*`NPORT-1:0] issued;
  reg [22*`NPORT-1:0] requests=0;
  wire [33*`NPORT-1:0] replies;
  reg [33*`NPORT-1:0] expected;
  reg [55*`NPORT:0] vectors [0:`VECTORS-1];
  reg [33*`NPORT-1:0] history [0:LAT];
  integer t,j,p,seen=0,longest=0,running=0;
  reg all_good;
  clocked dut(.*);
  always #2 clk=~clk;
  initial begin
    $readmemh("vectors.mem",vectors);
    for(j=0;j<=LAT;j=j+1) history[j]=0;
    for(j=0;j<160 && active!==1'b1;j=j+1) @(negedge clk);
    if (active!==1'b1) $fatal(1,"No internal stimulus");
    for(t=0;t<`VECTORS;t=t+1) begin
      if(t>0) @(negedge clk);
      {reset,requests,expected}=vectors[t];
      if ({clear,issued} !== {reset,requests}) begin
        $display("STIMULUS t=%0d got=%h expected=%h",t,{clear,issued},{reset,requests});
        $fatal(1,"CHECK FAILED stimulus");
      end
      if (reset) begin
        for(j=0;j<=LAT;j=j+1) history[j]=0;
      end else begin
        for(j=LAT;j>0;j=j-1) history[j]=history[j-1];
        history[0]=expected;
      end
      all_good=1;
      for(p=0;p<`NPORT;p=p+1) begin
        if (replies[33*p+32] !== history[LAT][33*p+32] ||
           (replies[33*p+32] && replies[33*p+:32] !== history[LAT][33*p+:32])) begin
          $display("MISMATCH t=%0d lane=%0d got=%h wanted=%h",t,p,replies[33*p+:33],history[LAT][33*p+:33]);
          $fatal(1,"CHECK FAILED response");
        end
        if (replies[33*p+32]) seen=seen+1;
        else all_good=0;
      end
      running=all_good ? running+1 : 0;
      if (running > longest) longest=running;
    end
    if (seen != `EXPECTED || longest < `NVALUES) $fatal(1,"CHECK FAILED totals");
    $display("ROM_CLOCK_OK ports=%0d shared=%0d core=%0d valid=%0d continuous=%0d",`NPORT,`SHARE,`DELAY,seen,longest);
    $finish;
  end
endmodule
