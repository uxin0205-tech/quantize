// Independent simultaneous lookups. Each memory group feeds either one or two lanes.
// The generator extracts ROM declarations and read logic from the verified single port.
`timescale 1ns/1ps
`include "ports.svh"
module lookup(
   input wire clk, reset,
   input wire [22*`NPORT-1:0] req,
   output wire [33*`NPORT-1:0] rsp
);
  genvar pair_id,side;
  generate
    for(pair_id=0; pair_id<`NPORT/`SHARE; pair_id=pair_id+1) begin: pairs
      `include "memories.svh"
      for(side=0; side<`SHARE; side=side+1) begin: port
        localparam integer P=pair_id*`SHARE+side;
        wire [15:0] index = req[22*P+:16];
        wire [4:0] table_id = req[22*P+16+:5];
        wire in_valid = req[22*P+21];
        reg out_valid;
        reg [31:0] data;
        `include "lane.svh"
        assign rsp[33*P+:33]={out_valid,data};
      end
    end
  endgenerate
endmodule
