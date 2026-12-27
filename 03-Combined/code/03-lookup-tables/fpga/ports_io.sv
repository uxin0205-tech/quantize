// Synchronous on-device source and sink. Observe stimulus as well as responses.
// No externally placed data inputs are required by the OOC implementation.
`timescale 1ns/1ps
`include "ports.svh"
module clocked(
   input wire clk,
   output reg active=0, clear=1,
   output reg [22*`NPORT-1:0] issued=0,
   output reg [33*`NPORT-1:0] replies=0
);
  localparam integer N=22*`NPORT;
  reg [6:0] warm=0;
  reg ready=0;
  reg [1:0] state=0;
  reg [4:0] id=0;
  reg [15:0] fwd=0;
  reg [15:0] rev=`LAST0;
  reg [15:0] lo=`START0;
  reg [15:0] hi=`BACK0;
  reg [15:0] last=`LAST0;
  reg [47:0] next_bounds;
  `include "next_bounds.svh"
  wire [87:0] sweep={1'b1,id,hi,1'b1,id,lo,1'b1,id,rev,1'b1,id,fwd};

  // Only the short, nonsequential suffix needs a test pattern memory.
  (* rom_style="block" *) reg [N:0] suffix [0:`NTAIL-1];
  initial $readmemh("suffix.mem",suffix);
  reg [12:0] cursor=0;
  reg [N:0] pattern=0;
  reg [N:0] stimulus={1'b1,{N{1'b0}}};
  always @(posedge clk) begin
    pattern <= suffix[cursor];
    if (!warm[6]) warm <= warm+1'b1;
    else begin
      ready <= 1;
      case(state)
        0: begin
          stimulus <= {1'b1,{N{1'b0}}};
          state <= 1;
        end
        1: begin
          stimulus <= {1'b0,sweep[N-1:0]};
          if(fwd==last) begin
            fwd <= 0;
            {last,lo,hi} <= next_bounds;
            rev <= next_bounds[47:32];
            id <= id+1'b1;
            if(id==24) begin state <= 2; cursor <= 1; end
          end else begin
            fwd <= fwd+1'b1;
            rev <= rev-1'b1;
            lo <= lo==last ? 16'd0 : lo+1'b1;
            hi <= hi==0 ? last : hi-1'b1;
          end
        end
        default: begin
          stimulus <= pattern;
          if(cursor < `NTAIL-1) cursor <= cursor+1'b1;
        end
      endcase
    end
  end

  (* DONT_TOUCH="TRUE" *) reg [N-1:0] driver=0;
  wire [33*`NPORT-1:0] responses;
  wire reset=stimulus[N];
  always @(posedge clk) begin
    active <= ready;
    clear <= reset;
    issued <= stimulus[N-1:0];
    driver <= reset ? 0 : stimulus[N-1:0];
    replies <= reset ? 0 : responses;
  end
  (* KEEP_HIERARCHY="TRUE" *) lookup dut(.clk(clk), .reset(reset), .req(driver), .rsp(responses));
endmodule
