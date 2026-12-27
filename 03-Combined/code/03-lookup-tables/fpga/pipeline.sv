// Internally driven copy of the memory path without standalone pin delays.
// The only cuts that change are after the groups and before decoding.
`timescale 1ns/1ps
module lookup (
  input wire clk, reset, in_valid,
  input wire [4:0] table_id,
  input wire [15:0] index,
  output reg out_valid,
  output reg [31:0] data
);
  `include "cuts.svh"
  wire rst = reset;
  reg [15:0] addr;
  reg [4:0] id;
  reg start;
  always @(posedge clk) begin
    id <= table_id;
    addr <= index;
    start <= !rst && in_valid;
  end
  wire [39:0] word_in [0:24];
  reg [24:0] hit;
  `include "banks.svh"
  wire [39:0] group [0:4];
  wire valid_g, valid_m;
  wire [39:0] operands;
  genvar j;
  generate
    for(j=0; j<5; j=j+1) begin: choose
      wire [39:0] chunk = ({40{hit[j*5  ]}} & word_in[j*5  ]) |
                          ({40{hit[j*5+1]}} & word_in[j*5+1]) |
                          ({40{hit[j*5+2]}} & word_in[j*5+2]) |
                          ({40{hit[j*5+3]}} & word_in[j*5+3]) |
                          ({40{hit[j*5+4]}} & word_in[j*5+4]);
      if (REG_G) begin: hold_group
        reg [39:0] value;
        always @(posedge clk) value <= chunk;
        assign group[j] = value;
      end else begin: direct_group
        assign group[j] = chunk;
      end
    end
    if (REG_G) begin: group_validity
      reg valid;
      always @(posedge clk) valid <= !rst && (|hit);
      assign valid_g = valid;
    end else begin: no_group_cut
      assign valid_g = |hit;
    end
  endgenerate
  wire [39:0] selected = group[0] | group[1] | group[2] | group[3] | group[4];
  generate
    if (REG_M) begin: hold_operands
      reg [39:0] value;
      reg valid;
      always @(posedge clk) begin
        value <= selected;
        valid <= !rst && valid_g;
      end
      assign operands = value;
      assign valid_m = valid;
    end else begin: no_operand_cut
      assign operands = selected;
      assign valid_m = valid_g;
    end
  endgenerate
  wire [15:0] total = operands[23:8] + {{8{operands[7]}}, operands[7:0]};
  wire [15:0] upper = (|operands[7:0]) ? {16{total[15]}} : operands[39:24];
  always @(posedge clk) begin
    out_valid <= !rst && valid_m;
    data <= {upper, total};
  end
endmodule
