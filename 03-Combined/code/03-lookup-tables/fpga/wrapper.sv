// Identical input delays in every variant, including the table identifier.
// No extra sampling edge, reset flushes the pipeline. Input A is sampled
// at edge k, its response is visible after edge k+4.
`timescale 1ns/1ps
module lookup (
  input wire clk, reset, in_valid,
  input wire [4:0] table_id,
  input wire [15:0] index,
  output reg out_valid,
  output reg [31:0] data
);
  wire [22:0] pins_in = {reset, in_valid, table_id, index};
  wire [22:0] pins;
  genvar i;
  generate
    for (i=0; i<23; i=i+1) begin: boundary
      wire mid;
      (* DONT_TOUCH="true" *) LUT1 #(.INIT(2'b10)) pa(.I0(pins_in[i]), .O(mid));
      (* DONT_TOUCH="true" *) LUT1 #(.INIT(2'b10)) pb(.I0(mid), .O(pins[i]));
    end
  endgenerate
  wire rst = pins[22];
  reg [15:0] addr;
  reg [4:0] id;
  reg start;
  always @(posedge clk) begin
    {id, addr} <= pins[20:0];
    start <= !rst && pins[21];
  end

  // The generated banks use the same one-cycle read for every table.
  // A 32-bit literal word (or signed base) and a signed delta travel together.
  wire [39:0] word_in [0:24];
  reg [24:0] hit;
  `include "banks.svh"
  reg [39:0] group [0:4];
  reg [39:0] operands;
  reg valid_g, valid_m;
  wire [15:0] total = operands[23:8] + {{8{operands[7]}}, operands[7:0]};
  wire [15:0] upper = (|operands[7:0]) ? {16{total[15]}} : operands[39:24];
  wire [31:0] decoded = {upper, total};
  integer j;
  always @(posedge clk) begin
    for (j=0; j<5; j=j+1) begin
      group[j] <= ({40{hit[j*5  ]}} & word_in[j*5  ]) |
                  ({40{hit[j*5+1]}} & word_in[j*5+1]) |
                  ({40{hit[j*5+2]}} & word_in[j*5+2]) |
                  ({40{hit[j*5+3]}} & word_in[j*5+3]) |
                  ({40{hit[j*5+4]}} & word_in[j*5+4]);
    end
    operands <= group[0] | group[1] | group[2] | group[3] | group[4];
    valid_g <= !rst && (|hit);
    valid_m <= !rst && valid_g;
    out_valid <= !rst && valid_m;
    data <= decoded;
  end
endmodule
