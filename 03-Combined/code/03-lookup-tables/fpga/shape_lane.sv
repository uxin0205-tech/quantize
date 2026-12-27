// Registered address, block lookup, parallel payload read, signed recovery.
// Outside the long functions, use the same QMS-width arrays and fixed endpoints.
reg [15:0] addr;
reg [4:0] id;
reg start;
always @(posedge clk) begin
  addr <= index;
  id <= table_id;
  start <= !reset && in_valid;
end

reg [12:0] group_addr;
reg [24:0] hit;
reg [3:0] offset;
reg is_function;
reg [31:0] descriptor;
`include "routing.svh"
always @(posedge clk) begin
  descriptor <= directory[group_addr];
  offset <= addr[3:0];
  is_function <= selected;
end

`ifdef ORIGINAL_BLOCKS
  wire [15:0] pointer=descriptor[15:0];
  wire [3:0] pos=offset;
  wire signed [15:0] recovered=direct;
`else
  wire [15:0] pointer=descriptor[31:16];
  `ifdef SYMMETRY
    wire [3:0] pos=offset ^ {4{pointer[14]}};
    wire invert=pointer[13];
  `else
    wire [3:0] pos=offset;
    wire invert=1'b0;
  `endif
  reg [7:0] delta;
  reg [15:0] base;
  reg complement, exception;
  always @(posedge clk) begin
    if(!pointer[15]) delta <= patterns[{pointer[`DSIZE-1:0],pos}];
    base <= descriptor[15:0];
    complement <= invert;
    exception <= pointer[15];
  end
  wire [7:0] residual=delta ^ {8{complement}};
  wire [15:0] sum=base+{{8{residual[7]}},residual};
  wire signed [15:0] recovered=exception ? direct : sum;
`endif

reg from_rom,valid;
reg [31:0] literal_data;
always @(posedge clk) begin
  `ifdef ORIGINAL_BLOCKS
    direct <= raw_blocks[{pointer[`WSIZE-1:0],pos}];
  `else
    if(pointer[15]) direct <= raw_blocks[{pointer[`WSIZE-1:0],pos}];
  `endif
  from_rom <= is_function;
  literal_data <= literals;
  valid <= !reset && (|hit);
  data <= from_rom ? {{16{recovered[15]}},recovered} : literal_data;
  out_valid <= !reset && valid;
end
