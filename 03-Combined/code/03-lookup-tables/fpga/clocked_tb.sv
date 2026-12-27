`timescale 1ns/1ps
module clocked_tb;
    reg clk=0;
    wire done,good;
    clocked top(.clk(clk),.done(done),.good(good));
    always #2 clk=~clk;
    initial begin
        repeat (105400) begin
            @(negedge clk);
            if(done===1'b1) begin
                if(good!==1'b1) $fatal(1,"CHECK FAILED");
                $display("ROM_CLOCK_OK");
                $finish;
            end
        end
        $fatal(1,"Completion timeout");
    end
endmodule
