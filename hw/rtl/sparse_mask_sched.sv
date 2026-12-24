`timescale 1ns/1ps
module sparse_mask_sched (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        start_i,
    input  logic [15:0] tile_mask_i,
    output logic        valid_o,
    output logic [3:0]  tile_id_o,
    output logic [4:0]  active_cnt_o,
    output logic        done_o
);
    logic [15:0] rem_q;
    logic        busy_q;
    logic [4:0]  popcnt;
    logic [3:0]  next_id;
    logic        has_bit;

    always_comb begin
        popcnt = 5'd0;
        for (int b = 0; b < 16; b++)
            popcnt = popcnt + {4'd0, tile_mask_i[b]};
    end

    always_comb begin
        next_id = 4'd0;
        has_bit = 1'b0;
        for (int b = 15; b >= 0; b--) begin
            if (rem_q[b]) begin
                next_id = b[3:0];
                has_bit = 1'b1;
            end
        end
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            rem_q        <= 16'd0;
            busy_q       <= 1'b0;
            valid_o      <= 1'b0;
            tile_id_o    <= 4'd0;
            active_cnt_o <= 5'd0;
            done_o       <= 1'b0;
        end else begin
            done_o  <= 1'b0;
            valid_o <= 1'b0;
            if (start_i) begin
                active_cnt_o <= popcnt;
                if (tile_mask_i == 16'd0) begin
                    rem_q  <= 16'd0;
                    busy_q <= 1'b0;
                    done_o <= 1'b1;
                end else begin
                    rem_q  <= tile_mask_i;
                    busy_q <= 1'b1;
                end
            end else if (busy_q) begin
                if (has_bit) begin
                    valid_o   <= 1'b1;
                    tile_id_o <= next_id;
                    rem_q     <= rem_q & ~(16'd1 << next_id);
                    if ((rem_q & ~(16'd1 << next_id)) == 16'd0) begin
                        busy_q <= 1'b0;
                        done_o <= 1'b1;
                    end
                end else begin
                    busy_q <= 1'b0;
                    done_o <= 1'b1;
                end
            end
        end
    end
endmodule