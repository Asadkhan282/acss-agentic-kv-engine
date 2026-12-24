`timescale 1ns/1ps
module kv_page_lru #(
    parameter integer N_WAYS = 8
)(
    input  logic       clk_i,
    input  logic       rst_ni,
    input  logic       access_en_i,
    input  logic [2:0] access_way_i,
    output logic [2:0] victim_way_o
);
    logic [N_WAYS*3-1:0] age_q;

    always_comb begin
        victim_way_o = 3'd0;
        for (int wc = 0; wc < N_WAYS; wc = wc + 1) begin
            if (age_q[wc*3 +: 3] == 3'd7) victim_way_o = wc[2:0];
        end
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            for (int ws = 0; ws < N_WAYS; ws = ws + 1) age_q[ws*3 +: 3] <= ws[2:0];
        end else if (access_en_i) begin
            for (int ws = 0; ws < N_WAYS; ws = ws + 1) begin
                if (ws[2:0] == access_way_i)
                    age_q[ws*3 +: 3] <= 3'd0;
                else if (age_q[ws*3 +: 3] < age_q[access_way_i*3 +: 3])
                    age_q[ws*3 +: 3] <= age_q[ws*3 +: 3] + 3'd1;
            end
        end
    end
endmodule
