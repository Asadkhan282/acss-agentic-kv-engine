`timescale 1ns/1ps
module kv_top (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        pkt_wr_en_i,
    input  logic [2:0]  pkt_wr_word_i,
    input  logic [31:0] pkt_wr_data_i,
    input  logic [2:0]  lane_grp_sel_i,
    output logic [63:0] fp16_grp_o,
    input  logic        sched_start_i,
    input  logic [15:0] tile_mask_i,
    output logic        sched_valid_o,
    output logic [3:0]  sched_tile_id_o,
    output logic [4:0]  sched_active_cnt_o,
    output logic        sched_done_o,
    input  logic        lru_access_en_i,
    input  logic [2:0]  lru_access_way_i,
    output logic [2:0]  lru_victim_way_o
);
    logic [191:0] pkt_q;
    logic [63:0]  decoded_grp;

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni)
            pkt_q <= 192'd0;
        else if (pkt_wr_en_i && (pkt_wr_word_i < 3'd6))
            pkt_q[pkt_wr_word_i*32 +: 32] <= pkt_wr_data_i;
    end

    kv_unpack_fp4 u_unpack (
        .pkt_i          (pkt_q),
        .lane_grp_sel_i (lane_grp_sel_i),
        .fp16_grp_o     (decoded_grp)
    );

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni)
            fp16_grp_o <= 64'd0;
        else
            fp16_grp_o <= decoded_grp;
    end

    sparse_mask_sched u_sched (
        .clk_i        (clk_i),
        .rst_ni       (rst_ni),
        .start_i      (sched_start_i),
        .tile_mask_i  (tile_mask_i),
        .valid_o      (sched_valid_o),
        .tile_id_o    (sched_tile_id_o),
        .active_cnt_o (sched_active_cnt_o),
        .done_o       (sched_done_o)
    );

    kv_page_lru u_lru (
        .clk_i        (clk_i),
        .rst_ni       (rst_ni),
        .access_en_i  (lru_access_en_i),
        .access_way_i (lru_access_way_i),
        .victim_way_o (lru_victim_way_o)
    );
endmodule
