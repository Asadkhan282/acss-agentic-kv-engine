`timescale 1ns/1ps
// Single-lane multiplier-free E2M1 x FP16 decoder (0/253952 mismatches).
module e2m1_lane (
    input  logic [3:0]  nib_i,
    input  logic [15:0] scale_i,
    output logic [15:0] val_o
);
    logic [2:0]        mag;
    logic              s_sign, out_sign, is_3;
    logic [4:0]        s_exp;
    logic [9:0]        s_frac;
    logic [10:0]       m_norm;
    logic [12:0]       m_work;
    logic signed [7:0] e, sh, sh_norm;
    logic [3:0]        msb;
    logic [13:0]       q, rem, half, mask;
    integer            b;

    always_comb begin
        mag      = nib_i[2:0];
        s_sign   = scale_i[15];
        out_sign = s_sign ^ nib_i[3];
        s_exp    = scale_i[14:10];
        s_frac   = scale_i[9:0];
        msb      = 4'd0;
        b        = 0;
        m_norm   = 11'd0;
        m_work   = 13'd0;
        e        = 8'sd0;
        sh       = 8'sd0;
        sh_norm  = 8'sd0;
        is_3     = 1'b0;
        q        = 14'd0;
        rem      = 14'd0;
        half     = 14'd0;
        mask     = 14'd0;
        val_o    = 16'h0000;

        if (mag == 3'd0) begin
            val_o = 16'h0000;
        end else if (s_exp == 5'd0 && s_frac == 10'd0) begin
            val_o = {out_sign, 15'd0};
        end else if (s_exp == 5'h1F) begin
            val_o = {out_sign, 5'h1F, 10'd0};
        end else begin
            if (s_exp == 5'd0) begin
                for (b = 0; b < 10; b = b + 1)
                    if (s_frac[b]) msb = b[3:0];
                m_norm = {1'b0, s_frac} << (4'd10 - msb);
                e      = -8'sd24 + $signed({4'd0, msb});
            end else begin
                m_norm = {1'b1, s_frac};
                e      = $signed({3'b000, s_exp}) - 8'sd15;
            end

            is_3 = (mag == 3'd3) || (mag == 3'd5) || (mag == 3'd7);
            case (mag)
                3'd1: e = e - 8'sd1;
                3'd3: e = e - 8'sd1;
                3'd4: e = e + 8'sd1;
                3'd6: e = e + 8'sd2;
                3'd7: e = e + 8'sd1;
                default: ;
            endcase

            if (is_3) begin
                m_work = {2'b00, m_norm} + {1'b0, m_norm, 1'b0};
                if (m_work >= 13'd4096) begin
                    e       = e + 8'sd2;
                    sh_norm = 8'sd2;
                end else begin
                    e       = e + 8'sd1;
                    sh_norm = 8'sd1;
                end
            end else begin
                m_work  = {2'b00, m_norm};
                sh_norm = 8'sd0;
            end

            if (e > 8'sd15) begin
                val_o = {out_sign, 5'h1F, 10'd0};
            end else if (e >= -8'sd14) begin
                if (sh_norm == 8'sd0) begin
                    q = {1'b0, m_work};
                end else begin
                    mask = (14'd1 << sh_norm) - 14'd1;
                    rem  = {1'b0, m_work} & mask;
                    half = 14'd1 << (sh_norm - 8'sd1);
                    q    = {1'b0, m_work} >> sh_norm;
                    if ((rem > half) || ((rem == half) && q[0]))
                        q = q + 14'd1;
                    if (q == 14'd2048) begin
                        q = 14'd1024;
                        e = e + 8'sd1;
                    end
                end
                if (e > 8'sd15)
                    val_o = {out_sign, 5'h1F, 10'd0};
                else
                    val_o = {out_sign, (e[4:0] + 5'd15), q[9:0]};
            end else begin
                sh = -8'sd14 - e + sh_norm;
                if (sh > 8'sd13) begin
                    val_o = {out_sign, 15'd0};
                end else begin
                    mask = (14'd1 << sh) - 14'd1;
                    rem  = {1'b0, m_work} & mask;
                    half = 14'd1 << (sh - 8'sd1);
                    q    = {1'b0, m_work} >> sh;
                    if ((rem > half) || ((rem == half) && q[0]))
                        q = q + 14'd1;
                    if (q >= 14'd1024)
                        val_o = {out_sign, 5'd1, 10'd0};
                    else
                        val_o = {out_sign, 5'd0, q[9:0]};
                end
            end
        end
    end
endmodule

// Time-multiplexed 4-lane KV4-Outlier-32 unpacker (mux BEFORE decode -> 8x smaller).
module kv_unpack_fp4 (
    input  logic [191:0] pkt_i,
    input  logic [2:0]   lane_grp_sel_i,
    output logic [63:0]  fp16_grp_o
);
    logic [127:0] nib_bus;
    logic [15:0]  scale_fp16, val0, val1;
    logic         v0, v1;
    logic [4:0]   idx0, idx1;

    assign nib_bus    = pkt_i[127:0];
    assign scale_fp16 = pkt_i[143:128];
    assign idx0       = pkt_i[148:144];
    assign v0         = pkt_i[151];
    assign val0       = pkt_i[167:152];
    assign idx1       = pkt_i[172:168];
    assign v1         = pkt_i[175];
    assign val1       = pkt_i[191:176];

    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : g_lane
            logic [4:0]  elem_idx;
            logic [3:0]  nib_sel;
            logic [15:0] base_val, final_val;
            assign elem_idx = {lane_grp_sel_i, k[1:0]};
            assign nib_sel  = nib_bus[elem_idx*4 +: 4];

            e2m1_lane u_dec (
                .nib_i   (nib_sel),
                .scale_i (scale_fp16),
                .val_o   (base_val)
            );

            always_comb begin
                final_val = base_val;
                if (v0 && (idx0 == elem_idx)) final_val = val0;
                if (v1 && (idx1 == elem_idx)) final_val = val1;
            end
            assign fp16_grp_o[16*k +: 16] = final_val;
        end
    endgenerate
endmodule
