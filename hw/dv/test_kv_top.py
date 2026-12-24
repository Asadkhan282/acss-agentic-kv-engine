from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

GOLDEN_DIR = Path(__file__).resolve().parent.parent.parent / "spec" / "golden_vectors"

@cocotb.test()
async def test_kv_top_golden_vectors(dut):
    cocotb.start_soon(Clock(dut.clk_i, 20, units="ns").start())
    dut.rst_ni.value = 0
    dut.pkt_wr_en_i.value = 0
    dut.sched_start_i.value = 0
    dut.lru_access_en_i.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)

    pkts = [int(l, 16) for l in (GOLDEN_DIR / "kv4_packets.hex").read_text().splitlines() if l.strip()]
    exps = [int(l, 16) for l in (GOLDEN_DIR / "kv4_expected_fp16.hex").read_text().splitlines() if l.strip()]
    assert len(pkts) == 32

    for idx, (pkt_val, exp_val) in enumerate(zip(pkts, exps)):
        for w in range(6):
            dut.pkt_wr_en_i.value = 1
            dut.pkt_wr_word_i.value = w
            dut.pkt_wr_data_i.value = (pkt_val >> (32 * w)) & 0xFFFFFFFF
            await RisingEdge(dut.clk_i)
        dut.pkt_wr_en_i.value = 0

        got_vec = 0
        for g in range(8):
            dut.lane_grp_sel_i.value = g
            await RisingEdge(dut.clk_i)
            await RisingEdge(dut.clk_i)
            got_vec |= (int(dut.fp16_grp_o.value) & ((1 << 64) - 1)) << (64 * g)
        assert got_vec == exp_val, f"KV4 mismatch @ vec {idx}: got={got_vec:0128x} exp={exp_val:0128x}"
    dut._log.info("PASS: 32/32 KV4-Outlier-32 packets bit-exact vs spec/golden_vectors")

    masks  = [int(l, 16) for l in (GOLDEN_DIR / "tree_masks.hex").read_text().splitlines() if l.strip()]
    counts = [int(l, 16) for l in (GOLDEN_DIR / "tree_sched_counts.hex").read_text().splitlines() if l.strip()]
    orders = [int(l, 16) for l in (GOLDEN_DIR / "tree_sched_order.hex").read_text().splitlines() if l.strip()]

    total_sparse = 0
    for idx, (m, c_exp, ord_exp) in enumerate(zip(masks, counts, orders)):
        dut.tile_mask_i.value = m
        dut.sched_start_i.value = 1
        await RisingEdge(dut.clk_i)
        dut.sched_start_i.value = 0

        emitted = []
        for _ in range(20):
            await RisingEdge(dut.clk_i)
            if int(dut.sched_valid_o.value):
                emitted.append(int(dut.sched_tile_id_o.value))
            if int(dut.sched_done_o.value):
                break
        assert len(emitted) == c_exp, f"Mask {idx} count got {len(emitted)} exp {c_exp}"
        exp_list = [(ord_exp >> (4 * s)) & 0xF for s in range(c_exp)]
        assert emitted == exp_list, f"Mask {idx} order got {emitted} exp {exp_list}"
        total_sparse += len(emitted)

    dense_total = 32 * 16
    dut._log.info(
        f"PASS: 32/32 sparse masks exact | cycles={total_sparse} vs dense={dense_total} "
        f"({dense_total/total_sparse:.3f}x avg cycle speedup)"
    )