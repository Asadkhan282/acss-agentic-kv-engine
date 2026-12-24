# acss-agentic-kv-engine

**[Technical Paper (PDF)](docs/acss_agentic_kv_engine_paper.pdf)** · **[Release v1.0.0 (`kv_top.gds`)](https://github.com/Asadkhan282/acss-agentic-kv-engine/releases/tag/v1.0.0)**

![kv_top SKY130A GDSII layout](docs/kv_top_sky130.png)

Full-stack open-source engineering repo addressing three bottlenecks in **agentic AI inference & long-context scaling**:

1. **Capacity + Bandwidth Wall** — Paged KV-cache manager with prefix sharing and HBM-hot / CPU-cold LRU tiering.
2. **Irregular Compute** — Fused OpenAI Triton sparse/tree-attention decode kernel skipping masked blocks at runtime, paired with a synthesizable SystemVerilog irregular-mask scheduler.
3. **Sub-4-Bit Accuracy Tails** — Bit-exact `KV4-Outlier-32` quantization format verified across Python spec, GPU Triton kernels, a real 1.5B LLM (`Qwen/Qwen2.5-1.5B-Instruct`), Cocotb+Verilator RTL simulation, and SKY130 GDSII via OpenLane 2.

All benchmarks below are **measured** on free/open-source tooling (Kaggle Tesla T4 `sm_75`, Verilator 5.020 + Cocotb 1.9.2, Yosys 0.46, OpenLane 2 + SKY130A).

## `KV4-Outlier-32` Hardware Packet (192-bit / 24 B, little-endian)

Each group of 32 FP16 elements encodes to:

| Bit Range | Bytes | Field | Description |
|---|---|---|---|
| `[127:0]` | `0..15` | `4 × uint32` | 32 × 4-bit FP4 E2M1 nibbles (element `i` at `[4i+3:4i]`) |
| `[143:128]` | `16..17` | `scale_fp16` | Abs-max scale over non-outliers only, rounded to FP16 before quantizing |
| `[151:144]` | `18` | `meta0` | `{valid0[7], 2'b00, idx0[4:0]}` |
| `[167:152]` | `19..20` | `val0_fp16` | Sparse outlier 0 (exact FP16) |
| `[175:168]` | `21` | `meta1` | `{valid1[7], 2'b00, idx1[4:0]}` |
| `[191:176]` | `22..23` | `val1_fp16` | Sparse outlier 1 (exact FP16) |

- **Fixed HW compression**: `24 B / group` (**2.667×** vs FP16 `64 B / group`).
- **SW sparse compression**: `18 B` base + `3 B / outlier` + `2-bit` header (`18.25 / 21.25 / 24.25 B / group`).
- **Multiplier-free E2M1 × FP16 decode**: Shift-add single-RNE hardware math exhaustively verified across `31,744 scales × 8 magnitudes = 253,952` pairs (**0 mismatches**).

## Verified Results Summary

### Phase 1 — Golden Spec (`spec/`)
- Unit tests: **6/6 passed** (`kv4_outlier32.py`, `tree_mask.py`, `gen_golden_vectors.py`, `test_spec.py`).
- Synthetic dual-outlier stress (`64 × 32`, `N(0, 0.25)` + `+20.0` / `-18.0`): `naive_fp4` MSE **`0.181703`** vs `kv4_outlier32` MSE **`0.000576`** (~**315×** lower MSE).
- Golden vectors: 32 KV4 packets (outlier histogram `0: 19, 1: 9, 2: 4`), 32 tree masks (`mean_active_tiles_per_window = 6.6875`).

### Phase 2 — Triton Kernels & Paged KV Manager (`sw/`, Kaggle Tesla T4 `sm_75`)
- Unit tests: **3/3 passed** — Triton packer bit-exact (`128/128` groups), sparse decode exact (`max_abs_err = 0.000000`).
- Paged prefix-cache trace (`8 sessions × 6 turns`, `hot_cap = 64`): `29,184` logical tokens, `25,728` hits (**`88.16%`** prefix hit rate), `1,140` hot hits, `468` cold promotions, `620` evictions to cold, `0` cold drops.
- Sparse Triton decode sweep (`B=1, H=32, N_CTX=4096, D=64`):

| Density | Mask | Latency | Speedup | Bandwidth |
|---|---|---|---|---|
| `100%` dense | `0xFFFF` | `0.8055 ms` | `1.00×` | `41.66 GB/s` |
| `50%` active | `0x5555` | `0.3063 ms` | `2.63×` | `54.77 GB/s` |
| `25%` active | `0x1111` | `0.1335 ms` | `6.03×` | `62.84 GB/s` |
| `12.5%` active | `0x0101` | `0.0651 ms` | **`12.37×`** | `64.42 GB/s` |

### Phase 3 — Real LLM Evaluation (`eval/`, `Qwen/Qwen2.5-1.5B-Instruct`, Tesla T4)
Initial per-token K/V quantization collapsed PPL (`1064.41`). Isolating K-only vs V-only proved `V` degraded PPL by only `+0.006` while `K` carried the outliers along the channel axis. Switching to **per-channel `K` (along `Seq`) + per-token `V` (along `HeadDim`)** with zero RTL change dropped PPL **489×**:

| Configuration | Layout | PPL | HW Comp | SW Comp |
|---|---|---|---|---|
| `fp16` baseline | — | **`2.1527`** | `1.000×` | `1.000×` |
| `naive_fp4` | K-tok / V-tok | `1067.6162` | `3.556×` | `3.556×` |
| `kv4_outlier32` | K-tok / V-tok | `1064.4139` | `2.667×` | `3.488×` |
| `naive_fp4_Kch_Vtok` | K-ch / V-tok | `2.2083` | `3.556×` | `3.556×` |
| `kv4_out32_Kch_Vtok_r4.0` | K-ch / V-tok | `2.2633` | `2.667×` | `3.501×` |
| `kv4_out32_Kch_Vtok_r4.0_mean0` | K-ch / V-tok + mean0 | **`2.1753`** (`+0.0226`) | `2.667×` | `3.501×` |


**Streaming prefill-only evaluation (`K-ch / V-tok + mean0`, tail `<32` kept FP16):** even after fixing the K-channel axis, `naive_fp4` still collapses long-context retrieval (`NIAH 0/6`), while `KV4-Outlier-32` matches FP16 identically on both `NIAH` (`5/6`) and `ToolJSON` (`0.600`):

| Configuration | PPL | NIAH | ToolJSON | Latency | out/grp | HW Comp | SW Comp |
|---|---|---|---|---|---|---|---|
| `fp16_baseline` | `2.3599` | **`5/6`** | **`0.600`** | `51.5 ms/tok` | `0.0000` | `1.000×` | `1.000×` |
| `naive_fp4_Kch_Vtok` | `2.6037` | `0/6` | `0.600` | `53.2 ms/tok` | `0.0000` | `3.556×` | `3.556×` |
| `kv4_out32_Kch_Vtok_r4.0_mean0` | **`2.3897`** (`+0.0298`) | **`5/6`** | **`0.600`** | `54.3 ms/tok` | `0.6185` | `2.667×` | `3.183×` |

### Phase 4 — RTL Verification & SKY130A GDSII (`hw/`)
- **Cocotb 1.9.2 + Verilator 5.020** (final 4-lane tapeout RTL & 32-lane baseline): `32/32` KV4 packets bit-exact, `32/32` sparse masks exact (`214` vs `512` cycles, **`2.393×`** avg cycle speedup, `0.13 s` real time).
- **Architecture Refactor (32-lane → 4-lane time-multiplexed `e2m1_lane`)**: mux before decode cut stdcell count **3.09×** and stdcell area **3.65×**, bringing full 78-stage OpenLane 2 runtime down to **`0:06:20`**.

| Metric | `kv_run3` (32-lane synth only) | `kv_run5_signoff` (4-lane GDSII) |
|---|---|---|
| Stdcell count | `12,186` | **`3,949`** |
| Stdcell area | `115,309.34 µm²` | **`31,591.5 µm²`** |
| Die / Core area | — | `81,244.7` / `71,608.7 µm²` |
| Utilization | — | `44.12%` |
| Routed wirelength | — | `98,364 µm` |
| `nom_tt_025C_1v80` setup WNS | — | **`+10.103 ns`** (Fmax ≈ **101.0 MHz**) |
| `max_ss_100C_1v60` setup WNS | — | `-0.059 ns` (`1` vio, Fmax ≈ `49.85 MHz`) |
| `min_ff_n40C_1v95` hold WNS | — | **`+0.117 ns`** (`0` violations all 9 corners) |
| Max slew / Max cap (`ss_100C_1v60` only) | — | `9` / `1` (`0` in other 7 corners) |
| Total power (`nom_tt`, 50 MHz) | — | **`7.256 mW`** |
| Antenna / Magic DRC / Netgen LVS | — | **`0` / `0` / Clean** (KLayout DRC skipped) |


### v2 — Real Packed Triton KV4 VRAM Benchmark (`Qwen2.5-1.5B`, Tesla T4×2)
Actual packed 24 B/group GPU storage (`16B` nibbles + `2B` FP16 scale + `6B` outlier slots) unpacked via `@triton.jit`:
- **4K context KV VRAM (28L, `Hkv=2`, `D=128`):** `117.44 MB` FP16 → **`44.04 MB`** (`2.667×`, no mean) / **`45.88 MB`** (`2.560×`, +K mean).
- **Steady-state Triton unpack (28L, `N_CTX=4096`):** **`8.45 ms`** (`0.30 ms/layer`, `0.4401` out/grp).
- **End-to-end NIAH:** `fp16_baseline` `5/6` (`61.4 ms/tok`, `21.45 MB`) vs `triton_packed_kv4_out32` **`5/6`** (`74.6 ms/tok`, **`8.48 MB`**, **`2.529×`** real reduction).


### v3.1 — Fused Flash-Decoding (Split-K) `KV4-Outlier-32` Sparse Kernel (Tesla T4 `sm_75`)
Unpacks packed 24 B/group KV4 directly in registers across `H_Q × SPLIT_K = 12 × 32 = 384` blocks (`max_abs_err = 0.000061` vs exact KV4 reference; never materializes FP16 KV in HBM):

| `N_CTX` | `FP16` dense | `KV4` 100% dense | `KV4` 50% active | `KV4` 25% active | `KV4` 12.5% active |
|---|---|---|---|---|---|
| `4096` | `1.016 ms` | **`0.478 ms` (`2.12×`)** | **`0.247 ms` (`4.11×`)** | **`0.238 ms` (`4.27×`)** | **`0.191 ms` (`5.33×`)** |
| `8192` | `2.086 ms` | **`0.936 ms` (`2.23×`)** | **`0.477 ms` (`4.37×`)** | **`0.249 ms` (`8.38×`)** | **`0.235 ms` (`8.86×`)** |
| `16384` | `3.340 ms` | **`1.075 ms` (`3.11×`)** | **`0.519 ms` (`6.43×`)** | **`0.262 ms` (`12.73×`)** | **`0.132 ms` (`25.37×`)** |

## Repository Structure

```text
spec/        # KV4-Outlier-32 reference codec, tree mask scheduler, RTL .hex vectors
sw/          # Fused Triton packer & sparse decode kernel, sm_75 autotuner, paged KV manager
eval/        # Qwen2.5-1.5B-Instruct DynamicCache quantization & PPL/NIAH/ToolJSON harness
hw/rtl/      # Synthesizable SystemVerilog (kv_unpack_fp4, sparse_mask_sched, kv_page_lru, kv_top)
hw/dv/       # Cocotb 1.9.2 + Verilator 5.020 testbench
hw/openlane/ # OpenLane 2 SKY130A config.json, constraints.sdc, final GDSII runs
results/     # Verified metrics summary (summary.json)
```

### v4 — Qwen2.5-7B-Instruct Streaming Eval (Kaggle T4x2)
| Config | PPL | NIAH | ToolJSON | ms/tok | out/grp | HW | SW |
|---|---|---|---|---|---|---|---|
| fp16_baseline_7b | 2.3160 | 5/6 | 1.000 | 64.9 | 0.0000 | 1.000x | 1.000x |
| naive_fp4_Kch_Vtok_7b | 2.5084 | 0/6 | 1.000 | 66.0 | 0.0000 | 3.556x | 3.556x |
| kv4_out32_Kch_Vtok_r4.0_mean0_7b | 2.3810 | 6/6 | 1.000 | 66.2 | 0.5704 | 2.667x | 3.206x |

### Phase 4 Update — `kv_run10_9of9_clean` (Full 9/9 Corner Timing Closure)
Fixing `constraints.sdc` to reference `$::env(CLOCK_PERIOD)` with `CLOCK_PERIOD=21.0 ns` (`47.6 MHz` worst-case SS, zero RTL changes) closes timing cleanly across every corner: **0 setup violations (9/9 corners)**, **0 hold violations (9/9 corners)**, `31,580.3 µm²` stdcell area, **0 Antenna**, **0 Magic DRC**, and **Netgen LVS clean**.

### v4 — Pinned-Memory PCIe H2D/D2H Offload (Qwen2.5-7B-Instruct Geometry, Tesla T4)
| Pages (16 tok/pg) | H2D (FP16 -> KV4) | Speedup | D2H (FP16 -> KV4) | Speedup |
|---|---|---|---|---|
| 1 | 0.078 -> 0.031 ms | 2.53x | 0.071 -> 0.028 ms | 2.56x |
| 8 | 0.599 -> 0.227 ms | 2.65x | 0.561 -> 0.211 ms | 2.65x |
| 32 | 2.386 -> 0.897 ms | 2.66x | 2.234 -> 0.839 ms | 2.66x |
| 64 | 4.758 -> 1.781 ms | 2.67x | 4.465 -> 1.675 ms | 2.67x |
