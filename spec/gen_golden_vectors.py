from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from kv4_outlier32 import GROUP_SIZE, encode_group, decode_group
from tree_mask import NUM_BLOCKS, TreeMaskWindow, make_speculative_tree_window, make_sink_sliding_window

def _fp16_vec_to_hex_512b(vec: np.ndarray) -> str:
    return vec.view(np.uint16).astype("<u2").tobytes()[::-1].hex()

def _order_to_hex_64b(active_tiles: list[int]) -> str:
    val = 0
    for slot, tid in enumerate(active_tiles[:NUM_BLOCKS]):
        val |= (tid & 0xF) << (4 * slot)
    return f"{val:016x}"

def build_kv4_cases(seed: int = 20261224):
    rng = np.random.default_rng(seed)
    cases = [
        np.zeros(GROUP_SIZE, dtype=np.float16),
        np.full(GROUP_SIZE, -0.0, dtype=np.float16),
        np.linspace(-1.5, 1.5, GROUP_SIZE, dtype=np.float16),
    ]
    c3 = rng.normal(0.0, 0.25, size=GROUP_SIZE).astype(np.float16); c3[0] = np.float16(18.5); cases.append(c3)
    c4 = rng.normal(0.0, 0.25, size=GROUP_SIZE).astype(np.float16); c4[31] = np.float16(-24.25); cases.append(c4)
    c5 = rng.normal(0.0, 0.20, size=GROUP_SIZE).astype(np.float16); c5[7] = np.float16(14.75); c5[22] = np.float16(-19.5); cases.append(c5)
    cases.append(np.array([
        0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 6.0,
        -0.0, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -1.75, -2.0, -2.5, -3.0, -3.5, -4.0, -5.0, -6.0, -6.0,
    ], dtype=np.float16))
    for i in range(25):
        base = rng.normal(0.0, 0.4 + 0.05 * (i % 5), size=GROUP_SIZE).astype(np.float16)
        if i % 3 == 0:
            base[int(rng.integers(0, GROUP_SIZE))] = np.float16(rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 30.0))
        if i % 5 == 0:
            idxs = rng.choice(GROUP_SIZE, size=2, replace=False)
            base[idxs[0]] = np.float16(rng.uniform(8.0, 25.0))
            base[idxs[1]] = np.float16(-rng.uniform(8.0, 25.0))
        cases.append(base)
    return cases

def build_tree_mask_cases(seed: int = 20261224):
    rng = np.random.default_rng(seed)
    masks = [0x0000, 0xFFFF, 0x0001, 0x8000, 0x5555, 0xAAAA, make_speculative_tree_window().tile_mask, make_sink_sliding_window().tile_mask]
    masks.extend(int(rng.integers(0, 0x10000)) for _ in range(24))
    return masks

out_dir = Path(__file__).resolve().parent / "golden_vectors"
out_dir.mkdir(parents=True, exist_ok=True)
pkts, exps, hist = [], [], {0: 0, 1: 0, 2: 0}
for v in build_kv4_cases():
    p = encode_group(v)
    pkts.append(p.to_hw_hex_192b())
    exps.append(_fp16_vec_to_hex_512b(decode_group(p)))
    hist[p.num_outliers] += 1
masks, cnts, ords, tot = [], [], [], 0
for m in build_tree_mask_cases():
    act = TreeMaskWindow(tile_mask=m, tok_masks=np.zeros(NUM_BLOCKS, dtype=np.uint16)).active_tiles
    masks.append(f"{m:04x}"); cnts.append(f"{len(act):02x}"); ords.append(_order_to_hex_64b(act)); tot += len(act)
files = {
    "kv4_packets.hex": "\n".join(pkts) + "\n",
    "kv4_expected_fp16.hex": "\n".join(exps) + "\n",
    "tree_masks.hex": "\n".join(masks) + "\n",
    "tree_sched_counts.hex": "\n".join(cnts) + "\n",
    "tree_sched_order.hex": "\n".join(ords) + "\n",
}
sha = {}
for k, c in files.items():
    (out_dir / k).write_text(c, encoding="utf-8")
    sha[k] = hashlib.sha256(c.encode("utf-8")).hexdigest()
print(json.dumps({"num_kv4": len(pkts), "hist": hist, "mean_active_tiles": tot/len(masks), "sha256": sha}, indent=2))