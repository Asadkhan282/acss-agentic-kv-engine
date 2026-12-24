"""Measured CUDA-event microbenchmark & warps/stages sweep on Colab/Kaggle T4 (sm_75)."""

from __future__ import annotations

import json
from pathlib import Path
import torch
from triton_sparse_attn import sparse_tree_decode_fp16


def bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def make_mask(B: int, N_WIN: int, active_bits_hex: int, device: str):
    tile_mask = torch.full((B, N_WIN), active_bits_hex, dtype=torch.int32, device=device)
    tok_mask = torch.full((B, N_WIN, 16), 0xFFFF, dtype=torch.int32, device=device)
    return tile_mask, tok_mask


def main() -> None:
    B, H, N_WIN, D = 1, 32, 16, 64  # N_CTX = 4096
    N_CTX = N_WIN * 256
    q = torch.randn(B, H, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, N_CTX, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, N_CTX, D, device="cuda", dtype=torch.float16)

    patterns = [
        ("100%_dense", 0xFFFF),
        ("50%_active", 0x5555),
        ("25%_active", 0x1111),
        ("12.5%_active", 0x0101),
    ]
    results = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_cap": list(torch.cuda.get_device_capability(0)),
        "shape": {"B": B, "H": H, "N_CTX": N_CTX, "D": D},
        "sweeps": [],
    }

    dense_best_ms = None
    for label, mask_hex in patterns:
        tmask, tokmask = make_mask(B, N_WIN, mask_hex, "cuda")
        active_frac = bin(mask_hex).count("1") / 16.0
        best = {"ms": 1e9, "num_warps": 0, "num_stages": 0}
        for nw in (2, 4, 8):
            for ns in (1, 2):
                ms = bench_ms(
                    lambda: sparse_tree_decode_fp16(q, k, v, tmask, tokmask, num_warps=nw, num_stages=ns)
                )
                if ms < best["ms"]:
                    best = {"ms": ms, "num_warps": nw, "num_stages": ns}
        if label == "100%_dense":
            dense_best_ms = best["ms"]
        actual_bytes = (2 * B * H * N_CTX * D * 2) * active_frac
        results["sweeps"].append({
            "pattern": label,
            "active_fraction": active_frac,
            "best_ms": round(best["ms"], 4),
            "num_warps": best["num_warps"],
            "num_stages": best["num_stages"],
            "speedup_vs_dense": round(dense_best_ms / best["ms"], 3) if dense_best_ms else 1.0,
            "effective_bw_gbps": round((actual_bytes / 1e9) / (best["ms"] / 1e3), 2),
        })

    out_path = Path(__file__).resolve().parent.parent / "results" / "phase2_sm75_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
