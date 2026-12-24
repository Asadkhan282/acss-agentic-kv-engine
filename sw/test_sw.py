"""Phase 2 verification: Triton packer vs spec, sparse decode vs PyTorch, paged cache."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "spec"))
sys.path.insert(0, str(ROOT / "sw"))

from kv4_outlier32 import encode_group, decode_group
from triton_kv4_pack import kv4_pack_triton, kv4_unpack_triton
from triton_sparse_attn import sparse_tree_decode_fp16, reference_sparse_decode
from paged_kv_manager import run_agentic_trace_sim


def test_triton_packer_matches_spec() -> None:
    torch.manual_seed(2026)
    x = torch.randn(128, 32, device="cuda", dtype=torch.float16) * 0.25
    x[::2, 5] = 19.5
    x[::3, 27] = -22.25
    x[0] = 0.0

    packed = kv4_pack_triton(x, enable_outliers=True)
    recon_triton = kv4_unpack_triton(packed).cpu().numpy()

    x_np = x.cpu().numpy()
    exact_groups = 0
    for g in range(x_np.shape[0]):
        ref_dec = decode_group(encode_group(x_np[g]))
        if np.array_equal(recon_triton[g].view(np.uint16), ref_dec.view(np.uint16)):
            exact_groups += 1
        else:
            max_err = float(np.max(np.abs(recon_triton[g].astype(np.float32) - ref_dec.astype(np.float32))))
            assert max_err == 0.0, f"Group {g} mismatch: max_err={max_err}"
    print(f"PASS test_triton_packer_matches_spec ({exact_groups}/{x_np.shape[0]} groups bit-exact)")


def test_sparse_decode_matches_reference() -> None:
    torch.manual_seed(7)
    B, H, N_WIN, D = 2, 8, 4, 64
    N_CTX = N_WIN * 256
    q = torch.randn(B, H, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, N_CTX, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, N_CTX, D, device="cuda", dtype=torch.float16)
    tile_mask = torch.tensor([[0x0013, 0x0101, 0x0000, 0x8003],
                              [0x000F, 0x0000, 0x1010, 0x00C0]],
                             dtype=torch.int32, device="cuda")
    tok_mask = torch.randint(1, 0x10000, (B, N_WIN, 16), dtype=torch.int32, device="cuda")

    out_triton = sparse_tree_decode_fp16(q, k, v, tile_mask, tok_mask)
    out_ref = reference_sparse_decode(q, k, v, tile_mask, tok_mask)
    max_err = (out_triton.float() - out_ref.float()).abs().max().item()
    assert max_err < 5e-3, f"Sparse decode error too high: {max_err}"
    print(f"PASS test_sparse_decode_matches_reference (max_abs_err={max_err:.6f})")


def test_paged_prefix_cache() -> None:
    res = run_agentic_trace_sim(n_sessions=8, n_turns=6, hot_capacity_pages=64)
    assert res["prefix_hit_rate"] > 0.70
    assert res["hot_evictions_to_cold"] > 0
    print(
        f"PASS test_paged_prefix_cache "
        f"(hit_rate={res['prefix_hit_rate']:.3f}, "
        f"evictions={res['hot_evictions_to_cold']}, "
        f"promotions={res['cold_promotions']})"
    )


if __name__ == "__main__":
    test_triton_packer_matches_spec()
    test_sparse_decode_matches_reference()
    test_paged_prefix_cache()
