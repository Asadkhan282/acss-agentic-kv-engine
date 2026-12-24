"""Fused Triton sparse/tree-attention decode kernel (skips masked tiles at runtime)."""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl

BLOCK_N = 16
NUM_BLOCKS_PER_WIN = 16


@triton.jit
def _sparse_decode_fp16_2d(
    q_ptr, k_ptr, v_ptr,
    tile_mask_ptr, tok_mask_ptr, o_ptr,
    sm_scale,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_tmb, stride_tokb, stride_tokw,
    stride_ob, stride_oh,
    n_win,
    HEAD_DIM: tl.constexpr,
    BLOCK_N_C: tl.constexpr,
    NUM_TILES_C: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    d_offs = tl.arange(0, HEAD_DIM)
    t_offs = tl.arange(0, BLOCK_N_C)

    q = tl.load(q_ptr + b * stride_qb + h * stride_qh + d_offs).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    k_bh = k_ptr + b * stride_kb + h * stride_kh
    v_bh = v_ptr + b * stride_vb + h * stride_vh

    for w in range(n_win):
        tmask = tl.load(tile_mask_ptr + b * stride_tmb + w)
        if tmask != 0:
            for tile in range(NUM_TILES_C):
                if ((tmask >> tile) & 1) != 0:
                    tok_bits = tl.load(
                        tok_mask_ptr + b * stride_tokb + w * stride_tokw + tile
                    )
                    valid = ((tok_bits >> t_offs) & 1) != 0
                    n_idx = w * (NUM_TILES_C * BLOCK_N_C) + tile * BLOCK_N_C + t_offs

                    k_tile = tl.load(
                        k_bh + n_idx[:, None] * stride_kn + d_offs[None, :],
                        mask=valid[:, None],
                        other=0.0,
                    ).to(tl.float32)

                    qk = tl.sum(k_tile * q[None, :], axis=1) * sm_scale
                    qk = tl.where(valid, qk, -float("inf"))

                    m_ij = tl.max(qk, axis=0)
                    m_new = tl.maximum(m_i, m_ij)
                    alpha = tl.exp(m_i - m_new)
                    p = tl.where(valid, tl.exp(qk - m_new), 0.0)

                    v_tile = tl.load(
                        v_bh + n_idx[:, None] * stride_vn + d_offs[None, :],
                        mask=valid[:, None],
                        other=0.0,
                    ).to(tl.float32)

                    acc = acc * alpha + tl.sum(v_tile * p[:, None], axis=0)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    m_i = m_new

    out = tl.where(l_i > 0.0, acc / l_i, 0.0).to(tl.float16)
    tl.store(o_ptr + b * stride_ob + h * stride_oh + d_offs, out)


def sparse_tree_decode_fp16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tile_mask: torch.Tensor,
    tok_mask: torch.Tensor,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    B, H, D = q.shape
    N_WIN = tile_mask.shape[1]
    assert k.shape[2] == N_WIN * NUM_BLOCKS_PER_WIN * BLOCK_N
    assert D in (32, 64, 128)
    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)
    _sparse_decode_fp16_2d[(B, H)](
        q, k, v, tile_mask, tok_mask, out,
        sm_scale,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        tile_mask.stride(0), tok_mask.stride(0), tok_mask.stride(1),
        out.stride(0), out.stride(1),
        N_WIN,
        HEAD_DIM=D, BLOCK_N_C=BLOCK_N, NUM_TILES_C=NUM_BLOCKS_PER_WIN,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def reference_sparse_decode(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    tile_mask: torch.Tensor, tok_mask: torch.Tensor,
) -> torch.Tensor:
    B, H, D = q.shape
    N_WIN = tile_mask.shape[1]
    N_CTX = k.shape[2]
    dense_valid = torch.zeros((B, N_CTX), dtype=torch.bool, device=q.device)
    tm_cpu = tile_mask.cpu().tolist()
    tk_cpu = tok_mask.cpu().tolist()
    for b in range(B):
        for w in range(N_WIN):
            wm = tm_cpu[b][w]
            for tile in range(NUM_BLOCKS_PER_WIN):
                if (wm >> tile) & 1:
                    bits = tk_cpu[b][w][tile]
                    base = (w * NUM_BLOCKS_PER_WIN + tile) * BLOCK_N
                    for t in range(BLOCK_N):
                        if (bits >> t) & 1:
                            dense_valid[b, base + t] = True
    scores = torch.einsum("bhd,bhnd->bhn", q.float(), k.float()) / math.sqrt(D)
    scores = scores.masked_fill(~dense_valid[:, None, :], float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.einsum("bhn,bhnd->bhd", probs, v.float()).to(torch.float16)
