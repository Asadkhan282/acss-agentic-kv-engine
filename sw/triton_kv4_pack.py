"""Fused OpenAI Triton KV4-Outlier-32 packer and unpacker for Turing sm_75."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GROUP_SIZE = 32
FP4_MAX_MAG = tl.constexpr(6.0)


@triton.jit
def _e2m1_quant_rne(x: tl.tensor) -> tl.tensor:
    a = tl.abs(x)
    mag = tl.zeros(x.shape, dtype=tl.int32)
    mag = tl.where((a > 0.25) & (a < 0.75), 1, mag)
    mag = tl.where((a >= 0.75) & (a <= 1.25), 2, mag)
    mag = tl.where((a > 1.25) & (a < 1.75), 3, mag)
    mag = tl.where((a >= 1.75) & (a <= 2.5), 4, mag)
    mag = tl.where((a > 2.5) & (a < 3.5), 5, mag)
    mag = tl.where((a >= 3.5) & (a <= 5.0), 6, mag)
    mag = tl.where(a > 5.0, 7, mag)
    sign = tl.where((x < 0.0) & (mag != 0), 8, 0)
    return sign | mag


@triton.jit
def _e2m1_dequant(nib: tl.tensor) -> tl.tensor:
    mag = nib & 0x7
    sign = (nib >> 3) & 0x1
    val = tl.zeros(nib.shape, dtype=tl.float32)
    val = tl.where(mag == 1, 0.5, val)
    val = tl.where(mag == 2, 1.0, val)
    val = tl.where(mag == 3, 1.5, val)
    val = tl.where(mag == 4, 2.0, val)
    val = tl.where(mag == 5, 3.0, val)
    val = tl.where(mag == 6, 4.0, val)
    val = tl.where(mag == 7, 6.0, val)
    return tl.where(sign == 1, -val, val)


@triton.jit
def _kv4_pack_kernel(
    x_ptr, words_ptr, scale_ptr, meta_ptr, oval_ptr,
    n_groups: tl.constexpr,
    outlier_ratio: tl.constexpr,
    outlier_min_abs: tl.constexpr,
    enable_outliers: tl.constexpr,
):
    gid = tl.program_id(0)
    if gid >= n_groups:
        return

    offs = tl.arange(0, 32)
    x_f32 = tl.load(x_ptr + gid * 32 + offs).to(tl.float32)
    mags = tl.abs(x_f32)

    if enable_outliers:
        i0 = tl.argmax(mags, axis=0)
        m0 = tl.sum(tl.where(offs == i0, mags, 0.0), axis=0)

        mags_no0 = tl.where(offs == i0, -1.0, mags)
        i1 = tl.argmax(mags_no0, axis=0)
        m1 = tl.sum(tl.where(offs == i1, mags, 0.0), axis=0)

        mags_no01 = tl.where((offs == i0) | (offs == i1), -1.0, mags)
        m2 = tl.max(mags_no01, axis=0)

        ref = tl.maximum(m2, outlier_min_abs)
        thresh = outlier_ratio * ref

        v0 = (m0 > thresh) & (m0 > outlier_min_abs)
        v1 = v0 & (m1 > thresh) & (m1 > outlier_min_abs)

        abs_max = tl.where(v1, m2, tl.where(v0, m1, m0))
        val0 = tl.sum(tl.where(offs == i0, x_f32, 0.0), axis=0).to(tl.float16)
        val1 = tl.sum(tl.where(offs == i1, x_f32, 0.0), axis=0).to(tl.float16)
    else:
        i0 = 0
        i1 = 0
        v0 = False
        v1 = False
        val0 = tl.zeros((), dtype=tl.float16)
        val1 = tl.zeros((), dtype=tl.float16)
        abs_max = tl.max(mags, axis=0)

    scale_fp16 = (abs_max / FP4_MAX_MAG).to(tl.float16)
    scale_f32 = scale_fp16.to(tl.float32)
    safe_scale = tl.where(scale_f32 == 0.0, 1.0, scale_f32)
    nib = tl.where(scale_f32 == 0.0, 0, _e2m1_quant_rne(x_f32 / safe_scale))

    if enable_outliers:
        nib = tl.where(v0 & (offs == i0), 0, nib)
        nib = tl.where(v1 & (offs == i1), 0, nib)

    word_id = offs // 8
    shift = (offs % 8) * 4
    shifted = (nib & 0xF) << shift
    tl.store(words_ptr + gid * 4 + 0, tl.sum(tl.where(word_id == 0, shifted, 0), axis=0))
    tl.store(words_ptr + gid * 4 + 1, tl.sum(tl.where(word_id == 1, shifted, 0), axis=0))
    tl.store(words_ptr + gid * 4 + 2, tl.sum(tl.where(word_id == 2, shifted, 0), axis=0))
    tl.store(words_ptr + gid * 4 + 3, tl.sum(tl.where(word_id == 3, shifted, 0), axis=0))
    tl.store(scale_ptr + gid, scale_fp16)

    tl.store(meta_ptr + gid * 2 + 0, tl.where(v0, 0x80 | (i0 & 0x1F), 0).to(tl.uint8))
    tl.store(meta_ptr + gid * 2 + 1, tl.where(v1, 0x80 | (i1 & 0x1F), 0).to(tl.uint8))
    tl.store(oval_ptr + gid * 2 + 0, tl.where(v0, val0, tl.zeros((), dtype=tl.float16)))
    tl.store(oval_ptr + gid * 2 + 1, tl.where(v1, val1, tl.zeros((), dtype=tl.float16)))


@triton.jit
def _kv4_unpack_kernel(
    words_ptr, scale_ptr, meta_ptr, oval_ptr, out_ptr,
    n_groups: tl.constexpr,
):
    gid = tl.program_id(0)
    if gid >= n_groups:
        return

    offs = tl.arange(0, 32)
    word_id = offs // 8
    shift = (offs % 8) * 4

    w0 = tl.load(words_ptr + gid * 4 + 0)
    w1 = tl.load(words_ptr + gid * 4 + 1)
    w2 = tl.load(words_ptr + gid * 4 + 2)
    w3 = tl.load(words_ptr + gid * 4 + 3)

    word = tl.where(word_id == 0, w0, tl.where(word_id == 1, w1, tl.where(word_id == 2, w2, w3)))
    nib = (word >> shift) & 0xF

    scale_f32 = tl.load(scale_ptr + gid).to(tl.float32)
    vals = tl.where(scale_f32 == 0.0, 0.0, _e2m1_dequant(nib) * scale_f32).to(tl.float16)

    meta0 = tl.load(meta_ptr + gid * 2 + 0).to(tl.int32)
    meta1 = tl.load(meta_ptr + gid * 2 + 1).to(tl.int32)
    v0 = (meta0 & 0x80) != 0
    v1 = (meta1 & 0x80) != 0
    i0 = meta0 & 0x1F
    i1 = meta1 & 0x1F
    ov0 = tl.load(oval_ptr + gid * 2 + 0)
    ov1 = tl.load(oval_ptr + gid * 2 + 1)

    vals = tl.where(v0 & (offs == i0), ov0, vals)
    vals = tl.where(v1 & (offs == i1), ov1, vals)
    tl.store(out_ptr + gid * 32 + offs, vals)


def kv4_pack_triton(
    x_fp16: torch.Tensor,
    outlier_ratio: float = 4.0,
    outlier_min_abs: float = 1e-4,
    enable_outliers: bool = True,
) -> dict[str, torch.Tensor]:
    assert x_fp16.is_cuda and x_fp16.dtype == torch.float16
    assert x_fp16.numel() % GROUP_SIZE == 0
    shape = tuple(x_fp16.shape)
    n_groups = x_fp16.numel() // GROUP_SIZE

    words = torch.empty((n_groups, 4), dtype=torch.int32, device=x_fp16.device)
    scale = torch.empty((n_groups,), dtype=torch.float16, device=x_fp16.device)
    meta = torch.empty((n_groups, 2), dtype=torch.uint8, device=x_fp16.device)
    oval = torch.empty((n_groups, 2), dtype=torch.float16, device=x_fp16.device)

    _kv4_pack_kernel[(n_groups,)](
        x_fp16.contiguous().view(-1), words, scale, meta, oval,
        n_groups=n_groups,
        outlier_ratio=outlier_ratio,
        outlier_min_abs=outlier_min_abs,
        enable_outliers=enable_outliers,
        num_warps=1,
    )
    return {"words": words, "scale": scale, "meta": meta, "oval": oval,
            "shape": torch.tensor(shape, dtype=torch.int64)}


def kv4_unpack_triton(packed: dict[str, torch.Tensor]) -> torch.Tensor:
    n_groups = packed["scale"].numel()
    shape = tuple(int(v) for v in packed["shape"].tolist())
    out = torch.empty((n_groups, GROUP_SIZE), dtype=torch.float16, device=packed["scale"].device)
    _kv4_unpack_kernel[(n_groups,)](
        packed["words"], packed["scale"], packed["meta"], packed["oval"], out,
        n_groups=n_groups, num_warps=1,
    )
    return out.view(shape)
