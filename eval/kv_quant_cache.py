"""Bit-exact Triton KV-cache quantization wrapper for HuggingFace DynamicCache."""

from __future__ import annotations

import sys
from pathlib import Path
import torch
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sw"))
from triton_kv4_pack import kv4_pack_triton, kv4_unpack_triton


class KVQuantDynamicCache(DynamicCache):
    """Applies real Triton FP4 / KV4-Outlier-32 round-trip to every cached K/V slice."""

    def __init__(self, mode: str = "fp16", outlier_ratio: float = 4.0) -> None:
        super().__init__()
        assert mode in ("fp16", "naive_fp4", "kv4_outlier32")
        self.mode = mode
        self.outlier_ratio = outlier_ratio
        self.total_groups = 0
        self.total_outliers = 0
        self.total_fp16_bytes = 0
        self.total_hw_bytes = 0
        self.total_sw_bytes = 0

    def _quant_roundtrip(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "fp16":
            self.total_fp16_bytes += x.numel() * 2
            return x

        orig_dtype = x.dtype
        x_fp16 = x.to(torch.float16).contiguous()
        assert x_fp16.shape[-1] % 32 == 0, f"Head dim {x_fp16.shape[-1]} not multiple of 32"

        enable_out = (self.mode == "kv4_outlier32")
        packed = kv4_pack_triton(
            x_fp16,
            outlier_ratio=self.outlier_ratio,
            enable_outliers=enable_out,
        )
        n_groups = packed["scale"].numel()
        n_out = int((packed["meta"] & 0x80).ne(0).sum().item())

        self.total_groups += n_groups
        self.total_outliers += n_out
        self.total_fp16_bytes += n_groups * 64
        # Fixed 24B HW packet (KV4-Outlier-32) vs 18B naive FP4 (16B nib + 2B scale)
        self.total_hw_bytes += n_groups * (24 if enable_out else 18)
        # Sparse SW: 18B base + 3B per active outlier + 0.25B (2-bit count header)
        self.total_sw_bytes += n_groups * 18.25 + n_out * 3.0 if enable_out else n_groups * 18

        return kv4_unpack_triton(packed).to(orig_dtype)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_q = self._quant_roundtrip(key_states)
        v_q = self._quant_roundtrip(value_states)
        return super().update(k_q, v_q, layer_idx, cache_kwargs)

    def stats(self) -> dict:
        fp16_b = max(self.total_fp16_bytes, 1)
        if self.mode == "fp16":
            return {
                "mode": self.mode,
                "fp16_mb": round(self.total_fp16_bytes / 1e6, 3),
                "hw_mb": round(self.total_fp16_bytes / 1e6, 3),
                "sw_mb": round(self.total_fp16_bytes / 1e6, 3),
                "hw_compression_ratio": 1.0,
                "sw_compression_ratio": 1.0,
                "mean_outliers_per_group": 0.0,
            }
        return {
            "mode": self.mode,
            "groups": self.total_groups,
            "total_outliers": self.total_outliers,
            "mean_outliers_per_group": round(self.total_outliers / max(self.total_groups, 1), 4),
            "fp16_mb": round(self.total_fp16_bytes / 1e6, 3),
            "hw_mb": round(self.total_hw_bytes / 1e6, 3),
            "sw_mb": round(self.total_sw_bytes / 1e6, 3),
            "hw_compression_ratio": round(fp16_b / max(self.total_hw_bytes, 1), 3),
            "sw_compression_ratio": round(fp16_b / max(self.total_sw_bytes, 1), 3),
        }
