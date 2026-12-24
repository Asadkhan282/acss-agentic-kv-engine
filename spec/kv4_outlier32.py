from __future__ import annotations
from dataclasses import dataclass
import struct
import numpy as np

GROUP_SIZE: int = 32
MAX_OUTLIERS: int = 2
HW_PACKET_BYTES: int = 24
HW_PACKET_BITS: int = 192
SW_BASE_BYTES: int = 18
DEFAULT_OUTLIER_RATIO: float = 4.0
DEFAULT_OUTLIER_MIN_ABS: float = 1e-4

FP4_E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)
FP4_MAX_MAG: float = 6.0

@dataclass(frozen=True)
class KV4Packet:
    nibbles: np.ndarray
    scale_fp16: np.float16
    out_valid: tuple[bool, bool]
    out_idx: tuple[int, int]
    out_val: tuple[np.float16, np.float16]

    @property
    def num_outliers(self) -> int:
        return int(self.out_valid[0]) + int(self.out_valid[1])

    def pack_words_u32(self) -> np.ndarray:
        n = self.nibbles.astype(np.uint32)
        words = np.zeros(4, dtype=np.uint32)
        for w in range(4):
            val = np.uint32(0)
            for k in range(8):
                val |= (n[8 * w + k] & np.uint32(0xF)) << np.uint32(4 * k)
            words[w] = val
        return words

    def to_hw_bytes(self) -> bytes:
        words = self.pack_words_u32()
        scale_u16 = int(np.uint16(self.scale_fp16.view(np.uint16)))
        meta0 = ((1 if self.out_valid[0] else 0) << 7) | (self.out_idx[0] & 0x1F)
        val0_u16 = int(np.uint16(self.out_val[0].view(np.uint16))) if self.out_valid[0] else 0
        meta1 = ((1 if self.out_valid[1] else 0) << 7) | (self.out_idx[1] & 0x1F)
        val1_u16 = int(np.uint16(self.out_val[1].view(np.uint16))) if self.out_valid[1] else 0
        return struct.pack(
            "<IIIIHBHBH", int(words[0]), int(words[1]), int(words[2]), int(words[3]),
            scale_u16, meta0, val0_u16, meta1, val1_u16,
        )

    def to_hw_hex_192b(self) -> str:
        return self.to_hw_bytes()[::-1].hex()

def quantize_e2m1_vec(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    a = np.abs(xf)
    mag = np.zeros_like(a, dtype=np.uint8)
    mag = np.where((a > 0.25) & (a < 0.75), 1, mag)
    mag = np.where((a >= 0.75) & (a <= 1.25), 2, mag)
    mag = np.where((a > 1.25) & (a < 1.75), 3, mag)
    mag = np.where((a >= 1.75) & (a <= 2.5), 4, mag)
    mag = np.where((a > 2.5) & (a < 3.5), 5, mag)
    mag = np.where((a >= 3.5) & (a <= 5.0), 6, mag)
    mag = np.where(a > 5.0, 7, mag)
    sign = np.where((xf < 0.0) & (mag != 0), 8, 0).astype(np.uint8)
    return (sign | mag).astype(np.uint8)

def _select_outliers(x_fp16: np.ndarray, outlier_ratio: float = DEFAULT_OUTLIER_RATIO, outlier_min_abs: float = DEFAULT_OUTLIER_MIN_ABS):
    mags = np.abs(x_fp16.astype(np.float32))
    order = np.argsort(-mags, kind="stable")
    i0, i1 = int(order[0]), int(order[1])
    m2 = float(mags[order[2]])
    thresh = outlier_ratio * max(m2, outlier_min_abs)
    selected = []
    if float(mags[i0]) > thresh and float(mags[i0]) > outlier_min_abs:
        selected.append(i0)
        if float(mags[i1]) > thresh and float(mags[i1]) > outlier_min_abs:
            selected.append(i1)
    abs_max = float(mags[i0]) if len(selected) == 0 else (float(mags[i1]) if len(selected) == 1 else m2)
    return selected, abs_max

def encode_group(x_fp16: np.ndarray, outlier_ratio: float = DEFAULT_OUTLIER_RATIO, outlier_min_abs: float = DEFAULT_OUTLIER_MIN_ABS, enable_outliers: bool = True) -> KV4Packet:
    arr = np.asarray(x_fp16, dtype=np.float16).reshape(-1)
    out_indices, abs_max = _select_outliers(arr, outlier_ratio, outlier_min_abs) if enable_outliers else ([], float(np.max(np.abs(arr.astype(np.float32)))))
    if abs_max == 0.0:
        scale_fp16 = np.float16(0.0)
        nibbles = np.zeros(GROUP_SIZE, dtype=np.uint8)
    else:
        scale_fp16 = np.float16(np.float32(abs_max / FP4_MAX_MAG))
        scale_f32 = float(scale_fp16)
        nibbles = np.zeros(GROUP_SIZE, dtype=np.uint8) if scale_f32 == 0.0 else quantize_e2m1_vec(arr.astype(np.float32) / scale_f32)
    v0, v1 = len(out_indices) >= 1, len(out_indices) >= 2
    i0, i1 = (out_indices[0] if v0 else 0), (out_indices[1] if v1 else 0)
    val0, val1 = (np.float16(arr[i0]) if v0 else np.float16(0.0)), (np.float16(arr[i1]) if v1 else np.float16(0.0))
    if v0: nibbles[i0] = np.uint8(0)
    if v1: nibbles[i1] = np.uint8(0)
    return KV4Packet(nibbles=nibbles, scale_fp16=scale_fp16, out_valid=(v0, v1), out_idx=(i0, i1), out_val=(val0, val1))

def decode_group(pkt: KV4Packet) -> np.ndarray:
    scale_f32 = np.float32(pkt.scale_fp16)
    out = np.zeros(GROUP_SIZE, dtype=np.float16) if float(scale_f32) == 0.0 else (FP4_E2M1_LUT[pkt.nibbles.astype(np.int32) & 0xF] * scale_f32).astype(np.float16)
    if pkt.out_valid[0]: out[pkt.out_idx[0]] = pkt.out_val[0]
    if pkt.out_valid[1]: out[pkt.out_idx[1]] = pkt.out_val[1]
    return out