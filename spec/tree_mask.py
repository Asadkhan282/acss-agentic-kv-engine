from __future__ import annotations
from dataclasses import dataclass
import numpy as np

NUM_BLOCKS: int = 16
BLOCK_N: int = 16
WINDOW_TOKENS: int = NUM_BLOCKS * BLOCK_N

@dataclass(frozen=True)
class TreeMaskWindow:
    tile_mask: int
    tok_masks: np.ndarray

    @property
    def active_tiles(self) -> list[int]:
        return [b for b in range(NUM_BLOCKS) if (self.tile_mask >> b) & 1]

    @classmethod
    def from_dense_bool(cls, valid_tokens: np.ndarray) -> "TreeMaskWindow":
        v = np.asarray(valid_tokens, dtype=bool).reshape(NUM_BLOCKS, BLOCK_N)
        tile_mask = 0
        tok_masks = np.zeros(NUM_BLOCKS, dtype=np.uint16)
        for b in range(NUM_BLOCKS):
            tm = sum((1 << t) for t in range(BLOCK_N) if v[b, t])
            tok_masks[b] = np.uint16(tm)
            if tm != 0: tile_mask |= (1 << b)
        return cls(tile_mask=tile_mask, tok_masks=tok_masks)

def make_speculative_tree_window(shared_prefix_tokens: int = 32, active_branches=((64, 16), (112, 12), (192, 8))) -> TreeMaskWindow:
    mask = np.zeros(WINDOW_TOKENS, dtype=bool)
    mask[: min(shared_prefix_tokens, WINDOW_TOKENS)] = True
    for s, l in active_branches:
        mask[max(s, 0) : min(s + l, WINDOW_TOKENS)] = True
    return TreeMaskWindow.from_dense_bool(mask)

def make_sink_sliding_window(sink_tokens: int = 16, local_start: int = 208, local_len: int = 48) -> TreeMaskWindow:
    mask = np.zeros(WINDOW_TOKENS, dtype=bool)
    mask[: min(sink_tokens, WINDOW_TOKENS)] = True
    mask[max(local_start, 0) : min(local_start + local_len, WINDOW_TOKENS)] = True
    return TreeMaskWindow.from_dense_bool(mask)