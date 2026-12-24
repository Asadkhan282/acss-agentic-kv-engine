"""Paged KV-cache manager with prefix sharing and HBM-hot / CPU-cold LRU tiering."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json


@dataclass
class KVPage:
    page_id: int
    content_hash: str
    tokens: tuple[int, ...]
    bytes_size: int
    ref_count: int = 0
    tier: str = "hot"


@dataclass
class Session:
    session_id: str
    page_hashes: list[str] = field(default_factory=list)
    total_tokens: int = 0


class PagedKVCacheManager:
    def __init__(
        self,
        page_tokens: int = 16,
        bytes_per_token: int = 64,
        hot_capacity_pages: int = 64,
        cold_capacity_pages: int = 256,
    ) -> None:
        self.page_tokens = page_tokens
        self.bytes_per_token = bytes_per_token
        self.hot_capacity_pages = hot_capacity_pages
        self.cold_capacity_pages = cold_capacity_pages

        self._next_page_id = 0
        self._pages: dict[str, KVPage] = {}
        self._hot_lru: OrderedDict[str, KVPage] = OrderedDict()
        self._cold_lru: OrderedDict[str, KVPage] = OrderedDict()
        self._sessions: dict[str, Session] = {}
        self.stats = {
            "total_logical_tokens": 0,
            "prefix_hit_tokens": 0,
            "prefix_miss_tokens": 0,
            "hot_hits": 0,
            "cold_promotions": 0,
            "hot_evictions_to_cold": 0,
            "cold_drops": 0,
            "bytes_demoted_to_cold": 0,
            "bytes_promoted_to_hot": 0,
            "peak_hot_pages": 0,
            "peak_cold_pages": 0,
        }

    def _hash_block(self, prev_hash: str, block: tuple[int, ...]) -> str:
        h = hashlib.sha256()
        h.update(prev_hash.encode("utf-8") + b":" + ",".join(str(t) for t in block).encode("utf-8"))
        return h.hexdigest()[:16]

    def _ensure_hot_space(self) -> None:
        while len(self._hot_lru) >= self.hot_capacity_pages:
            eh, ep = self._hot_lru.popitem(last=False)
            ep.tier = "cold"
            self._cold_lru[eh] = ep
            self._cold_lru.move_to_end(eh)
            self.stats["hot_evictions_to_cold"] += 1
            self.stats["bytes_demoted_to_cold"] += ep.bytes_size
            self.stats["peak_cold_pages"] = max(self.stats["peak_cold_pages"], len(self._cold_lru))
            while len(self._cold_lru) > self.cold_capacity_pages:
                dh, _ = self._cold_lru.popitem(last=False)
                self._pages.pop(dh, None)
                self.stats["cold_drops"] += 1

    def _touch_hot(self, page: KVPage) -> None:
        if page.content_hash in self._hot_lru:
            self._hot_lru.move_to_end(page.content_hash)
            self.stats["hot_hits"] += 1
            return
        if page.content_hash in self._cold_lru:
            del self._cold_lru[page.content_hash]
            page.tier = "hot"
            self.stats["cold_promotions"] += 1
            self.stats["bytes_promoted_to_hot"] += page.bytes_size
        self._ensure_hot_space()
        self._hot_lru[page.content_hash] = page
        self._hot_lru.move_to_end(page.content_hash)
        self.stats["peak_hot_pages"] = max(self.stats["peak_hot_pages"], len(self._hot_lru))

    def ingest_turn(self, session_id: str, full_tokens: list[int]) -> dict[str, int]:
        sess = self._sessions.setdefault(session_id, Session(session_id=session_id))
        n_full_pages = len(full_tokens) // self.page_tokens
        prev_hash = "ROOT"
        new_hashes: list[str] = []
        turn_hits = turn_misses = 0

        for p_idx in range(n_full_pages):
            block = tuple(full_tokens[p_idx * self.page_tokens : (p_idx + 1) * self.page_tokens])
            ch = self._hash_block(prev_hash, block)
            prev_hash = ch
            new_hashes.append(ch)

            if ch in self._pages:
                self._touch_hot(self._pages[ch])
                turn_hits += self.page_tokens
            else:
                self._ensure_hot_space()
                page = KVPage(
                    page_id=self._next_page_id,
                    content_hash=ch,
                    tokens=block,
                    bytes_size=self.page_tokens * self.bytes_per_token,
                    tier="hot",
                )
                self._next_page_id += 1
                self._pages[ch] = page
                self._hot_lru[ch] = page
                self._hot_lru.move_to_end(ch)
                self.stats["peak_hot_pages"] = max(self.stats["peak_hot_pages"], len(self._hot_lru))
                turn_misses += self.page_tokens

        old_set, new_set = set(sess.page_hashes), set(new_hashes)
        for ch in new_set - old_set:
            if ch in self._pages:
                self._pages[ch].ref_count += 1
        for ch in old_set - new_set:
            if ch in self._pages:
                self._pages[ch].ref_count = max(0, self._pages[ch].ref_count - 1)
        sess.page_hashes = new_hashes
        sess.total_tokens = len(full_tokens)

        self.stats["total_logical_tokens"] += n_full_pages * self.page_tokens
        self.stats["prefix_hit_tokens"] += turn_hits
        self.stats["prefix_miss_tokens"] += turn_misses
        return {"hit_tokens": turn_hits, "miss_tokens": turn_misses}

    def summary(self) -> dict:
        tot = max(self.stats["total_logical_tokens"], 1)
        return {
            **self.stats,
            "prefix_hit_rate": self.stats["prefix_hit_tokens"] / tot,
            "unique_pages_resident": len(self._pages),
            "hot_pages_now": len(self._hot_lru),
            "cold_pages_now": len(self._cold_lru),
        }


def run_agentic_trace_sim(
    n_sessions: int = 8,
    n_turns: int = 6,
    system_prompt_tokens: int = 256,
    tool_schema_tokens: int = 128,
    turn_delta_tokens: int = 64,
    hot_capacity_pages: int = 64,
) -> dict:
    mgr = PagedKVCacheManager(
        page_tokens=16, bytes_per_token=64,
        hot_capacity_pages=hot_capacity_pages, cold_capacity_pages=512,
    )
    base_prefix = list(range(1000, 1000 + system_prompt_tokens)) + list(range(5000, 5000 + tool_schema_tokens))
    histories = {f"s{i}": list(base_prefix) for i in range(n_sessions)}
    for t in range(n_turns):
        for i in range(n_sessions):
            histories[f"s{i}"].extend([10000 + i * 1000 + t * 100 + k for k in range(turn_delta_tokens)])
            mgr.ingest_turn(f"s{i}", histories[f"s{i}"])
    return mgr.summary()


if __name__ == "__main__":
    print(json.dumps(run_agentic_trace_sim(), indent=2))
