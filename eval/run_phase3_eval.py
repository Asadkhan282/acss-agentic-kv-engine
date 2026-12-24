"""Phase 3 real LLM evaluation: FP16 vs naive FP4 vs KV4-Outlier-32 on T4."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_quant_cache import KVQuantDynamicCache

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

PPL_TEXT = (
    "Modern agentic language model serving is constrained by three tightly coupled bottlenecks: "
    "the KV-cache capacity and memory-bandwidth wall across multi-turn concurrent sessions, "
    "irregular compute patterns from speculative decoding and tree-attention masks that leave "
    "dense tensor cores underutilized, and sub-4-bit quantization accuracy tails caused by "
    "extreme channel outliers in key and value activations. "
) * 18

HAYSTACK_SENTENCES = [
    "The quarterly foundry yield review noted steady defect density reduction across logic macros.",
    "Calibration benches operate under controlled humidity to minimize probe-card resistance drift.",
    "Static timing closure across slow corners requires careful buffer insertion and slew control.",
    "Distributed inference schedulers partition prompt prefixes to maximize shared page residency.",
    "Thermal budgets in edge accelerators favor tokens per joule over peak theoretical throughput.",
]

TOOL_PROMPTS = [
    {
        "query": "Schedule a design review for acss-kv-engine on Friday at 14:00 with 45 minute duration.",
        "required_keys": {"tool", "title", "day", "time", "duration_min"},
    },
    {
        "query": "Fetch weather telemetry for Islamabad with units set to metric and forecast days 5.",
        "required_keys": {"tool", "city", "units", "days"},
    },
    {
        "query": "Run an OpenLane DRC check on module kv_top using PDK sky130_fd_sc_hd at clock_ns 20.",
        "required_keys": {"tool", "module", "pdk", "clock_ns"},
    },
    {
        "query": "Search GitHub repositories for keyword triton-fp4 with language python and limit 10.",
        "required_keys": {"tool", "query", "language", "limit"},
    },
    {
        "query": "Create a Jira ticket in project ACSS with priority high and summary fix LVS mismatch.",
        "required_keys": {"tool", "project", "priority", "summary"},
    },
]


def sample_gpu_power_w() -> tuple[float, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip().splitlines()[0]
        return float(out), "nvidia-smi_live"
    except Exception:
        return 70.0, "t4_tdp_70w_fallback"


@torch.no_grad()
def eval_perplexity(model, tokenizer, mode: str, seq_len: int = 512) -> tuple[float, dict]:
    enc = tokenizer(PPL_TEXT, return_tensors="pt", truncation=True, max_length=seq_len).to("cuda")
    input_ids = enc.input_ids
    cache = KVQuantDynamicCache(mode=mode)
    out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    logits = out.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    ppl = math.exp(min(loss.item(), 20.0))
    return round(ppl, 4), cache.stats()


@torch.no_grad()
def eval_niah(model, tokenizer, mode: str) -> dict:
    hits = 0
    total = 0
    details = []
    for target_words, code in [(350, "73914"), (750, "48206")]:
        for depth in (0.2, 0.5, 0.8):
            chunks = []
            while len(" ".join(chunks).split()) < target_words:
                chunks.extend(HAYSTACK_SENTENCES)
            chunks = chunks[: max(4, len(chunks))]
            insert_at = max(1, int(len(chunks) * depth))
            chunks.insert(insert_at, f"CRITICAL PASSCODE RECORD: the vault verification code is {code}.")
            prompt = (
                "Read the notes below carefully and reply with ONLY the 5-digit vault verification code.\n\n"
                + " ".join(chunks)
                + "\n\nVault verification code:"
            )
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            cache = KVQuantDynamicCache(mode=mode)
            gen = model.generate(
                **inputs,
                past_key_values=cache,
                max_new_tokens=12,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            reply = tokenizer.decode(gen[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
            ok = code in reply
            hits += int(ok)
            total += 1
            details.append({"len_tokens": int(inputs.input_ids.shape[1]), "depth": depth, "ok": ok, "reply": reply[:32]})
    return {"recall": round(hits / max(total, 1), 3), "hits": hits, "total": total, "cases": details}


@torch.no_grad()
def eval_tool_json(model, tokenizer, mode: str) -> dict:
    valid_json = 0
    exact_schema = 0
    for item in TOOL_PROMPTS:
        keys_str = ", ".join(sorted(item["required_keys"]))
        prompt = (
            f"Respond with ONLY a single valid JSON object containing these exact keys: {keys_str}. "
            f"Do not add markdown fences or explanations.\nRequest: {item['query']}\nJSON:"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        cache = KVQuantDynamicCache(mode=mode)
        gen = model.generate(
            **inputs,
            past_key_values=cache,
            max_new_tokens=96,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        reply = tokenizer.decode(gen[0, inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
        # Trim to first {...} object
        s, e = reply.find("{"), reply.rfind("}")
        snippet = reply[s : e + 1] if (s != -1 and e > s) else reply
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                valid_json += 1
                if item["required_keys"].issubset(obj.keys()):
                    exact_schema += 1
        except Exception:
            pass
    n = len(TOOL_PROMPTS)
    return {
        "valid_json_rate": round(valid_json / n, 3),
        "exact_schema_rate": round(exact_schema / n, 3),
        "valid_json": valid_json,
        "exact_schema": exact_schema,
        "total": n,
    }


@torch.no_grad()
def eval_decode_perf(model, tokenizer, mode: str, n_new: int = 48) -> dict:
    prompt = "Explain why KV cache compression matters for long-running multi-turn AI agents:"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    p0, src0 = sample_gpu_power_w()
    t0 = time.perf_counter()
    cache = KVQuantDynamicCache(mode=mode)
    model.generate(
        **inputs,
        past_key_values=cache,
        max_new_tokens=n_new,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    torch.cuda.synchronize()
    dt_s = time.perf_counter() - t0
    p1, _ = sample_gpu_power_w()

    avg_w = max(0.5 * (p0 + p1), 1.0)
    ms_per_tok = (dt_s * 1000.0) / n_new
    tok_per_s = n_new / dt_s
    tok_per_j = tok_per_s / avg_w
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    return {
        "ms_per_token": round(ms_per_tok, 2),
        "tokens_per_s": round(tok_per_s, 2),
        "avg_power_w": round(avg_w, 2),
        "power_source": src0,
        "tokens_per_joule_proxy": round(tok_per_j, 4),
        "peak_vram_mb": round(peak_mb, 1),
        "kv_cache_stats": cache.stats(),
    }


def main() -> None:
    print(f"Loading {MODEL_ID} in FP16 on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "modes": {},
    }
    for mode in ("fp16", "naive_fp4", "kv4_outlier32"):
        print(f"\n=== Evaluating mode: {mode} ===")
        ppl, ppl_kv = eval_perplexity(model, tokenizer, mode)
        niah = eval_niah(model, tokenizer, mode)
        tools = eval_tool_json(model, tokenizer, mode)
        perf = eval_decode_perf(model, tokenizer, mode)
        report["modes"][mode] = {
            "perplexity": ppl,
            "ppl_kv_stats": ppl_kv,
            "niah": niah,
            "tool_json": tools,
            "perf": perf,
        }
        print(
            f"  PPL={ppl:.4f} | NIAH={niah['recall']:.3f} ({niah['hits']}/{niah['total']}) | "
            f"ToolJSON={tools['exact_schema_rate']:.3f} | "
            f"{perf['ms_per_token']:.1f} ms/tok | "
            f"HW_comp={ppl_kv['hw_compression_ratio']}x | SW_comp={ppl_kv['sw_compression_ratio']}x"
        )

    out_path = Path(__file__).resolve().parent.parent / "results" / "phase3_llm_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved measured report to {out_path}")


if __name__ == "__main__":
    main()
