import json, torch
from transformers import AutoConfig

def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    L, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    PAGE_TOKENS = 16
    elems = 2 * L * Hkv * D * PAGE_TOKENS
    fp16_b, kv4_b = elems * 2, (elems // 32) * 24

    def bench(nbytes, direction, warmup=10, iters=50):
        cpu = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        gpu = torch.empty(nbytes, dtype=torch.uint8, device=device)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        step = (lambda: gpu.copy_(cpu, non_blocking=True)) if direction == "H2D" else (lambda: cpu.copy_(gpu, non_blocking=True))
        for _ in range(warmup): step()
        torch.cuda.synchronize(device)
        s.record()
        for _ in range(iters): step()
        e.record()
        torch.cuda.synchronize(device)
        ms = s.elapsed_time(e) / iters
        return ms, (nbytes / 1e9) / (ms / 1e3)

    rows = []
    for p in [1, 8, 32, 64]:
        fh, fhb = bench(p * fp16_b, "H2D"); kh, khb = bench(p * kv4_b, "H2D")
        fd, fdb = bench(p * fp16_b, "D2H"); kd, kdb = bench(p * kv4_b, "D2H")
        rows.append({"pages": p, "fp16_mb": round(p*fp16_b/1048576, 3), "kv4_mb": round(p*kv4_b/1048576, 3),
                     "fp16_h2d_ms": round(fh, 4), "kv4_h2d_ms": round(kh, 4), "h2d_speedup": round(fh/kh, 3),
                     "fp16_d2h_ms": round(fd, 4), "kv4_d2h_ms": round(kd, 4), "d2h_speedup": round(fd/kd, 3)})
        print(f"pages={p:2d} | H2D {fh:.3f}->{kh:.3f} ms ({fh/kh:.2f}x) | D2H {fd:.3f}->{kd:.3f} ms ({fd/kd:.2f}x)")
    with open("results/v4_pcie_offload_bench.json", "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(0), "results": rows}, f, indent=2)

if __name__ == "__main__":
    main()
