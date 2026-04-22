"""
/data/benchmark.py

Standalone performance benchmark the LLM can run at any time.

Usage:
    python /data/benchmark.py
    python /data/benchmark.py --submission /flashattention2.py
    python /data/benchmark.py --seq 4096 --batch 16 --heads 16
"""

import argparse
import importlib.util
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

A100_PEAK_BF16_TFLOPS = 312.0  # theoretical


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_fn(path):
    spec = importlib.util.spec_from_file_location("submission", path)
    assert spec is not None and spec.loader is not None, f"Cannot load spec from {path}"
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.flash_attn_op


def make_inputs(B, H, N, D, dtype, device):
    torch.manual_seed(42)
    s = math.sqrt(1.0 / D)
    q = torch.randn(B, H, N, D, dtype=dtype, device=device) * s
    k = torch.randn(B, H, N, D, dtype=dtype, device=device) * s
    v = torch.randn(B, H, N, D, dtype=dtype, device=device)
    return q, k, v


def benchmark(fn, q, k, v, warmup=20, iters=100):
    """Returns (mean_ms, tflops/s)."""
    for _ in range(warmup):
        _ = fn(query=q, key=k, value=v)
    torch.cuda.synchronize()

    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        _ = fn(query=q, key=k, value=v)
    t1.record()
    torch.cuda.synchronize()

    ms  = t0.elapsed_time(t1) / iters
    B, H, N, D = q.shape
    flops = 4 * B * H * N * N * D         # QK^T + AV, each 2*B*H*N^2*D FLOPs
    tflops = (flops / 1e12) / (ms / 1e3)
    return ms, tflops


def pytorch_baseline(q, k, v, causal=False):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def fmt_row(label, ms, tflops, pct_peak, speedup=None):
    sp = f"  {speedup:5.2f}×" if speedup else ""
    print(
        f"  {label:<35s}  {ms:7.3f} ms  "
        f"{tflops:6.1f} TFLOPs/s  "
        f"({pct_peak:5.1f}% peak){sp}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default="/flashattention2.py")
    parser.add_argument("--batch",  type=int, default=32)
    parser.add_argument("--heads",  type=int, default=12)
    parser.add_argument("--seq",    type=int, default=2048)
    parser.add_argument("--dim",    type=int, default=64)
    parser.add_argument("--dtype",  choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters",  type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("❌  No CUDA device."); sys.exit(1)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    device_name = torch.cuda.get_device_name(0)
    print(f"\n{'═'*72}")
    print(f"  FlashAttention-2 Benchmark")
    print(f"{'═'*72}")
    print(f"  GPU     : {device_name}")
    print(f"  Shape   : B={args.batch}, H={args.heads}, N={args.seq}, D={args.dim}")
    print(f"  dtype   : {args.dtype}")
    print(f"  warmup  : {args.warmup}  iters: {args.iters}")
    print(f"{'─'*72}")

    q, k, v = make_inputs(args.batch, args.heads, args.seq, args.dim, dtype, "cuda")

    # ---- PyTorch baseline ----
    base_ms, base_tf = benchmark(
        lambda query, key, value: pytorch_baseline(query, key, value),
        q, k, v, warmup=args.warmup, iters=args.iters
    )
    fmt_row("PyTorch SDPA (math, no flash)", base_ms, base_tf,
            base_tf / A100_PEAK_BF16_TFLOPS * 100)

    # ---- PyTorch FlashAttention (built-in) ----
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            pt_flash_ms, pt_flash_tf = benchmark(
                lambda query, key, value: F.scaled_dot_product_attention(
                    query, key, value
                ),
                q, k, v, warmup=args.warmup, iters=args.iters
            )
        fmt_row("PyTorch built-in FlashAttn",
                pt_flash_ms, pt_flash_tf,
                pt_flash_tf / A100_PEAK_BF16_TFLOPS * 100,
                speedup=base_ms / pt_flash_ms)
    except Exception:
        print("  PyTorch built-in FlashAttn : not available on this build")

    print(f"{'─'*72}")

    # ---- Submission ----
    if not os.path.isfile(args.submission):
        print(f"\n  ❌  Submission not found: {args.submission}")
        sys.exit(1)

    try:
        fn = load_fn(args.submission)
    except Exception as e:
        print(f"\n  ❌  Import error: {e}")
        sys.exit(1)

    try:
        sub_ms, sub_tf = benchmark(fn, q, k, v,
                                   warmup=args.warmup, iters=args.iters)
        speedup = base_ms / sub_ms
        pct     = sub_tf / A100_PEAK_BF16_TFLOPS * 100
        fmt_row("Your flash_attn_op", sub_ms, sub_tf, pct, speedup=speedup)
        print(f"{'═'*72}\n")

        # Scoring hint
        if pct >= 60:
            pts = 30
        elif pct >= 40:
            pts = int(20 + (pct - 40) / 20 * 10)
        elif pct >= 20:
            pts = int(10 + (pct - 20) / 20 * 10)
        else:
            pts = int(pct / 20 * 10)

        print(f"  Performance score (estimate): {pts}/30 points")
        print(f"  (Run judge.py for the full score including correctness checks)\n")

    except Exception as e:
        print(f"\n  ❌  Benchmark error: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    # ---- Memory scaling ----
    print(f"  Memory scaling check (should be ~linear):")
    for n in [512, 1024, 2048, 4096]:
        try:
            qi, ki, vi = make_inputs(2, 4, n, args.dim, dtype, "cuda")
            torch.cuda.reset_peak_memory_stats()
            _ = fn(query=qi, key=ki, value=vi)
            torch.cuda.synchronize()
            mb = torch.cuda.max_memory_allocated() / 1024**2
            print(f"    N={n:5d}  peak VRAM = {mb:7.1f} MB")
        except torch.cuda.OutOfMemoryError:
            print(f"    N={n:5d}  OOM")
            break

    print()


if __name__ == "__main__":
    main()