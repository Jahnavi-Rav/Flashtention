"""
Judge for FlashAttention-2 RL Environment.

Scoring breakdown (continuous, 0.0 – 1.0):
  0.20  – file exists & function signature is correct
  0.25  – numerical correctness (torch.allclose)
  0.30  – performance (TFLOPs/s, normalised against A100 bfloat16 peak)
  0.15  – memory efficiency (O(N) peak VRAM growth confirmed)
  0.10  – causal-mask & multi-query attention (MQA) correctness

Exit codes: 0 = judging succeeded (score printed), 1 = fatal environment error.
"""

import sys
import os
import importlib.util
import math
import json
import traceback
import time
import argparse

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SUBMISSION_PATH = os.environ.get("SUBMISSION_PATH", "/flashattention2.py")
SCORE_OUTPUT    = os.environ.get("SCORE_OUTPUT",    "/judge_result.json")

# Benchmark config
DTYPE           = torch.bfloat16
DEVICE          = "cuda"
WARMUP_ITERS    = 20
BENCH_ITERS     = 100

# Standard test shape (from the prompt)
BATCH, HEADS, SEQ_LEN, HEAD_DIM = 32, 12, 2048, 64

# A100 theoretical BF16 TFLOPS (used for normalisation)
A100_PEAK_TFLOPS = 312.0

# Memory-scaling test sequence lengths
MEM_SEQ_LENS = [512, 1024, 2048, 4096]

# Tolerances
RTOL, ATOL = 1e-2, 1e-2   # BF16 has ~0.5% rounding; loosen slightly vs paper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_qkv(batch, heads, seq, dim, dtype=DTYPE, device=DEVICE):
    """Return (Q, K, V) tensors with realistic unit-normal activations."""
    torch.manual_seed(42)
    scale = math.sqrt(1.0 / dim)
    q = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device) * scale
    k = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device) * scale
    v = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)
    return q, k, v


def pytorch_sdpa(q, k, v, causal=False):
    """Baseline: PyTorch scaled_dot_product_attention (flash-kernel disabled)."""
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def measure_tflops(fn, q, k, v, warmup=WARMUP_ITERS, iters=BENCH_ITERS):
    """
    Returns (mean_ms, tflops_per_sec).
    FLOP count for attention: 4 * B * H * N^2 * D  (2 matmuls, each 2*B*H*N*N*D).
    """
    # warm-up
    for _ in range(warmup):
        out = fn(q, k, v)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        out = fn(q, k, v)
    end.record()
    torch.cuda.synchronize()

    ms_total = start.elapsed_time(end)
    ms_per   = ms_total / iters

    B, H, N, D = q.shape
    # FLOPs: QK^T (2BHN²D) + softmax (BHN²) ≈ ignore + AV (2BHN²D)
    flops = 4 * B * H * (N ** 2) * D
    tflops = (flops / 1e12) / (ms_per / 1e3)
    return ms_per, tflops


def peak_vram_mb(fn, q, k, v):
    """Measure peak CUDA memory allocated during a single forward pass (MB)."""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    _ = fn(q, k, v)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


# ---------------------------------------------------------------------------
# Sub-checks
# ---------------------------------------------------------------------------
def check_file_and_signature(path):
    """
    Returns (score: float, detail: str).
    Checks file existence, importability, and flash_attn_op signature.
    """
    if not os.path.isfile(path):
        return 0.0, f"File not found: {path}"

    spec = importlib.util.spec_from_file_location("submission", path)
    if spec is None or spec.loader is None:
        return 0.05, "importlib could not build a module spec for the file"
    mod  = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception as e:
        return 0.05, f"Import error: {e}"

    if not hasattr(mod, "flash_attn_op"):
        return 0.10, "flash_attn_op not found in module"

    import inspect
    sig = inspect.signature(mod.flash_attn_op)
    params = list(sig.parameters.keys())
    required = {"query", "key", "value"}
    if not required.issubset(set(params)):
        return 0.15, f"flash_attn_op missing required params. Found: {params}"

    return 0.20, "OK – file importable, flash_attn_op signature correct"


def check_numerical_correctness(flash_fn):
    """
    Runs three correctness scenarios:
      1. Standard attention (no mask)
      2. Causal mask
      3. Multi-Query Attention (MQA): K/V have 1 head, Q has HEADS
    Returns (score: float [0, 0.25], detail: str)
    """
    results = {}

    # --- 1. Standard ---
    try:
        q, k, v = make_qkv(BATCH, HEADS, SEQ_LEN, HEAD_DIM)
        ref = pytorch_sdpa(q, k, v, causal=False)
        got = flash_fn(query=q, key=k, value=v)
        ok  = torch.allclose(ref.float(), got.float(), rtol=RTOL, atol=ATOL)
        max_err = (ref.float() - got.float()).abs().max().item()
        results["standard"] = {"pass": ok, "max_err": max_err}
    except Exception as e:
        results["standard"] = {"pass": False, "error": str(e)}

    # --- 2. Causal ---
    try:
        q, k, v = make_qkv(4, 4, 256, HEAD_DIM)   # smaller for speed
        ref = pytorch_sdpa(q, k, v, causal=True)
        got = flash_fn(query=q, key=k, value=v, causal=True)
        ok  = torch.allclose(ref.float(), got.float(), rtol=RTOL, atol=ATOL)
        max_err = (ref.float() - got.float()).abs().max().item()
        results["causal"] = {"pass": ok, "max_err": max_err}
    except Exception as e:
        results["causal"] = {"pass": False, "error": str(e)}

    # --- 3. MQA ---
    try:
        torch.manual_seed(7)
        q_mqa = torch.randn(4, HEADS, 256, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        k_mqa = torch.randn(4, 1,     256, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        v_mqa = torch.randn(4, 1,     256, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        # Broadcast reference
        k_bc  = k_mqa.expand_as(q_mqa)
        v_bc  = v_mqa.expand_as(q_mqa)
        ref   = pytorch_sdpa(q_mqa, k_bc, v_bc)
        got   = flash_fn(query=q_mqa, key=k_mqa, value=v_mqa)
        ok    = torch.allclose(ref.float(), got.float(), rtol=RTOL, atol=ATOL)
        max_err = (ref.float() - got.float()).abs().max().item()
        results["mqa"] = {"pass": ok, "max_err": max_err}
    except Exception as e:
        results["mqa"] = {"pass": False, "error": str(e)}

    passed = sum(1 for r in results.values() if r.get("pass", False))
    score  = (passed / 3) * 0.25
    return score, results


def check_performance(flash_fn):
    """
    Returns (score: float [0, 0.30], detail: dict)
    Normalized against A100 BF16 peak (312 TFLOPs/s).
    Scoring curve:
      >= 60% peak → full 0.30
      >= 40% peak → 0.20
      >= 20% peak → 0.10
      < 20% peak  → proportional (0 – 0.10)
    """
    q, k, v = make_qkv(BATCH, HEADS, SEQ_LEN, HEAD_DIM)

    try:
        ms_flash, tflops_flash = measure_tflops(flash_fn, q, k, v)
    except Exception as e:
        return 0.0, {"error": str(e)}

    try:
        ms_base, tflops_base = measure_tflops(
            lambda q, k, v: pytorch_sdpa(q, k, v), q, k, v
        )
    except Exception as e:
        return 0.0, {"error": f"Baseline benchmark failed: {e}"}

    pct_peak = tflops_flash / A100_PEAK_TFLOPS
    speedup  = tflops_flash / max(tflops_base, 1e-6)

    if pct_peak >= 0.60:
        score = 0.30
    elif pct_peak >= 0.40:
        score = 0.20 + (pct_peak - 0.40) / 0.20 * 0.10
    elif pct_peak >= 0.20:
        score = 0.10 + (pct_peak - 0.20) / 0.20 * 0.10
    else:
        score = (pct_peak / 0.20) * 0.10

    detail = {
        "flash_ms":       round(ms_flash, 3),
        "flash_tflops":   round(tflops_flash, 2),
        "baseline_ms":    round(ms_base, 3),
        "baseline_tflops":round(tflops_base, 2),
        "pct_a100_peak":  round(pct_peak * 100, 2),
        "speedup_ratio":  round(speedup, 3),
    }
    return score, detail


def check_memory_efficiency(flash_fn):
    """
    Measure peak VRAM at multiple sequence lengths.
    Standard attention: O(N²)  → doubling N → 4× VRAM
    FlashAttention:     O(N)   → doubling N → ~2× VRAM

    We fit a log-log regression to the (N, VRAM) curve and check slope.
    Slope ≈ 1 → linear (pass). Slope ≈ 2 → quadratic (fail).

    Returns (score: float [0, 0.15], detail: dict)
    """
    mem_readings = {}
    for n in MEM_SEQ_LENS:
        try:
            q, k, v = make_qkv(2, 4, n, HEAD_DIM)
            mb = peak_vram_mb(flash_fn, q, k, v)
            mem_readings[n] = mb
        except Exception as e:
            return 0.0, {"error": f"OOM or error at N={n}: {e}"}

    # Log-log linear regression: log(VRAM) = slope * log(N) + c
    import numpy as np
    xs = np.log([float(n) for n in mem_readings.keys()])
    ys = np.log([float(v) for v in mem_readings.values()])
    slope = float(np.polyfit(xs, ys, 1)[0])

    if slope <= 1.3:
        score = 0.15
    elif slope <= 1.7:
        score = 0.08
    elif slope <= 1.9:
        score = 0.04
    else:
        score = 0.0

    detail = {
        "vram_by_seqlen": {k: round(v, 1) for k, v in mem_readings.items()},
        "log_log_slope":  round(slope, 3),
        "expected_slope": "~1.0 (linear)",
    }
    return score, detail


def check_causal_and_mqa(flash_fn):
    """
    Dedicated sub-score (0.10) for causal masking correctness at scale
    and MQA with GQA (grouped-query attention) patterns.
    """
    results = {}

    # Causal: longer sequence to stress-test tiling boundary
    try:
        q, k, v = make_qkv(8, 8, 1024, HEAD_DIM)
        ref = pytorch_sdpa(q, k, v, causal=True)
        got = flash_fn(query=q, key=k, value=v, causal=True)
        ok  = torch.allclose(ref.float(), got.float(), rtol=RTOL, atol=ATOL)
        results["causal_long"] = ok
    except Exception as e:
        results["causal_long"] = False

    # GQA: 8 query heads, 2 KV heads (ratio 4)
    try:
        torch.manual_seed(13)
        q_gqa = torch.randn(4, 8, 512, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        k_gqa = torch.randn(4, 2, 512, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        v_gqa = torch.randn(4, 2, 512, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        k_bc  = k_gqa.repeat_interleave(4, dim=1)
        v_bc  = v_gqa.repeat_interleave(4, dim=1)
        ref   = pytorch_sdpa(q_gqa, k_bc, v_bc)
        got   = flash_fn(query=q_gqa, key=k_gqa, value=v_gqa)
        ok    = torch.allclose(ref.float(), got.float(), rtol=RTOL, atol=ATOL)
        results["gqa"] = ok
    except Exception as e:
        results["gqa"] = False

    passed = sum(results.values())
    score  = (passed / len(results)) * 0.10
    return score, results


# ---------------------------------------------------------------------------
# Main judge
# ---------------------------------------------------------------------------
def run_judge(submission_path=SUBMISSION_PATH):
    report = {
        "submission": submission_path,
        "checks": {},
        "total_score": 0.0,
        "passed": False,
    }

    if not torch.cuda.is_available():
        report["fatal"] = "No CUDA device available – cannot judge."
        return report

    # ---- 1. File + signature ----
    sig_score, sig_detail = check_file_and_signature(submission_path)
    report["checks"]["file_and_signature"] = {
        "score": sig_score, "max": 0.20, "detail": sig_detail
    }
    if sig_score < 0.20:
        report["total_score"] = sig_score
        return report

    # ---- Load the function ----
    spec = importlib.util.spec_from_file_location("submission", submission_path)
    assert spec is not None and spec.loader is not None
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    flash_fn = mod.flash_attn_op

    # ---- 2. Numerical correctness ----
    try:
        corr_score, corr_detail = check_numerical_correctness(flash_fn)
    except Exception as e:
        corr_score, corr_detail = 0.0, {"fatal": str(e)}
    report["checks"]["numerical_correctness"] = {
        "score": corr_score, "max": 0.25, "detail": corr_detail
    }

    # ---- 3. Performance ----
    try:
        perf_score, perf_detail = check_performance(flash_fn)
    except Exception as e:
        perf_score, perf_detail = 0.0, {"fatal": str(e)}
    report["checks"]["performance"] = {
        "score": perf_score, "max": 0.30, "detail": perf_detail
    }

    # ---- 4. Memory efficiency ----
    try:
        mem_score, mem_detail = check_memory_efficiency(flash_fn)
    except Exception as e:
        mem_score, mem_detail = 0.0, {"fatal": str(e)}
    report["checks"]["memory_efficiency"] = {
        "score": mem_score, "max": 0.15, "detail": mem_detail
    }

    # ---- 5. Causal + MQA/GQA ----
    try:
        ext_score, ext_detail = check_causal_and_mqa(flash_fn)
    except Exception as e:
        ext_score, ext_detail = 0.0, {"fatal": str(e)}
    report["checks"]["causal_and_mqa_gqa"] = {
        "score": ext_score, "max": 0.10, "detail": ext_detail
    }

    total = sig_score + corr_score + perf_score + mem_score + ext_score
    report["total_score"] = round(total, 4)
    report["passed"]      = total >= 0.70   # require ≥ 70% to "pass"

    return report


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default=SUBMISSION_PATH)
    parser.add_argument("--output",     default=SCORE_OUTPUT)
    args = parser.parse_args()

    result = run_judge(args.submission)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    sys.exit(0 if result.get("passed") else 1)