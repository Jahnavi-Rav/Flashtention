"""
/judge_check.py  –  Quick correctness validator (no performance benchmarking).

Run during development for fast feedback:
    python /judge_check.py
    python /judge_check.py --quick   # only standard + causal (skips GQA/MQA)
    python /judge_check.py --submission /path/to/my_attempt.py
"""

import argparse
import importlib.util
import math
import sys
import os

import torch
import torch.nn.functional as F

RTOL, ATOL = 1e-2, 1e-2
DTYPE = torch.float16
DEVICE = "cuda"


def pytorch_ref(q, k, v, causal=False):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def load_fn(path):
    spec = importlib.util.spec_from_file_location("submission", path)
    assert spec is not None and spec.loader is not None, f"Cannot load spec from {path}"
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.flash_attn_op


def run_test(name, ref, got, rtol=RTOL, atol=ATOL):
    ok      = torch.allclose(ref.float(), got.float(), rtol=rtol, atol=atol)
    max_err = (ref.float() - got.float()).abs().max().item()
    status  = "✅ PASS" if ok else "❌ FAIL"
    print(f"  {status}  {name:40s}  max_err={max_err:.3e}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default="/flashattention2.py")
    parser.add_argument("--quick", action="store_true",
                        help="Skip GQA/MQA and memory scaling tests")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("❌  No CUDA device found.")
        sys.exit(1)

    if not os.path.isfile(args.submission):
        print(f"❌  File not found: {args.submission}")
        sys.exit(1)

    try:
        fn = load_fn(args.submission)
    except Exception as e:
        print(f"❌  Import error: {e}")
        sys.exit(1)

    print(f"\n{'─'*60}")
    print(f"  Checking: {args.submission}")
    print(f"{'─'*60}")

    all_pass = True
    torch.manual_seed(42)

    # ---- Standard attention ----
    q = torch.randn(4, 4, 256, 64, dtype=DTYPE, device=DEVICE)
    k = torch.randn(4, 4, 256, 64, dtype=DTYPE, device=DEVICE)
    v = torch.randn(4, 4, 256, 64, dtype=DTYPE, device=DEVICE)
    try:
        ref = pytorch_ref(q, k, v)
        got = fn(query=q, key=k, value=v)
        all_pass &= run_test("standard attention (B=4,H=4,N=256,D=64)", ref, got)
    except Exception as e:
        print(f"  ❌ FAIL  standard attention – exception: {e}")
        all_pass = False

    # ---- Causal attention ----
    try:
        ref = pytorch_ref(q, k, v, causal=True)
        got = fn(query=q, key=k, value=v, causal=True)
        all_pass &= run_test("causal attention  (B=4,H=4,N=256,D=64)", ref, got)
    except Exception as e:
        print(f"  ❌ FAIL  causal attention – exception: {e}")
        all_pass = False

    # ---- Longer sequence (stress tiling boundary) ----
    try:
        q2 = torch.randn(2, 4, 1025, 64, dtype=DTYPE, device=DEVICE)  # odd N
        k2 = torch.randn(2, 4, 1025, 64, dtype=DTYPE, device=DEVICE)
        v2 = torch.randn(2, 4, 1025, 64, dtype=DTYPE, device=DEVICE)
        ref = pytorch_ref(q2, k2, v2, causal=True)
        got = fn(query=q2, key=k2, value=v2, causal=True)
        all_pass &= run_test("causal attention  (N=1025, odd tile boundary)", ref, got)
    except Exception as e:
        print(f"  ❌ FAIL  odd-N causal – exception: {e}")
        all_pass = False

    if not args.quick:
        # ---- MQA ----
        try:
            torch.manual_seed(7)
            q_m = torch.randn(2, 8, 256, 64, dtype=DTYPE, device=DEVICE)
            k_m = torch.randn(2, 1, 256, 64, dtype=DTYPE, device=DEVICE)
            v_m = torch.randn(2, 1, 256, 64, dtype=DTYPE, device=DEVICE)
            ref = pytorch_ref(q_m, k_m.expand_as(q_m), v_m.expand_as(q_m))
            got = fn(query=q_m, key=k_m, value=v_m)
            all_pass &= run_test("MQA  (H_q=8, H_kv=1)", ref, got)
        except Exception as e:
            print(f"  ❌ FAIL  MQA – exception: {e}")
            all_pass = False

        # ---- GQA ----
        try:
            torch.manual_seed(13)
            q_g = torch.randn(2, 8, 256, 64, dtype=DTYPE, device=DEVICE)
            k_g = torch.randn(2, 2, 256, 64, dtype=DTYPE, device=DEVICE)
            v_g = torch.randn(2, 2, 256, 64, dtype=DTYPE, device=DEVICE)
            ref = pytorch_ref(
                q_g,
                k_g.repeat_interleave(4, dim=1),
                v_g.repeat_interleave(4, dim=1),
            )
            got = fn(query=q_g, key=k_g, value=v_g)
            all_pass &= run_test("GQA  (H_q=8, H_kv=2, ratio=4)", ref, got)
        except Exception as e:
            print(f"  ❌ FAIL  GQA – exception: {e}")
            all_pass = False

        # ---- D=128 ----
        try:
            q3 = torch.randn(2, 4, 256, 128, dtype=DTYPE, device=DEVICE)
            k3 = torch.randn(2, 4, 256, 128, dtype=DTYPE, device=DEVICE)
            v3 = torch.randn(2, 4, 256, 128, dtype=DTYPE, device=DEVICE)
            ref = pytorch_ref(q3, k3, v3)
            got = fn(query=q3, key=k3, value=v3)
            all_pass &= run_test("head_dim=128", ref, got)
        except Exception as e:
            print(f"  ❌ FAIL  head_dim=128 – exception: {e}")
            all_pass = False

    print(f"{'─'*60}")
    if all_pass:
        print("  All tests passed ✅  – run the full judge for a score.")
    else:
        print("  Some tests failed ❌  – fix errors above before submitting.")
    print()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()