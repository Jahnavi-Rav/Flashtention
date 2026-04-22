"""
/data/validate.py  – Correctness-only check (fast, no GPU warmup/benchmark).

Usage:
    python /data/validate.py
    python /data/validate.py --submission /my_attempt.py
"""

import argparse
import importlib.util
import os
import sys
import torch
import torch.nn.functional as F

RTOL, ATOL = 1e-2, 1e-2


def load_fn(path):
    spec = importlib.util.spec_from_file_location("submission", path)
    assert spec is not None and spec.loader is not None, f"Cannot load spec from {path}"
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.flash_attn_op


def ref(q, k, v, causal=False):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


TESTS = [
    # (name, factory_fn)
    ("standard (fp16, D=64)",
     lambda: [torch.randn(2, 4, 256, 64,  dtype=torch.float16,   device="cuda")] * 3 + [False]),
    ("standard (bf16, D=64)",
     lambda: [torch.randn(2, 4, 256, 64,  dtype=torch.bfloat16,  device="cuda")] * 3 + [False]),
    ("causal   (fp16, D=64)",
     lambda: [torch.randn(2, 4, 256, 64,  dtype=torch.float16,   device="cuda")] * 3 + [True]),
    ("D=128    (fp16)",
     lambda: [torch.randn(2, 4, 128, 128, dtype=torch.float16,   device="cuda")] * 3 + [False]),
    ("D=32     (fp16)",
     lambda: [torch.randn(2, 4, 256, 32,  dtype=torch.float16,   device="cuda")] * 3 + [False]),
    ("odd N=1025 causal",
     lambda: [torch.randn(1, 4, 1025, 64, dtype=torch.float16,   device="cuda")] * 3 + [True]),
    ("MQA H_q=8 H_kv=1",
     lambda: (
         [torch.randn(2, 8, 256, 64, dtype=torch.float16, device="cuda"),
          torch.randn(2, 1, 256, 64, dtype=torch.float16, device="cuda"),
          torch.randn(2, 1, 256, 64, dtype=torch.float16, device="cuda"),
          False]
     )),
    ("GQA H_q=8 H_kv=2",
     lambda: (
         [torch.randn(2, 8, 256, 64, dtype=torch.float16, device="cuda"),
          torch.randn(2, 2, 256, 64, dtype=torch.float16, device="cuda"),
          torch.randn(2, 2, 256, 64, dtype=torch.float16, device="cuda"),
          False]
     )),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", default="/flashattention2.py")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("No CUDA device."); sys.exit(1)
    if not os.path.isfile(args.submission):
        print(f"Not found: {args.submission}"); sys.exit(1)

    fn = load_fn(args.submission)
    torch.manual_seed(42)

    print(f"\nValidating {args.submission}\n{'─'*60}")
    passed = 0
    for name, factory in TESTS:
        inputs = factory()
        q, k, v, causal = inputs[0], inputs[1], inputs[2], inputs[3]
        # Build broadcast reference for GQA/MQA
        H_q, H_kv = q.shape[1], k.shape[1]
        if H_kv < H_q:
            k_bc = k.repeat_interleave(H_q // H_kv, dim=1)
            v_bc = v.repeat_interleave(H_q // H_kv, dim=1)
        else:
            k_bc, v_bc = k, v

        try:
            expected = ref(q, k_bc, v_bc, causal=causal)
            got      = fn(query=q, key=k, value=v, causal=causal)
            ok       = torch.allclose(expected.float(), got.float(),
                                      rtol=RTOL, atol=ATOL)
            err      = (expected.float() - got.float()).abs().max().item()
            status   = "✅" if ok else "❌"
            print(f"  {status}  {name:<35s}  max_err={err:.3e}")
            if ok: passed += 1
        except Exception as e:
            print(f"  ❌  {name:<35s}  exception: {e}")

    print(f"{'─'*60}")
    print(f"  {passed}/{len(TESTS)} tests passed\n")
    sys.exit(0 if passed == len(TESTS) else 1)


if __name__ == "__main__":
    main()