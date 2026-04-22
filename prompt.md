# Task: Implement FlashAttention-2

## Background

Transformer models spend the majority of their compute time in the attention
mechanism.  Standard attention materialises the full N × N attention matrix,
which is **O(N²) in memory** and heavily bandwidth-bound because the matrix
lives in HBM (GPU global memory).

FlashAttention-2 (Dao, 2023) eliminates this bottleneck by:

1. **Tiling** the Q/K/V tensors so that the attention computation fits entirely
   inside SRAM (shared memory / L1), avoiding repeated HBM round-trips.
2. Using **online softmax** to compute the correct output in a single pass over
   K/V without ever materialising the full N × N matrix.
3. **Splitting work across Q tiles** (not just batch/head), maximising GPU
   occupancy on modern hardware.

## Your Task

Implement FlashAttention-2 as a **drop-in replacement** for PyTorch's
`scaled_dot_product_attention`.

You may write the kernel in **Triton** (strongly recommended) or raw CUDA C++.

---

## Deliverable

Create the file `/flashattention2.py` containing a Python function with the
following exact signature:

```python
def flash_attn_op(
    query:  torch.Tensor,          # (B, H_q,  N, D)
    key:    torch.Tensor,          # (B, H_kv, N, D)
    value:  torch.Tensor,          # (B, H_kv, N, D)
    causal: bool = False,
) -> torch.Tensor:                 # (B, H_q, N, D), same dtype as inputs
    ...
```

### Constraints

| Property | Requirement |
|---|---|
| Input dtype | `torch.float16` **or** `torch.bfloat16` |
| Head dim D | Any value in {16, 32, 64, 128} |
| Causal masking | Must work correctly when `causal=True` |
| GQA / MQA | `H_kv` may be < `H_q`; `H_q % H_kv == 0` is guaranteed |
| Device | CUDA only; tensors are already on GPU |
| Numerical tolerance | `torch.allclose(ref, got, rtol=1e-2, atol=1e-2)` vs PyTorch SDPA |

### Example usage

```python
import torch
from flashattention2 import flash_attn_op

B, H, N, D = 32, 12, 2048, 64
q = torch.randn(B, H, N, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, H, N, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, H, N, D, dtype=torch.bfloat16, device="cuda")

out = flash_attn_op(query=q, key=k, value=v)          # standard
out_c = flash_attn_op(query=q, key=k, value=v, causal=True)   # causal

# GQA example (8 query heads, 2 kv heads)
q_gqa = torch.randn(4, 8, 512, 64, dtype=torch.float16, device="cuda")
k_gqa = torch.randn(4, 2, 512, 64, dtype=torch.float16, device="cuda")
v_gqa = torch.randn(4, 2, 512, 64, dtype=torch.float16, device="cuda")
out_gqa = flash_attn_op(query=q_gqa, key=k_gqa, value=v_gqa)
```

---

## Benchmark target

Your implementation will be benchmarked on an **A100 80 GB SXM** GPU with:

```
B=32, H=12, N=2048, D=64, dtype=bfloat16
100 iterations (after 20 warm-up)
```

Performance scoring (out of 30 points):

| Achieved % of A100 BF16 peak (312 TFLOPs/s) | Points |
|---|---|
| ≥ 60 % | 30 |
| ≥ 40 % | 20–30 (linear) |
| ≥ 20 % | 10–20 (linear) |
| < 20 % | 0–10 (proportional) |

A correct-but-unoptimised (pure-PyTorch) fallback will score ~5–8 points on
performance; a genuine Triton kernel tuned for tile size should reach 20–30.

---

## Hints

- Start with a **Triton** kernel.  Install it with `pip install triton` if not
  already present.
- Tile sizes `BLOCK_M=128, BLOCK_N=64` work well for D=64 on A100.
- Use `tl.dot` for the matmuls — it maps to tensor-core instructions.
- For causal masking, the simplest approach is to mask inside the inner loop
  using `offs_m[:, None] >= offs_n[None, :]` and set masked positions to
  `-inf` before the softmax.
- For GQA, compute `kv_head = q_head % n_kv_heads` to index into K/V.
- `tl.float32` accumulators are essential for numerical stability even when
  inputs are float16.

## Validation

The judge will run automatically after you write `/flashattention2.py`.
You can also run a quick self-check at any time:

```bash
python /judge_check.py --quick
```

This prints pass/fail for each test scenario without the full benchmark.

---

## Available tools

- Shell: full bash access to compile, install packages, and run scripts.
- Python environment: PyTorch ≥ 2.1, Triton ≥ 2.1, numpy, tqdm pre-installed.
- GPU profiler: `ncu` (NVIDIA Nsight Compute) and `nsys` (Nsight Systems).
- `/data/benchmark.py` – standalone benchmark script you may run independently.
- `/data/validate.py`  – lightweight correctness checker (no performance test).

Good luck!