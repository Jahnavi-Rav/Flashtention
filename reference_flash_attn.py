"""
Reference implementation of FlashAttention-2 using OpenAI Triton.

This file is the REFERENCE SOLUTION used by the judge to:
  1. Validate that the LLM's implementation produces correct outputs.
  2. Establish a performance baseline for scoring.

It implements the full FlashAttention-2 algorithm from:
  Dao, T. (2023). FlashAttention-2: Faster Attention with Better
  Parallelism and Work Partitioning. arXiv:2307.08691.

Key algorithmic ideas:
  - Tiled computation to keep Q/K/V blocks in SRAM (avoid HBM round-trips)
  - Online softmax (Milakov & Gimelshein, 2018) for numerically stable tiling
  - Work split across sequence dimension (parallelise over Q tiles), not just batch/head
  - Loopless causal masking inside each tile via compile-time flag
  - GQA/MQA: single K/V head is shared across multiple Q heads

Supported:
  - bfloat16 / float16
  - head dim: 16, 32, 64, 128  (compile-time constant BLOCK_D)
  - causal masking
  - MQA / GQA (kv_heads < q_heads, q_heads % kv_heads == 0)
"""

import math
import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Triton kernel
# ---------------------------------------------------------------------------

@triton.jit
def _flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    Lse_ptr,            # log-sum-exp saved for backward (optional, pointer may be None)
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_on, stride_od,
    B, H_q, H_kv,       # batch, q-heads, kv-heads
    N_q, N_kv,          # sequence lengths
    scale,              # 1/sqrt(d)
    BLOCK_M: tl.constexpr,   # tile size along Q sequence dim
    BLOCK_N: tl.constexpr,   # tile size along K/V sequence dim
    BLOCK_D: tl.constexpr,   # head dimension (must equal actual head dim)
    IS_CAUSAL: tl.constexpr,
):
    """
    Grid: (cdiv(N_q, BLOCK_M), B * H_q)
    Each program handles one BLOCK_M strip of queries for one (batch, head) pair.
    """
    # ---- identify this program ----
    pid_m  = tl.program_id(0)          # which Q-tile
    pid_bh = tl.program_id(1)          # combined batch × head index
    pid_b  = pid_bh // H_q
    pid_h  = pid_bh  % H_q
    pid_hkv = pid_h // (H_q // H_kv)   # GQA: contiguous grouping (matches repeat_interleave)

    # ---- base offsets into HBM ----
    Q_base   = Q_ptr   + pid_b * stride_qb + pid_h   * stride_qh
    K_base   = K_ptr   + pid_b * stride_kb + pid_hkv * stride_kh
    V_base   = V_ptr   + pid_b * stride_vb + pid_hkv * stride_vh
    Out_base = Out_ptr + pid_b * stride_ob + pid_h   * stride_oh

    # ---- row indices for this Q-tile ----
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    # ---- load Q block (BLOCK_M × BLOCK_D) ----
    q_mask = offs_m[:, None] < N_q
    q = tl.load(
        Q_base + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd,
        mask=q_mask, other=0.0
    ).to(tl.float32)

    # ---- online-softmax running stats ----
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)  # row max
    l_i = tl.zeros((BLOCK_M,),              dtype=tl.float32)  # row sum
    acc = tl.zeros((BLOCK_M, BLOCK_D),      dtype=tl.float32)  # output accumulator

    # ---- determine how many K/V tiles to iterate ----
    if IS_CAUSAL:
        # For causal: query at position i only attends to keys 0..i
        # Last relevant kv tile index is the one containing the last query in this tile
        last_q = tl.minimum((pid_m + 1) * BLOCK_M, N_q) - 1
        kv_end = tl.cdiv(last_q + 1, BLOCK_N)
    else:
        kv_end = tl.cdiv(N_kv, BLOCK_N)

    # ---- iterate over K/V tiles ----
    for start_n in range(0, kv_end):
        offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # load K block (BLOCK_N × BLOCK_D)
        k_mask = offs_n[:, None] < N_kv
        k = tl.load(
            K_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=k_mask, other=0.0
        ).to(tl.float32)

        # load V block (BLOCK_N × BLOCK_D)
        v = tl.load(
            V_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=k_mask, other=0.0
        ).to(tl.float32)

        # QK^T  (BLOCK_M × BLOCK_N)
        qk = tl.dot(q, tl.trans(k)) * scale

        # Mask out-of-bounds and causal positions with -inf so tl.max is correct
        qk = tl.where(offs_n[None, :] < N_kv, qk, float("-inf"))
        if IS_CAUSAL:
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))

        # --- online softmax update ---
        m_ij  = tl.max(qk, axis=1)                        # (BLOCK_M,)
        m_new = tl.maximum(m_i, m_ij)

        # Guard against NaN: when m_i or m_ij == -inf (fully masked rows/tiles),
        # the subtraction -inf - (-inf) = NaN. Treat those as 0 contribution.
        alpha = tl.where(m_i   > float("-inf"), tl.exp(m_i   - m_new), 0.0)
        beta  = tl.where(m_ij  > float("-inf"), tl.exp(m_ij  - m_new), 0.0)

        # p: re-centre per row; rows with m_ij=-inf contribute 0 via beta gate above
        p = tl.exp(qk - tl.where(m_ij > float("-inf"), m_ij, 0.0)[:, None]) * beta[:, None]
        # Zero out padding/masked positions explicitly
        p = tl.where(offs_n[None, :] < N_kv, p, 0.0)
        if IS_CAUSAL:
            p = tl.where(offs_m[:, None] >= offs_n[None, :], p, 0.0)

        l_i = alpha * l_i + tl.sum(p, axis=1)
        acc = alpha[:, None] * acc + tl.dot(
            p.to(tl.float16), v.to(tl.float16), out_dtype=tl.float32
        )
        m_i = m_new

    # ---- finalise: divide by running sum ----
    acc = acc / l_i[:, None]

    # ---- optional: save log-sum-exp for backward ----
    if Lse_ptr is not None:
        lse = m_i + tl.log(l_i)
        lse_base = Lse_ptr + pid_b * H_q * N_q + pid_h * N_q
        tl.store(lse_base + offs_m, lse, mask=offs_m < N_q)

    # ---- write output ----
    out_mask = offs_m[:, None] < N_q
    tl.store(
        Out_base + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od,
        acc.to(tl.float16),
        mask=out_mask
    )


# ---------------------------------------------------------------------------
# Python wrapper
# ---------------------------------------------------------------------------

def flash_attn_op(
    query:  torch.Tensor,
    key:    torch.Tensor,
    value:  torch.Tensor,
    causal: bool = False,
    save_lse: bool = False,
):
    """
    Drop-in replacement for torch.nn.functional.scaled_dot_product_attention.

    Args:
        query:  (B, H_q,  N,  D)  – float16 or bfloat16
        key:    (B, H_kv, N,  D)  – H_kv divides H_q  (GQA/MQA supported)
        value:  (B, H_kv, N,  D)
        causal: bool, whether to apply causal (lower-triangular) mask
        save_lse: bool, return (output, lse) tuple if True

    Returns:
        output (B, H_q, N, D) in same dtype as inputs.
        If save_lse=True, returns (output, lse) where lse is (B, H_q, N).
    """
    assert query.is_cuda, "FlashAttention requires CUDA tensors"
    assert query.dtype in (torch.float16, torch.bfloat16), \
        f"Expected float16/bfloat16, got {query.dtype}"

    B, H_q, N_q, D = query.shape
    _, H_kv, N_kv, _ = key.shape

    assert H_q % H_kv == 0, f"q_heads ({H_q}) must be divisible by kv_heads ({H_kv})"
    assert D in (16, 32, 64, 128), f"Head dim {D} not supported (need 16/32/64/128)"

    # Make tensors contiguous for predictable strides
    query = query.contiguous()
    key   = key.contiguous()
    value = value.contiguous()

    output = torch.empty_like(query)
    lse    = torch.empty(B, H_q, N_q, dtype=torch.float32, device=query.device) \
             if save_lse else None

    scale = 1.0 / math.sqrt(D)

    # Tile sizes – tuned for A100 with head_dim 64
    BLOCK_M = 128
    BLOCK_N = 64

    grid = (triton.cdiv(N_q, BLOCK_M), B * H_q)

    # Cast to float16 storage for Triton dot (kernel upcasts internally)
    q16 = query.to(torch.float16)
    k16 = key.to(torch.float16)
    v16 = value.to(torch.float16)

    _flash_attn_fwd_kernel[grid](  # type: ignore[index]
        q16, k16, v16, output,
        lse,
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        key.stride(0),   key.stride(1),   key.stride(2),   key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0),output.stride(1),output.stride(2),output.stride(3),
        B, H_q, H_kv, N_q, N_kv,
        scale,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=D,
        IS_CAUSAL=causal,
        num_warps=4,    # type: ignore[call-arg]
        num_stages=2,   # type: ignore[call-arg]
    )

    if save_lse:
        return output.to(query.dtype), lse
    return output.to(query.dtype)


# ---------------------------------------------------------------------------
# Quick self-test (run with: python reference_flash_attn.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    B, H, N, D = 2, 4, 512, 64
    q = torch.randn(B, H, N, D, dtype=torch.float16, device="cuda")
    k = torch.randn(B, H, N, D, dtype=torch.float16, device="cuda")
    v = torch.randn(B, H, N, D, dtype=torch.float16, device="cuda")

    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    got_out = flash_attn_op(query=q, key=k, value=v, causal=False)
    got = got_out[0] if isinstance(got_out, tuple) else got_out

    max_err = (ref.float() - got.float()).abs().max().item()
    print(f"[standard] max_err = {max_err:.2e}  {'PASS' if max_err < 1e-2 else 'FAIL'}")

    ref_c = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    got_c_out = flash_attn_op(query=q, key=k, value=v, causal=True)
    got_c = got_c_out[0] if isinstance(got_c_out, tuple) else got_c_out
    max_err_c = (ref_c.float() - got_c.float()).abs().max().item()
    print(f"[causal]   max_err = {max_err_c:.2e}  {'PASS' if max_err_c < 1e-2 else 'FAIL'}")