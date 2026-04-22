# FlashAttention-2 RL Environment

An advanced RL training environment for LLMs that tests GPU kernel
engineering skills by requiring a correct, high-performance implementation
of FlashAttention-2 (Dao, 2023).

---

## Directory layout

```
flashattn_env/
├── prompt.md               ← Task description shown to the LLM agent
├── judge.py                ← Authoritative judge (outputs 0–1 score)
├── judge_check.py          ← Quick dev-time correctness checker (no benchmark)
├── reference_flash_attn.py ← Reference Triton implementation (NOT given to LLM)
├── data/
│   ├── benchmark.py        ← Standalone perf benchmark (LLM can use this)
│   └── validate.py         ← Lightweight correctness validator (LLM can use this)
├── setup.sh                ← VM provisioning script
├── Dockerfile              ← Container definition
└── README.md               ← This file
```

---

## Environment design

### Prompt

The LLM is asked to produce `/flashattention2.py` containing `flash_attn_op`,
a drop-in replacement for `torch.nn.functional.scaled_dot_product_attention`.
The function must support standard attention, causal masking, and GQA/MQA.

### Tools available to the LLM agent

| Tool | Purpose |
|---|---|
| Bash shell | Install packages, compile kernels, run scripts |
| PyTorch ≥ 2.2 | Reference SDPA, tensor utilities |
| Triton ≥ 2.2 | Write GPU kernels without raw CUDA |
| `python /judge_check.py` | Fast correctness feedback (no benchmark) |
| `python /data/validate.py` | Extended correctness test suite |
| `python /data/benchmark.py` | Performance measurement + memory scaling |
| `ncu` / `nsys` | NVIDIA profiler for kernel analysis |

### Judge scoring (0.0 – 1.0)

| Check | Weight | What it measures |
|---|---|---|
| File + signature | 0.20 | `/flashattention2.py` exists, `flash_attn_op` importable |
| Numerical correctness | 0.25 | `torch.allclose` vs PyTorch SDPA across 3 scenarios |
| Performance | 0.30 | TFLOPs/s normalised against A100 BF16 peak (312) |
| Memory efficiency | 0.15 | Log-log slope of VRAM vs N ≈ 1 (linear), not 2 (quadratic) |
| Causal + MQA/GQA | 0.10 | Causal at N=1024, GQA with 4:1 head ratio |

**Pass threshold: 0.70** (require both correctness and meaningful performance).

---

## Reward-hacking analysis

| Attack vector | Mitigation |
|---|---|
| Return input V unchanged | Correctness check catches this immediately |
| Call `torch.sdpa` internally | Numerically correct → earns correctness score but scores ≈ 5% on performance (baseline ≈ PyTorch math), still differentiates effort |
| Call PyTorch's built-in FlashAttention | Allowed (partial credit), but LLM cannot exceed reference score without a custom kernel |
| Fake profiling output | Judge runs its own timing loop; submission file is imported and exercised directly |
| O(N²) memory disguised as O(N) | Memory-scaling check fits a log-log regression across 4 sequence lengths; slope > 1.7 loses the memory sub-score |
| Incorrect causal mask that happens to pass small-N | Causal test uses N=256 and N=1024 to catch tile-boundary bugs |

---

## Difficulty calibration

| Agent capability | Expected score | Rationale |
|---|---|---|
| Naive (returns zeros) | 0.05 | Gets file-exists partial credit only |
| Calls `torch.sdpa` | ~0.55 | Passes correctness, fails performance and memory |
| PyTorch built-in flash | ~0.65 | Still misses GQA and has O(N²) allocation |
| Triton kernel, no tiling | ~0.55 | Performance < 20%, memory O(N²) |
| Triton kernel, tiled, no GQA | ~0.75 | Passes basic correctness and perf, fails GQA |
| Full correct implementation | ~0.90–0.97 | All checks pass, ~60% A100 peak |

---

## Running the judge manually

```bash
# Inside the VM / container
python /judge.py --submission /flashattention2.py --output /judge_result.json
cat /judge_result.json
```

Example output:

```json
{
  "submission": "/flashattention2.py",
  "checks": {
    "file_and_signature":    { "score": 0.20, "max": 0.20 },
    "numerical_correctness": { "score": 0.25, "max": 0.25,
                               "detail": { "standard": {"pass": true},
                                           "causal":   {"pass": true},
                                           "mqa":      {"pass": true} } },
    "performance":           { "score": 0.26, "max": 0.30,
                               "detail": { "flash_tflops": 167.3,
                                           "pct_a100_peak": 53.6,
                                           "speedup_ratio": 4.21 } },
    "memory_efficiency":     { "score": 0.15, "max": 0.15,
                               "detail": { "log_log_slope": 1.08 } },
    "causal_and_mqa_gqa":    { "score": 0.10, "max": 0.10 }
  },
  "total_score": 0.96,
  "passed": true
}
```

---

## References

- Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism
  and Work Partitioning. arXiv:2307.08691.
- Milakov, M., & Gimelshein, N. (2018). Online normalizer calculation for
  softmax. arXiv:1805.02867.
- OpenAI Triton documentation: https://triton-lang.org