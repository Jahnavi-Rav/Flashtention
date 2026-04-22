#!/usr/bin/env bash
# setup.sh – Provision the FlashAttention-2 RL environment inside the VM.
#
# Assumes: Ubuntu 22.04, CUDA 12.1 driver installed, Python 3.10
# Run as root (or with sudo) once at VM boot time.

set -euo pipefail

echo "=== FlashAttention-2 RL Environment Setup ==="

# ---- Python dependencies ----
pip install --quiet --upgrade pip
pip install --quiet \
    torch==2.2.0 \
    torchvision \
    triton==2.2.0 \
    numpy \
    tqdm

echo "✓ Python packages installed"

# ---- Copy data/ scripts to /data/ ----
mkdir -p /data
cp "$(dirname "$0")/data/benchmark.py" /data/benchmark.py
cp "$(dirname "$0")/data/validate.py"  /data/validate.py
echo "✓ Benchmark and validation scripts placed in /data/"

# ---- Copy judge_check.py to / ----
cp "$(dirname "$0")/judge_check.py" /judge_check.py
echo "✓ Quick-check script placed at /judge_check.py"

# ---- Copy judge to / ----
cp "$(dirname "$0")/judge.py" /judge.py
echo "✓ Judge placed at /judge.py"

# ---- Verify CUDA ----
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available!"
print(f"✓ CUDA OK: {torch.cuda.get_device_name(0)}")
EOF

echo ""
echo "=== Environment ready ==="
echo ""
echo "The LLM agent should write its solution to: /flashattention2.py"
echo "Quick check : python /judge_check.py"
echo "Benchmark   : python /data/benchmark.py"
echo "Full judge  : python /judge.py  (writes result to /judge_result.json)"
echo ""