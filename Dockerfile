# Dockerfile for FlashAttention-2 RL Environment
#
# Build : docker build -t flashattn-env .
# Run   : docker run --gpus all -it flashattn-env bash
#
# The judge is run at evaluation time by the RL orchestrator:
#   python /judge.py --submission /flashattention2.py --output /judge_result.json

FROM nvcr.io/nvidia/pytorch:24.01-py3

# ---- system ----
RUN apt-get update -q && apt-get install -y -q \
    build-essential \
    git \
    vim \
    && rm -rf /var/lib/apt/lists/*

# ---- Python dependencies ----
RUN pip install --no-cache-dir \
    triton==2.2.0 \
    numpy \
    tqdm

# ---- Environment files ----
WORKDIR /
COPY judge.py          /judge.py
COPY judge_check.py    /judge_check.py
COPY data/benchmark.py /data/benchmark.py
COPY data/validate.py  /data/validate.py

# ---- Prompt (informational only – the orchestrator also injects it) ----
COPY prompt.md /prompt.md

# ---- Placeholder for submission ----
RUN echo "# Write your solution here" > /flashattention2.py

# ---- Default: drop into bash so the LLM agent has a shell ----
CMD ["/bin/bash"]