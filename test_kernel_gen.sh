# PROBLEM=./examples/xpu/optimize_01_attention/problem.py
PROBLEM=/home/yangqun/workspace/KernelBench/KernelBench/level1/19_ReLU.py

python -m Fuser.auto_agent \
  --problem $PROBLEM \
  --no-router-cache \
  --verify \
  --ka-model claude-opus-4-6 \
  --ka-workers 1 \
  --ka-rounds 5 \
  --workers 1 \
  --target-platform xpu \
  --router-model claude-opus-4-6 \
  --extract-model claude-opus-4-6 \
  --dispatch-model claude-opus-4-6 \
  --compose-model claude-opus-4-6