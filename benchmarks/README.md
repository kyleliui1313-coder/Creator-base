# Creator-Base Inference-Time Scaling Benchmarks

Standardized, reproducible zero-retraining inference-time scaling benchmarks for any trained Creator 2 checkpoint (`total_inference = 39,007,765 <= 40M`, strict `0.05 mm` `PhysicsVerifier`, zero fallbacks, zero compliance settling).

## 1. Backbone Recurrence Depth Curve (`num_loops in {1, 2, 3, 4}`)

Evaluates accuracy (L2 / L2 Top-4 / L3 Top-1 / L4 full model) vs single-step P50/P95 latency (ms) on the canonical stratified test split (`seed=42`, `steps_per_set=4`, `max_steps=776`):

```bash
python benchmarks/inference_scaling.py \
  --ckpt checkpoints/stage1b_v1/best_stage1.pt \
  --data-dir runs/stage1b_data \
  --ldraw-dir data/raw/ldraw \
  --connector-dir checkpoints/connectors_v2 \
  --mode loops \
  --loops 1 2 3 4 \
  --pose-max-steps 776 \
  --out-dir runs/scaling_loops_stage1b_v1 \
  --resume
```

## 2. Strict Closed-Loop Search Budget × Top-A Pareto Frontier (`20-step` & `50-step`)

Sweeps `max_candidates in {8, 16, 32, 64, 128}` × `Top-A in {1, 2, 4}` for 20-step and 50-step strict closed-loop rollouts, automatically tracking full/buildable success rate, distinct part count, P50/P95 step latency (ms), candidate evaluations, budget hits, and Pareto optimality:

```bash
python benchmarks/inference_scaling.py \
  --ckpt checkpoints/stage1b_v1/best_stage1.pt \
  --data-dir runs/stage1b_data \
  --ldraw-dir data/raw/ldraw \
  --connector-dir checkpoints/connectors_v2 \
  --mode pareto \
  --rollout-steps 20 50 \
  --max-candidates 8 16 32 64 128 \
  --top-a-values 1 2 4 \
  --episodes 20 \
  --pareto-num-loops 2 \
  --vocab-order freq \
  --max-vocab-parts 512 \
  --vocab-repeat-penalty 0.5 \
  --out-dir runs/scaling_pareto_stage1b_v1 \
  --resume
```

## 3. One-Command Combined Sweep

Pass `--mode all` to run both sweeps and write `scaling_report.json` and `scaling_summary.md` under `--out-dir`. Per-cell results are cached in `<out-dir>/cells/` so interrupted runs can resume cleanly with `--resume`.
