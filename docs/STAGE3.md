# Stage 3 online PLACE pilot

This is a **seeded continuation** task. Each group starts from one grounded
target part and the same reference views. The policy sees the seed and images,
not the remaining part list, target role maps or the original assembly order.
The evaluator uses those labels for rendering and reward. Do not compare
seeded completion directly with unseeded generation.

## Inputs

Use the Stage 1 bank and splits corresponding to the Stage 2 checkpoint.
Install the ldraw, vision and export extras and provide the two Pilot weights
in checkpoints/connectors_v2. Use a separate cache for Stage 3. This keeps
the original Stage 2 training cache intact. Paths below are examples.

~~~powershell
python -m creator_base.cli prep-stage2 --stage1-data-dir runs/stage1b_data --omr-dir data/omr --ldraw-dir data/raw/ldraw --out-dir runs/targets3 --num-views 4 --stage3-targets
$common = @('--stage1-data-dir','runs/stage1b_data','--vision-cache-dir','runs/targets3','--ldraw-dir','data/raw/ldraw','--device','cuda','--views','4','--group-size','4','--horizon','4','--seed','42')
python -m creator_base.cli eval-stage3 @common --ckpt runs/stage2/best_stage2.pt --out-dir runs/baseline3 --split val --steps 20
python -m creator_base.cli train-stage3 @common --ckpt runs/stage2/best_stage2.pt --out-dir runs/pilot3 --steps 20
python -m creator_base.cli eval-stage3 @common --ckpt runs/pilot3/last_stage3.pt --out-dir runs/validation3 --split val --steps 20
python -m creator_base.cli export-onnx --ckpt runs/pilot3/last_stage3.pt --int8 --out-dir runs/export3
~~~

Only train sets can supply training prompts and the global candidate vocabulary.
Only entries with real meshes and matching Pilot ports are usable. A scene
needs an eligible seed. Check settings.json for coverage before comparing runs.
Validation and test sets must be disjoint from training. The sampler cycles
through shuffled eligible sets, so always report unique_sets alongside groups.
Use the same settings for paired comparisons. Reserve test for final evaluation.

## What gets optimized

- Each attempt samples a local parent, child part, semantic color, port pair,
  angle mode and zero-displacement gate. Continuous angle and displacement
  residuals use the model prediction. No placement fallback, snap or settling.
  Only PLACE is supported. No removal, replanning or learned stopping yet.
- A rejection consumes an attempt without changing the scene. Occupancy,
  compatibility, support, 0.05 mm verifier checks and final connectivity apply.
  The existing compliant-press-fit regime remains unchanged.
- Terminal visual score combines mean foreground IoU (75%) with correct visible
  semantic colors divided by foreground union (25%). Both use 128-pixel role
  maps and the same camera frame. This is a proxy, not a learned aesthetics score.
- A disconnected, penetrating or unchanged scene earns -1. Otherwise reward is
  accepted fraction plus verifier reward plus visual score. Critic targets are
  accepted fraction, stability and visual score. Watch groups_with_reward_signal
  in summary.json. It is the fraction of groups with nonconstant rewards.
  Equal-reward groups give no relative policy gradient.
- One on-policy update per group. Each action is replayed with its original
  context, normalized trajectory advantage and a KL penalty to the frozen
  starting policy. Single-transition backward bounds activation memory.
  The geometry encoder stays frozen because the bank is cached.
- The last ceil(5% of groups) use straight-through fake weight quantization.
  last_stage3.pt contains restored floating-point weights, not optimizer state.
  Loading it starts a new run and reference policy. It is not an exact resume.
  ORT dynamic INT8 export is separate. Validate it on deployment hardware.

## Acceptance

history.jsonl records per-group acceptance, rejection counts, complete_rate
(all attempted placements accepted), silhouette IoU and training diagnostics.
These trajectories are stochastic. Complete rate does not measure reproduction
of the entire target. Inspect the held-out before/after results and repeat
the Stage 2 visual and blind checks before promoting any weights. No hardware
throughput, generalization or deployment parity claim follows from unit tests.
