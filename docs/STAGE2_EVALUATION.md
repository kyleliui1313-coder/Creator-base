# Stage 2A training and evaluation

Start a new run in a fresh output directory. Provide exactly one of
`--init-stage1 <best_stage1.pt>` or `--resume <last_stage2.pt>`.
Initialization checks the backbone, heads, Mesh2Token and remaining vision tensors
before copying them. The original Stage 1B model can omit the new world pose
projection and training-only auxiliary heads. With pretrained vision enabled,
Stage 1's ConvNeXt weights are ignored.

## Checkpoint selection

Before optimization the trainer evaluates the initial model without images
on the same validation loader used during training. The reference metrics are
focus accuracy, vocabulary Top-1 and pair Top-1. Keep the validation data,
batch size, loop count and optional validation batch limit fixed when resuming.
The baseline and best scores are saved in the checkpoint. Older Stage 2 snapshots
without the baseline can be evaluated if their architecture matches, but cannot
resume training with this selection policy.

| File | Selection |
| --- | --- |
| `last_stage2.pt` | Latest completed epoch |
| `best_visual_stage2.pt` | Highest mean of the three decisions with images |
| `best_stage2.pt` | Highest mean across all six decisions, subject to the no-image gate |

By default each no-image metric must remain within 2 percentage points of its
initial value or improve. Set `--max-noimg-drop` as an absolute fraction and
keep it fixed on resume. If every epoch fails the gate, the run produces no
combined best file. Inspect `noimg_retained`, `baseline_noimg_*`, `val_noimg_*`,
`visual_score` and `combined_score` in `history.jsonl`. Image lift is diagnostic
only. These metrics measure single decisions with teacher forcing. Check
autonomous rollouts separately before promotion.

## Visual Lift

Run `eval-stage2-visual-lift` on val or test. The audit compares true images,
no image, camera only, unrelated images, same dominant color distractors and
geometrically corrupted images. Camera only uses a constant normalized zero
frame through the vision path to retain the camera and mode inputs. Wrong images
keep the true camera and view indices. The same-color control requires a
different set in the split with the same explicit dominant LDraw color.
Colors 16 and 24 cannot establish this match.

Check `control_coverage` for eligible step counts. Same-color lift compares the
matched subset against its own true-image result in `same_palette_matched_true`.
Unavailable comparisons produce JSON null. For a full audit omit `--max-batches`.
The default dataset supplies target views only. The engine's optional current
render callback needs separate paired training and evaluation before drawing
conclusions about visual error correction.

## Stage 2A v2 Anti-Overfit & Phase 2 Unfreeze Controls

To prevent Phase 2 joint unfreezing from shattering Stage 1 retrieval geometry or
memorizing fixed rendered views:

- **Independent Phase 2 LR & Warmup**: `train-stage2` transitions Phase 1 (`warmup`)
  into Phase 2 (`joint`) with gentler base LRs (`--joint-muon-lr 8e-4`,
  `--joint-adamw-lr 5e-5`, `--joint-vision-backbone-lr 3e-5`) and an independent
  linear warmup (`--joint-warmup-steps 500`) before cosine decay. Resuming an older
  checkpoint applies current CLI LRs/weight decay cleanly, and `--reset-optimizer-on-resume`
  restarts Phase 2 from a saved warmup/joint checkpoint with fresh optimizer state and
  full secondary warmup while preserving the Stage 1 blind baseline.
- **Single-Pass 100%-Coverage View Mixing**: `--mix-single-view` permutes the full
  dataset once per epoch (`_UnifiedMixedViewBatchSampler`) and selects V=1 vs V=4 per
  batch (`--single-view-prob 0.25`), covering 100% of unique samples with 0 duplicates.
- **Regularization & Online Augmentation**: `--weight-decay 0.05`,
  padding-aware `--label-smoothing 0.05` (training only; evaluation CE stays unsmoothed),
  and geometry-preserving GPU photometric jitter + Random Erasing (`--image-aug`).
- **Visual Pathway Diagnostics**: Validation logs `val_lift_color_acc`,
  `val_lift_vocab_top5`, and eval-only `val_local_to_vis_attn` (mean local-to-vision
  attention mass across backbone layers) to track whether the visual pathway opens.
- **Ampere/Ada Precision**: `--bf16` enables native BF16 autocast without `GradScaler`
  (ideal for L4/A100), alongside automatic TF32 matmul acceleration on CUDA.
- **Explicit 3D→2D Feature Lifting & True Frontier `anchor_uv`**: `Stage2VisionDataset`
  and `Creator2Model.forward_step` project placed 3D parts onto the `40×40` high-res
  pyramid via exact pinhole camera geometry, supplying true active-frontier `anchor_uv`
  to `PoseFreeDeformableFoveation` and injecting depth-weighted multi-view visual
  features into `local_tokens` through a zero-initialized residual (`vis_lift_proj`,
  exact 0 in blind-box / wild-camera mode and at Stage 1B init).
- **Non-Cheatable Pure-Vision Auxiliary Heads (0 Inference Params)**: `PureVisionAuxHeads`
  predicts set-level Part Bag-of-Words (`vis_bow_f1`, `vis_bow_recall20`), 8-class color
  distribution (`vis_dom_color_acc`, `vis_color_l1`), and yaw-invariant 3D bbox extents
  (`vis_bbox_mae_mm`) strictly from `vision_tokens` with zero 3D prefix input
  (`--vis-aux-weight 0.5`). Use `--max-train-batches` for rapid A/B visual-lift audits.
