# Stage 1 evaluation comparisons

Use the same checkpoint, ordered split, port library and meshes for every run.
For the epoch 6 pose benchmark, pass `--split test --stratified --seed 42 --steps-per-set 4 --max-steps 776 --num-loops 2` to `diagnose-stage1-pose`.
Compare sorted `sample_indices` across reports before interpreting score changes.
These are zero-based source row numbers. Round-robin order differs from the original
global shuffle. Check the evaluated count and skipped rows separately.

For rollout comparisons, use the same `--part-bank` with its sibling `steps_train.pt`.
Pass `--vocab-order freq --max-vocab-parts 512 --episodes 20 --steps 20 --num-loops 2 --seed 42 --strict-only --no-compliance-settling --require-compatible-contact --adaptive-search --top-a 1`.
Check that `vocab_order_used` is `freq`. Use separate export directories and JSON files.
Keep all requested starts for the main comparison. The default report also includes
the buildable subset. With `--buildable-seeds-only`, rates cover only the retained
starts. The original episode IDs and skipped seeds are recorded without replacements.

| Run | --adaptive-max-a | --vocab-repeat-penalty | --vocab-temperature |
| --- | ---: | ---: | ---: |
| A | 1 | 0 | 0 |
| B | 2 | 0 | 0 |
| C | 4 | 0 | 0 |
| D | 4 | 0.5 | 0 |
| E | 4 | 1 | 0 |
| F | 4 | 0.5 | 0.3 |

Compare full episode success, top-four part share, distinct parts, candidates tried
and runtime together. Pair rank follows the single-angle ordering. Angle rank is
within a pair. Joint rank is the position in the expanded list for that search
tier and part. All three ranks start at zero.
