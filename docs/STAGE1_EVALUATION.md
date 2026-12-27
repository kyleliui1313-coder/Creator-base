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

## Profiling a slow episode

Replay E episode 17 (the eighteenth start) with the same weights, ordered
vocabulary, original seed and connector assets. Append these arguments to
`python -m creator_base.cli eval-stage1-rollout` with your checkpoint, part bank,
LDraw and connector paths. Use a fresh export directory for each configuration.

```text
--device cpu --vocab-order freq --max-vocab-parts 512 --seed 42
--episode-start 17 --episodes 1 --steps 20 --num-loops 2
--strict-only --no-compliance-settling --require-compatible-contact
--adaptive-search --top-a 1 --adaptive-max-a 4
--vocab-repeat-penalty 1 --vocab-temperature 0
--export-dir runs/e-replay --trace-steps --out-json runs/e-replay/report.json
```

- Episode IDs start at zero. To resume the remaining three episodes of a
  20-episode run after ep16, use `--episode-start 17 --episodes 3`. Each start
  retains its original seed and RNG stream. Completed action files are
  replaced atomically. The JSON report covers only the requested range.
- The trace records start, sampled candidate and end events. Inspect the last
  line of `strict/trace_ep17.jsonl` during a long step. Counters reset each
  step. Tier timing starts at the first candidate. Occupancy time is included
  in solid time. Peak RSS is a process high-water mark where available.
- For a bounded diagnostic run add `--max-model-candidates 48`. The default
  search remains unlimited by this option. The cap counts distinct model
  proposals per step after deduplication and failed-action filtering. It is
  not a wall-clock timeout. If additional proposals would exceed the cap,
  the episode ends without fallback. Check `budget_exhausted_steps` before
  comparing completion rates. Truncated episodes count as incomplete.
- `precheck_incompatible_count` reports candidates without a possible Pilot
  connection before checking geometry. This optimization requires complete
  port maps, strict compatible contact and disabled settling. Rejection
  categories can change while accepted poses stay the same.

The verifier keeps its original 0.05 mm tolerance and grid pitch. For inferred
placements, broad-phase overlap only orders the neighbours. A collision is
conclusive only after the existing pair verifier runs. Diagnostics still scan
all neighbours. Fast rejects can have partial collision lists and penetration
depths. Successful placements retain all supports in their original order.
