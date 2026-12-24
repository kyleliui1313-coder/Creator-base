# PR 3 training on real LDraw parts

Use the original data/raw/ldraw library and full0a manifest and split from the
same library. The parity results are used only for candidate selection and
pilot ordering. The new labels come from the 64-resolution exterior flood
fill and a clipped point-to-triangle UDF. Keep the original cache intact.
Regenerate in a new cache directory if the library or labeling changes.

    .venv/Scripts/python prepare_v2.py --pilot
    .venv/Scripts/python probe_v2.py 3001 2453a 8 32 128
    .venv/Scripts/python prepare_v2.py
    .venv/Scripts/python train_ldraw.py --epochs 20

The full run defaults to data/flood64 and runs/flood64. To continue after
a saved epoch, pass --resume with a higher total epoch count. Per-epoch
train_sample is a fixed sample of up to 256 parts. Best train uses every
training part. All metrics use raw logits at zero and mixed near-surface
and uniform queries. The evaluation uses the same label generator as training.
Pilot parts and their numeric families are kept in training.

Each probe resets the model and uses 1000 AdamW steps at 0.0003, one part
per step for singles and two otherwise. Each part uses fixed 512 surface
points and 512 fixed queries. Held queries are disjoint, 3584 per single
or 512 per part for groups. Output pairs are pooled IoU and clipped UDF
MAE in mm. Equal step budgets do not give equal exposures per part.

The new auxiliary decoder adds a training-only 448-to-256 projection to
the global latent. Older auxiliary checkpoints cannot be resumed here.
The historical parity experiment used a different decoder and sampling
distribution. Do not compare scores across label versions directly.

# Stage 0A CPU pilot

Run from the repository root with Python 3.14 and uv. Replace LDRAW_ROOT
with the folder containing parts/ and p/. Use a fresh output directory
for each dataset or changed sampling policy.

    uv venv
    uv pip install -e ".[ldraw]" pytest
    .venv/Scripts/python prepare_ldraw.py LDRAW_ROOT data/processed
    .venv/Scripts/python train_ldraw.py --data data/processed --epochs 20 --run runs/example
    .venv/Scripts/python train_ldraw.py --data data/processed --epochs 25 --run runs/example --resume
    .venv/Scripts/python -m pytest tests/test_ldraw_stage0.py

Use only trusted local LDraw libraries. Keep source attribution and licenses.
The manifest records failures. Three ray directions must agree at 95% of
4096 random bounding-box queries. Discard disagreements and require at least
64 points of each class. This heuristic cannot guarantee closed solids.
The numeric ID prefix groups suffix variants but cannot eliminate all
geometric duplicates. Keep the cache unchanged when resuming.

Each epoch samples 512 of 2048 surface points per part and 256 queries
per class with replacement for small pools. Evaluation uses 512 fixed
unbalanced queries per part. IoU is pooled over queries at threshold 0.5.
The best checkpoint uses validation IoU. Load its encoder key into Mesh2Token.
The occupancy head now consumes e_part, so previous 256-input auxiliary
checkpoints need a new head. Contact outputs have no supervision here.

Local pilot used 144/17/17 parts. The preliminary unbalanced five-epoch
run used validation BCE for selection. Its test IoU was 0.2359. The
balanced twenty-epoch run selected epoch 4 with validation IoU 0.3555
and test IoU 0.3361 versus 0.2698 for all occupied. The two runs shared
a test split and differed in duration and selection criterion. Reserve
a new independent evaluation set before drawing generalization conclusions.
