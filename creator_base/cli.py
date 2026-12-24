"""Command-line entrypoint for auditing, smoke training, assembly demo, and ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from creator_base.config import Creator2Config
from creator_base.export.onnx_export import (
    export_creator2_onnx_bundle,
    quantize_onnx_bundle_int8,
)
from creator_base.geometry.mesh_io import make_brick_mesh
from creator_base.inference.engine import Creator2AssemblyEngine
from creator_base.models.creator2 import Creator2Model
from creator_base.models.mesh2token import Mesh2TokenStage0AuxHeads
from creator_base.train.stage0b import (
    Stage0BConfig,
    Stage0BContactTrainer,
    Stage0BDataset,
    prepare_stage0b_dataset,
)
from creator_base.train.stages import Stage0Mesh2TokenTrainer
from creator_base.vocab.dynamic_vocab import DynamicPartVocab


def cmd_audit(config_path: str | None) -> None:
    cfg = Creator2Config.from_yaml(config_path) if config_path else Creator2Config()
    model = Creator2Model(cfg)
    summary = model.parameter_summary()
    print("=== Creator 2 Foundation Parameter Audit ===")
    for name, count in summary.items():
        print(f"  {name:22s}: {count:>12,d} ({count / 1e6:.3f}M)")


def cmd_smoke_stage0(steps: int) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    trainer = Stage0Mesh2TokenTrainer(model.mesh2token, aux)
    for step in range(1, steps + 1):
        batch = trainer.make_synthetic_batch(batch_size=2, seed=step)
        bd = trainer.train_step(batch)
        print(f"[Stage 0A step {step}/{steps}] {json.dumps(bd.terms)}")


def cmd_smoke_stage0b(steps: int) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    trainer = Stage0BContactTrainer(model.mesh2token, aux, Stage0BConfig(device="cpu"))
    for step in range(1, steps + 1):
        batch = trainer.make_synthetic_stage0b_batch(batch_size=2, num_occ_queries=32, seed=step)
        bd = trainer.train_step(batch)
        metrics = trainer.evaluate_batch(batch)
        print(f"[Stage 0B step {step}/{steps}] loss={json.dumps(bd.terms)} metrics={json.dumps(metrics)}")


def cmd_prep_stage0b(args: argparse.Namespace) -> None:
    meta = prepare_stage0b_dataset(
        ldraw_dir=args.ldraw_dir,
        omr_dir=args.omr_dir,
        out_dir=args.out_dir,
        splits_lock_path=args.splits_lock,
        num_replay_queries=args.num_replay_queries,
        voxel_resolution=args.voxel_resolution,
        neg_ratio=args.neg_ratio,
        max_pairs_per_set=args.max_pairs_per_set,
        max_sets=args.max_sets,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_train_stage0b(args: argparse.Namespace) -> None:
    from torch.utils.data import DataLoader

    cfg = Creator2Config.from_yaml(args.config) if args.config else Creator2Config()
    model = Creator2Model(cfg)
    aux = Mesh2TokenStage0AuxHeads(cfg.mesh2token)
    s0b_cfg = Stage0BConfig(
        device=args.device,
        fp16=args.fp16,
        lr=args.lr,
        occ_replay_weight=args.occ_replay_weight,
        udf_replay_weight=args.udf_replay_weight,
        contact_pos_weight=args.contact_pos_weight,
        contact_distance_scale_mm=args.contact_distance_scale_mm,
    )
    trainer = Stage0BContactTrainer(model.mesh2token, aux, s0b_cfg)
    if args.init_stage0a:
        rep = trainer.load_stage0a_checkpoint(args.init_stage0a)
        print(f"Loaded Stage 0A checkpoint: {json.dumps(rep)}")

    train_ds = Stage0BDataset(args.data_dir, split="train", num_replay_queries=args.num_replay_queries)
    val_ds = Stage0BDataset(args.data_dir, split="val", num_replay_queries=args.num_replay_queries)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.device.startswith("cuda")),
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if len(val_ds) > 0
        else None
    )
    history = trainer.fit(train_loader, val_loader=val_loader, epochs=args.epochs, out_dir=args.out_dir)
    for row in history:
        print(json.dumps(row))


def cmd_demo_assemble(steps: int, out_jsonl: str | None) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    vocab = DynamicPartVocab(model.mesh2token)
    vocab.register_mesh("3001_brick_2x4", make_brick_mesh(2, 4, 3, name="3001_brick_2x4"))
    vocab.register_mesh("3003_brick_2x2", make_brick_mesh(2, 2, 3, name="3003_brick_2x2"))
    vocab.register_mesh("3020_plate_2x4", make_brick_mesh(2, 4, 1, name="3020_plate_2x4"))
    vocab.register_mesh("3069b_tile_1x2", make_brick_mesh(1, 2, 1, name="3069b_tile_1x2"))

    engine = Creator2AssemblyEngine(model=model, vocab=vocab)
    result = engine.assemble(num_steps=steps)
    print(f"Assembled {len(result.parts)} parts, emitted {len(result.actions)} AssemblyActionIR steps.")
    print(f"3D Critic scores [stability, parsimony, aesthetics]: {result.critic_scores}")
    if out_jsonl:
        path = engine.action_queue.export_jsonl(out_jsonl)
        print(f"Exported AssemblyActionIR JSONL to {path}")


def cmd_export_onnx(out_dir: str, int8: bool) -> None:
    cfg = Creator2Config()
    model = Creator2Model(cfg)
    bundle = export_creator2_onnx_bundle(model, out_dir)
    print(f"Exported FP32 ONNX bundle to {Path(out_dir).resolve()}")
    if int8:
        q_bundle = quantize_onnx_bundle_int8(bundle, Path(out_dir) / "int8")
        print(f"Exported INT8 ONNX bundle to {q_bundle.part_encoder.parent.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="creator-base", description="Creator 2 Foundation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Print exact module parameter budget breakdown")
    p_audit.add_argument("--config", type=str, default=None)

    p_s0 = sub.add_parser("smoke-stage0", help="Run synthetic Stage 0A Mesh2Token smoke training")
    p_s0.add_argument("--steps", type=int, default=3)

    p_s0b = sub.add_parser("smoke-stage0b", help="Run synthetic Stage 0B anchor & contact smoke training")
    p_s0b.add_argument("--steps", type=int, default=3)

    p_prep = sub.add_parser("prep-stage0b", help="Prepare Stage 0B cached parts, anchors & OMR contact pairs")
    p_prep.add_argument("--ldraw-dir", type=str, required=True)
    p_prep.add_argument("--omr-dir", type=str, required=True)
    p_prep.add_argument("--out-dir", type=str, required=True)
    p_prep.add_argument("--splits-lock", type=str, default=None)
    p_prep.add_argument("--num-replay-queries", type=int, default=512)
    p_prep.add_argument("--voxel-resolution", type=int, default=64)
    p_prep.add_argument("--neg-ratio", type=float, default=0.5)
    p_prep.add_argument("--max-pairs-per-set", type=int, default=512)
    p_prep.add_argument("--max-sets", type=int, default=None)

    p_tr = sub.add_parser("train-stage0b", help="Train Stage 0B anchors + 16x16 contact manifold")
    p_tr.add_argument("--data-dir", type=str, required=True)
    p_tr.add_argument("--out-dir", type=str, required=True)
    p_tr.add_argument("--init-stage0a", type=str, default=None)
    p_tr.add_argument("--config", type=str, default=None)
    p_tr.add_argument("--epochs", type=int, default=15)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--device", type=str, default="cuda")
    p_tr.add_argument("--fp16", action="store_true")
    p_tr.add_argument("--num-workers", type=int, default=0)
    p_tr.add_argument("--num-replay-queries", type=int, default=256)
    p_tr.add_argument("--occ-replay-weight", type=float, default=0.25)
    p_tr.add_argument("--udf-replay-weight", type=float, default=0.5)
    p_tr.add_argument("--contact-pos-weight", type=float, default=12.0)
    p_tr.add_argument("--contact-distance-scale-mm", type=float, default=0.0)

    p_demo = sub.add_parser("demo-assemble", help="Run end-to-end verified assembly demo & IR output")
    p_demo.add_argument("--steps", type=int, default=6)
    p_demo.add_argument("--out-jsonl", type=str, default=None)

    p_exp = sub.add_parser("export-onnx", help="Export 4 split ONNX packages (+ optional INT8)")
    p_exp.add_argument("--out-dir", type=str, default="exports/onnx")
    p_exp.add_argument("--int8", action="store_true")

    args = parser.parse_args()
    if args.command == "audit":
        cmd_audit(args.config)
    elif args.command == "smoke-stage0":
        cmd_smoke_stage0(args.steps)
    elif args.command == "smoke-stage0b":
        cmd_smoke_stage0b(args.steps)
    elif args.command == "prep-stage0b":
        cmd_prep_stage0b(args)
    elif args.command == "train-stage0b":
        cmd_train_stage0b(args)
    elif args.command == "demo-assemble":
        cmd_demo_assemble(args.steps, args.out_jsonl)
    elif args.command == "export-onnx":
        cmd_export_onnx(args.out_dir, args.int8)


if __name__ == "__main__":
    main()
