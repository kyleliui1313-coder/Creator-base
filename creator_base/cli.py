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
        print(f"[Stage 0 step {step}/{steps}] {json.dumps(bd.terms)}")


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

    p_s0 = sub.add_parser("smoke-stage0", help="Run synthetic Stage 0 Mesh2Token smoke training")
    p_s0.add_argument("--steps", type=int, default=3)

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
    elif args.command == "demo-assemble":
        cmd_demo_assemble(args.steps, args.out_jsonl)
    elif args.command == "export-onnx":
        cmd_export_onnx(args.out_dir, args.int8)


if __name__ == "__main__":
    main()
