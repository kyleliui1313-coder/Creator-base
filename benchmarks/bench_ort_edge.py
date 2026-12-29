"""Benchmark Creator 2 edge inference: PyTorch FP32 vs ONNX Runtime FP32 vs INT8.

Outputs:
  1. End-to-end single-step latency breakdown (Mesh2Token, VisionStem, Backbone Prelude,
     Backbone Core per-loop, ActionHeads/Coda, ContactHead, PhysicsVerifier) across
     PyTorch FP32, ORT FP32, and ORT INT8.
  2. FP32 vs INT8 numerical accuracy and discrete/geometric action consistency report.
  3. Structured JSON report for reproducible regression tracking.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from creator_base.config import Creator2Config
from creator_base.inference.ort_backend import (
    ORTCreator2Backend,
    compare_fp32_vs_int8,
    profile_ort_step_latency,
    profile_pytorch_step_latency,
)
from creator_base.models.creator2 import Creator2Model


def _load_model(checkpoint: Path | None) -> Creator2Model:
    model = Creator2Model(Creator2Config()).eval()
    if checkpoint is not None:
        ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        # Support checkpoints saved prior to zero-initialized Stage 2 bridge & VisionStem layers.
        for parent_name, parent_mod, attrs in (
            ("backbone", model.backbone, ("world_pose_proj", "vis_lift_norm", "vis_lift_proj")),
            ("vision_stem", model.vision_stem, ("edge_80_to_40", "plucker_proj", "cross_view_attn")),
            ("heads.vocab_color", model.heads.vocab_color, ("vis_xattn",)),
        ):
            for attr in attrs:
                mod = getattr(parent_mod, attr)
                for k, value in mod.state_dict().items():
                    full_k = f"{parent_name}.{attr}.{k}"
                    if full_k not in state:
                        state[full_k] = value
        model.load_state_dict(state, strict=False)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Creator 2 ONNX Runtime Edge Latency & FP32/INT8 Parity Benchmark")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional trained .pt checkpoint path")
    parser.add_argument("--export-dir", type=Path, default=Path("runs/ort_edge_bench"), help="ONNX export cache dir")
    parser.add_argument("--provider", type=str, default="cpu", help="ORT provider: cpu | cuda | dml | auto")
    parser.add_argument("--num-loops", type=int, default=2, help="Recurrent Core loop count R in {1..4}")
    parser.add_argument("--local-parts", type=int, default=32, help="Active local window length L")
    parser.add_argument("--vocab-size", type=int, default=512, help="Dynamic vocabulary size")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=10, help="Timed iterations per backend")
    parser.add_argument("--consistency-samples", type=int, default=8, help="Samples for FP32 vs INT8 parity")
    parser.add_argument("--threads", type=int, default=None, help="Optional intra_op_num_threads")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report to this path")
    args = parser.parse_args()

    model = _load_model(args.checkpoint)
    params = model.parameter_summary()

    fp32_be = ORTCreator2Backend.from_model(
        model,
        args.export_dir,
        precision="fp32",
        provider=args.provider,
        local_parts_export_len=args.local_parts,
        reuse_existing=False if args.checkpoint is not None else True,
        intra_op_num_threads=args.threads,
    )
    int8_be = ORTCreator2Backend.from_model(
        model,
        args.export_dir,
        precision="int8",
        provider=args.provider,
        local_parts_export_len=args.local_parts,
        reuse_existing=False if args.checkpoint is not None else True,
        intra_op_num_threads=args.threads,
    )

    pt_lat = profile_pytorch_step_latency(
        model,
        num_loops=args.num_loops,
        local_parts_len=args.local_parts,
        vocab_size=args.vocab_size,
        warmup=args.warmup,
        num_runs=args.runs,
        seed=args.seed,
    )
    fp32_lat = profile_ort_step_latency(
        fp32_be,
        num_loops=args.num_loops,
        local_parts_len=args.local_parts,
        vocab_size=args.vocab_size,
        warmup=args.warmup,
        num_runs=args.runs,
        seed=args.seed,
    )
    int8_lat = profile_ort_step_latency(
        int8_be,
        num_loops=args.num_loops,
        local_parts_len=args.local_parts,
        vocab_size=args.vocab_size,
        warmup=args.warmup,
        num_runs=args.runs,
        seed=args.seed,
    )
    consistency = compare_fp32_vs_int8(
        fp32_be,
        int8_be,
        pytorch_model=model,
        num_samples=args.consistency_samples,
        num_loops=args.num_loops,
        local_parts_len=args.local_parts,
        vocab_size=args.vocab_size,
        seed=args.seed,
    )

    report = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "parameter_summary": params,
        "providers": {
            "ort_fp32": fp32_be.provider_info(),
            "ort_int8": int8_be.provider_info(),
        },
        "latency_breakdown_ms": {
            "pytorch_fp32": pt_lat.to_dict(),
            "ort_fp32": fp32_lat.to_dict(),
            "ort_int8": int8_lat.to_dict(),
        },
        "speedups_vs_pytorch_online_p50": {
            "ort_fp32": round(pt_lat.online_step_p50_ms / max(fp32_lat.online_step_p50_ms, 1e-6), 3),
            "ort_int8": round(pt_lat.online_step_p50_ms / max(int8_lat.online_step_p50_ms, 1e-6), 3),
        },
        "fp32_vs_int8_consistency": consistency.to_dict(),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf8")

    print("=== Creator 2 Edge Latency Breakdown (ms) ===")
    header = f"{'Stage':28s} | {'PyTorch FP32':>12s} | {'ORT FP32':>10s} | {'ORT INT8':>10s}"
    print(header)
    print("-" * len(header))
    rows = [
        ("Mesh2Token (offline/part)", pt_lat.mesh2token_ms, fp32_lat.mesh2token_ms, int8_lat.mesh2token_ms),
        ("VisionStem Encoder (once)", pt_lat.vision_encoder_ms, fp32_lat.vision_encoder_ms, int8_lat.vision_encoder_ms),
        ("VisionStem Foveation", pt_lat.vision_foveation_ms, fp32_lat.vision_foveation_ms, int8_lat.vision_foveation_ms),
        ("Backbone Prelude (2L)", pt_lat.backbone_prelude_ms, fp32_lat.backbone_prelude_ms, int8_lat.backbone_prelude_ms),
        ("Backbone Core / loop (4L)", pt_lat.backbone_core_mean_loop_ms, fp32_lat.backbone_core_mean_loop_ms, int8_lat.backbone_core_mean_loop_ms),
        (f"Backbone Core x{args.num_loops} total", pt_lat.backbone_core_total_ms, fp32_lat.backbone_core_total_ms, int8_lat.backbone_core_total_ms),
        ("ActionHeads + Coda (2L)", pt_lat.action_heads_coda_ms, fp32_lat.action_heads_coda_ms, int8_lat.action_heads_coda_ms),
        ("ContactManifoldHead", pt_lat.contact_head_ms, fp32_lat.contact_head_ms, int8_lat.contact_head_ms),
        ("PhysicsVerifier (0.05mm)", pt_lat.physics_verifier_ms, fp32_lat.physics_verifier_ms, int8_lat.physics_verifier_ms),
        ("Online Step P50", pt_lat.online_step_p50_ms, fp32_lat.online_step_p50_ms, int8_lat.online_step_p50_ms),
        ("Online Step P95", pt_lat.online_step_p95_ms, fp32_lat.online_step_p95_ms, int8_lat.online_step_p95_ms),
    ]
    for label, a, b, c in rows:
        print(f"{label:28s} | {a:12.2f} | {b:10.2f} | {c:10.2f}")
    print("\n=== FP32 vs INT8 Consistency ===")
    print(f"Bundle size: FP32 {consistency.fp32_bundle_mb:.2f} MB -> INT8 {consistency.int8_bundle_mb:.2f} MB ({consistency.compression_ratio:.2f}x)")
    for k, v in consistency.action_consistency.items():
        print(f"  {k:32s}: {v:.4f}")


if __name__ == "__main__":
    main()
