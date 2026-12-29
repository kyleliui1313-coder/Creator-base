"""Pluggable ONNX Runtime Edge Inference Engine (FP32 / INT8, CPU / CUDA / DirectML).

Provides:
  1. `ORTCreator2Backend`: Drop-in ONNX Runtime execution backend over the exported
     composable Creator 2 ONNX bundle (part_encoder, vision_encoder, vision_foveation,
     assembly_prelude, assembly_core x R, assembly_coda_heads, contact_head).
  2. `profile_ort_step_latency` & `profile_pytorch_step_latency`: End-to-end single-step
     latency breakdown across Mesh2Token, VisionStem (encoder + foveation), Backbone
     (prelude + per-loop core + coda), ActionHeads, ContactHead, and PhysicsVerifier.
  3. `compare_fp32_vs_int8`: Numerical accuracy and discrete/geometric action consistency
     report comparing PyTorch FP32, ORT FP32, and ORT INT8.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

# Sentinel |u| > 1.5 selects pose-free full-coverage foveation inside vision_foveation.onnx
# (matching PyTorch VisionStem.forward_from_pyramid(..., anchor_uv=None)).
UNANCHORED_UV_SENTINEL: float = 2.0
_EXPORT_MANIFEST_VERSION = 4
_AUX_HEAD_PREFIXES = ("stage0_aux.", "proj_2d3d_aux.", "vision_aux.")

from creator_base.config import Creator2Config
from creator_base.context.multiscale_window import AssemblyPartState
from creator_base.export.onnx_export import (
    INT8_QUANT_POLICY,
    ExportedONNXBundle,
    export_creator2_onnx_bundle,
    quantize_onnx_bundle_int8,
    save_onnx_runtime_meta,
)
from creator_base.models.action_heads import ActionHeadsOutput, ContactManifoldOutput, MTPOutput
from creator_base.models.backbone import BackboneOutput
from creator_base.models.creator2 import Creator2Model, Creator2StepOutput
from creator_base.models.vision_stem import CachedVisionPyramid
from creator_base.verifier.physics_verifier import PhysicsVerifier
from creator_base.vision.renderer import CAMERA_TRANS_SCALE_MM


def _project_points_to_ndc_np(
    points_mm: np.ndarray,
    camera_params: np.ndarray,
    image_size: int = 640,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact match to `project_points_to_ndc_torch` for ONNX Runtime edge inference."""
    cam = np.asarray(camera_params, dtype=np.float32)
    if cam.ndim == 2:
        cam = cam[:, None, :]  # [B, 1, 16]
    pts = np.asarray(points_mm, dtype=np.float32)  # [B, L, 3]
    B, V, _ = cam.shape

    is_known_cam = np.abs(cam).sum(axis=-1, keepdims=True) > 1e-6  # [B, V, 1]
    R_cam = cam[..., :9].reshape(B, V, 3, 3)
    t_cam = cam[..., 9:12] * float(CAMERA_TRANS_SCALE_MM)
    fx_n = cam[..., 12:13]
    fy_n = cam[..., 13:14]
    cx_n = cam[..., 14:15]
    cy_n = cam[..., 15:16]

    p_cam = np.einsum("bvij,blj->bvli", R_cam, pts) + t_cam[:, :, None, :]
    z_raw = p_cam[..., 2]
    z_safe = np.maximum(z_raw, 1e-3)

    scale_ndc = 2.0 * float(image_size) / max(float(image_size - 1), 1.0)
    u_raw = (fx_n * (p_cam[..., 0] / z_safe) + cx_n) * scale_ndc - 1.0
    v_raw = (fy_n * (p_cam[..., 1] / z_safe) + cy_n) * scale_ndc - 1.0

    in_view = (
        is_known_cam
        & (z_raw > 1.0)
        & (np.abs(u_raw) <= 1.05)
        & (np.abs(v_raw) <= 1.05)
    )
    uv = np.stack([np.clip(u_raw, -1.0, 1.0), np.clip(v_raw, -1.0, 1.0)], axis=-1).astype(np.float32)
    return uv, in_view, z_safe.astype(np.float32)


def _compute_frontier_anchor_uv_np(
    local_pos_mm: np.ndarray,
    local_mask: np.ndarray,
    camera_params: np.ndarray,
    local_meta: np.ndarray | None = None,
    image_size: int = 640,
) -> np.ndarray:
    """Pure-NumPy exact match to `Creator2Model.forward_step` auto frontier `anchor_uv` derivation."""
    B, L, _ = local_pos_mm.shape
    mask_b = np.asarray(local_mask, dtype=bool)
    if L == 0 or not bool(mask_b.any()):
        return np.full((B, 2), -2.0, dtype=np.float32)

    # Local slots are strictly ordered chronologically by placement order (see
    # build_multiscale_context), so the last valid slot in local_mask is always the true frontier.
    _ = local_meta
    idx_grid = np.broadcast_to(np.arange(L, dtype=np.int64)[None, :], (B, L))
    frontier_idx = np.maximum(np.where(mask_b, idx_grid, -1).max(axis=1), 0)

    b_idx = np.arange(B, dtype=np.int64)
    frontier_pos = local_pos_mm[b_idx, frontier_idx][:, None, :]  # [B, 1, 3]
    f_uv, f_in, _ = _project_points_to_ndc_np(frontier_pos, camera_params, image_size=image_size)
    has_part = mask_b.any(axis=1)[:, None, None]
    f_valid = f_in & has_part
    sentinel = np.full_like(f_uv, -2.0)
    anc = np.where(f_valid[..., None], f_uv, sentinel)[:, :, 0, :]  # [B, V, 2]
    return anc[:, 0, :] if anc.shape[1] == 1 else anc


def _bilinear_sample_border_np(feat: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Exact NumPy match to `F.grid_sample(feat, uv[:, :, None, :], mode='bilinear', padding_mode='border', align_corners=True)`.

    Args:
        feat: [B, C, H, W] float32
        uv:   [B, L, 2] float32 NDC in [-1, 1]
    Returns:
        out:  [B, L, C] float32
    """
    B, C, H, W = feat.shape
    L = uv.shape[1]
    ix = np.clip((uv[..., 0] + 1.0) * 0.5 * float(W - 1), 0.0, float(W - 1))  # [B, L]
    iy = np.clip((uv[..., 1] + 1.0) * 0.5 * float(H - 1), 0.0, float(H - 1))  # [B, L]
    x0 = np.floor(ix).astype(np.int64)
    y0 = np.floor(iy).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (ix - x0).astype(np.float32)[:, :, None]  # [B, L, 1]
    wy = (iy - y0).astype(np.float32)[:, :, None]  # [B, L, 1]

    # Gather [B, L, C] from feat [B, C, H, W] -> transpose to [B, H, W, C] for clean fancy indexing
    f_hwc = np.transpose(feat, (0, 2, 3, 1))
    b_idx = np.arange(B, dtype=np.int64)[:, None]
    v00 = f_hwc[b_idx, y0, x0]
    v01 = f_hwc[b_idx, y0, x1]
    v10 = f_hwc[b_idx, y1, x0]
    v11 = f_hwc[b_idx, y1, x1]
    out = (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v01
        + (1.0 - wx) * wy * v10
        + wx * wy * v11
    )
    return out.astype(np.float32)


def _lift_local_features_np(
    feat_40x40: np.ndarray,
    local_pos_mm: np.ndarray,
    camera_params: np.ndarray,
    local_mask: np.ndarray | None = None,
    image_size: int = 640,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact match to `VisionStem.lift_local_features_from_pyramid`."""
    f40 = np.asarray(feat_40x40, dtype=np.float32)
    if f40.ndim == 4:
        f40 = f40[:, None, :, :, :]  # [B, 1, d, H, W]
    B, V, d, _, _ = f40.shape
    L = int(local_pos_mm.shape[1])
    if L == 0:
        return np.zeros((B, 0, d), dtype=np.float32), np.zeros((B, 0), dtype=bool)

    uv, in_view, depth_mm = _project_points_to_ndc_np(local_pos_mm, camera_params, image_size=image_size)
    if uv.shape[1] != V:
        if uv.shape[1] == 1:
            uv = np.broadcast_to(uv, (B, V, L, 2))
            in_view = np.broadcast_to(in_view, (B, V, L))
            depth_mm = np.broadcast_to(depth_mm, (B, V, L))
        else:
            v_min = min(int(uv.shape[1]), V)
            uv = uv[:, :v_min]
            in_view = in_view[:, :v_min]
            depth_mm = depth_mm[:, :v_min]
            f40 = f40[:, :v_min]
            V = v_min

    per_view = [_bilinear_sample_border_np(f40[:, v], uv[:, v]) for v in range(V)]
    stacked = np.stack(per_view, axis=1)  # [B, V, L, d]
    w_raw = in_view.astype(np.float32) / np.maximum(depth_mm, 10.0)
    w_sum = w_raw.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0, :] > 0.0
    w_norm = w_raw / np.maximum(w_sum, 1e-8)

    lifted = (stacked * w_norm[..., None]).sum(axis=1).astype(np.float32)
    valid = has_any
    if local_mask is not None:
        valid = valid & np.asarray(local_mask, dtype=bool)
    lifted = lifted * valid.astype(np.float32)[..., None]
    return lifted, valid


def resolve_ort_providers(provider: str = "cpu") -> list[str]:
    """Resolve user provider alias ('cpu', 'cuda', 'dml', 'directml', 'auto') to ORT providers."""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    key = provider.strip().lower()
    if key == "cpu":
        return ["CPUExecutionProvider"]
    if key == "cuda":
        order = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return [p for p in order if p in available] or ["CPUExecutionProvider"]
    if key in ("dml", "directml"):
        order = ["DmlExecutionProvider", "CPUExecutionProvider"]
        return [p for p in order if p in available] or ["CPUExecutionProvider"]
    if key == "auto":
        order = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        return [p for p in order if p in available] or ["CPUExecutionProvider"]
    if provider in available:
        return [provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else [provider]
    raise ValueError(
        f"Unsupported ORT provider {provider!r}; use 'cpu', 'cuda', 'dml', 'directml', or 'auto' "
        f"(available: {sorted(available)})"
    )


@dataclass
class ORTRuntimeMeta:
    """Lightweight metadata required alongside the ONNX graphs for exact Creator2 parity."""

    no_image_tokens: np.ndarray  # [1, 136, d] float32
    vocab_logit_scale: float
    mtp_logit_scale: float
    d_model: int = 448
    num_vision_tokens: int = 136
    num_mode_style_tokens: int = 2
    num_global_blocks: int = 64
    max_local_parts: int = 256
    max_recurrence: int = 4
    num_anchors: int = 16

    @classmethod
    @torch.no_grad()
    def from_model(cls, model: Creator2Model) -> "ORTRuntimeMeta":
        model_cpu = model.eval().to("cpu")
        no_img = (
            model_cpu.vision_stem.forward_no_image(1, torch.device("cpu"))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        cfg = model_cpu.cfg
        return cls(
            no_image_tokens=no_img,
            vocab_logit_scale=float(model_cpu.heads.vocab_color.log_temp.exp().clamp(1.0, 50.0).item()),
            mtp_logit_scale=float(model_cpu.heads.mtp.log_temp.exp().clamp(1.0, 50.0).item()),
            d_model=int(cfg.backbone.d_model),
            num_vision_tokens=int(cfg.backbone.num_vision_tokens),
            num_mode_style_tokens=int(cfg.backbone.num_mode_style_tokens),
            num_global_blocks=int(cfg.backbone.num_global_blocks),
            max_local_parts=int(cfg.backbone.max_local_parts),
            max_recurrence=int(cfg.backbone.max_recurrence),
            num_anchors=int(cfg.heads.num_anchors),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ORTRuntimeMeta":
        data = np.load(path)
        return cls(
            no_image_tokens=np.asarray(data["no_image_tokens"], dtype=np.float32),
            vocab_logit_scale=float(data["vocab_logit_scale"]),
            mtp_logit_scale=float(data["mtp_logit_scale"]),
            d_model=int(data["d_model"]),
            num_vision_tokens=int(data["num_vision_tokens"]),
            num_mode_style_tokens=int(data["num_mode_style_tokens"]),
            num_global_blocks=int(data["num_global_blocks"]),
            max_local_parts=int(data["max_local_parts"]),
            max_recurrence=int(data["max_recurrence"]),
            num_anchors=int(data["num_anchors"]),
        )


@dataclass
class ORTStepResult:
    """Raw NumPy step outputs and per-substage wall-clock latencies in ms."""

    focus_logits: np.ndarray
    op_logits: np.ndarray
    vocab_query: np.ndarray
    vocab_logits: np.ndarray | None
    color_logits: np.ndarray
    critic_scores: np.ndarray
    mtp_op_logits: np.ndarray
    mtp_color_logits: np.ndarray
    mtp_vocab_query: np.ndarray
    mtp_vocab_logits: np.ndarray | None
    summary_token: np.ndarray
    local_tokens: np.ndarray
    vision_tokens: np.ndarray
    timings_ms: dict[str, Any] = field(default_factory=dict)


def _cosine_vocab_logits(query: np.ndarray, e_vocab: np.ndarray, scale: float) -> np.ndarray:
    q = np.asarray(query, dtype=np.float32)
    v = np.asarray(e_vocab, dtype=np.float32)
    q_norm = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    v_norm = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    return (q_norm @ v_norm.T) * np.float32(scale)


def compute_onnx_export_fingerprint(
    model: Creator2Model,
    *,
    local_parts_export_len: int,
    opset_version: int,
    precision: str,
    quant_policy: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding model weights, config, export args & quant policy."""
    prec_norm = precision.strip().lower()
    q_pol = (
        quant_policy
        if quant_policy is not None
        else (INT8_QUANT_POLICY if prec_norm == "int8" else "fp32")
    )
    h = hashlib.sha256()
    meta = {
        "v": _EXPORT_MANIFEST_VERSION,
        "precision": prec_norm,
        "quant_policy": q_pol,
        "local_parts_export_len": int(local_parts_export_len),
        "opset_version": int(opset_version),
        "d_model": int(model.cfg.backbone.d_model),
        "num_vision_tokens": int(model.cfg.backbone.num_vision_tokens),
        "num_global_blocks": int(model.cfg.backbone.num_global_blocks),
        "max_recurrence": int(model.cfg.backbone.max_recurrence),
        "num_anchors": int(model.cfg.heads.num_anchors),
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf8"))
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith(_AUX_HEAD_PREFIXES):
            continue
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf8"))
        h.update(str(arr.shape).encode("utf8"))
        h.update(arr.dtype.str.encode("utf8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _manifest_matches(manifest_path: Path, expected_fingerprint: str) -> bool:
    if not manifest_path.is_file():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return False
    return data.get("export_fingerprint") == expected_fingerprint


def _write_manifest(
    manifest_path: Path,
    fingerprint: str,
    *,
    precision: str,
    opset_version: int,
    local_parts_export_len: int,
    quant_policy: str | None = None,
) -> None:
    prec_norm = precision.strip().lower()
    q_pol = (
        quant_policy
        if quant_policy is not None
        else (INT8_QUANT_POLICY if prec_norm == "int8" else "fp32")
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "version": _EXPORT_MANIFEST_VERSION,
                "precision": precision,
                "quant_policy": q_pol,
                "opset_version": int(opset_version),
                "local_parts_export_len": int(local_parts_export_len),
                "export_fingerprint": fingerprint,
            },
            indent=2,
        ),
        encoding="utf8",
    )


class ORTCreator2Backend:
    """Pluggable ONNX Runtime backend executing the composable Creator 2 ONNX bundle."""

    def __init__(
        self,
        bundle: ExportedONNXBundle,
        meta: ORTRuntimeMeta,
        *,
        provider: str = "cpu",
        precision: str = "fp32",
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        cfg: Creator2Config | None = None,
    ) -> None:
        import onnxruntime as ort

        self.bundle = bundle
        self.meta = meta
        self.cfg = cfg or Creator2Config()
        self.precision = precision.lower()
        self.requested_provider = provider
        self.providers = resolve_ort_providers(provider)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = int(inter_op_num_threads) if inter_op_num_threads is not None else 1
        if intra_op_num_threads is not None:
            opts.intra_op_num_threads = int(intra_op_num_threads)
        else:
            # Hybrid P+E CPUs scale cleanly up to 75% logical cores (cap 16) with allow_spinning=0.
            opts.intra_op_num_threads = max(1, min(((os.cpu_count() or 4) * 3) // 4, 16))
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.sess_part = ort.InferenceSession(str(bundle.part_encoder), sess_options=opts, providers=self.providers)
        self.sess_vision = ort.InferenceSession(str(bundle.vision_encoder), sess_options=opts, providers=self.providers)
        self.sess_fovea = ort.InferenceSession(str(bundle.vision_foveation), sess_options=opts, providers=self.providers)
        self.sess_prelude = ort.InferenceSession(str(bundle.assembly_prelude), sess_options=opts, providers=self.providers)
        self._prelude_input_names = {inp.name for inp in self.sess_prelude.get_inputs()}
        self._supports_dynamic_macro = any(
            inp.name == "macro_mask" and isinstance(inp.shape[1], str)
            for inp in self.sess_prelude.get_inputs()
            if len(inp.shape) >= 2
        )
        self.sess_core = ort.InferenceSession(str(bundle.assembly_core), sess_options=opts, providers=self.providers)
        self.sess_coda = ort.InferenceSession(str(bundle.assembly_coda_heads), sess_options=opts, providers=self.providers)
        self._supports_dynamic_macro = self._supports_dynamic_macro and any(
            inp.name == "macro_mask" and isinstance(inp.shape[1], str)
            for inp in self.sess_coda.get_inputs()
            if len(inp.shape) >= 2
        )
        self.sess_contact = ort.InferenceSession(str(bundle.contact_head), sess_options=opts, providers=self.providers)
        self.last_timings_ms: dict[str, Any] = {}

    @classmethod
    def from_model(
        cls,
        model: Creator2Model,
        export_dir: str | Path,
        *,
        precision: str = "fp32",
        provider: str = "cpu",
        local_parts_export_len: int = 32,
        opset_version: int = 17,
        reuse_existing: bool = True,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
    ) -> "ORTCreator2Backend":
        """Export (and optionally dynamically quantize to INT8) a Creator2Model into an ORT backend."""
        out_root = Path(export_dir)
        fp32_dir = out_root / "fp32"
        fp32_bundle = ExportedONNXBundle.from_dir(fp32_dir, int8=False)
        fp32_fp = compute_onnx_export_fingerprint(
            model,
            local_parts_export_len=local_parts_export_len,
            opset_version=opset_version,
            precision="fp32",
        )
        fp32_manifest = fp32_dir / "export_manifest.json"
        fp32_valid = (
            reuse_existing
            and all(p.is_file() for p in fp32_bundle.all_paths())
            and _manifest_matches(fp32_manifest, fp32_fp)
        )
        if not fp32_valid:
            fp32_bundle = export_creator2_onnx_bundle(
                model,
                fp32_dir,
                local_parts_export_len=local_parts_export_len,
                opset_version=opset_version,
            )
            _write_manifest(
                fp32_manifest,
                fp32_fp,
                precision="fp32",
                opset_version=opset_version,
                local_parts_export_len=local_parts_export_len,
            )
        save_onnx_runtime_meta(model, fp32_dir)

        prec = precision.strip().lower()
        if prec == "fp32":
            active_bundle = fp32_bundle
        elif prec == "int8":
            int8_dir = out_root / "int8"
            int8_bundle = ExportedONNXBundle.from_dir(int8_dir, int8=True)
            int8_fp = compute_onnx_export_fingerprint(
                model,
                local_parts_export_len=local_parts_export_len,
                opset_version=opset_version,
                precision="int8",
            )
            int8_manifest = int8_dir / "export_manifest.json"
            int8_valid = (
                reuse_existing
                and fp32_valid
                and all(p.is_file() for p in int8_bundle.all_paths())
                and _manifest_matches(int8_manifest, int8_fp)
            )
            if not int8_valid:
                int8_bundle = quantize_onnx_bundle_int8(fp32_bundle, int8_dir)
                _write_manifest(
                    int8_manifest,
                    int8_fp,
                    precision="int8",
                    opset_version=opset_version,
                    local_parts_export_len=local_parts_export_len,
                )
            save_onnx_runtime_meta(model, int8_dir)
            active_bundle = int8_bundle
        else:
            raise ValueError(f"precision must be 'fp32' or 'int8', got {precision!r}")

        meta = ORTRuntimeMeta.from_model(model)
        return cls(
            bundle=active_bundle,
            meta=meta,
            provider=provider,
            precision=prec,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
            cfg=model.cfg,
        )

    @classmethod
    def from_dir(
        cls,
        bundle_dir: str | Path,
        *,
        precision: str = "fp32",
        provider: str = "cpu",
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
    ) -> "ORTCreator2Backend":
        """Load an already-exported ONNX bundle + runtime_meta.npz from disk."""
        d = Path(bundle_dir)
        prec = precision.strip().lower()
        bundle = ExportedONNXBundle.from_dir(d, int8=(prec == "int8"))
        meta = ORTRuntimeMeta.load(d / "runtime_meta.npz")
        return cls(
            bundle=bundle,
            meta=meta,
            provider=provider,
            precision=prec,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )

    def provider_info(self) -> dict[str, Any]:
        import onnxruntime as ort

        return {
            "precision": self.precision,
            "requested_provider": self.requested_provider,
            "resolved_providers": list(self.providers),
            "active_providers": list(self.sess_core.get_providers()),
            "available_providers": list(ort.get_available_providers()),
            "bundle_size_mb": round(self.bundle.total_size_bytes() / (1024 * 1024), 3),
        }

    def encode_part(
        self, points: np.ndarray, global_feat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        outs = self.sess_part.run(
            None,
            {
                "points": np.asarray(points, dtype=np.float32),
                "global_feat": np.asarray(global_feat, dtype=np.float32),
            },
        )
        return tuple(outs)  # type: ignore[return-value]

    def encode_vision_pyramid(
        self, image_640: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        outs = self.sess_vision.run(
            None,
            {"image_640": np.asarray(image_640, dtype=np.float32)},
        )
        return outs[0], outs[1], outs[2]

    def encode_vision_pyramid_cached(self, image_640: torch.Tensor) -> CachedVisionPyramid:
        img_np = image_640.detach().cpu().numpy().astype(np.float32)
        if img_np.ndim == 5:
            if img_np.shape[1] != 1:
                raise ValueError("Single-view ONNX vision_encoder supports V=1 images; got V>1")
            img_np = img_np[:, 0]
        f40, f20, gtoks = self.encode_vision_pyramid(img_np)
        return CachedVisionPyramid(
            feat_40x40=torch.from_numpy(f40).unsqueeze(1),
            feat_20x20=torch.from_numpy(f20).unsqueeze(1),
            global_tokens=torch.from_numpy(gtoks),
        )

    def foveate_vision(
        self,
        feat_40x40: np.ndarray,
        global_tokens: np.ndarray,
        focus_query: np.ndarray,
        camera_params: np.ndarray,
        anchor_uv: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        f40 = np.asarray(feat_40x40, dtype=np.float32)
        if f40.ndim == 5:
            if f40.shape[1] != 1:
                raise NotImplementedError(
                    f"Single-view ONNX vision_foveation supports V=1 only; got V={f40.shape[1]}"
                )
            f40 = f40[:, 0]
        cam = np.asarray(camera_params, dtype=np.float32)
        if cam.ndim == 3:
            if cam.shape[1] != 1:
                raise NotImplementedError(
                    f"Single-view ONNX vision_foveation supports V=1 camera_params only; got V={cam.shape[1]}"
                )
            cam = cam[:, 0]
        if anchor_uv is None:
            uv = np.full((f40.shape[0], 2), UNANCHORED_UV_SENTINEL, dtype=np.float32)
        else:
            uv = np.asarray(anchor_uv, dtype=np.float32)
        outs = self.sess_fovea.run(
            None,
            {
                "feat_40x40": f40,
                "global_tokens": np.asarray(global_tokens, dtype=np.float32),
                "focus_query": np.asarray(focus_query, dtype=np.float32),
                "camera_params": cam,
                "anchor_uv": uv,
            },
        )
        return outs[0], outs[1]

    def predict_contact(
        self,
        *,
        summary_token: np.ndarray,
        focus_feat: np.ndarray,
        parent_anchor_pos_mm: np.ndarray,
        parent_anchor_normal: np.ndarray,
        parent_anchor_type_logits: np.ndarray,
        parent_anchor_feat: np.ndarray,
        child_anchor_pos_mm: np.ndarray,
        child_anchor_normal: np.ndarray,
        child_anchor_type_logits: np.ndarray,
        child_anchor_feat: np.ndarray,
        parent_anchor_idx: np.ndarray,
        child_anchor_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        outs = self.sess_contact.run(
            None,
            {
                "summary_token": np.asarray(summary_token, dtype=np.float32),
                "focus_feat": np.asarray(focus_feat, dtype=np.float32),
                "parent_anchor_pos_mm": np.asarray(parent_anchor_pos_mm, dtype=np.float32),
                "parent_anchor_normal": np.asarray(parent_anchor_normal, dtype=np.float32),
                "parent_anchor_type_logits": np.asarray(parent_anchor_type_logits, dtype=np.float32),
                "parent_anchor_feat": np.asarray(parent_anchor_feat, dtype=np.float32),
                "child_anchor_pos_mm": np.asarray(child_anchor_pos_mm, dtype=np.float32),
                "child_anchor_normal": np.asarray(child_anchor_normal, dtype=np.float32),
                "child_anchor_type_logits": np.asarray(child_anchor_type_logits, dtype=np.float32),
                "child_anchor_feat": np.asarray(child_anchor_feat, dtype=np.float32),
                "parent_anchor_idx": np.asarray(parent_anchor_idx, dtype=np.int64),
                "child_anchor_idx": np.asarray(child_anchor_idx, dtype=np.int64),
            },
        )
        return outs[0], outs[1], outs[2], outs[3]

    def forward_step_np(
        self,
        *,
        macro_e_part: np.ndarray,
        macro_meta: np.ndarray,
        macro_mask: np.ndarray,
        local_e_part: np.ndarray,
        local_meta: np.ndarray,
        local_pos_mm: np.ndarray,
        local_quat_xyzw: np.ndarray,
        local_mask: np.ndarray,
        local_contact_types: np.ndarray | None = None,
        e_vocab: np.ndarray | None = None,
        vision_tokens: np.ndarray | None = None,
        feat_40x40: np.ndarray | None = None,
        global_tokens: np.ndarray | None = None,
        camera_params: np.ndarray | None = None,
        anchor_uv: np.ndarray | None = None,
        focus_query: np.ndarray | None = None,
        mode_id: np.ndarray | None = None,
        num_loops: int = 2,
    ) -> ORTStepResult:
        """Execute one full assembly step in ONNX Runtime with per-substage timing."""
        B = int(local_e_part.shape[0])
        L = int(local_e_part.shape[1])
        local_e_np = np.asarray(local_e_part, dtype=np.float32)
        local_mask_np = np.asarray(local_mask, dtype=bool)
        macro_mask_np = np.asarray(macro_mask, dtype=bool)
        if local_contact_types is None:
            local_ct_np = np.zeros((B, L, L), dtype=np.int64)
        else:
            local_ct_np = np.asarray(local_contact_types, dtype=np.int64)
        if mode_id is None:
            mode_np = np.zeros((B,), dtype=np.int64)
        else:
            mode_np = np.asarray(mode_id, dtype=np.int64)

        # 1. Vision foveation + 3D->2D high-res feature lifting (or [NO_IMAGE] tokens)
        t0 = perf_counter()
        local_pos_np = np.asarray(local_pos_mm, dtype=np.float32)
        local_meta_np = np.asarray(local_meta, dtype=np.float32)
        lifted_vis_np = np.zeros((B, L, self.meta.d_model), dtype=np.float32)
        lifted_mask_np = np.zeros((B, L), dtype=bool)
        if vision_tokens is not None:
            vis_np = np.asarray(vision_tokens, dtype=np.float32)
        elif feat_40x40 is not None and global_tokens is not None:
            if focus_query is None:
                mf = local_mask_np.astype(np.float32)[..., None]
                denom = np.maximum(mf.sum(axis=1), 1.0)
                fq_np = (local_e_np * mf).sum(axis=1) / denom
            else:
                fq_np = np.asarray(focus_query, dtype=np.float32)
            cam_np = (
                np.asarray(camera_params, dtype=np.float32)
                if camera_params is not None
                else np.zeros((B, self.cfg.vision.camera_param_dim), dtype=np.float32)
            )
            if anchor_uv is not None:
                uv_np = np.asarray(anchor_uv, dtype=np.float32)
            elif camera_params is not None and L > 0 and bool(local_mask_np.any()):
                uv_np = _compute_frontier_anchor_uv_np(
                    local_pos_np,
                    local_mask_np,
                    cam_np,
                    local_meta=local_meta_np,
                    image_size=self.cfg.vision.image_size,
                )
            else:
                uv_np = np.full((B, 2), UNANCHORED_UV_SENTINEL, dtype=np.float32)
            vis_np, _ = self.foveate_vision(feat_40x40, global_tokens, fq_np, cam_np, uv_np)
            if camera_params is not None and L > 0:
                lifted_vis_np, lifted_mask_np = _lift_local_features_np(
                    feat_40x40,
                    local_pos_np,
                    cam_np,
                    local_mask=local_mask_np,
                    image_size=self.cfg.vision.image_size,
                )
        else:
            vis_np = np.repeat(self.meta.no_image_tokens, B, axis=0)
        foveation_ms = (perf_counter() - t0) * 1000.0

        # 2. Assembly Prelude (2L + 3D pairwise bias + optional 3D->2D lifted visual residual)
        t1 = perf_counter()
        macro_e_np = np.asarray(macro_e_part, dtype=np.float32)
        macro_meta_np = np.asarray(macro_meta, dtype=np.float32)
        orig_n_macro = int(macro_mask_np.shape[1])
        trimmed_empty_macro = False
        if self._supports_dynamic_macro and orig_n_macro > 0 and not bool(macro_mask_np.any()):
            macro_e_np = macro_e_np[:, :0]
            macro_meta_np = macro_meta_np[:, :0]
            macro_mask_np = macro_mask_np[:, :0]
            trimmed_empty_macro = True
        prelude_feed: dict[str, Any] = {
            "vision_tokens": vis_np,
            "macro_e_part": macro_e_np,
            "macro_meta": macro_meta_np,
            "macro_mask": macro_mask_np,
            "local_e_part": local_e_np,
            "local_meta": local_meta_np,
            "local_pos_mm": local_pos_np,
            "local_quat_xyzw": np.asarray(local_quat_xyzw, dtype=np.float32),
            "local_mask": local_mask_np,
            "local_contact_types": local_ct_np,
            "mode_id": mode_np,
        }
        if "local_vis_feat" in self._prelude_input_names:
            prelude_feed["local_vis_feat"] = lifted_vis_np
        if "local_vis_mask" in self._prelude_input_names:
            prelude_feed["local_vis_mask"] = lifted_mask_np
        h_anchor, full_mask, base_local_bias = self.sess_prelude.run(None, prelude_feed)
        prelude_ms = (perf_counter() - t1) * 1000.0

        # 3. Recurrent Core (4 weight-shared layers x R loops)
        n_loops = max(1, min(int(num_loops), self.meta.max_recurrence))
        h_cur = h_anchor
        core_per_loop_ms: list[float] = []
        for r in range(n_loops):
            tl = perf_counter()
            (h_cur,) = self.sess_core.run(
                None,
                {
                    "h": h_cur,
                    "h_anchor": h_anchor,
                    "full_mask": full_mask,
                    "base_local_bias": base_local_bias,
                    "loop_idx": np.array(r, dtype=np.int64),
                },
            )
            core_per_loop_ms.append((perf_counter() - tl) * 1000.0)

        # 4. Assembly Coda (2L) + ActionHeads + Critic + MTP
        t2 = perf_counter()
        (
            focus_logits,
            op_logits,
            vocab_query,
            color_logits,
            critic_scores,
            mtp_op_logits,
            mtp_color_logits,
            mtp_vocab_query,
            summary_token,
            local_tokens,
        ) = self.sess_coda.run(
            None,
            {
                "h": h_cur,
                "full_mask": full_mask,
                "base_local_bias": base_local_bias,
                "macro_mask": macro_mask_np,
                "local_mask": local_mask_np,
            },
        )
        if trimmed_empty_macro:
            pad_focus = np.full((B, orig_n_macro), -1e4, dtype=focus_logits.dtype)
            focus_logits = np.concatenate([pad_focus, focus_logits], axis=1)
        coda_heads_ms = (perf_counter() - t2) * 1000.0

        # 5. Cosine open-vocabulary retrieval
        t3 = perf_counter()
        vocab_logits = None
        mtp_vocab_logits = None
        if e_vocab is not None and len(e_vocab) > 0:
            vocab_logits = _cosine_vocab_logits(vocab_query, e_vocab, self.meta.vocab_logit_scale)
            mtp_vocab_logits = _cosine_vocab_logits(mtp_vocab_query, e_vocab, self.meta.mtp_logit_scale)
        vocab_ms = (perf_counter() - t3) * 1000.0

        timings = {
            "vision_foveation_ms": foveation_ms,
            "backbone_prelude_ms": prelude_ms,
            "backbone_core_per_loop_ms": core_per_loop_ms,
            "backbone_core_total_ms": float(sum(core_per_loop_ms)),
            "action_heads_coda_ms": coda_heads_ms + vocab_ms,
            "vocab_retrieval_ms": vocab_ms,
            "num_loops": n_loops,
        }
        self.last_timings_ms = timings
        return ORTStepResult(
            focus_logits=focus_logits,
            op_logits=op_logits,
            vocab_query=vocab_query,
            vocab_logits=vocab_logits,
            color_logits=color_logits,
            critic_scores=critic_scores,
            mtp_op_logits=mtp_op_logits,
            mtp_color_logits=mtp_color_logits,
            mtp_vocab_query=mtp_vocab_query,
            mtp_vocab_logits=mtp_vocab_logits,
            summary_token=summary_token,
            local_tokens=local_tokens,
            vision_tokens=vis_np,
            timings_ms=timings,
        )

    @torch.no_grad()
    def forward_step(
        self,
        *,
        macro_e_part: torch.Tensor,
        macro_meta: torch.Tensor,
        macro_mask: torch.Tensor,
        local_e_part: torch.Tensor,
        local_meta: torch.Tensor,
        local_pos_mm: torch.Tensor,
        local_quat_xyzw: torch.Tensor,
        local_mask: torch.Tensor,
        local_contact_types: torch.Tensor | None = None,
        e_vocab: torch.Tensor | None = None,
        cached_pyramid: CachedVisionPyramid | None = None,
        current_render_pyramid: CachedVisionPyramid | None = None,
        camera_params: torch.Tensor | None = None,
        current_camera_params: torch.Tensor | None = None,
        anchor_uv: torch.Tensor | None = None,
        focus_query: torch.Tensor | None = None,
        mode_id: torch.Tensor | None = None,
        num_loops: int | None = None,
        device: torch.device | str | None = None,
    ) -> Creator2StepOutput:
        """PyTorch-tensor drop-in equivalent of Creator2Model.forward_step for Creator2AssemblyEngine."""
        if current_render_pyramid is not None:
            raise NotImplementedError(
                "Dual-stream current_render_pyramid is not yet part of the 4-package ONNX bundle."
            )
        if cached_pyramid is not None and int(cached_pyramid.feat_40x40.shape[1]) != 1:
            raise NotImplementedError(
                f"Single-view ONNX vision_foveation supports V=1 cached_pyramid only; "
                f"got V={int(cached_pyramid.feat_40x40.shape[1])}"
            )
        out_dev = torch.device(device) if device is not None else local_e_part.device
        feat_40 = cached_pyramid.feat_40x40.detach().cpu().numpy() if cached_pyramid is not None else None
        glob_t = cached_pyramid.global_tokens.detach().cpu().numpy() if cached_pyramid is not None else None
        res = self.forward_step_np(
            macro_e_part=macro_e_part.detach().cpu().numpy(),
            macro_meta=macro_meta.detach().cpu().numpy(),
            macro_mask=macro_mask.detach().cpu().numpy(),
            local_e_part=local_e_part.detach().cpu().numpy(),
            local_meta=local_meta.detach().cpu().numpy(),
            local_pos_mm=local_pos_mm.detach().cpu().numpy(),
            local_quat_xyzw=local_quat_xyzw.detach().cpu().numpy(),
            local_mask=local_mask.detach().cpu().numpy(),
            local_contact_types=(
                local_contact_types.detach().cpu().numpy() if local_contact_types is not None else None
            ),
            e_vocab=e_vocab.detach().cpu().numpy() if e_vocab is not None else None,
            feat_40x40=feat_40,
            global_tokens=glob_t,
            camera_params=camera_params.detach().cpu().numpy() if camera_params is not None else None,
            anchor_uv=anchor_uv.detach().cpu().numpy() if anchor_uv is not None else None,
            focus_query=focus_query.detach().cpu().numpy() if focus_query is not None else None,
            mode_id=mode_id.detach().cpu().numpy() if mode_id is not None else None,
            num_loops=num_loops if num_loops is not None else self.cfg.backbone.default_recurrence,
        )
        B = int(local_e_part.shape[0])
        n_macro = int(macro_e_part.shape[1])
        d = self.meta.d_model
        vis_t = torch.from_numpy(res.vision_tokens).to(out_dev)
        mode_t = torch.zeros(B, self.meta.num_mode_style_tokens, d, device=out_dev)
        macro_t = torch.zeros(B, n_macro, d, device=out_dev)
        local_t = torch.from_numpy(res.local_tokens).to(out_dev)
        bb_out = BackboneOutput(
            full_tokens=torch.cat([vis_t, mode_t, macro_t, local_t], dim=1),
            vision_tokens=vis_t,
            mode_tokens=mode_t,
            macro_tokens=macro_t,
            local_tokens=local_t,
            summary_token=torch.from_numpy(res.summary_token).to(out_dev),
            num_loops=int(res.timings_ms["num_loops"]),
        )
        mtp_out = MTPOutput(
            op_logits=torch.from_numpy(res.mtp_op_logits).to(out_dev),
            color_logits=torch.from_numpy(res.mtp_color_logits).to(out_dev),
            vocab_query=torch.from_numpy(res.mtp_vocab_query).to(out_dev),
            vocab_logits=(
                torch.from_numpy(res.mtp_vocab_logits).to(out_dev)
                if res.mtp_vocab_logits is not None
                else None
            ),
        )
        act_out = ActionHeadsOutput(
            focus_logits=torch.from_numpy(res.focus_logits).to(out_dev),
            op_logits=torch.from_numpy(res.op_logits).to(out_dev),
            vocab_query=torch.from_numpy(res.vocab_query).to(out_dev),
            vocab_logits=(
                torch.from_numpy(res.vocab_logits).to(out_dev)
                if res.vocab_logits is not None
                else None
            ),
            color_logits=torch.from_numpy(res.color_logits).to(out_dev),
            critic_scores=torch.from_numpy(res.critic_scores).to(out_dev),
            mtp=mtp_out,
            contact=None,
        )
        return Creator2StepOutput(backbone=bb_out, actions=act_out)


@dataclass
class StepLatencyBreakdown:
    """End-to-end single-step latency breakdown (in milliseconds)."""

    backend: str
    precision: str
    provider: str
    num_loops: int
    local_parts_len: int
    vocab_size: int
    num_runs: int
    mesh2token_ms: float
    vision_encoder_ms: float
    vision_foveation_ms: float
    backbone_prelude_ms: float
    backbone_core_per_loop_ms: list[float]
    backbone_core_mean_loop_ms: float
    backbone_core_total_ms: float
    action_heads_coda_ms: float
    contact_head_ms: float
    physics_verifier_ms: float
    online_step_p50_ms: float
    online_step_p95_ms: float
    online_step_mean_ms: float
    e2e_cold_step_mean_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_benchmark_step_inputs(
    cfg: Creator2Config,
    *,
    local_parts_len: int = 32,
    vocab_size: int = 512,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Build deterministic realistic synthetic inputs for single-step latency & parity profiling."""
    rng = np.random.default_rng(seed)
    d = cfg.backbone.d_model
    n_macro = cfg.backbone.num_global_blocks
    n_a = cfg.heads.num_anchors
    L = int(local_parts_len)
    return {
        "points": rng.standard_normal((1, cfg.mesh2token.num_surface_points, cfg.mesh2token.point_feat_dim)).astype(np.float32),
        "global_feat": rng.standard_normal((1, cfg.mesh2token.global_feat_dim)).astype(np.float32),
        "image_640": rng.standard_normal((1, 3, cfg.vision.image_size, cfg.vision.image_size)).astype(np.float32),
        "camera_params": rng.standard_normal((1, cfg.vision.camera_param_dim)).astype(np.float32),
        "anchor_uv": np.full((1, 2), UNANCHORED_UV_SENTINEL, dtype=np.float32),
        "macro_e_part": rng.standard_normal((1, n_macro, d)).astype(np.float32),
        "macro_meta": rng.standard_normal((1, n_macro, cfg.backbone.macro_meta_dim)).astype(np.float32),
        "macro_mask": np.ones((1, n_macro), dtype=bool),
        "local_e_part": rng.standard_normal((1, L, d)).astype(np.float32),
        "local_meta": rng.standard_normal((1, L, cfg.backbone.part_meta_dim)).astype(np.float32),
        "local_pos_mm": (rng.standard_normal((1, L, 3)) * 20.0).astype(np.float32),
        "local_quat_xyzw": np.broadcast_to(np.array([[[0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (1, L, 4)).copy(),
        "local_mask": np.ones((1, L), dtype=bool),
        "local_contact_types": np.zeros((1, L, L), dtype=np.int64),
        "mode_id": np.array([1], dtype=np.int64),
        "e_vocab": rng.standard_normal((vocab_size, cfg.mesh2token.d_vocab)).astype(np.float32),
        "parent_anchor_pos_mm": rng.standard_normal((1, n_a, 3)).astype(np.float32) * 8.0,
        "parent_anchor_normal": np.broadcast_to(np.array([[[0.0, 1.0, 0.0]]], dtype=np.float32), (1, n_a, 3)).copy(),
        "parent_anchor_type_logits": rng.standard_normal((1, n_a, cfg.heads.anchor_num_types)).astype(np.float32),
        "parent_anchor_feat": rng.standard_normal((1, n_a, cfg.heads.anchor_feat_dim)).astype(np.float32),
        "child_anchor_pos_mm": rng.standard_normal((1, n_a, 3)).astype(np.float32) * 8.0,
        "child_anchor_normal": np.broadcast_to(np.array([[[0.0, -1.0, 0.0]]], dtype=np.float32), (1, n_a, 3)).copy(),
        "child_anchor_type_logits": rng.standard_normal((1, n_a, cfg.heads.anchor_num_types)).astype(np.float32),
        "child_anchor_feat": rng.standard_normal((1, n_a, cfg.heads.anchor_feat_dim)).astype(np.float32),
        "parent_anchor_idx": np.array([0], dtype=np.int64),
        "child_anchor_idx": np.array([1], dtype=np.int64),
    }


def _make_verifier_scene(num_parts: int = 32) -> tuple[list[AssemblyPartState], AssemblyPartState]:
    existing = [
        AssemblyPartState(
            instance_id=i,
            part_id=f"bench_{i}",
            vocab_index=i,
            pos_mm=np.array([(i % 4) * 8.0, 4.0 + (i // 4) * 8.0, 0.0], dtype=np.float32),
            quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            bbox_size_mm=np.array([8.0, 8.0, 8.0], dtype=np.float32),
            grounded=(i < 4),
        )
        for i in range(num_parts)
    ]
    top_layer = (num_parts - 1) // 4 + 1
    cand = AssemblyPartState(
        instance_id=num_parts,
        part_id="bench_cand",
        vocab_index=0,
        pos_mm=np.array([0.0, 4.0 + top_layer * 8.0, 0.0], dtype=np.float32),
        quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        bbox_size_mm=np.array([8.0, 8.0, 8.0], dtype=np.float32),
    )
    return existing, cand


def profile_ort_step_latency(
    backend: ORTCreator2Backend,
    *,
    num_loops: int = 2,
    local_parts_len: int = 32,
    vocab_size: int = 512,
    warmup: int = 2,
    num_runs: int = 10,
    seed: int = 42,
    verifier: PhysicsVerifier | None = None,
) -> StepLatencyBreakdown:
    """Measure end-to-end single-step latency breakdown on an ORTCreator2Backend."""
    inp = make_benchmark_step_inputs(
        backend.cfg, local_parts_len=local_parts_len, vocab_size=vocab_size, seed=seed
    )
    ver = verifier or PhysicsVerifier(backend.cfg.verifier)
    existing, cand = _make_verifier_scene(local_parts_len)

    # Cache vision pyramid once (and measure its cold latency separately)
    f40, _, gtoks = backend.encode_vision_pyramid(inp["image_640"])

    def _run_once(measure_cold: bool):
        m2t_ms = 0.0
        vis_ms = 0.0
        if measure_cold:
            t0 = perf_counter()
            backend.encode_part(inp["points"], inp["global_feat"])
            m2t_ms = (perf_counter() - t0) * 1000.0
            t0 = perf_counter()
            backend.encode_vision_pyramid(inp["image_640"])
            vis_ms = (perf_counter() - t0) * 1000.0

        step = backend.forward_step_np(
            macro_e_part=inp["macro_e_part"],
            macro_meta=inp["macro_meta"],
            macro_mask=inp["macro_mask"],
            local_e_part=inp["local_e_part"],
            local_meta=inp["local_meta"],
            local_pos_mm=inp["local_pos_mm"],
            local_quat_xyzw=inp["local_quat_xyzw"],
            local_mask=inp["local_mask"],
            local_contact_types=inp["local_contact_types"],
            e_vocab=inp["e_vocab"],
            feat_40x40=f40,
            global_tokens=gtoks,
            camera_params=inp["camera_params"],
            anchor_uv=inp["anchor_uv"],
            mode_id=inp["mode_id"],
            num_loops=num_loops,
        )
        t_ch = perf_counter()
        backend.predict_contact(
            summary_token=step.summary_token,
            focus_feat=step.local_tokens[:, 0],
            parent_anchor_pos_mm=inp["parent_anchor_pos_mm"],
            parent_anchor_normal=inp["parent_anchor_normal"],
            parent_anchor_type_logits=inp["parent_anchor_type_logits"],
            parent_anchor_feat=inp["parent_anchor_feat"],
            child_anchor_pos_mm=inp["child_anchor_pos_mm"],
            child_anchor_normal=inp["child_anchor_normal"],
            child_anchor_type_logits=inp["child_anchor_type_logits"],
            child_anchor_feat=inp["child_anchor_feat"],
            parent_anchor_idx=inp["parent_anchor_idx"],
            child_anchor_idx=inp["child_anchor_idx"],
        )
        ch_ms = (perf_counter() - t_ch) * 1000.0

        t_ver = perf_counter()
        ver.check_placement(cand, existing, fail_fast=True)
        ver_ms = (perf_counter() - t_ver) * 1000.0
        return m2t_ms, vis_ms, step.timings_ms, ch_ms, ver_ms

    for _ in range(max(0, warmup)):
        _run_once(measure_cold=True)

    m2t_l, vis_l, fov_l, pre_l, coda_l, ch_l, ver_l, online_l = [], [], [], [], [], [], [], []
    loops_mat: list[list[float]] = []
    for _ in range(max(1, num_runs)):
        m2t_ms, vis_ms, t_step, ch_ms, ver_ms = _run_once(measure_cold=True)
        m2t_l.append(m2t_ms)
        vis_l.append(vis_ms)
        fov_l.append(float(t_step["vision_foveation_ms"]))
        pre_l.append(float(t_step["backbone_prelude_ms"]))
        loops_mat.append([float(x) for x in t_step["backbone_core_per_loop_ms"]])
        coda_l.append(float(t_step["action_heads_coda_ms"]))
        ch_l.append(ch_ms)
        ver_l.append(ver_ms)
        online_l.append(
            fov_l[-1] + pre_l[-1] + sum(loops_mat[-1]) + coda_l[-1] + ch_l[-1] + ver_l[-1]
        )

    per_loop_mean = np.mean(np.asarray(loops_mat, dtype=np.float64), axis=0).tolist()
    core_total_mean = float(sum(per_loop_mean))
    online_arr = np.asarray(online_l, dtype=np.float64)
    return StepLatencyBreakdown(
        backend="onnxruntime",
        precision=backend.precision,
        provider=backend.sess_core.get_providers()[0],
        num_loops=int(num_loops),
        local_parts_len=int(local_parts_len),
        vocab_size=int(vocab_size),
        num_runs=int(num_runs),
        mesh2token_ms=float(np.mean(m2t_l)),
        vision_encoder_ms=float(np.mean(vis_l)),
        vision_foveation_ms=float(np.mean(fov_l)),
        backbone_prelude_ms=float(np.mean(pre_l)),
        backbone_core_per_loop_ms=[float(x) for x in per_loop_mean],
        backbone_core_mean_loop_ms=float(np.mean(per_loop_mean)),
        backbone_core_total_ms=core_total_mean,
        action_heads_coda_ms=float(np.mean(coda_l)),
        contact_head_ms=float(np.mean(ch_l)),
        physics_verifier_ms=float(np.mean(ver_l)),
        online_step_p50_ms=float(np.percentile(online_arr, 50)),
        online_step_p95_ms=float(np.percentile(online_arr, 95)),
        online_step_mean_ms=float(np.mean(online_arr)),
        e2e_cold_step_mean_ms=float(np.mean(online_arr) + np.mean(m2t_l) + np.mean(vis_l)),
    )


@torch.no_grad()
def profile_pytorch_step_latency(
    model: Creator2Model,
    *,
    num_loops: int = 2,
    local_parts_len: int = 32,
    vocab_size: int = 512,
    warmup: int = 2,
    num_runs: int = 10,
    seed: int = 42,
    device: str = "cpu",
    verifier: PhysicsVerifier | None = None,
) -> StepLatencyBreakdown:
    """Measure PyTorch reference single-step latency breakdown on identical synthetic inputs."""
    from creator_base.context.multiscale_window import compute_pairwise_3d_features

    dev = torch.device(device)
    m = model.eval().to(dev)
    inp_np = make_benchmark_step_inputs(
        m.cfg, local_parts_len=local_parts_len, vocab_size=vocab_size, seed=seed
    )
    t = {k: torch.from_numpy(v).to(dev) for k, v in inp_np.items()}
    ver = verifier or PhysicsVerifier(m.cfg.verifier)
    existing, cand = _make_verifier_scene(local_parts_len)
    pyr = m.vision_stem.encode_pyramid(t["image_640"])
    n_vis = m.cfg.backbone.num_vision_tokens
    n_mode = m.cfg.backbone.num_mode_style_tokens
    n_macro = m.cfg.backbone.num_global_blocks
    local_offset = n_vis + n_mode + n_macro

    def _run_once():
        t0 = perf_counter()
        m.mesh2token(t["points"], t["global_feat"])
        m2t_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        m.vision_stem.encode_pyramid(t["image_640"])
        vis_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        mask_f = t["local_mask"].to(t["local_e_part"].dtype).unsqueeze(-1)
        fq = (t["local_e_part"] * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        vis_toks, _ = m.vision_stem.forward_from_pyramid(
            pyr, focus_query=fq, camera_params=t["camera_params"].unsqueeze(1), anchor_uv=t["anchor_uv"]
        )
        fov_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        seq, full_mask = m.backbone.assemble_input_sequence(
            vision_tokens=vis_toks,
            macro_e_part=t["macro_e_part"],
            macro_meta=t["macro_meta"],
            macro_mask=t["macro_mask"],
            local_e_part=t["local_e_part"],
            local_meta=t["local_meta"],
            local_mask=t["local_mask"],
            local_pos_mm=t["local_pos_mm"],
            local_quat_xyzw=t["local_quat_xyzw"],
            mode_id=t["mode_id"],
        )
        pw_feat = compute_pairwise_3d_features(
            t["local_pos_mm"], t["local_quat_xyzw"], contact_types=t["local_contact_types"]
        )
        base_bias = m.backbone.pairwise_bias.compute_base_bias(pw_feat)
        h_anchor = m.backbone.forward_prelude(seq, full_mask, base_bias, local_offset, local_parts_len)
        pre_ms = (perf_counter() - t0) * 1000.0

        h_cur = h_anchor
        loop_ms: list[float] = []
        total_len = h_cur.shape[1]
        gate = torch.sigmoid(m.backbone.anchor_gate)
        offset = m.cfg.backbone.prelude_layers
        for r in range(num_loops):
            tl = perf_counter()
            step_emb = m.backbone.loop_step_emb[min(r, m.cfg.backbone.max_recurrence - 1)]
            h_cur = (1.0 - gate) * h_cur + gate * h_anchor + step_emb
            for i, blk in enumerate(m.backbone.core):
                bias = m.backbone._build_full_attn_bias(
                    base_bias, offset + i, total_len, local_offset, local_parts_len
                )
                h_cur = blk(h_cur, attn_bias=bias, key_padding_mask=full_mask)
            loop_ms.append((perf_counter() - tl) * 1000.0)

        t0 = perf_counter()
        h_out = m.backbone.forward_coda(h_cur, full_mask, base_bias, local_offset, local_parts_len)
        mode_out = h_out[:, n_vis : n_vis + n_mode]
        macro_out = h_out[:, n_vis + n_mode : local_offset]
        local_out = h_out[:, local_offset : local_offset + local_parts_len]
        summary = mode_out.mean(dim=1)
        m.heads(
            summary_token=summary,
            macro_tokens=macro_out,
            local_tokens=local_out,
            macro_mask=t["macro_mask"],
            local_mask=t["local_mask"],
            e_vocab=t["e_vocab"],
        )
        coda_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        m.heads.contact_manifold(
            summary_token=summary,
            focus_feat=local_out[:, 0],
            parent_anchor_pos_mm=t["parent_anchor_pos_mm"],
            parent_anchor_normal=t["parent_anchor_normal"],
            parent_anchor_type_logits=t["parent_anchor_type_logits"],
            parent_anchor_feat=t["parent_anchor_feat"],
            child_anchor_pos_mm=t["child_anchor_pos_mm"],
            child_anchor_normal=t["child_anchor_normal"],
            child_anchor_type_logits=t["child_anchor_type_logits"],
            child_anchor_feat=t["child_anchor_feat"],
            parent_anchor_idx=t["parent_anchor_idx"],
            child_anchor_idx=t["child_anchor_idx"],
        )
        ch_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        ver.check_placement(cand, existing, fail_fast=True)
        ver_ms = (perf_counter() - t0) * 1000.0
        return m2t_ms, vis_ms, fov_ms, pre_ms, loop_ms, coda_ms, ch_ms, ver_ms

    for _ in range(max(0, warmup)):
        _run_once()

    m2t_l, vis_l, fov_l, pre_l, coda_l, ch_l, ver_l, online_l = [], [], [], [], [], [], [], []
    loops_mat: list[list[float]] = []
    for _ in range(max(1, num_runs)):
        m2t_ms, vis_ms, fov_ms, pre_ms, loop_ms, coda_ms, ch_ms, ver_ms = _run_once()
        m2t_l.append(m2t_ms)
        vis_l.append(vis_ms)
        fov_l.append(fov_ms)
        pre_l.append(pre_ms)
        loops_mat.append(loop_ms)
        coda_l.append(coda_ms)
        ch_l.append(ch_ms)
        ver_l.append(ver_ms)
        online_l.append(fov_ms + pre_ms + sum(loop_ms) + coda_ms + ch_ms + ver_ms)

    per_loop_mean = np.mean(np.asarray(loops_mat, dtype=np.float64), axis=0).tolist()
    online_arr = np.asarray(online_l, dtype=np.float64)
    return StepLatencyBreakdown(
        backend="pytorch",
        precision="fp32",
        provider=str(dev),
        num_loops=int(num_loops),
        local_parts_len=int(local_parts_len),
        vocab_size=int(vocab_size),
        num_runs=int(num_runs),
        mesh2token_ms=float(np.mean(m2t_l)),
        vision_encoder_ms=float(np.mean(vis_l)),
        vision_foveation_ms=float(np.mean(fov_l)),
        backbone_prelude_ms=float(np.mean(pre_l)),
        backbone_core_per_loop_ms=[float(x) for x in per_loop_mean],
        backbone_core_mean_loop_ms=float(np.mean(per_loop_mean)),
        backbone_core_total_ms=float(sum(per_loop_mean)),
        action_heads_coda_ms=float(np.mean(coda_l)),
        contact_head_ms=float(np.mean(ch_l)),
        physics_verifier_ms=float(np.mean(ver_l)),
        online_step_p50_ms=float(np.percentile(online_arr, 50)),
        online_step_p95_ms=float(np.percentile(online_arr, 95)),
        online_step_mean_ms=float(np.mean(online_arr)),
        e2e_cold_step_mean_ms=float(np.mean(online_arr) + np.mean(m2t_l) + np.mean(vis_l)),
    )


def _tensor_diff_metrics(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(test, dtype=np.float64).ravel()
    diff = np.abs(a - b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 1e-12 else 1.0
    return {
        "max_abs_err": float(diff.max()) if len(diff) else 0.0,
        "mean_abs_err": float(diff.mean()) if len(diff) else 0.0,
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))) if len(diff) else 0.0,
        "cosine_sim": cos,
    }


def _angle_diff_deg(cs_a: np.ndarray, cs_b: np.ndarray) -> float:
    a = np.asarray(cs_a, dtype=np.float64).ravel()
    b = np.asarray(cs_b, dtype=np.float64).ravel()
    a /= max(float(np.linalg.norm(a)), 1e-8)
    b /= max(float(np.linalg.norm(b)), 1e-8)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


@dataclass
class PrecisionConsistencyReport:
    """Numerical & discrete/geometric action consistency report (ORT FP32 vs ORT INT8)."""

    num_samples: int
    num_loops: int
    local_parts_len: int
    vocab_size: int
    fp32_bundle_mb: float
    int8_bundle_mb: float
    compression_ratio: float
    numerical_metrics: dict[str, dict[str, float]]
    action_consistency: dict[str, float]
    pytorch_vs_ort_fp32_max_abs_err: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def compare_fp32_vs_int8(
    fp32_backend: ORTCreator2Backend,
    int8_backend: ORTCreator2Backend,
    *,
    pytorch_model: Creator2Model | None = None,
    num_samples: int = 8,
    num_loops: int = 2,
    local_parts_len: int = 32,
    vocab_size: int = 512,
    seed: int = 42,
) -> PrecisionConsistencyReport:
    """Compare ORT FP32 vs ORT INT8 numerical accuracy and action-level agreement."""
    tensor_keys = [
        "e_part",
        "anchor_pos_mm",
        "vision_tokens",
        "focus_logits",
        "op_logits",
        "vocab_query",
        "vocab_logits",
        "color_logits",
        "critic_scores",
        "mtp_op_logits",
        "contact_pair_logits",
        "contact_cos_sin",
        "contact_delta_mm",
        "contact_p_valid",
    ]
    accum: dict[str, list[dict[str, float]]] = {k: [] for k in tensor_keys}
    pt_err: dict[str, float] = {}

    focus_top1 = []
    focus_top3 = []
    op_top1 = []
    vocab_top1 = []
    vocab_top4 = []
    color_top1 = []
    pair_top1 = []
    angle_diffs = []
    delta_diffs = []
    critic_diffs = []

    for s in range(max(1, num_samples)):
        inp = make_benchmark_step_inputs(
            fp32_backend.cfg,
            local_parts_len=local_parts_len,
            vocab_size=vocab_size,
            seed=seed + s * 37,
        )
        # 1. Mesh2Token
        p_fp = fp32_backend.encode_part(inp["points"], inp["global_feat"])
        p_i8 = int8_backend.encode_part(inp["points"], inp["global_feat"])
        accum["e_part"].append(_tensor_diff_metrics(p_fp[0], p_i8[0]))
        accum["anchor_pos_mm"].append(_tensor_diff_metrics(p_fp[1], p_i8[1]))

        # 2. Vision encoder + step
        f40_fp, _, gt_fp = fp32_backend.encode_vision_pyramid(inp["image_640"])
        f40_i8, _, gt_i8 = int8_backend.encode_vision_pyramid(inp["image_640"])

        st_fp = fp32_backend.forward_step_np(
            macro_e_part=inp["macro_e_part"],
            macro_meta=inp["macro_meta"],
            macro_mask=inp["macro_mask"],
            local_e_part=inp["local_e_part"],
            local_meta=inp["local_meta"],
            local_pos_mm=inp["local_pos_mm"],
            local_quat_xyzw=inp["local_quat_xyzw"],
            local_mask=inp["local_mask"],
            local_contact_types=inp["local_contact_types"],
            e_vocab=inp["e_vocab"],
            feat_40x40=f40_fp,
            global_tokens=gt_fp,
            camera_params=inp["camera_params"],
            anchor_uv=inp["anchor_uv"],
            mode_id=inp["mode_id"],
            num_loops=num_loops,
        )
        st_i8 = int8_backend.forward_step_np(
            macro_e_part=inp["macro_e_part"],
            macro_meta=inp["macro_meta"],
            macro_mask=inp["macro_mask"],
            local_e_part=inp["local_e_part"],
            local_meta=inp["local_meta"],
            local_pos_mm=inp["local_pos_mm"],
            local_quat_xyzw=inp["local_quat_xyzw"],
            local_mask=inp["local_mask"],
            local_contact_types=inp["local_contact_types"],
            e_vocab=inp["e_vocab"],
            feat_40x40=f40_i8,
            global_tokens=gt_i8,
            camera_params=inp["camera_params"],
            anchor_uv=inp["anchor_uv"],
            mode_id=inp["mode_id"],
            num_loops=num_loops,
        )

        # Optional PyTorch FP32 reference check on sample 0
        if pytorch_model is not None and s == 0:
            pm = pytorch_model.eval().to("cpu")
            pyr = pm.vision_stem.encode_pyramid(torch.from_numpy(inp["image_640"]))
            pt_out = pm.forward_step(
                macro_e_part=torch.from_numpy(inp["macro_e_part"]),
                macro_meta=torch.from_numpy(inp["macro_meta"]),
                macro_mask=torch.from_numpy(inp["macro_mask"]),
                local_e_part=torch.from_numpy(inp["local_e_part"]),
                local_meta=torch.from_numpy(inp["local_meta"]),
                local_pos_mm=torch.from_numpy(inp["local_pos_mm"]),
                local_quat_xyzw=torch.from_numpy(inp["local_quat_xyzw"]),
                local_mask=torch.from_numpy(inp["local_mask"]),
                local_contact_types=torch.from_numpy(inp["local_contact_types"]),
                e_vocab=torch.from_numpy(inp["e_vocab"]),
                cached_pyramid=pyr,
                camera_params=torch.from_numpy(inp["camera_params"]).unsqueeze(1),
                anchor_uv=torch.from_numpy(inp["anchor_uv"]),
                mode_id=torch.from_numpy(inp["mode_id"]),
                num_loops=num_loops,
            )
            pt_err = {
                "focus_logits": float(np.max(np.abs(st_fp.focus_logits - pt_out.actions.focus_logits.numpy()))),
                "op_logits": float(np.max(np.abs(st_fp.op_logits - pt_out.actions.op_logits.numpy()))),
                "vocab_logits": float(np.max(np.abs(st_fp.vocab_logits - pt_out.actions.vocab_logits.numpy()))),
                "color_logits": float(np.max(np.abs(st_fp.color_logits - pt_out.actions.color_logits.numpy()))),
                "critic_scores": float(np.max(np.abs(st_fp.critic_scores - pt_out.actions.critic_scores.numpy()))),
            }

        accum["vision_tokens"].append(_tensor_diff_metrics(st_fp.vision_tokens, st_i8.vision_tokens))
        accum["focus_logits"].append(_tensor_diff_metrics(st_fp.focus_logits, st_i8.focus_logits))
        accum["op_logits"].append(_tensor_diff_metrics(st_fp.op_logits, st_i8.op_logits))
        accum["vocab_query"].append(_tensor_diff_metrics(st_fp.vocab_query, st_i8.vocab_query))
        assert st_fp.vocab_logits is not None and st_i8.vocab_logits is not None
        accum["vocab_logits"].append(_tensor_diff_metrics(st_fp.vocab_logits, st_i8.vocab_logits))
        accum["color_logits"].append(_tensor_diff_metrics(st_fp.color_logits, st_i8.color_logits))
        accum["critic_scores"].append(_tensor_diff_metrics(st_fp.critic_scores, st_i8.critic_scores))
        accum["mtp_op_logits"].append(_tensor_diff_metrics(st_fp.mtp_op_logits, st_i8.mtp_op_logits))

        # 3. Contact head
        ch_fp = fp32_backend.predict_contact(
            summary_token=st_fp.summary_token,
            focus_feat=st_fp.local_tokens[:, 0],
            parent_anchor_pos_mm=inp["parent_anchor_pos_mm"],
            parent_anchor_normal=inp["parent_anchor_normal"],
            parent_anchor_type_logits=inp["parent_anchor_type_logits"],
            parent_anchor_feat=inp["parent_anchor_feat"],
            child_anchor_pos_mm=inp["child_anchor_pos_mm"],
            child_anchor_normal=inp["child_anchor_normal"],
            child_anchor_type_logits=inp["child_anchor_type_logits"],
            child_anchor_feat=inp["child_anchor_feat"],
            parent_anchor_idx=inp["parent_anchor_idx"],
            child_anchor_idx=inp["child_anchor_idx"],
        )
        ch_i8 = int8_backend.predict_contact(
            summary_token=st_i8.summary_token,
            focus_feat=st_i8.local_tokens[:, 0],
            parent_anchor_pos_mm=inp["parent_anchor_pos_mm"],
            parent_anchor_normal=inp["parent_anchor_normal"],
            parent_anchor_type_logits=inp["parent_anchor_type_logits"],
            parent_anchor_feat=inp["parent_anchor_feat"],
            child_anchor_pos_mm=inp["child_anchor_pos_mm"],
            child_anchor_normal=inp["child_anchor_normal"],
            child_anchor_type_logits=inp["child_anchor_type_logits"],
            child_anchor_feat=inp["child_anchor_feat"],
            parent_anchor_idx=inp["parent_anchor_idx"],
            child_anchor_idx=inp["child_anchor_idx"],
        )
        accum["contact_pair_logits"].append(_tensor_diff_metrics(ch_fp[0], ch_i8[0]))
        accum["contact_cos_sin"].append(_tensor_diff_metrics(ch_fp[1], ch_i8[1]))
        accum["contact_delta_mm"].append(_tensor_diff_metrics(ch_fp[2], ch_i8[2]))
        accum["contact_p_valid"].append(_tensor_diff_metrics(ch_fp[3], ch_i8[3]))

        # Action-level agreement
        fl_fp, fl_i8 = st_fp.focus_logits[0], st_i8.focus_logits[0]
        focus_top1.append(float(int(np.argmax(fl_fp)) == int(np.argmax(fl_i8))))
        f3_fp = set(np.argsort(-fl_fp)[:3].tolist())
        f3_i8 = set(np.argsort(-fl_i8)[:3].tolist())
        focus_top3.append(len(f3_fp & f3_i8) / 3.0)

        op_top1.append(float(int(np.argmax(st_fp.op_logits[0])) == int(np.argmax(st_i8.op_logits[0]))))
        vl_fp, vl_i8 = st_fp.vocab_logits[0], st_i8.vocab_logits[0]
        vocab_top1.append(float(int(np.argmax(vl_fp)) == int(np.argmax(vl_i8))))
        v4_fp = set(np.argsort(-vl_fp)[:4].tolist())
        v4_i8 = set(np.argsort(-vl_i8)[:4].tolist())
        vocab_top4.append(len(v4_fp & v4_i8) / 4.0)
        color_top1.append(float(int(np.argmax(st_fp.color_logits[0])) == int(np.argmax(st_i8.color_logits[0]))))
        pair_top1.append(float(int(np.argmax(ch_fp[0][0])) == int(np.argmax(ch_i8[0][0]))))
        angle_diffs.append(_angle_diff_deg(ch_fp[1][0], ch_i8[1][0]))
        delta_diffs.append(float(np.max(np.abs(ch_fp[2][0] - ch_i8[2][0]))))
        critic_diffs.append(float(np.max(np.abs(st_fp.critic_scores[0] - st_i8.critic_scores[0]))))

    agg_num: dict[str, dict[str, float]] = {}
    for k, rows in accum.items():
        agg_num[k] = {
            "max_abs_err": float(max(r["max_abs_err"] for r in rows)),
            "mean_abs_err": float(np.mean([r["mean_abs_err"] for r in rows])),
            "rmse": float(np.mean([r["rmse"] for r in rows])),
            "cosine_sim": float(np.mean([r["cosine_sim"] for r in rows])),
        }

    fp32_mb = fp32_backend.bundle.total_size_bytes() / (1024 * 1024)
    int8_mb = int8_backend.bundle.total_size_bytes() / (1024 * 1024)
    return PrecisionConsistencyReport(
        num_samples=int(num_samples),
        num_loops=int(num_loops),
        local_parts_len=int(local_parts_len),
        vocab_size=int(vocab_size),
        fp32_bundle_mb=round(fp32_mb, 3),
        int8_bundle_mb=round(int8_mb, 3),
        compression_ratio=round(fp32_mb / max(int8_mb, 1e-6), 3),
        numerical_metrics=agg_num,
        action_consistency={
            "focus_top1_match_rate": float(np.mean(focus_top1)),
            "focus_top3_overlap": float(np.mean(focus_top3)),
            "op_top1_match_rate": float(np.mean(op_top1)),
            "vocab_top1_match_rate": float(np.mean(vocab_top1)),
            "vocab_top4_overlap": float(np.mean(vocab_top4)),
            "color_top1_match_rate": float(np.mean(color_top1)),
            "contact_pair_top1_match_rate": float(np.mean(pair_top1)),
            "contact_angle_mean_deg_diff": float(np.mean(angle_diffs)),
            "contact_angle_max_deg_diff": float(np.max(angle_diffs)),
            "contact_delta_max_mm_diff": float(np.max(delta_diffs)),
            "critic_max_abs_diff": float(np.max(critic_diffs)),
        },
        pytorch_vs_ort_fp32_max_abs_err=pt_err,
    )
