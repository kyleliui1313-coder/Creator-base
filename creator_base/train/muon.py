"""Muon (Newton-Schulz orthogonalized momentum) + AdamW hybrid optimizer for Creator 2."""

from __future__ import annotations

from typing import Any, Iterable

import torch
from torch.optim import AdamW, Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute approximate polar factor U V^T of a 2D matrix G via 5-step Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class Muon(Optimizer):
    """Muon optimizer for 2D hidden weight matrices using Newton-Schulz orthogonalization."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Aspect-ratio RMS scaling recommended by Muon
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)

        return loss


class MuonAdamW:
    """Hybrid optimizer pairing Muon (2D hidden linear matrices) with AdamW (1D/conv/head/emb/vision)."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 1e-2,
        adamw_lr: float = 3e-4,
        weight_decay: float = 0.01,
        vision_backbone_lr: float | None = None,
    ) -> None:
        self.muon_lr = float(muon_lr)
        self.adamw_lr = float(adamw_lr)
        self.vision_backbone_lr = (
            float(vision_backbone_lr) if vision_backbone_lr is not None else float(adamw_lr) * 0.25
        )
        self.weight_decay = float(weight_decay)
        self._tracked_ids: set[int] = set()

        muon_params, adamw_params, vision_bb_params = self._partition_named_params(
            model.named_parameters()
        )
        self.muon = (
            Muon(
                [
                    {
                        "params": muon_params,
                        "lr": self.muon_lr,
                        "base_lr": self.muon_lr,
                        "weight_decay": self.weight_decay,
                        "group_name": "muon",
                    }
                ],
                lr=self.muon_lr,
                weight_decay=self.weight_decay,
            )
            if muon_params
            else None
        )
        adamw_groups: list[dict] = []
        if adamw_params:
            adamw_groups.append(
                {
                    "params": adamw_params,
                    "lr": self.adamw_lr,
                    "base_lr": self.adamw_lr,
                    "weight_decay": self.weight_decay,
                    "group_name": "adamw",
                }
            )
        if vision_bb_params:
            adamw_groups.append(
                {
                    "params": vision_bb_params,
                    "lr": self.vision_backbone_lr,
                    "base_lr": self.vision_backbone_lr,
                    "weight_decay": self.weight_decay,
                    "group_name": "vision_backbone",
                }
            )
        self.adamw = (
            AdamW(adamw_groups, lr=self.adamw_lr, weight_decay=self.weight_decay)
            if adamw_groups
            else None
        )
        self.last_grad_norm: float | None = None

    def _partition_named_params(
        self,
        named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    ) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
        muon_params: list[torch.nn.Parameter] = []
        adamw_params: list[torch.nn.Parameter] = []
        vision_bb_params: list[torch.nn.Parameter] = []
        for name, p in named_parameters:
            if not p.requires_grad or id(p) in self._tracked_ids:
                continue
            self._tracked_ids.add(id(p))
            # Never send pretrained ConvNeXt-Pico pwconv1/2 weights into Muon orthogonalized steps!
            if name.startswith("vision_stem.backbone.") or ".vision_stem.backbone." in name:
                vision_bb_params.append(p)
                continue
            # Keep zero-initialized cross-modal/visual residual bridges in AdamW rather than Muon:
            # Muon's Newton-Schulz polar factor U V^T has Frobenius norm sqrt(min(m, n)), which
            # immediately destroys step-0 zero-initialization and injects OOD shockwaves.
            _adamw_only_tokens = (
                "emb",
                "head",
                "queries",
                "vis_lift",
                "cross_view_attn",
                "plucker_proj",
                "world_pose_proj",
                "vis_xattn",
            )
            is_hidden_matrix = (
                p.ndim == 2
                and min(p.shape) >= 64
                and not any(tok in name for tok in _adamw_only_tokens)
            )
            if is_hidden_matrix:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params, vision_bb_params

    def add_parameters(
        self,
        named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
        lr_scale: float = 1.0,
    ) -> int:
        """Append newly unfrozen parameters without wiping existing optimizer states."""
        muon_new, adamw_new, vision_bb_new = self._partition_named_params(named_parameters)
        if muon_new:
            lr_m = self.muon_lr * float(lr_scale)
            grp_m = {
                "params": muon_new,
                "lr": lr_m,
                "base_lr": lr_m,
                "weight_decay": self.weight_decay,
                "group_name": "muon",
            }
            if self.muon is None:
                self.muon = Muon([grp_m], lr=lr_m, weight_decay=self.weight_decay)
            else:
                self.muon.add_param_group(grp_m)
        if adamw_new:
            lr_a = self.adamw_lr * float(lr_scale)
            grp_a = {
                "params": adamw_new,
                "lr": lr_a,
                "base_lr": lr_a,
                "weight_decay": self.weight_decay,
                "group_name": "adamw",
            }
            if self.adamw is None:
                self.adamw = AdamW([grp_a], lr=lr_a, weight_decay=self.weight_decay)
            else:
                self.adamw.add_param_group(grp_a)
        if vision_bb_new:
            lr_v = self.vision_backbone_lr * float(lr_scale)
            grp_v = {
                "params": vision_bb_new,
                "lr": lr_v,
                "base_lr": lr_v,
                "weight_decay": self.weight_decay,
                "group_name": "vision_backbone",
            }
            if self.adamw is None:
                self.adamw = AdamW([grp_v], lr=lr_v, weight_decay=self.weight_decay)
            else:
                self.adamw.add_param_group(grp_v)
        return len(muon_new) + len(adamw_new) + len(vision_bb_new)

    def scale_lr(self, factor: float) -> None:
        """Scale learning rates across all existing parameter groups without losing state."""
        f = float(factor)
        self.muon_lr *= f
        self.adamw_lr *= f
        self.vision_backbone_lr *= f
        for opt in (self.muon, self.adamw):
            if opt is not None:
                for g in opt.param_groups:
                    g["lr"] *= f
                    if "base_lr" in g:
                        g["base_lr"] *= f

    def set_base_lrs(
        self,
        *,
        muon_lr: float | None = None,
        adamw_lr: float | None = None,
        vision_backbone_lr: float | None = None,
    ) -> None:
        """Update base LRs for future and existing parameter groups while preserving optimizer state."""
        if muon_lr is not None:
            self.muon_lr = float(muon_lr)
            if self.muon is not None:
                for g in self.muon.param_groups:
                    g["base_lr"] = self.muon_lr
                    g["lr"] = self.muon_lr
        if adamw_lr is not None:
            self.adamw_lr = float(adamw_lr)
            if self.adamw is not None:
                for g in self.adamw.param_groups:
                    if g.get("group_name") == "adamw":
                        g["base_lr"] = self.adamw_lr
                        g["lr"] = self.adamw_lr
        if vision_backbone_lr is not None:
            self.vision_backbone_lr = float(vision_backbone_lr)
            if self.adamw is not None:
                for g in self.adamw.param_groups:
                    if g.get("group_name") == "vision_backbone":
                        g["base_lr"] = self.vision_backbone_lr
                        g["lr"] = self.vision_backbone_lr

    def set_weight_decay(self, weight_decay: float) -> None:
        """Update weight_decay across all existing parameter groups while preserving optimizer state."""
        wd = float(weight_decay)
        self.weight_decay = wd
        for opt in (self.muon, self.adamw):
            if opt is not None:
                for g in opt.param_groups:
                    g["weight_decay"] = wd

    def apply_lr_factor(self, factor: float) -> None:
        """Set each param group's `lr = group['base_lr'] * factor` (safe across dynamic unfreezes)."""
        f = float(factor)
        for opt in (self.muon, self.adamw):
            if opt is not None:
                for g in opt.param_groups:
                    base = float(g.get("base_lr", g["lr"]))
                    g["lr"] = base * f

    @property
    def param_groups(self) -> list[dict]:
        """Combined parameter groups across Muon and AdamW sub-optimizers."""
        groups: list[dict] = []
        if self.muon is not None:
            groups.extend(self.muon.param_groups)
        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def _active_optimizers(self) -> list[torch.optim.Optimizer]:
        active: list[torch.optim.Optimizer] = []
        for opt in (self.muon, self.adamw):
            if opt is None:
                continue
            if any(p.grad is not None for g in opt.param_groups for p in g["params"]):
                active.append(opt)
        return active

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
            "muon_lr": float(self.muon_lr),
            "adamw_lr": float(self.adamw_lr),
            "vision_backbone_lr": float(self.vision_backbone_lr),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("muon") is not None and self.muon is not None:
            self.muon.load_state_dict(state["muon"])
        if state.get("adamw") is not None and self.adamw is not None:
            self.adamw.load_state_dict(state["adamw"])
        if "muon_lr" in state:
            self.muon_lr = float(state["muon_lr"])
        if "adamw_lr" in state:
            self.adamw_lr = float(state["adamw_lr"])
        if "vision_backbone_lr" in state:
            self.vision_backbone_lr = float(state["vision_backbone_lr"])

    def unscale_(self, scaler: torch.amp.GradScaler) -> None:
        for opt in self._active_optimizers():
            scaler.unscale_(opt)

    def clip_and_step(
        self,
        max_grad_norm: float,
        scaler: torch.amp.GradScaler | None = None,
    ) -> bool:
        """Atomically unscale, check finiteness across both sub-optimizers, clip, and step.

        Prevents two critical FP16 dual-optimizer bugs:
          1. Never lets a NaN/Inf in one sub-optimizer poison finite grads in the other via joint
             `clip_grad_norm_`, and never steps one sub-optimizer while skipping the other.
          2. Never calls `scaler.unscale_`/`scaler.step` on a sub-optimizer with zero grads
             (avoids `AssertionError: No inf checks were recorded for this optimizer`).
        """
        active_opts = self._active_optimizers()
        if not active_opts:
            return False

        active_params = [
            p for opt in active_opts for g in opt.param_groups for p in g["params"] if p.grad is not None
        ]
        if scaler is not None:
            for opt in active_opts:
                scaler.unscale_(opt)
            norms = torch.stack([p.grad.detach().float().norm(2) for p in active_params])
            total_norm = torch.linalg.vector_norm(norms)
            self.last_grad_norm = float(total_norm.item())
            if not bool(torch.isfinite(total_norm)):
                # Skip BOTH sub-optimizers atomically and back off GradScaler without poisoning grads
                cur_scale = float(scaler.get_scale())
                backoff = float(scaler.get_backoff_factor())
                scaler.update(new_scale=max(cur_scale * backoff, 1.0))
                return False
            torch.nn.utils.clip_grad_norm_(active_params, max_grad_norm)
            for opt in active_opts:
                scaler.step(opt)
            scaler.update()
            return True

        total_norm = torch.nn.utils.clip_grad_norm_(active_params, max_grad_norm)
        self.last_grad_norm = float(total_norm.item())
        for opt in active_opts:
            opt.step()
        return True

    def step(self, scaler: torch.amp.GradScaler | None = None) -> None:
        active_opts = self._active_optimizers()
        if not active_opts:
            return
        if scaler is not None:
            for opt in active_opts:
                scaler.step(opt)
            scaler.update()
        else:
            for opt in active_opts:
                opt.step()
