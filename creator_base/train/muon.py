"""Muon (Newton-Schulz orthogonalized momentum) + AdamW hybrid optimizer for Creator 2."""

from __future__ import annotations

from typing import Iterable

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
    """Hybrid optimizer pairing Muon (2D hidden linear matrices) with AdamW (1D/conv/head/emb)."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 1e-2,
        adamw_lr: float = 3e-4,
        weight_decay: float = 0.01,
    ) -> None:
        muon_params: list[torch.nn.Parameter] = []
        adamw_params: list[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_matrix = (
                p.ndim == 2
                and min(p.shape) >= 64
                and "emb" not in name
                and "head" not in name
                and "queries" not in name
            )
            if is_hidden_matrix:
                muon_params.append(p)
            else:
                adamw_params.append(p)

        self.muon = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay) if muon_params else None
        self.adamw = AdamW(adamw_params, lr=adamw_lr, weight_decay=weight_decay) if adamw_params else None

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()
