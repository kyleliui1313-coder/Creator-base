"""Hardware-agnostic Assembly Action IR and Async Producer-Consumer Queue."""

from __future__ import annotations

import json
import queue
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


IROpType = Literal["PLACE", "MERGE", "REPLACE", "DELETE", "FOLD"]


@dataclass
class GraspHint:
    """Robotic gripper grasp hint aligned to local part geometry."""

    axis: str = "Z"
    width_mm: float = 8.0
    clearance_ok: bool = True


@dataclass
class AssemblyActionIR:
    """Hardware-agnostic standard assembly instruction emitted on every verified step.

    Shared by ToyCreator step-by-step tutorial export and future asynchronous
    robotic arm execution queues.
    """

    step_id: int
    subassembly_id: str
    op: IROpType
    part_id: str
    color: str
    target_pose_mm_quat: list[float]  # [x, y, z, qx, qy, qz, qw]
    approach_vec: list[float]         # [ax, ay, az] unit vector
    n_support: int
    press_force_n: float = 10.0
    grasp_hint: GraspHint = field(default_factory=GraspHint)
    depends_on: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssemblyActionIR:
        gh = data.get("grasp_hint", {})
        grasp = gh if isinstance(gh, GraspHint) else GraspHint(**gh)
        return cls(
            step_id=int(data["step_id"]),
            subassembly_id=str(data["subassembly_id"]),
            op=data["op"],
            part_id=str(data["part_id"]),
            color=str(data["color"]),
            target_pose_mm_quat=[float(x) for x in data["target_pose_mm_quat"]],
            approach_vec=[float(x) for x in data["approach_vec"]],
            n_support=int(data["n_support"]),
            press_force_n=float(data.get("press_force_n", 10.0)),
            grasp_hint=grasp,
            depends_on=[int(x) for x in data.get("depends_on", [])],
        )


class AsyncAssemblyQueue:
    """Asynchronous producer-consumer instruction stream for ToyCreator & robotics.

    Supports streaming emit while planning ("plan-while-building"), JSONL tutorial
    persistence, and dependency-aware consumption with missing-part substitution hooks.
    """

    def __init__(self, maxsize: int = 0) -> None:
        self._q: queue.Queue[AssemblyActionIR] = queue.Queue(maxsize=maxsize)
        self._history: list[AssemblyActionIR] = []

    @property
    def history(self) -> list[AssemblyActionIR]:
        return list(self._history)

    def push(self, action: AssemblyActionIR) -> None:
        self._history.append(action)
        self._q.put(action)

    def pop(self, timeout: float | None = 0.0) -> AssemblyActionIR | None:
        try:
            return self._q.get(block=(timeout is not None and timeout > 0.0), timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> None:
        """Reset queued items and action history (e.g. between rollout episodes)."""
        self._history.clear()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def export_jsonl(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for item in self._history:
                f.write(item.to_json() + "\n")
        return out_path

    @classmethod
    def load_jsonl(cls, path: str | Path) -> list[AssemblyActionIR]:
        items: list[AssemblyActionIR] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(AssemblyActionIR.from_dict(json.loads(line)))
        return items
