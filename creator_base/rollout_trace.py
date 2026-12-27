"""Optional, per-step rollout diagnostics. No files are opened in normal inference."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import sys
from time import perf_counter

_active = ContextVar("rollout_trace", default=None)


def peak_rss_bytes():
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                            ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
            ):
                return counters.peak
        else:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    except (ImportError, AttributeError, OSError):
        pass
    return None


def count(name):
    trace = _active.get()
    if trace is not None:
        trace.stats[name] += 1


def timed(fn):
    @wraps(fn)
    def measured(*args, **kwargs):
        trace = _active.get()
        if trace is None:
            return fn(*args, **kwargs)
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            trace.stats[fn.__name__ + "_calls"] += 1
            trace.stats[fn.__name__ + "_seconds"] += perf_counter() - start
    return measured


class StepTrace:
    def __init__(self, path, episode, step):
        self.path = path
        self.row = dict(episode=episode, step=step)
        self.stats = Counter()
        self.start = self.last = perf_counter()
        self.tier = None

    def emit(self, event, **kwargs):
        self.last = perf_counter()
        row = dict(self.row, event=event, seconds=self.last - self.start,
                   peak_rss_bytes=peak_rss_bytes(), **self.stats, **kwargs)
        with self.path.open("a", encoding="utf8") as out:
            out.write(json.dumps(row) + "\n")

    def close_tier(self):
        if self.tier is not None:
            self.stats[f"tier{self.tier}_seconds"] += perf_counter() - self.tier_start


def candidate(tier, parent, child, pa, ca, rank):
    trace = _active.get()
    if trace is None:
        return
    if tier != trace.tier:
        trace.close_tier()
        trace.tier, trace.tier_start = tier, perf_counter()
    trace.stats[f"tier{tier}_candidates"] += 1
    trace.row.update(tier=tier, parent=parent, child=child, parent_port=int(pa),
                     child_port=int(ca), angle_rank=int(rank))
    if perf_counter() - trace.last >= 5 or trace.stats[f"tier{tier}_candidates"] == 1:
        trace.emit("candidate")


@contextmanager
def trace_step(path, episode, step):
    if path is None:
        yield None
        return
    trace = StepTrace(path, episode, step)
    trace.emit("start")
    token = _active.set(trace)
    try:
        yield trace
    finally:
        _active.reset(token)
        trace.close_tier()
        trace.emit("end" if sys.exc_info()[0] is None else "error")
