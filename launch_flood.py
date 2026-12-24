"""Wait for this run's probes and preprocessing, then start the CPU experiment."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path("runs")
    for tag in ("3001", "2453a", "128"):
        lines = (root / f"v2_{tag}.log").read_text().splitlines()
        scores = [float(line.split("(")[1].split(",")[0])
                  for line in lines if line.startswith("1000 train ")]
        expected = 1 if tag == "128" else 2
        if len(scores) != expected or not all(math.isfinite(s) and 0 < s <= 1 for s in scores):
            raise ValueError(f"Check probe {tag}: {scores}")
        if tag != "128" and scores[0] < .95:
            raise ValueError("Single-part memorization failed")
        print(tag, scores, flush=True)
    manifest = Path("data/flood64/manifest.json")
    print("Waiting for full preprocessing", flush=True)
    while True:
        log = (root/"floodprep.log").read_text()
        if manifest.exists() and "\nvalid " in log:
            break
        if "Traceback" in (root/"floodprep.err").read_text():
            raise RuntimeError("Inspect runs/floodprep.err")
        time.sleep(15)
    rows = json.loads(manifest.read_text())
    previous = json.loads(Path("data/full0a/manifest.json").read_text())
    candidates = {r["geometry"] for r in previous if "geometry" in r}
    approved = sum("agreement" in r for r in previous)
    if {r["geometry"] for r in rows} != candidates or sum("pos_ratio" in r for r in rows) < approved:
        raise ValueError("Inspect coverage before training")
    subprocess.run([sys.executable, "-u", "train_ldraw.py", "--epochs", "20"], check=True)


if __name__ == "__main__":
    main()
