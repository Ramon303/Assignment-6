"""Run every config x 5 fresh processes, then analyze."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
configs = [("cpu", t) for t in (1, 4, 8)] + [("cuda", 1)]
for model, (dev, t) in [(m, c) for m in ("flat", "hier") for c in configs]:
    for b in (1, 64, 256):
        for r in range(5):
            subprocess.run([sys.executable, os.path.join(here, "bench_flat.py"), "--device", dev,
                            "--threads", str(t), "--batch", str(b), "--rep", str(r), "--model", model], check=True)
for s in ("analyze_flat.py", "analyze_hier.py"):
    subprocess.run([sys.executable, os.path.join(here, s)], check=True)
