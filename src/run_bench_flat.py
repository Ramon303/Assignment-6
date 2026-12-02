"""Run every config x 5 fresh processes, then analyze."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
configs = [("cpu", t) for t in (1, 4, 8)] + [("cuda", 1)]
for dev, t in configs:
    for b in (1, 64, 256):
        for r in range(5):
            subprocess.run([sys.executable, os.path.join(here, "bench_flat.py"), "--device", dev,
                            "--threads", str(t), "--batch", str(b), "--rep", str(r)], check=True)
subprocess.run([sys.executable, os.path.join(here, "analyze_flat.py")], check=True)
