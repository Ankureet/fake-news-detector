import urllib.request
import time
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
p = subprocess.Popen([sys.executable, "app.py"], cwd=str(root))
time.sleep(2.5)

endpoints = [
    ("/", "Executive Research Dashboard"),
    ("/audit", "Dataset Quality & Bias Audit"),
    ("/experiment/r0", "R0: Random-Split Evaluation"),
    ("/experiment/r1", "R1: Source-Disjoint Evaluation"),
    ("/experiment/r2", "R2: Event-Disjoint Evaluation"),
    ("/experiment/r3", "R3: Temporal Forward-Chaining Evaluation"),
    ("/comparison", "Comprehensive Performance Comparison"),
    ("/visualisations", "Publication Visualisations Gallery"),
    ("/reports", "Research Reports & Download Center"),
    ("/logs", "Experiment Execution History"),
    ("/api/overview", "FakeNewsRobustness Framework"),
    ("/api/comparison", "comparison_table"),
]

success_count = 0
try:
    for ep, expected in endpoints:
        url = f"http://127.0.0.1:5000{ep}"
        req = urllib.request.Request(url, headers={"User-Agent": "ProbeTest/1.0"})
        with urllib.request.urlopen(req) as res:
            data = res.read().decode("utf-8")
            matched = expected in data
            print(f"[{res.status}] {ep:<20} -> Match: {matched}")
            if res.status == 200 and matched:
                success_count += 1

    print(f"\nSuccessfully probed {success_count}/{len(endpoints)} endpoints on live Flask server!")
finally:
    p.terminate()
    p.wait()
    print("Flask server shutdown cleanly.")
