"""
Master Runner for R3 Temporal Evaluation Experiment.

Executes:
1. Publication timestamp audit and UTC normalization on PHEME dataset.
2. Verified Chronological Forward-Chaining Partitioning (Max Train <= Min Val <= Min Test).
3. Cluster integrity enforcement (no duplicate or near-duplicate cluster across folds).
4. Hyperparameter selection on Validation period only.
5. Evaluation on held-out future Test period.
6. Scientific temporal shift degradation analysis against PHEME R0 and R2.
7. Export of all metrics, reports, models, and publication charts.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models_r3 import run_r3_experiment


def main():
    results = run_r3_experiment()


if __name__ == "__main__":
    main()
