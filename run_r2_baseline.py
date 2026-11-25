"""
Master Runner for R2 Event-Disjoint Evaluation Experiment.

Executes:
1. Preparation and verification of the PHEME rumour dataset.
2. Verified Event-Disjoint Partitioning (0 event overlap).
3. Hyperparameter selection on Validation events only.
4. Evaluation on unseen Test events.
5. Scientific event shift degradation analysis.
6. Export of all metrics, reports, models, and publication charts.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models_r2 import run_r2_experiment


def main():
    results = run_r2_experiment()


if __name__ == "__main__":
    main()
