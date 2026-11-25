"""
Master Runner for R1 Source-Disjoint Baseline Experiment.

Executes:
1. Verification of cleaned LIAR dataset.
2. Source-Disjoint Partitioning (70% Train, 10% Val, 20% Test) on speakers with 0 overlap.
3. Grid Search tuning over C in [0.01, 0.1, 1, 10, 100] on the Validation set.
4. Evaluation on held-out Test speakers.
5. Export of metrics JSON, confusion matrix, classification report, trained model, and plots.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models_r1 import run_r1_experiment


def main():
    results = run_r1_experiment()


if __name__ == "__main__":
    main()
