"""
Master Runner for R0 Baseline Experiment: TF-IDF + Logistic Regression.

Executes:
1. Verification of cleaned dataset availability.
2. Grouped Stratified Partitioning (70% Train, 10% Val, 20% Test) to prevent near-duplicate leakage.
3. Grid Search tuning over C in [0.01, 0.1, 1, 10, 100] on the Validation set.
4. Evaluation on held-out Test set.
5. Export of metrics JSON, confusion matrix, classification report, trained model, and publication plots.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASETS_CLEANED_DIR, DATASETS_PROCESSED_DIR
from src.models_lr import run_r0_experiment


def main():
    # Check if cleaned datasets exist; if not, advise user or trigger preprocessing
    c_train = DATASETS_CLEANED_DIR / "train.csv"
    if not c_train.exists():
        print(f"[*] Cleaned data not found in {DATASETS_CLEANED_DIR}. Checking for processed data...")
        p_train = DATASETS_PROCESSED_DIR / "train.csv"
        if not p_train.exists():
            print(f"[!] Neither cleaned nor processed data found.")
            print(f"    Please execute the data loading module first:")
            print(f"      python src/data_io.py")
            print(f"    Then run preprocessing:")
            print(f"      python src/preprocessing.py")
            sys.exit(1)
        else:
            print("[+] Running preprocessing to generate cleaned data...")
            from src.preprocessing import run_preprocessing
            run_preprocessing()

    # Execute the baseline experiment
    results = run_r0_experiment()


if __name__ == "__main__":
    main()
