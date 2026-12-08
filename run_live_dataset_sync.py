"""
Updates datasets/cleaned/live_verified_news.csv with today's latest credible
Tier 1-4 news reports and fact-checked debunks, then retrains combined_robust_v3
(keeping LIAR R0/R1 and PHEME R2/R3 benchmark evaluations strictly untouched).
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.predictor import retrain_combined_model
from src.live_news_updater import sync_live_verified_news_dataset


def main() -> None:
    print("=" * 80)
    print(" SYNCING TODAY'S CREDIBLE NEWS & FACT-CHECK DEBUNKS")
    print("=" * 80)
    sync_res = sync_live_verified_news_dataset()
    print(json.dumps(sync_res, indent=2))

    if sync_res.get("total_live_records", 0) > 0:
        print("\n" + "=" * 80)
        print(" RETRAINING COMBINED ROBUST v3 MODEL WITH LATEST VOCABULARY")
        print("=" * 80)
        meta = retrain_combined_model()
        print(
            f"[+] Selected Classifier : {meta['selected_classifier']}\n"
            f"[+] Train / Val Rows    : {meta['train_samples']} / {meta['val_samples']}\n"
            f"[+] Validation Macro-F1 : {meta['validation_macro_f1']} | Acc={meta['validation_accuracy']}"
        )
    else:
        print("\n[!] Skipping ML retraining because no live RSS feeds were reachable.")


if __name__ == "__main__":
    main()
