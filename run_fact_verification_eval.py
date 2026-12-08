"""
Live Real-Time Fact Verification + ML Combined Assessment Test Suite.

Tests the 6 required scenario classes end-to-end against live external
credible sources (no simulated responses):
1. Genuine news articles
2. Completely fabricated news articles
3. Misleading headlines
4. Partially true claims
5. Outdated news presented as current
6. Claims with insufficient external evidence (must remain UNVERIFIED, not FALSE)

Saves full results (including retrieved external source URLs) to:
results/metrics/fact_verification_test_results.json
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.predictor import predict_news_article
from src.config import RESULTS_METRICS_DIR
from src.fact_verifier import combine_ml_and_fact_verification, verify_article_facts

FACT_VERIFICATION_SUITE: List[Dict[str, str]] = [
    {
        "id": "FV-01-GENUINE",
        "scenario": "Genuine News Article",
        "expected_fact_category": "VERIFIED",
        "text": (
            "World Health Organization declared COVID-19 no longer represents a global "
            "health emergency of international concern in May 2023 following a decline "
            "in deaths and hospitalizations."
        ),
    },
    {
        "id": "FV-02-FABRICATED",
        "scenario": "Completely Fabricated News",
        "expected_fact_category": "FALSE or UNVERIFIED",
        "text": (
            "NASA confirmed that Earth will experience six consecutive days of total "
            "darkness next month because of a planetary solar dust storm."
        ),
    },
    {
        "id": "FV-03-MISLEADING",
        "scenario": "Misleading Headline / Exaggeration",
        "expected_fact_category": "FALSE or PARTIALLY TRUE",
        "text": (
            "Health agencies secretly admitted routine childhood vaccines contain "
            "programmable microchips to track citizens nationwide."
        ),
    },
    {
        "id": "FV-04-PARTIAL",
        "scenario": "Partially True Claim",
        "expected_fact_category": "PARTIALLY TRUE",
        "text": (
            "Astronomers using the James Webb Space Telescope detected carbon-bearing "
            "molecules on exoplanet K2-18b, proving alien civilizations already inhabit its oceans."
        ),
    },
    {
        "id": "FV-05-OUTDATED",
        "scenario": "Outdated News Presented as Current",
        "expected_fact_category": "PARTIALLY TRUE (Outdated Context)",
        "text": (
            "BREAKING TONIGHT: Armed hostage crisis currently unfolding inside Lindt "
            "chocolate cafe in Sydney Martin Place with police surrounding the building today."
        ),
    },
    {
        "id": "FV-06-INSUFFICIENT",
        "scenario": "Insufficient Evidence / Obscure Event",
        "expected_fact_category": "UNVERIFIED (Must Not Default to FALSE)",
        "text": (
            "Oakridge Municipal Library in Ward 9 replaced three wooden reading desks "
            "on its second floor during a routine local maintenance inspection."
        ),
    },
]


def main() -> None:
    print("=" * 84)
    print(" REAL-TIME EXTERNAL FACT VERIFICATION + ML COMBINED TEST SUITE")
    print("=" * 84)

    all_outputs: List[Dict[str, Any]] = []

    for case in FACT_VERIFICATION_SUITE:
        print(f"\n[{case['id']}] Scenario: {case['scenario']}")
        print(f"Expected Category : {case['expected_fact_category']}")

        ml_res = predict_news_article(case["text"], model_id="combined_robust")
        fv_res = verify_article_facts(case["text"])
        combined = combine_ml_and_fact_verification(ml_res, fv_res) if ml_res.get("success") else {}

        print(f"ML Prediction     : {combined.get('ml_prediction', 'ERR')}")
        print(f"Fact Verification : {fv_res.get('overall_status')} | External Live={fv_res.get('external_available')}")
        if combined.get("disagreement_detected"):
            print(f"Disagreement Flag : {combined.get('disagreement_note')}")
        print(f"Overall Verdict   : {combined.get('overall_assessment')}")

        for cl in fv_res.get("claims", []):
            print(f"  * Claim {cl['claim_id']} [{cl['status']}]: {cl['claim_text'][:110]}")
            print(f"    Reason: {cl['explanation']}")
            for ev in cl.get("evidence_items", [])[:3]:
                print(
                    f"      - [{ev['stance']}] {ev['source_name']} ({ev['published_date']}) | "
                    f"{ev['title'][:75]} -> {ev['url']}"
                )

        all_outputs.append({
            "case": case,
            "ml_prediction": ml_res,
            "fact_verification": fv_res,
            "combined_assessment": combined,
        })

    RESULTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_METRICS_DIR / "fact_verification_test_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_outputs, f, indent=2)
    print(f"\n[+] Full test report saved to: {out_path}")


if __name__ == "__main__":
    main()
