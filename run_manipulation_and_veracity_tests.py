"""
Comprehensive Verification & Manipulation Test Suite.

Validates:
1. Preprocessing preservation of negations (NOT, NEVER, DID NOT, REJECTED), dates,
   numbers, names, and locations.
2. Original-source comparison & manipulation detection across ALL perturbation types
   on sample articles and realistic multi-sentence news reports:
   - Unchanged original article -> TRUE
   - Harmless punctuation / formatting / spelling edits -> TRUE (NOT MANIPULATED)
   - One-word semantic reversal (approved->rejected, announced->cancelled) -> MANIPULATED
   - Negation insertion/removal (did not, not, never, no longer->still) -> MANIPULATED
   - Date change (December 20 -> December 25, May 2023 -> May 2021) -> MANIPULATED
   - Number / scale change (50 -> 500, million -> billion) -> MANIPULATED
   - Person / organization name swap -> MANIPULATED
   - Location swap -> MANIPULATED
   - Statement / role reversal (A defeated B -> B defeated A) -> MANIPULATED
   - Multiple sentence alterations -> MANIPULATED
   - Completely fabricated news article -> FAKE
   - Unverifiable obscure claim -> UNVERIFIED (never treated as TRUE)
3. Automatic lookup against trusted local corpus (no reference_text supplied) AND
   optional live external verification when internet access is available.

Usage:
    python run_manipulation_and_veracity_tests.py
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.predictor import evaluate_article_pipeline
from src.config import RESULTS_METRICS_DIR
from src.manipulation_detector import compare_against_original_source
from src.preprocessing import clean_text_statement


def test_preprocessing_preserves_context() -> List[Dict[str, Any]]:
    samples = [
        ("Did NOT approve on Dec 25, 2026 in New Delhi for $500M!", ["did not", "approve", "dec", "25", "2026", "new delhi", "$500m"]),
        ("The government REJECTED the proposal and NEVER agreed.", ["rejected", "never"]),
        ("Obama didn't sign the 2015 treaty in Paris.", ["did not", "2015", "paris", "obama"]),
    ]
    results = []
    for text, must_contain in samples:
        cleaned = clean_text_statement(text).lower()
        missing = [tok for tok in must_contain if tok not in cleaned]
        results.append({
            "test": "preprocessing_preservation",
            "input": text,
            "cleaned": cleaned,
            "passed": len(missing) == 0,
            "missing": missing,
        })
    return results


def build_perturbation_suite() -> List[Dict[str, Any]]:
    """Builds systematic test cases including all required Section 3 examples & dashboard samples."""
    policy_orig = "The government approved the new policy on December 20."
    econ_orig = "National industrial output increased while the team won the championship before 100 people in India."
    gov_orig = "The government approved the urban transit proposal in New Delhi on December 20, 2025 with $250 million funding."
    min_orig = "The health minister announced the new vaccination policy in Geneva after 14 days of clinical review."
    pheme_orig = "NSW Police confirm three people have emerged from the Lindt cafe in Martin Place"
    multi_orig = (
        "National Aviation Safety Board approved the updated runway lighting standard on March 10, 2024 in Chicago. "
        "Officials allocated $40 million to upgrade 12 regional airports before winter."
    )
    reversal_orig = "TechCorp acquired DataSystems in a $2 billion agreement announced in Seattle."

    return [
        # Exact Section 3 benchmark cases (Approved->Rejected, Increased->Decreased, Won->Lost, Dec 20->Dec 25, 100->1,000, India->Pakistan)
        {"id": "S3_01_POLICY_ORIGINAL", "expected": "TRUE", "submitted": policy_orig, "reference": policy_orig},
        {"id": "S3_02_APPROVED_TO_REJECTED", "expected": "MANIPULATED", "submitted": "The government rejected the new policy on December 20.", "reference": policy_orig},
        {"id": "S3_03_DEC20_TO_DEC25", "expected": "MANIPULATED", "submitted": "The government approved the new policy on December 25.", "reference": policy_orig},
        {"id": "S3_04_INCREASED_TO_DECREASED", "expected": "MANIPULATED", "submitted": "National industrial output decreased while the team won the championship before 100 people in India.", "reference": econ_orig},
        {"id": "S3_05_WON_TO_LOST", "expected": "MANIPULATED", "submitted": "National industrial output increased while the team lost the championship before 100 people in India.", "reference": econ_orig},
        {"id": "S3_06_100_TO_1000_PEOPLE", "expected": "MANIPULATED", "submitted": "National industrial output increased while the team won the championship before 1,000 people in India.", "reference": econ_orig},
        {"id": "S3_07_INDIA_TO_PAKISTAN", "expected": "MANIPULATED", "submitted": "National industrial output increased while the team won the championship before 100 people in Pakistan.", "reference": econ_orig},
        {"id": "S3_08_NO_REF_NO_FABRICATE", "expected": "UNVERIFIED", "submitted": "The regional water authority adjusted meter billing on November 12 in Springfield.", "reference": None},
        # General & Harmless & Multi-sentence cases
        {"id": "T01_UNCHANGED_GOV", "expected": "TRUE", "submitted": gov_orig, "reference": gov_orig},
        {"id": "T02_UNCHANGED_MINISTER", "expected": "TRUE", "submitted": min_orig, "reference": min_orig},
        # 2. Harmless changes (punctuation, capitalization, spacing, spelling fix) -> TRUE
        {
            "id": "T03_HARMLESS_PUNCT_CASE",
            "expected": "TRUE",
            "submitted": "The  Government approved the urban transit proposal in New Delhi on December 20, 2025 with $250 million funding!",
            "reference": gov_orig,
        },
        {
            "id": "T04_HARMLESS_SPELLING",
            "expected": "TRUE",
            "submitted": "The government approved the urban transit proposl in New Delhi on December 20, 2025 with $250 million funding.",
            "reference": gov_orig,
        },
        # 3. One-word semantic alteration -> MANIPULATED
        {
            "id": "T05_WORD_APPROVED_REJECTED",
            "expected": "MANIPULATED",
            "submitted": "The government rejected the urban transit proposal in New Delhi on December 20, 2025 with $250 million funding.",
            "reference": gov_orig,
        },
        {
            "id": "T06_WORD_ANNOUNCED_CANCELLED",
            "expected": "MANIPULATED",
            "submitted": "The health minister cancelled the new vaccination policy in Geneva after 14 days of clinical review.",
            "reference": min_orig,
        },
        # 4. Negation alteration -> MANIPULATED
        {
            "id": "T07_NEGATION_DID_NOT",
            "expected": "MANIPULATED",
            "submitted": "The government did not approve the urban transit proposal in New Delhi on December 20, 2025 with $250 million funding.",
            "reference": gov_orig,
        },
        {
            "id": "T08_NEGATION_NEVER",
            "expected": "MANIPULATED",
            "submitted": "NSW Police confirm three people have never emerged from the Lindt cafe in Martin Place",
            "reference": pheme_orig,
        },
        # 5. Date change -> MANIPULATED
        {
            "id": "T09_DATE_DEC20_DEC25",
            "expected": "MANIPULATED",
            "submitted": "The government approved the urban transit proposal in New Delhi on December 25, 2025 with $250 million funding.",
            "reference": gov_orig,
        },
        # 6. Number / quantity change -> MANIPULATED
        {
            "id": "T10_NUMBER_250_500",
            "expected": "MANIPULATED",
            "submitted": "The government approved the urban transit proposal in New Delhi on December 20, 2025 with $500 million funding.",
            "reference": gov_orig,
        },
        {
            "id": "T11_NUMBER_THREE_THIRTY",
            "expected": "MANIPULATED",
            "submitted": "NSW Police confirm thirty people have emerged from the Lindt cafe in Martin Place",
            "reference": pheme_orig,
        },
        # 7. Person / organization name change -> MANIPULATED
        {
            "id": "T12_ORG_NSW_FBI",
            "expected": "MANIPULATED",
            "submitted": "FBI confirm three people have emerged from the Lindt cafe in Martin Place",
            "reference": pheme_orig,
        },
        # 8. Location change -> MANIPULATED
        {
            "id": "T13_LOCATION_DELHI_MUMBAI",
            "expected": "MANIPULATED",
            "submitted": "The government approved the urban transit proposal in Mumbai on December 20, 2025 with $250 million funding.",
            "reference": gov_orig,
        },
        # 9. Reversed statement -> MANIPULATED
        {
            "id": "T14_REVERSED_ROLE",
            "expected": "MANIPULATED",
            "submitted": "DataSystems acquired TechCorp in a $2 billion agreement announced in Seattle.",
            "reference": reversal_orig,
        },
        # 10. Multiple sentence alterations -> MANIPULATED
        {
            "id": "T15_MULTI_SENTENCE_EDIT",
            "expected": "MANIPULATED",
            "submitted": (
                "National Aviation Safety Board rejected the updated runway lighting standard on March 18, 2024 in Boston. "
                "Officials allocated $400 million to upgrade 12 regional airports before winter."
            ),
            "reference": multi_orig,
        },
        # 11. Local corpus auto-lookup without explicit reference_text (PHEME sample #3 edited)
        {
            "id": "T16_AUTO_CORPUS_DATE_NUMBER",
            "expected": "MANIPULATED",
            "submitted": "NSW Police confirm 300 people have emerged from the Lindt cafe in Martin Place #sydneysiege",
            "reference": None,
        },
        {
            "id": "T17_AUTO_CORPUS_UNCHANGED",
            "expected": "TRUE",
            "submitted": "NSW Police confirm three people have emerged from the Lindt cafe in Martin Place #sydneysiege",
            "reference": None,
        },
        # 12. Completely fabricated sensational hoax -> FAKE
        {
            "id": "T18_FABRICATED_HOAX",
            "expected": "FAKE",
            "submitted": (
                "Breaking exclusive: Cash withdrawals at all major national banks are frozen indefinitely "
                "tonight as emergency digital currency confiscation begins at midnight. Wake up people!"
            ),
            "reference": None,
        },
        # 13. Internal impossible calendar/timeline -> FAKE
        {
            "id": "T19_IMPOSSIBLE_TIMELINE",
            "expected": "FAKE",
            "submitted": "On February 30, 2029, the committee passed emergency maritime tariffs in Geneva.",
            "reference": None,
        },
        # 14. Obscure unverifiable claim -> UNVERIFIED (must NOT be TRUE)
        {
            "id": "T20_UNVERIFIED_OBSCURE",
            "expected": "UNVERIFIED",
            "submitted": "Oakridge Municipal Library in Ward 9 replaced three wooden reading desks during a routine maintenance inspection.",
            "reference": None,
        },
    ]


def main() -> None:
    print("=" * 84)
    print(" FAKE NEWS & MANIPULATED NEWS MULTI-LAYER VERIFICATION TEST SUITE")
    print("=" * 84)

    prep_results = test_preprocessing_preserves_context()
    prep_passed = sum(1 for r in prep_results if r["passed"])
    print(f"\n[1] Preprocessing Context Preservation: {prep_passed}/{len(prep_results)} passed")
    for r in prep_results:
        print(f"  - [{'PASS' if r['passed'] else 'FAIL'}] {r['input']} -> {r['cleaned']}")

    suite = build_perturbation_suite()
    case_results = []
    passed_count = 0

    print(f"\n[2] Running {len(suite)} Perturbation, Manipulation, Fake & Unverified Scenarios...")
    for case in suite:
        res = evaluate_article_pipeline(
            case["submitted"],
            model_id="combined_robust",
            reference_text=case.get("reference"),
            enable_fact_check=True,
            print_debug=True,
        )
        fv_res = res.get("fact_verification") or {}
        combined = res.get("combined_assessment") or {}

        actual = combined.get("final_verdict", "ERROR")
        ok = actual == case["expected"]
        if ok:
            passed_count += 1

        oc = fv_res.get("original_source_comparison") or {}
        mark = "PASS" if ok else "FAIL"
        print(
            f"  [{mark}] {case['id']:28s} | Expected={case['expected']:11s} | Actual={actual:11s} "
            f"| Conf={combined.get('final_confidence_pct', 0.0):5.1f}% | DiffStatus={oc.get('comparison_status', 'N/A')}"
        )
        if not ok:
            print(f"         Reason: {combined.get('overall_assessment')} | {fv_res.get('status_message')}")

        case_results.append({
            "id": case["id"],
            "expected": case["expected"],
            "actual": actual,
            "passed": ok,
            "ml_prediction": combined.get("ml_prediction"),
            "ml_confidence_pct": combined.get("ml_confidence_pct"),
            "final_confidence_pct": combined.get("final_confidence_pct"),
            "confidence_explanation": combined.get("confidence_explanation"),
            "manipulation_status": combined.get("manipulation_status"),
            "word_changes": oc.get("word_changes", []),
            "changed_sentences": oc.get("changed_sentences", []),
        })

    # Verify diff highlighter directly
    diff_sample = compare_against_original_source(
        "The government rejected the proposal on December 25.",
        "The government approved the proposal on December 20.",
    )
    print(f"\n[3] Diff Engine Highlight Sample Status: {diff_sample['comparison_status']} ({diff_sample['substantive_changes_count']} substantive)")

    RESULTS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_METRICS_DIR / "manipulation_veracity_test_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "preprocessing_tests": prep_results,
                "scenario_summary": {"passed": passed_count, "total": len(suite)},
                "scenarios": case_results,
            },
            f,
            indent=2,
        )

    print(f"\nSUMMARY: Preprocessing {prep_passed}/{len(prep_results)} | Scenarios {passed_count}/{len(suite)} passed.")
    print(f"Saved detailed test report to: {out_file}")
    if prep_passed < len(prep_results) or passed_count < len(suite):
        sys.exit(1)


if __name__ == "__main__":
    main()
