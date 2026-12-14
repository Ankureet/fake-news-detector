"""
Regression & Accuracy Test Suite for Phase 1-3 Veracity, Manipulation & ML Fixes.

Covers:
- Phase 1: Stance alignment (preventing topic-overlap Fake->TRUE and true-denial->FAKE),
  Trojan-horse multi-claim aggregation, PARTIALLY TRUE != MANIPULATED, and ML override guards.
- Phase 2: Headline vs full-report word diff, expanded antonyms & prefix opposites,
  word-numbers, subject-object role reversal, publish-date vs event-date isolation,
  alias-aware location checks, and future-context timeline guards.
- Phase 3: Weighted ensemble feature explanation blending across LR + CalSVC + ComplementNB.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from gui.predictor import _extract_linear_coefs
from src.fact_verifier import (
    _check_internal_timeline_consistency,
    _detect_claim_manipulations,
    _extract_factual_slots,
    _judge_claim_from_evidence,
    _score_evidence_relevance_and_stance,
    combine_ml_and_fact_verification,
)
from src.manipulation_detector import are_semantic_opposites, detect_manipulation


def _make_claim(text: str, entities=None, stats=None, dates=None, verbs=None):
    return {
        "claim_id": "C1",
        "claim_text": text,
        "entities": entities or [],
        "statistics": stats or [],
        "dates": dates or [],
        "event_verbs": verbs or [],
    }


def _make_ev(title: str, snippet: str = "", tier: int = 3, domain: str = "reuters.com", pub_date: str = "2026-05-10"):
    return {
        "provider": "Test Provider",
        "title": title,
        "snippet": snippet or title,
        "explicit_rating": "",
        "url": f"https://{domain}/article",
        "source_name": domain,
        "source_domain": domain,
        "tier": tier,
        "tier_label": f"Tier {tier}",
        "published_date": pub_date,
    }


# ---------------------------------------------------------------------------
# Phase 1 Tests
# ---------------------------------------------------------------------------
def test_topic_overlap_caution_headline_does_not_support_fake_claim():
    claim = _make_claim(
        "NASA confirmed an asteroid will hit Earth in May 2026.",
        entities=["NASA", "Earth"],
        dates=["May 2026"],
        verbs=["confirmed"],
    )
    ev = _make_ev("NASA says asteroid will safely pass Earth in May 2026", domain="bbc.com")
    scored = _score_evidence_relevance_and_stance(claim, ev)
    assert scored["stance"] != "SUPPORTS"


def test_true_denial_news_not_falsely_contradicted_by_matching_denial():
    claim = _make_claim(
        "Court says there is no evidence against accused and officials deny charges.",
        entities=["Court"],
    )
    ev = _make_ev(
        "Court finds no evidence against accused; officials deny charges",
        domain="thehindu.com",
    )
    scored = _score_evidence_relevance_and_stance(claim, ev)
    assert scored["stance"] != "CONTRADICTS"


def test_partially_true_does_not_become_manipulated():
    ml_res = {
        "success": True,
        "predicted_short": "REAL",
        "predicted_class": 0,
        "confidence_pct": 68.0,
        "real_probability_pct": 68.0,
        "fake_probability_pct": 32.0,
        "sensational_cues": 0,
        "is_uncertain": False,
    }
    fv_res = {
        "overall_status": "PARTIALLY TRUE",
        "external_available": True,
        "manipulation_detected": False,
        "internal_contradictions": [],
        "original_source_comparison": {"original_found": False, "comparison_status": "NO_ORIGINAL_FOUND"},
        "claims": [{"supporting_sources_count": 1, "contradicting_sources_count": 0, "manipulation_types": []}],
        "status_message": "Older framing detected.",
    }
    combined = combine_ml_and_fact_verification(ml_res, fv_res)
    assert combined["final_verdict"] == "UNVERIFIED"
    assert combined["final_verdict"] != "MANIPULATED"


def test_unverified_moderate_ml_with_routine_news_word_stays_unverified():
    ml_res = {
        "success": True,
        "predicted_short": "FAKE",
        "predicted_class": 1,
        "confidence_pct": 68.0,
        "real_probability_pct": 32.0,
        "fake_probability_pct": 68.0,
        "sensational_cues": 1,
        "is_uncertain": False,
    }
    fv_res = {
        "overall_status": "UNVERIFIED",
        "external_available": True,
        "manipulation_detected": False,
        "internal_contradictions": [],
        "original_source_comparison": {"original_found": False, "comparison_status": "NO_ORIGINAL_FOUND"},
        "claims": [{"supporting_sources_count": 0, "contradicting_sources_count": 0, "manipulation_types": []}],
        "status_message": "Insufficient external evidence.",
    }
    combined = combine_ml_and_fact_verification(ml_res, fv_res)
    assert combined["final_verdict"] == "UNVERIFIED"


# ---------------------------------------------------------------------------
# Phase 2 Tests
# ---------------------------------------------------------------------------
def test_expanded_antonyms_and_prefix_opposites():
    assert are_semantic_opposites("legal", "illegal")
    assert are_semantic_opposites("safe", "toxic")
    assert are_semantic_opposites("built", "destroyed")
    assert are_semantic_opposites("vaccinated", "unvaccinated")
    assert not are_semantic_opposites("unit", "it")


def test_headline_brevity_and_synonym_do_not_false_trigger_manipulation():
    res = detect_manipulation(
        "Officials stated that India signed a trade agreement with Japan in Tokyo.",
        external_evidence_items=[
            {
                "tier": 3,
                "title": "India signed a trade agreement with Japan - Reuters",
                "snippet": "India signed a trade agreement with Japan",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "published_date": "2026-05-10",
                "url": "https://reuters.com/1",
            }
        ],
    )
    assert res["comparison_status"] != "MANIPULATED"


def test_role_reversal_caught_in_reference_diff_and_slot_check():
    diff_res = detect_manipulation(
        "India defeated Australia in the final.",
        reference_text="Australia defeated India in the final.",
    )
    assert diff_res["comparison_status"] == "MANIPULATED"
    assert "Statement / Role Reversal" in diff_res["change_categories"]

    claim = _make_claim("India defeated Australia in the final.", entities=["India", "Australia"])
    ev1 = _score_evidence_relevance_and_stance(claim, _make_ev("Australia defeated India in the final", domain="bbc.com"))
    ev2 = _score_evidence_relevance_and_stance(claim, _make_ev("Australia defeated India in the final match", domain="reuters.com"))
    findings = _detect_claim_manipulations(claim, [ev1, ev2])
    assert any("Role Reversal" in f[0] for f in findings)


def test_word_number_extraction_and_one_pronoun_guard():
    slots = _extract_factual_slots("Five people were injured in the accident.")
    assert any(q["scaled_val"] == 5.0 and q["unit"] == "people" for q in slots["quantities"])

    pronoun_slots = _extract_factual_slots("She is one of the ministers attending.")
    assert pronoun_slots["quantities"] == []


def test_publish_date_does_not_trigger_event_date_manipulation():
    claim = _make_claim(
        "Ministry launched the health scheme on May 10.",
        entities=["Ministry"],
        dates=["May 10"],
        verbs=["launched"],
    )
    # Headline mentions no event date in text, only published 4 days later
    ev = _score_evidence_relevance_and_stance(
        claim,
        _make_ev("Ministry launches national health scheme across states", pub_date="2026-05-14"),
    )
    findings = _detect_claim_manipulations(claim, [ev])
    assert not any("Specific date" in f[0] for f in findings)


def test_future_context_noun_guard_in_internal_timeline():
    assert _check_internal_timeline_consistency("Parliament approved the 2027 World Cup venue.") == []
    assert len(_check_internal_timeline_consistency("Einstein died in 2029 in Princeton.")) >= 1


def test_place_alias_does_not_false_trigger_location_swap():
    claim = _make_claim("US announced new tariffs on steel imports.", entities=["US"], verbs=["announced"])
    ev = _score_evidence_relevance_and_stance(
        claim,
        _make_ev("United States announces new tariffs on steel imports", domain="apnews.com"),
    )
    findings = _detect_claim_manipulations(claim, [ev])
    assert not any("Entity/location" in f[0] for f in findings)


# ---------------------------------------------------------------------------
# Phase 3 Tests
# ---------------------------------------------------------------------------
def test_extract_linear_coefs_blends_voting_ensemble():
    texts = [
        "official ministry report confirms growth",
        "government released audited economic data",
        "parliament passed budget bill cleanly",
        "shocking fake hoax microchip conspiracy",
        "secret coverup miracle cure exposed",
        "rigged stolen plot nobody talking",
    ]
    y = np.array([0, 0, 0, 1, 1, 1])
    vec = TfidfVectorizer(min_df=1)
    X = vec.fit_transform(texts)

    lr = LogisticRegression(random_state=42)
    svc = CalibratedClassifierCV(LinearSVC(random_state=42), cv=2)
    nb = ComplementNB(alpha=0.5)
    voting = VotingClassifier(
        estimators=[("lr", lr), ("svc", svc), ("nb", nb)],
        voting="soft",
        weights=[2.0, 2.0, 1.0],
    )
    voting.fit(X, y)

    blended = _extract_linear_coefs(voting)
    assert blended is not None
    assert blended.shape == (X.shape[1],)
    assert np.isfinite(blended).all()


def test_not_change_paraphrase_not_flagged_as_negation_manipulation():
    claim = _make_claim("RBI did not change interest rates in the policy meeting.", entities=["RBI"])
    ev = _score_evidence_relevance_and_stance(
        claim,
        _make_ev("RBI kept interest rates unchanged in the policy meeting", domain="reuters.com"),
    )
    assert ev["stance"] == "SUPPORTS"
    assert _detect_claim_manipulations(claim, [ev]) == []


def test_role_reversal_handles_leading_weekday_and_passive_voice():
    claim = _make_claim("On Monday, India defeated Australia in the final.", entities=["India", "Australia"])
    ev = _score_evidence_relevance_and_stance(
        claim,
        _make_ev("Australia defeated India in the final", domain="bbc.com"),
    )
    findings = _detect_claim_manipulations(claim, [ev])
    assert any("Role Reversal" in f[0] for f in findings)

    passive_rev = detect_manipulation(
        "India was defeated by Australia in the final.",
        reference_text="India defeated Australia in the final.",
    )
    assert passive_rev["comparison_status"] == "MANIPULATED"
    assert "Statement / Role Reversal" in passive_rev["change_categories"]
