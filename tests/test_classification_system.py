"""
Comprehensive unit and integration tests for the 4-class Fake News Classification System:
TRUE | FALSE | MANIPULATED | UNVERIFIED.

Uses deterministic offline stubs for external network calls where appropriate so
all evidence-based, manipulation, grammar, quotation, and uncertainty rules are
tested reliably without fabricating live sources.
"""

from typing import Any, Dict, List
import pytest

import app as flask_app_module
import src.fact_verifier as fv_mod
from gui.predictor import evaluate_article_pipeline
from src.fact_verifier import (
    combine_ml_and_fact_verification,
    extract_entities_and_claims,
    verify_article_facts,
)
from src.manipulation_detector import compare_against_original_source, detect_manipulation


def _fake_ml_result(pred_short: str = "REAL", real_pct: float = 82.0) -> Dict[str, Any]:
    pred_class = 0 if pred_short == "REAL" else 1
    fake_pct = round(100.0 - real_pct, 2)
    return {
        "success": True,
        "predicted_label": pred_short,
        "predicted_short": pred_short,
        "predicted_class": pred_class,
        "confidence_pct": real_pct if pred_class == 0 else fake_pct,
        "real_probability_pct": real_pct,
        "fake_probability_pct": fake_pct,
        "sensational_cues": 0,
        "is_uncertain": False,
        "meaningful_lexical_hits": 6,
        "matched_vocab_count": 6,
        "model_id": "combined_robust",
        "model_name": "Combined Robust v3",
        "word_count": 12,
        "original_text": "",
        "cleaned_text": "",
        "explanation": "ML test stub",
    }


def _mock_network_evidence(monkeypatch, rss_items: List[Dict[str, Any]]):
    """Mocks external network search providers deterministically without touching network."""
    monkeypatch.setattr(fv_mod, "_query_google_news_rss", lambda q, include_factcheck_pass=True: (True, list(rss_items), None))
    monkeypatch.setattr(fv_mod, "_query_crossref_api", lambda q: (True, [], None))
    monkeypatch.setattr(fv_mod, "_query_wikipedia_api", lambda q: (True, [], None))


def _mock_network_unavailable(monkeypatch):
    monkeypatch.setattr(fv_mod, "_query_google_news_rss", lambda q, include_factcheck_pass=True: (False, [], "Offline test"))
    monkeypatch.setattr(fv_mod, "_query_crossref_api", lambda q: (False, [], "Offline test"))
    monkeypatch.setattr(fv_mod, "_query_wikipedia_api", lambda q: (False, [], "Offline test"))


# ---------------------------------------------------------------------------
# 1. TRUE — Completely genuine news & harmless grammatical changes
# ---------------------------------------------------------------------------
class TestTrueClassification:
    def test_genuine_news_verbatim_against_original_is_true(self, monkeypatch):
        _mock_network_unavailable(monkeypatch)
        orig = "The Reserve Bank of India kept the repo rate unchanged at 6.5 percent on Friday."
        fv = verify_article_facts(orig, reference_text=orig)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 84.0), fv)
        assert combined["final_verdict"] == "TRUE"
        assert combined["original_source"] is not None
        assert combined["specific_changes_detected"] == []

    def test_rewritten_paraphrased_genuine_news_returns_true_even_when_ml_says_fake(self, monkeypatch):
        """Rewritten genuine news with different wording ('decided not to change' vs 'kept steady') must be TRUE."""
        claim_text = (
            "On Friday, the Reserve Bank of India decided not to change its benchmark lending rate, "
            "keeping it at 6.5 percent as price pressures moderated."
        )
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "India's central bank kept its key interest rate steady at 6.5% on Friday amid easing inflation - Reuters",
                "snippet": "India's central bank kept its key interest rate steady at 6.5% on Friday amid easing inflation.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/world/india/central-bank-rate-steady",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-07",
            },
            {
                "provider": "Google News RSS",
                "title": "RBI leaves benchmark repo rate unchanged at 6.5 percent as inflation cools - BBC",
                "snippet": "RBI leaves benchmark repo rate unchanged at 6.5 percent as inflation cools.",
                "explicit_rating": "",
                "url": "https://www.bbc.com/news/business-rbi-repo-unchanged",
                "source_name": "BBC News",
                "source_domain": "bbc.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-07",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("FAKE", 12.0), fv)
        assert combined["final_verdict"] == "TRUE"
        assert combined["manipulation_detected"] is False

    def test_verified_true_news_is_never_overridden_by_auto_diff_wording_differences(self, monkeypatch):
        """Even if a local/external snippet has wording differences, verified TRUE claims cannot be overridden to MANIPULATED."""
        claim_text = "ISRO launched the Aditya solar observation satellite from Sriharikota in September."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "ISRO launched Aditya solar observation satellite from Sriharikota - Reuters",
                "snippet": "ISRO launched the Aditya solar observation satellite from Sriharikota in September.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/science/isro-aditya-launch",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2024-09-02",
            },
            {
                "provider": "Google News RSS",
                "title": "India space agency ISRO launched Aditya solar observation satellite - BBC",
                "snippet": "ISRO launched the Aditya solar observation satellite from Sriharikota in September.",
                "explicit_rating": "",
                "url": "https://www.bbc.com/news/science-isro-aditya",
                "source_name": "BBC News",
                "source_domain": "bbc.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2024-09-02",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        # Simulate auto-diff returning MANIPULATED due to wording difference without explicit reference_text
        monkeypatch.setattr(
            fv_mod,
            "detect_manipulation",
            lambda *args, **kwargs: {
                "original_found": True,
                "comparison_status": "MANIPULATED",
                "similarity_score": 0.78,
                "source_name": "Auto Snippet",
                "source_domain": "auto-snippet",
                "source_url": "",
                "published_date": "2024-09-02",
                "original_text": "ISRO launched solar mission",
                "modified_text": claim_text,
                "substantive_changes_count": 1,
                "harmless_changes_count": 0,
                "change_categories": ["Word / Factual Claim Alteration"],
                "word_changes": [],
                "changed_sentences": [],
                "summary": "Wording variation",
            },
        )
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 85.0), fv)
        assert combined["final_verdict"] == "TRUE"
        assert combined["manipulation_detected"] is False

    def test_genuine_news_paraphrased_against_short_rss_headlines_is_true_not_manipulated(self, monkeypatch):
        """Regression test: real news with extra details or paraphrasing vs short RSS headlines must be TRUE, not MANIPULATED."""
        claim_text = "Reserve Bank of India holds repo rate steady at 6.5 percent after policy meeting in Mumbai on Friday."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "Reserve Bank of India keeps repo rate unchanged at 6.5% - Reuters",
                "snippet": "Reserve Bank of India keeps repo rate unchanged at 6.5% after policy meeting.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/world/india/rbi-rate-steady",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-07",
            },
            {
                "provider": "Google News RSS",
                "title": "RBI keeps repo rate unchanged at 6.5 percent - The Hindu",
                "snippet": "Reserve Bank of India keeps repo rate unchanged at 6.5 percent.",
                "explicit_rating": "",
                "url": "https://www.thehindu.com/business/rbi-repo-rate",
                "source_name": "The Hindu",
                "source_domain": "thehindu.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-07",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 81.0), fv)
        assert combined["final_verdict"] == "TRUE"

    def test_genuine_news_with_prepositions_up_down_over_and_entity_summary_is_true_not_manipulated(self, monkeypatch):
        """Regression test: common phrases ('up', 'over') or entity/country variations must not trigger MANIPULATED."""
        claim_text = "Prime Minister Modi met President Macron in Paris over clean energy cooperation up to 2030."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "Modi met Macron in Paris for clean energy cooperation - Reuters",
                "snippet": "Prime Minister Modi met President Macron in Paris on clean energy cooperation.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/world/modi-macron-paris",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-12",
            },
            {
                "provider": "Google News RSS",
                "title": "Modi and Macron hold clean energy talks in France - BBC",
                "snippet": "Prime Minister Modi met President Macron in France for clean energy cooperation.",
                "explicit_rating": "",
                "url": "https://www.bbc.com/news/world-europe-modi-macron",
                "source_name": "BBC News",
                "source_domain": "bbc.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-12",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 82.0), fv)
        assert combined["final_verdict"] == "TRUE"

    def test_genuine_news_corroborated_by_multiple_credible_sources_is_true(self, monkeypatch):
        claim_text = "India's space agency ISRO successfully launched the Aditya solar observation satellite in September."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "ISRO successfully launched the Aditya solar observation satellite in September - Reuters",
                "snippet": "India's space agency ISRO successfully launched the Aditya solar observation satellite in September from Sriharikota.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/world/india/isro-aditya-launch",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2024-09-02",
            },
            {
                "provider": "Google News RSS",
                "title": "ISRO successfully launched Aditya solar observation satellite in September - BBC",
                "snippet": "ISRO successfully launched the Aditya solar observation satellite in September.",
                "explicit_rating": "",
                "url": "https://www.bbc.com/news/world-asia-india-aditya",
                "source_name": "BBC News",
                "source_domain": "bbc.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2024-09-02",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("FAKE", 30.0), fv)
        assert combined["final_verdict"] == "TRUE"
        assert len(combined["supporting_verification_sources"]) >= 2

    @pytest.mark.parametrize(
        "orig,edited",
        [
            (
                "The government announced a ₹500 crore highway project on Monday.",
                "Government has announced a ₹500 crore highway project on Monday!",
            ),
            (
                "The committee didn't approve the proposal during the session.",
                "The committee did not approve a proposal during the session.",
            ),
            (
                "The company reported strong earnings in London. Police confirmed the road reopened.",
                "Police confirmed the road reopened. The firm reported strong earnings in London.",
            ),
            (
                "The ministry approved the healthcare bill on Tuesday.",
                "The healthcare bill was approved by the ministry on Tuesday.",
            ),
            (
                "Officials cancelled the programme in the city centre due to heavy rain.",
                "Officials canceled the program in the city center due to heavy rain.",
            ),
        ],
    )
    def test_genuine_news_with_harmless_grammatical_changes_is_true(self, monkeypatch, orig, edited):
        _mock_network_unavailable(monkeypatch)
        fv = verify_article_facts(edited, reference_text=orig)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 75.0), fv)
        assert combined["final_verdict"] == "TRUE"
        assert combined["specific_changes_detected"] == []


# ---------------------------------------------------------------------------
# 2. FALSE — Fabricated / demonstrably incorrect news
# ---------------------------------------------------------------------------
class TestFalseClassification:
    def test_fabricated_claim_with_similar_debunk_headline_is_false_not_manipulated(self, monkeypatch):
        """Regression test: a fabricated claim matched against a debunk headline must be FALSE, not MANIPULATED."""
        claim_text = "NASA confirmed a giant asteroid will strike London next week."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "Fact check: Claim that NASA confirmed a giant asteroid will strike London is false - Reuters",
                "snippet": "Claim that NASA confirmed a giant asteroid will strike London is unfounded and false.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/fact-check/nasa-asteroid-london-false",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-10",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 75.0), fv)
        assert combined["final_verdict"] == "FALSE"

    def test_fabricated_article_no_original_source_contradicted_by_factcheck_is_false(self, monkeypatch):
        claim_text = "World Health Organization declared drinking water is toxic to humans in 2024."
        rss_items = [
            {
                "provider": "Google Fact Check API",
                "title": "Fact Check: False claim that World Health Organization declared drinking water is toxic",
                "snippet": "Claim reviewed: World Health Organization declared drinking water is toxic | Rating: False",
                "explicit_rating": "False",
                "url": "https://www.snopes.com/fact-check/who-drinking-water-toxic",
                "source_name": "Snopes",
                "source_domain": "snopes.com",
                "tier": 4,
                "tier_label": fv_mod.TIER_DEFINITIONS[4]["label"],
                "published_date": "2024-05-10",
            }
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 70.0), fv)
        assert combined["final_verdict"] == "FALSE"

    def test_fabricated_claim_refuted_by_credible_news_denials_is_false(self, monkeypatch):
        claim_text = "NASA confirmed a giant asteroid struck London on Tuesday causing total blackout."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "Officials deny viral hoax claiming NASA confirmed asteroid struck London",
                "snippet": "NASA confirmed there is no evidence of any asteroid strike in London; the viral hoax never happened.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/fact-check/london-asteroid-hoax",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-01",
            },
            {
                "provider": "Google News RSS",
                "title": "Fact-check: Fake news about NASA asteroid hitting London debunked",
                "snippet": "The fabricated claim that an asteroid struck London has been refuted by authorities.",
                "explicit_rating": "",
                "url": "https://www.bbc.com/news/london-asteroid-debunk",
                "source_name": "BBC",
                "source_domain": "bbc.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-02-01",
            },
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("FAKE", 25.0), fv)
        assert combined["final_verdict"] == "FALSE"

    @pytest.mark.parametrize(
        "impossible_text",
        [
            "Parliament passed the emergency budget on February 30, 2024.",
            "The summit opened on February 29, 2023 in Geneva.",
            "The scientist died in 1998 after being born in 2004.",
        ],
    )
    def test_fabricated_impossible_timeline_no_original_is_false(self, monkeypatch, impossible_text):
        _mock_network_unavailable(monkeypatch)
        fv = verify_article_facts(impossible_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 80.0), fv)
        assert combined["final_verdict"] == "FALSE"


# ---------------------------------------------------------------------------
# 3. MANIPULATED — Edited or distorted genuine news
# ---------------------------------------------------------------------------
class TestManipulatedClassification:
    @pytest.mark.parametrize(
        "orig,edited",
        [
            (
                "Government announces a ₹500 crore project for rural roads.",
                "Government announces a ₹5,000 crore project for rural roads.",
            ),
            (
                "A major technology company reports a profit in the fourth quarter.",
                "The major technology company reports a major financial loss in the fourth quarter.",
            ),
            (
                "Parliament approved the new clean energy subsidy bill on Thursday.",
                "Parliament rejected the new clean energy subsidy bill on Thursday.",
            ),
            (
                "Health regulators declared the batch of vaccine completely safe for adults.",
                "Health regulators declared the batch of vaccine completely toxic for adults.",
            ),
            (
                "Police confirmed 50 hostages were rescued safely from the building.",
                "Police confirmed 500 hostages were rescued safely from the building.",
            ),
        ],
    )
    def test_factual_word_or_number_manipulation_is_manipulated(self, monkeypatch, orig, edited):
        _mock_network_unavailable(monkeypatch)
        fv = verify_article_facts(edited, reference_text=orig)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 86.0), fv)
        assert combined["final_verdict"] == "MANIPULATED"
        assert len(combined["specific_changes_detected"]) >= 1
        assert combined["original_source"] is not None

    @pytest.mark.parametrize(
        "orig,edited",
        [
            (
                'The finance minister said, "We will protect public healthcare funding this year."',
                'The finance minister said, "We will slash public healthcare funding this year."',
            ),
            (
                'The spokesperson stated, "The bridge remains open for normal traffic."',
                'The spokesperson stated, "The bridge remains closed for normal traffic."',
            ),
        ],
    )
    def test_changed_quotation_is_manipulated(self, monkeypatch, orig, edited):
        _mock_network_unavailable(monkeypatch)
        fv = verify_article_facts(edited, reference_text=orig)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 82.0), fv)
        assert combined["final_verdict"] == "MANIPULATED"
        cats = {c["category"] for c in combined["specific_changes_detected"]}
        assert "Quotation Alteration" in cats

    @pytest.mark.parametrize(
        "orig_headline,edited_headline",
        [
            (
                "Central Bank approves interest rate cut for small businesses",
                "Central Bank blocks interest rate cut for small businesses",
            ),
            (
                "India defeated Australia by five wickets in Melbourne",
                "India was defeated by Australia by five wickets in Melbourne",
            ),
            (
                "Supreme Court upholds environmental protection order",
                "Supreme Court did not uphold environmental protection order",
            ),
        ],
    )
    def test_partially_modified_headline_reversing_meaning_is_manipulated(
        self, monkeypatch, orig_headline, edited_headline
    ):
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": f"{orig_headline} - Reuters",
                "snippet": orig_headline,
                "explicit_rating": "",
                "url": "https://www.reuters.com/world/headline-match",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2025-03-01",
            }
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(edited_headline)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 80.0), fv)
        assert combined["final_verdict"] == "MANIPULATED"


# ---------------------------------------------------------------------------
# 4. UNVERIFIED — Insufficient evidence (never guess TRUE or FALSE)
# ---------------------------------------------------------------------------
class TestUnverifiedClassification:
    def test_unfamiliar_news_with_no_sources_is_unverified_even_if_ml_says_fake(self, monkeypatch):
        _mock_network_evidence(monkeypatch, [])
        text = "A local municipal council in Kalyani discussed upgrading street lighting on Ward 4."
        fv = verify_article_facts(text)
        # Even with 94% ML FAKE probability, absence of evidence MUST yield UNVERIFIED
        combined = combine_ml_and_fact_verification(_fake_ml_result("FAKE", 6.0), fv)
        assert combined["final_verdict"] == "UNVERIFIED"
        assert combined["uncertainty_reason"]

    def test_offline_with_no_reference_is_unverified_never_true_or_false(self, monkeypatch):
        _mock_network_unavailable(monkeypatch)
        text = "A regional cooperative bank announced an internal software upgrade for branch tellers."
        fv = verify_article_facts(text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("REAL", 92.0), fv)
        assert combined["final_verdict"] == "UNVERIFIED"
        assert combined["uncertainty_reason"]

    def test_partial_or_mixed_evidence_without_manipulation_is_unverified(self, monkeypatch):
        claim_text = "Global shipping costs jumped sharply this week due to port congestion."
        rss_items = [
            {
                "provider": "Google News RSS",
                "title": "Global shipping costs jumped sharply in an older 2021 report",
                "snippet": "Outdated and missing context: older shipping costs report from years old archive.",
                "explicit_rating": "",
                "url": "https://www.reuters.com/business/shipping-archive",
                "source_name": "Reuters",
                "source_domain": "reuters.com",
                "tier": 3,
                "tier_label": fv_mod.TIER_DEFINITIONS[3]["label"],
                "published_date": "2021-06-15",
            }
        ]
        _mock_network_evidence(monkeypatch, rss_items)
        fv = verify_article_facts(claim_text)
        combined = combine_ml_and_fact_verification(_fake_ml_result("FAKE", 5.0), fv)
        assert combined["final_verdict"] == "UNVERIFIED"
        assert combined["uncertainty_reason"]


# ---------------------------------------------------------------------------
# 5. End-to-End Pipeline, Entity Extraction & API Output Contract
# ---------------------------------------------------------------------------
class TestPipelineAndApiContract:
    def test_extract_entities_includes_headline_and_quotations(self):
        article = (
            "Ministry unveils transit plan.\n"
            'The transport secretary said, "Metro expansion will cover 45 km by 2028." '
            "The ₹500 crore phase begins on March 12, 2025 in Pune."
        )
        extracted = extract_entities_and_claims(article)
        ents = extracted["entities"]
        assert ents["headline"].startswith("Ministry unveils transit plan")
        assert len(ents["quotations"]) == 1
        assert "45 km" in ents["quotations"][0]
        assert any("500" in s for s in ents["statistics"])
        assert any("Pune" in n for n in ents["named_entities"])

    def test_label_normalizer_maps_to_four_strict_labels(self):
        assert flask_app_module._normalize_verdict_label("TRUE") == "TRUE"
        assert flask_app_module._normalize_verdict_label("REAL") == "TRUE"
        assert flask_app_module._normalize_verdict_label("FALSE") == "FALSE"
        assert flask_app_module._normalize_verdict_label("FAKE") == "FALSE"
        assert flask_app_module._normalize_verdict_label("MANIPULATED") == "MANIPULATED"
        assert flask_app_module._normalize_verdict_label("UNVERIFIED") == "UNVERIFIED"

    def test_api_predict_returns_required_fields_for_all_four_labels(self, monkeypatch):
        _mock_network_unavailable(monkeypatch)
        client = flask_app_module.app.test_client()

        # 1. MANIPULATED via API
        resp_m = client.post(
            "/api/predict",
            json={
                "text": "Government announces a ₹5,000 crore project for rural roads.",
                "reference_text": "Government announces a ₹500 crore project for rural roads.",
                "enable_fact_check": True,
            },
        )
        assert resp_m.status_code == 200
        data_m = resp_m.get_json()
        assert data_m["final_classification"] == "MANIPULATED"
        assert "confidence_score" in data_m
        assert data_m["original_source"] is not None
        assert len(data_m["specific_changes_detected"]) >= 1

        # 2. TRUE via API (harmless grammar edit)
        resp_t = client.post(
            "/api/predict",
            json={
                "text": "Government has announced a ₹500 crore project for rural roads.",
                "reference_text": "Government announces a ₹500 crore project for rural roads.",
                "enable_fact_check": True,
            },
        )
        assert resp_t.status_code == 200
        data_t = resp_t.get_json()
        assert data_t["final_classification"] == "TRUE"

        # 3. UNVERIFIED via API (fact check disabled & no reference)
        resp_u = client.post(
            "/api/predict",
            json={
                "text": "Regional committee reviewed drainage maintenance schedules yesterday.",
                "enable_fact_check": False,
            },
        )
        assert resp_u.status_code == 200
        data_u = resp_u.get_json()
        assert data_u["final_classification"] == "UNVERIFIED"
        assert data_u["uncertainty_reason"]
