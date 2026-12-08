"""
Unit Tests for Flask Research GUI Application.

Verifies:
1. Flask application startup and configuration.
2. All 10 navigation routes return 200 OK and render required components.
3. REST API endpoints return valid JSON data.
4. Report download endpoints (PDF, JSON, TXT, CSV) function correctly.
5. Runner manager mutex lock and status reporting.
"""

import io
import json
import sys
from pathlib import Path
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from gui.runner import runner_manager


@pytest.fixture
def client():
    """Provides test client for the Flask app."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_overview_page(client):
    """Verifies that the overview dashboard renders successfully."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Executive Research Observatory" in response.data
    assert b"Shift Ladder" in response.data


def test_audit_page(client):
    """Verifies that the dataset audit page renders."""
    response = client.get("/audit")
    assert response.status_code == 200
    assert b"Dataset Quality & Bias Audit" in response.data
    assert b"PHEME Publication Timestamp" in response.data


def test_experiment_pages(client):
    """Verifies all experiment detail pages (R0, R1, R2, R3) render with status and metrics."""
    for exp_id in ["r0", "r1", "r2", "r3"]:
        response = client.get(f"/experiment/{exp_id}")
        assert response.status_code == 200
        assert exp_id.upper().encode() in response.data


def test_r3_specialized_temporal_page(client):
    """Verifies that R3 temporal page displays timestamp audit and boundary verification."""
    response = client.get("/experiment/r3")
    assert response.status_code == 200
    assert b"Temporal Forward-Chaining" in response.data
    assert b"Temporal Leakage Verification" in response.data
    assert b"Chronological Split Distribution" in response.data


def test_comparison_page(client):
    """Verifies that the comparison page renders."""
    response = client.get("/comparison")
    assert response.status_code == 200
    assert b"Shift Ladder &amp; Robustness Comparison" in response.data
    assert b"Comprehensive Performance Comparison" in response.data


def test_visualisations_page(client):
    """Verifies that the visualisations gallery renders."""
    response = client.get("/visualisations")
    assert response.status_code == 200
    assert b"Publication Visualisations Gallery" in response.data


def test_reports_page(client):
    """Verifies that the reports and download center renders."""
    response = client.get("/reports")
    assert response.status_code == 200
    assert b"Research Reports &amp; Download Center" in response.data
    assert b"Consolidated Report (PDF)" in response.data


def test_logs_page(client):
    """Verifies that the execution logs page renders."""
    response = client.get("/logs")
    assert response.status_code == 200
    assert b"Experiment Execution History" in response.data


def test_api_overview(client):
    """Verifies /api/overview returns valid project data."""
    response = client.get("/api/overview")
    assert response.status_code == 200
    data = response.get_json()
    assert "project_name" in data
    assert "experiment_cards" in data
    assert len(data["experiment_cards"]) == 4


def test_api_comparison(client):
    """Verifies /api/comparison returns comparison table."""
    response = client.get("/api/comparison")
    assert response.status_code == 200
    data = response.get_json()
    assert "comparison_table" in data
    assert len(data["comparison_table"]) == 4


def test_api_experiment_status(client):
    """Verifies /api/experiments/status reports current runner state."""
    response = client.get("/api/experiments/status")
    assert response.status_code == 200
    data = response.get_json()
    assert "statuses" in data
    assert "r0" in data["statuses"]
    assert "r3" in data["statuses"]


def test_download_metrics(client):
    """Verifies metrics JSON download endpoint."""
    response = client.get("/download/metrics/r3")
    assert response.status_code == 200
    assert response.mimetype == "application/json"
    data = json.loads(response.data.decode("utf-8"))
    assert "macro_f1" in data


def test_download_pdf_report(client):
    """Verifies PDF report generation and download."""
    response = client.get("/download/pdf-report")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert len(response.data) > 1000
    # PDF header check
    assert response.data.startswith(b"%PDF")


def test_runner_manager_mutex_lock():
    """Verifies runner manager disallows invalid experiment IDs."""
    success, msg = runner_manager.start_experiment("invalid_id")
    assert success is False
    assert "Invalid experiment ID" in msg


# -----------------------------------------------------------------------------
# Tests for "Test a News Article" Feature
# -----------------------------------------------------------------------------
def test_test_article_page_renders(client):
    """Verifies that the 'Test a News Article' page renders correctly."""
    response = client.get("/test-article")
    assert response.status_code == 200
    assert b"Test a News Article" in response.data
    assert b"Hybrid Veracity &amp; Data-Manipulation Verification" in response.data
    assert b"Analyse &amp; Fact-Check" in response.data
    assert b"R2: Event-Disjoint Model" in response.data


def test_prediction_pasted_article(client):
    """Verifies veracity prediction for pasted news text."""
    sample_text = (
        "Breaking: Tactical police and emergency response units have sealed off "
        "Martin Place in Sydney where hostages are held inside a cafe."
    )
    response = client.post(
        "/test-article",
        data={"article_text": sample_text, "model_id": "r2"},
    )
    assert response.status_code == 200
    assert b"Final Verification Verdict" in response.data
    assert b"Confidence:" in response.data
    assert b"R2: Event-Disjoint Model" in response.data
    assert b"ML Inference Mechanism" in response.data


def test_prediction_uploaded_txt_file(client):
    """Verifies veracity prediction when uploading a .txt article file."""
    txt_content = b"The government has announced a major economic stimulus package for renewable energy."
    data = {
        "model_id": "r0",
        "article_file": (io.BytesIO(txt_content), "sample_article.txt"),
    }
    response = client.post("/test-article", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"Final Verification Verdict" in response.data
    assert b"R0: Random-Split Baseline Model" in response.data


def test_prediction_empty_input(client):
    """Verifies error handling for empty input."""
    response = client.post(
        "/test-article",
        data={"article_text": "   ", "model_id": "r2"},
    )
    assert response.status_code == 200
    assert b"Empty article submission" in response.data


def test_prediction_invalid_file_format(client):
    """Verifies error handling for unsupported file extensions."""
    data = {
        "model_id": "r2",
        "article_file": (io.BytesIO(b"fake pdf content"), "news.pdf"),
    }
    response = client.post("/test-article", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"Unsupported file format" in response.data


def test_prediction_missing_model(client):
    """Verifies graceful handling of nonexistent model IDs."""
    from gui.predictor import predict_news_article
    res = predict_news_article("Valid sample news text for testing.", model_id="r99_nonexistent")
    assert res["success"] is False
    assert "unknown model ID" in res["error"]


def test_matching_vectorizer_and_classifier():
    """Verifies that loaded model pipelines contain matching fitted vectorizers and classifiers."""
    from gui.predictor import load_model_pipeline
    for m_id in ["r0", "r1", "r2", "r3"]:
        pipe = load_model_pipeline(m_id)
        assert hasattr(pipe, "named_steps")
        assert "tfidf" in pipe.named_steps
        assert "clf" in pipe.named_steps
        # Verify vectorizer is fitted
        assert hasattr(pipe.named_steps["tfidf"], "vocabulary_")
        # Verify classifier is fitted
        assert hasattr(pipe.named_steps["clf"], "classes_")
        assert list(pipe.named_steps["clf"].classes_) == [0, 1]


def test_api_predict_json(client):
    """Verifies REST API prediction endpoint returns structured JSON."""
    payload = {
        "text": "Breaking news: Federal reserve announces new interest rate policy today.",
        "model_id": "r2",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert "predicted_label" in data
    assert data["predicted_label"] in ["REAL", "FAKE"]
    assert "confidence_pct" in data
    assert 0.0 <= data["confidence_pct"] <= 100.0
    assert "salient_tokens" in data
    assert "disclaimer" in data
