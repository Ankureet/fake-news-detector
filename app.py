"""
Flask Web Application for Fake News Detection Robustness Evaluation Framework.

GUI Research Dashboard:
- Pages: Overview, Dataset Audit, R0, R1, R2, R3, Comparison, Visualisations, Reports, Logs.
- Real-time experiment execution and streaming logs via safe subprocesses.
- Dynamic data loading from actual persisted metrics (no hardcoded metrics).
- Download endpoints for JSON, CSV, TXT, PNG, and consolidated PDF reports.
"""

import io
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
)
from werkzeug.exceptions import HTTPException

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.data_loader import (
    AUDIT_DIR,
    DATASETS_CLEANED_DIR,
    EXPERIMENT_METADATA,
    GRAPHS_DIR,
    LOGS_DIR,
    METRICS_DIR,
    get_audit_data,
    get_comparison_data,
    get_execution_history,
    get_experiment_detail,
    get_overview_data,
    get_visualisations_list,
    load_json_file,
)
from gui.predictor import (
    evaluate_article_pipeline,
    get_available_models_info,
    predict_news_article,
    retrain_combined_model,
)
from gui.capstone_report_gen import generate_capstone_report_pdf
from gui.report_gen import generate_pdf_report
from gui.ppt_gen import generate_gui_presentation_pptx
from gui.research_paper_gen import (
    generate_6page_research_paper_doc,
    generate_6page_research_paper_pdf,
    generate_6page_research_paper_rtf,
    generate_capstone_report_doc,
)
from gui.runner import ALLOWED_EXPERIMENTS, runner_manager
from src.fact_verifier import combine_ml_and_fact_verification, verify_article_facts
from src.live_news_updater import get_live_news_status, sync_live_verified_news_dataset

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "gui" / "templates"),
    static_folder=str(PROJECT_ROOT / "gui" / "static"),
)
app.config["SECRET_KEY"] = "anti-fake-robustness-research-2026-key"
app.config["TEMPLATES_AUTO_RELOAD"] = True


# -----------------------------------------------------------------------------
# Static Asset Routing for Persisted Graphs
# -----------------------------------------------------------------------------
@app.route("/static/graphs/<path:filename>")
def serve_graph(filename: str):
    """Serves publication PNG charts directly from results/graphs/."""
    if not (GRAPHS_DIR / filename).exists():
        abort(404)
    return send_from_directory(str(GRAPHS_DIR), filename)


# -----------------------------------------------------------------------------
# Frontend View Routes (10 Navigation Pages)
# -----------------------------------------------------------------------------
@app.route("/")
@app.route("/overview")
def overview():
    """1. Overview Dashboard Page."""
    data = get_overview_data()
    return render_template("overview.html", active_page="overview", data=data)


@app.route("/audit")
def audit():
    """2. Dataset Quality & Bias Audit Page."""
    audit_data = get_audit_data()
    return render_template("audit.html", active_page="audit", data=audit_data)


@app.route("/experiment/<exp_id>")
def experiment_detail(exp_id: str):
    """3-6. Detail Pages for R0, R1, R2, and R3."""
    exp_id = exp_id.lower()
    if exp_id not in EXPERIMENT_METADATA:
        abort(404)

    exp_data = get_experiment_detail(exp_id)
    if exp_id == "r3":
        # Specialized view for R3 with temporal audit and verification
        return render_template("r3_temporal.html", active_page=f"exp_{exp_id}", data=exp_data)

    return render_template("experiment_detail.html", active_page=f"exp_{exp_id}", data=exp_data)


@app.route("/comparison")
def comparison():
    """7. Experiment Comparison Page."""
    comp_data = get_comparison_data()
    return render_template("comparison.html", active_page="comparison", data=comp_data)


@app.route("/visualisations")
def visualisations():
    """8. Visualisations & Charts Gallery Page."""
    graphs = get_visualisations_list()
    comp_data = get_comparison_data()
    return render_template("visualisations.html", active_page="visualisations", graphs=graphs, comp_data=comp_data)


@app.route("/reports")
def reports():
    """9. Reports & Downloads Page."""
    overview_data = get_overview_data()
    comp_data = get_comparison_data()
    graphs = get_visualisations_list()
    return render_template("reports.html", active_page="reports", overview=overview_data, comp_data=comp_data, graphs=graphs)


@app.route("/logs")
def logs():
    """10. Experiment Logs & Live Execution History Page."""
    history = get_execution_history()
    statuses = runner_manager.get_all_statuses()
    return render_template("logs.html", active_page="logs", history=history, statuses=statuses)


def _extract_uploaded_txt(file_storage) -> Tuple[Optional[str], Optional[str]]:
    """Validates and decodes an uploaded .txt file, returning (text, error_message)."""
    filename = (file_storage.filename or "").strip()
    ext = Path(filename).suffix.lower()
    if ext != ".txt":
        return None, f"Unsupported file format '{ext or 'none'}'. Please upload a plain text (.txt) file."
    try:
        content_bytes = file_storage.read()
    except Exception as e:
        return None, f"Failed to read uploaded file: {str(e)}"
    if not content_bytes or not content_bytes.strip():
        return None, "Invalid uploaded file: the selected .txt file is empty."
    if b"\x00" in content_bytes:
        return None, "Unsupported or invalid file content: binary bytes detected in uploaded file."
    try:
        return content_bytes.decode("utf-8"), None
    except UnicodeDecodeError:
        try:
            return content_bytes.decode("latin-1"), None
        except Exception as e:
            return None, f"Invalid text encoding in uploaded file: {str(e)}"


def _normalize_verdict_label(label: Any) -> str:
    """Normalizes legacy labels cleanly across the 3 verdicts: REAL, FAKE, MANIPULATED."""
    upper = str(label or "").strip().upper()
    if upper in ("MANIPULATED",):
        return "MANIPULATED"
    if upper in ("TRUE", "REAL", "REAL NEWS", "0"):
        return "REAL"
    if upper in ("FALSE", "FAKE", "FAKE NEWS", "UNVERIFIED", "1"):
        return "FAKE"
    if "MANIPULAT" in upper:
        return "MANIPULATED"
    if "REAL" in upper or "TRUE" in upper:
        return "REAL"
    if "FALSE" in upper or "FAKE" in upper or "UNVERIF" in upper:
        return "FAKE"
    return upper or "FAKE"


def _sanitize_prediction_history(hist: list) -> list:
    """Normalizes session prediction history entries cleanly across all 3 verdicts."""
    sanitized = []
    for entry in hist or []:
        if not isinstance(entry, dict):
            continue
        sanitized.append({
            "text_preview": entry.get("text_preview", ""),
            "model_id": entry.get("model_id", ""),
            "model_short": entry.get("model_short", ""),
            "predicted_label": _normalize_verdict_label(entry.get("predicted_label")),
            "confidence_pct": entry.get("confidence_pct"),
            "fact_status": entry.get("fact_status", "ML-ONLY"),
            "manipulation_status": entry.get("manipulation_status", "N/A"),
            "timestamp": entry.get("timestamp", ""),
        })
    return sanitized[:10]


def _append_prediction_history(text: str, model_id: str, result: dict) -> None:
    """Appends the latest prediction summary (ML + 6-layer verification) to session history."""
    ca = result.get("combined_assessment") or {}
    history_entry = {
        "text_preview": text[:90] + "..." if len(text) > 90 else text,
        "model_id": model_id,
        "model_short": result.get("model_name"),
        "predicted_label": _normalize_verdict_label(ca.get("final_verdict", result.get("predicted_label"))),
        "confidence_pct": ca.get("final_confidence_pct", result.get("confidence_pct")),
        "fact_status": ca.get("fact_verification_result", "ML-ONLY"),
        "manipulation_status": ca.get("manipulation_status", "UNVERIFIED"),
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
    }
    hist = _sanitize_prediction_history(session.get("prediction_history", []))
    hist.insert(0, history_entry)
    session["prediction_history"] = hist[:10]
    session.modified = True


@app.route("/test-article", methods=["GET", "POST"])
def test_article():
    """11. Test a News Article Interactive Veracity & Fact-Verification Page."""
    try:
        models_info = get_available_models_info()
        live_status = get_live_news_status()
        result = None
        input_text = ""
        reference_text = ""
        selected_model = "combined_robust"
        enable_fact_check = True

        if "prediction_history" not in session:
            session["prediction_history"] = []
        else:
            session["prediction_history"] = _sanitize_prediction_history(session.get("prediction_history", []))

        if request.method == "POST":
            selected_model = request.form.get("model_id", "combined_robust")
            input_text = request.form.get("article_text", "")
            reference_text = (request.form.get("reference_text") or "").strip()
            enable_fact_check = request.form.get("enable_fact_check") == "on"

            if "article_file" in request.files:
                file = request.files["article_file"]
                if file and file.filename and file.filename.strip() != "":
                    extracted, file_err = _extract_uploaded_txt(file)
                    if file_err:
                        result = {"success": False, "error": file_err}
                    else:
                        input_text = extracted

            if result is None:
                try:
                    result = evaluate_article_pipeline(
                        input_text,
                        model_id=selected_model,
                        reference_text=reference_text or None,
                        enable_fact_check=enable_fact_check,
                        print_debug=True,
                    )
                    if result.get("success"):
                        _append_prediction_history(input_text, selected_model, result)
                except Exception as exc:
                    traceback.print_exc()
                    result = {
                        "success": False,
                        "error": f"Internal analysis error: {type(exc).__name__}: {exc}",
                    }

        return render_template(
            "test_article.html",
            active_page="test_article",
            models=models_info,
            result=result,
            input_text=input_text,
            reference_text=reference_text,
            selected_model=selected_model,
            enable_fact_check=enable_fact_check,
            live_status=live_status,
            history=session.get("prediction_history", []),
        )
    except Exception as exc:
        traceback.print_exc()
        return render_template(
            "test_article.html",
            active_page="test_article",
            models=[],
            result={"success": False, "error": f"Page rendering error: {type(exc).__name__}: {exc}"},
            input_text="",
            reference_text="",
            selected_model="combined_robust",
            enable_fact_check=True,
            live_status={"total_live_records": 0, "last_synced_utc": "Unavailable"},
            history=[],
        ), 200


# -----------------------------------------------------------------------------
# REST API Endpoints
# -----------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API for ML veracity prediction plus optional real-time external fact verification."""
    if request.is_json:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"success": False, "error": "Invalid JSON input: request body could not be parsed."}), 400
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Invalid input: JSON body must be an object containing 'text'."}), 400
    else:
        data = request.form.to_dict()

    if "text" in data:
        text = data.get("text")
    elif "article_text" in data:
        text = data.get("article_text")
    else:
        text = ""

    model_id = data.get("model_id") if data.get("model_id") is not None else "combined_robust"
    reference_text = (data.get("reference_text") or "").strip()
    raw_fc = data.get("enable_fact_check", True)
    enable_fact_check = raw_fc if isinstance(raw_fc, bool) else str(raw_fc).lower() not in ("false", "0", "no", "off")

    if "article_file" in request.files:
        file = request.files["article_file"]
        if file and file.filename and file.filename.strip() != "":
            extracted, file_err = _extract_uploaded_txt(file)
            if file_err:
                return jsonify({"success": False, "error": file_err}), 400
            text = extracted

    try:
        result = evaluate_article_pipeline(
            text,
            model_id=model_id,
            reference_text=reference_text or None,
            enable_fact_check=enable_fact_check,
            print_debug=True,
        )
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Internal prediction error: {type(exc).__name__}: {exc}"}), 500

    if result.get("success"):
        if "prediction_history" not in session:
            session["prediction_history"] = []
        _append_prediction_history(text, model_id, result)
        return jsonify(result), 200
    else:
        return jsonify(result), 400


@app.route("/api/fact-check", methods=["POST"])
def api_fact_check():
    """Standalone external real-time fact verification endpoint."""
    data = request.get_json(silent=True) if request.is_json else request.form.to_dict()
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Invalid JSON body: expected {'text': ...}."}), 400
    text = (data.get("text") or data.get("article_text") or "").strip()
    if len(text) < 10:
        return jsonify({"success": False, "error": "Please provide at least 10 characters to extract verifiable claims."}), 400
    try:
        fv = verify_article_facts(text)
        return jsonify({"success": True, **fv}), 200
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Fact verification error: {type(exc).__name__}: {exc}"}), 500


@app.route("/api/sync-live-news", methods=["POST"])
def api_sync_live_news():
    """Fetches today's credible Tier 1-4 news + debunks into live_verified_news.csv and refreshes combined v3 ML model."""
    sync_res = sync_live_verified_news_dataset()
    retrained_meta = None
    if sync_res.get("total_live_records", 0) > 0:
        try:
            retrained_meta = retrain_combined_model()
        except Exception as e:
            sync_res["retrain_error"] = str(e)
    return jsonify({
        "sync": sync_res,
        "model_retrained": retrained_meta is not None,
        "validation_macro_f1": retrained_meta.get("validation_macro_f1") if retrained_meta else None,
        "validation_accuracy": retrained_meta.get("validation_accuracy") if retrained_meta else None,
    }), (200 if sync_res.get("success") else 503)


@app.route("/api/clear-prediction-history", methods=["POST"])
def api_clear_history():
    """Clears current session prediction history."""
    session["prediction_history"] = []
    session.modified = True
    return jsonify({"success": True})
@app.route("/api/overview")
def api_overview():
    return jsonify(get_overview_data())


@app.route("/api/audit")
def api_audit():
    return jsonify(get_audit_data())


@app.route("/api/metrics/<exp_id>")
def api_metrics(exp_id: str):
    exp_data = get_experiment_detail(exp_id.lower())
    if not exp_data:
        return jsonify({"error": f"Experiment '{exp_id}' not found."}), 404
    return jsonify(exp_data)


@app.route("/api/comparison")
def api_comparison():
    return jsonify(get_comparison_data())


@app.route("/api/experiments/status")
def api_experiments_status():
    """Returns active job and statuses for all experiments."""
    return jsonify(runner_manager.get_all_statuses())


@app.route("/api/experiments/status/<exp_id>")
def api_experiment_single_status(exp_id: str):
    """Returns live status and log buffer for a single experiment."""
    return jsonify(runner_manager.get_status(exp_id.lower()))


@app.route("/api/experiments/run/<exp_id>", methods=["POST"])
def api_run_experiment(exp_id: str):
    """Safely triggers an experiment runner in background."""
    success, message = runner_manager.start_experiment(exp_id.lower())
    status_code = 200 if success else 409
    return jsonify({"success": success, "message": message}), status_code


@app.route("/api/logs")
def api_logs():
    return jsonify(get_execution_history())


# -----------------------------------------------------------------------------
# File Download Endpoints
# -----------------------------------------------------------------------------
@app.route("/download/metrics/<exp_id>")
def download_metrics(exp_id: str):
    filename = f"{exp_id.lower()}_metrics.json"
    file_path = METRICS_DIR / filename
    if not file_path.exists():
        abort(404)
    return send_file(file_path, as_attachment=True, download_name=filename, mimetype="application/json")


@app.route("/download/report/<exp_id>")
def download_report(exp_id: str):
    filename = f"{exp_id.lower()}_classification_report.txt"
    file_path = METRICS_DIR / filename
    if not file_path.exists():
        abort(404)
    return send_file(file_path, as_attachment=True, download_name=filename, mimetype="text/plain")


@app.route("/download/distribution/<exp_id>")
def download_distribution(exp_id: str):
    exp_id = exp_id.lower()
    if exp_id == "r1":
        filename = "r1_source_distribution.csv"
    elif exp_id == "r2":
        filename = "r2_event_distribution.csv"
    elif exp_id == "r3":
        filename = "r3_temporal_split_distribution.csv"
    else:
        filename = "r0_split_indices.json"

    file_path = METRICS_DIR / filename
    if not file_path.exists():
        abort(404)
    mimetype = "text/csv" if filename.endswith(".csv") else "application/json"
    return send_file(file_path, as_attachment=True, download_name=filename, mimetype=mimetype)


@app.route("/download/graph/<filename>")
def download_graph(filename: str):
    file_path = GRAPHS_DIR / filename
    if not file_path.exists():
        abort(404)
    return send_file(file_path, as_attachment=True, download_name=filename, mimetype="image/png")


@app.route("/download/pdf-report")
def download_pdf_report():
    """Generates and serves consolidated research PDF."""
    try:
        pdf_bytes = generate_pdf_report()
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=consolidated_research_report.pdf"},
        )
    except Exception as e:
        return jsonify({"error": f"Failed to generate PDF: {str(e)}"}), 500


@app.route("/download/research-paper")
def download_research_paper_pdf():
    """Generates, persists, and serves the strictly 6-page IEEE-style research paper PDF."""
    try:
        pdf_out = PROJECT_ROOT / "paper" / "research_paper_6pages.pdf"
        pdf_bytes = generate_6page_research_paper_pdf(output_path=pdf_out)
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=Ankureet_Cheema_Research_Paper_6Pages.pdf",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except Exception as e:
        return jsonify({"error": f"Failed to generate 6-page research paper PDF: {str(e)}"}), 500


@app.route("/download/research-paper-word")
def download_research_paper_doc():
    """Generates, persists, and serves the 6-page Word (.doc) research paper with embedded screenshots."""
    try:
        doc_out = PROJECT_ROOT / "paper" / "Ankureet_Cheema_Research_Paper_6Pages.doc"
        doc_bytes = generate_6page_research_paper_doc(output_path=doc_out)
        return Response(
            doc_bytes,
            mimetype="application/msword",
            headers={
                "Content-Disposition": "attachment; filename=Ankureet_Cheema_Research_Paper_6Pages.doc",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except FileNotFoundError:
        abort(404)
    except Exception as e:
        return jsonify({"error": f"Failed to generate 6-page Word (.doc) paper: {str(e)}"}), 500


@app.route("/download/research-paper-rtf")
def download_research_paper_rtf():
    """Serves the 6-page Word-editable RTF research paper with embedded GUI screenshots."""
    try:
        rtf_bytes = generate_6page_research_paper_rtf()
        return Response(
            rtf_bytes,
            mimetype="application/rtf",
            headers={
                "Content-Disposition": "attachment; filename=Ankureet_Cheema_Research_Paper_6Pages.rtf",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except FileNotFoundError:
        abort(404)
    except Exception as e:
        return jsonify({"error": f"Failed to generate 6-page Word (.rtf) paper: {str(e)}"}), 500


@app.route("/download/capstone-report")
def download_capstone_report_pdf():
    """Generates, persists, and serves Capstone_Project1_Report_Fake_News_Robustness.pdf."""
    try:
        pdf_out = PROJECT_ROOT / "paper" / "Capstone_Project1_Report_Fake_News_Robustness.pdf"
        pdf_bytes = generate_capstone_report_pdf(output_path=pdf_out)
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=Capstone_Project1_Report_Fake_News_Robustness.pdf",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except Exception as e:
        return jsonify({"error": f"Failed to generate Capstone Report (.pdf): {str(e)}"}), 500


@app.route("/download/capstone-report-word")
def download_capstone_report_doc():
    """Generates, persists, and serves the Capstone Project-1 Report (.doc) rooted in the research paper."""
    try:
        doc_out = PROJECT_ROOT / "paper" / "Capstone_Project1_Report_Fake_News_Robustness.doc"
        doc_bytes = generate_capstone_report_doc(output_path=doc_out)
        return Response(
            doc_bytes,
            mimetype="application/msword",
            headers={
                "Content-Disposition": "attachment; filename=Capstone_Project1_Report_Fake_News_Robustness.doc",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except FileNotFoundError:
        abort(404)
    except Exception as e:
        return jsonify({"error": f"Failed to generate Capstone Word (.doc) report: {str(e)}"}), 500


@app.route("/download/presentation")
def download_presentation_pptx():
    """Generates, persists, and serves the 9-slide Capstone & GUI PowerPoint (.pptx) presentation."""
    try:
        pptx_out = PROJECT_ROOT / "paper" / "Fake_News_Robustness_Capstone_9Slides.pptx"
        pptx_bytes = generate_gui_presentation_pptx(output_path=pptx_out)
        return Response(
            pptx_bytes,
            mimetype="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            headers={
                "Content-Disposition": "attachment; filename=Fake_News_Robustness_Capstone_9Slides.pptx",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except Exception as e:
        return jsonify({"error": f"Failed to generate 9-slide PowerPoint (.pptx): {str(e)}"}), 500


@app.errorhandler(500)
@app.errorhandler(Exception)
def handle_internal_server_error(err):
    """Prevents raw HTML 500 crashes on API endpoints while preserving HTTP 4xx errors."""
    if isinstance(err, HTTPException):
        return err
    traceback.print_exc()
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": f"Internal server error: {err}"}), 500
    return (
        f"<h2>Internal Server Error (500)</h2><p>{err}</p>"
        "<p><a href='/test-article'>Return to Test a News Article</a></p>",
        500,
    )


# -----------------------------------------------------------------------------
# Main Runner
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        generate_6page_research_paper_pdf(output_path=PROJECT_ROOT / "paper" / "research_paper_6pages.pdf")
    except Exception as _pdf_err:
        print(f"[Startup] Warning: Could not pre-generate research_paper_6pages.pdf: {_pdf_err}")
    try:
        generate_6page_research_paper_doc(
            output_path=PROJECT_ROOT / "paper" / "Ankureet_Cheema_Research_Paper_6Pages.doc"
        )
    except Exception as _doc_err:
        print(f"[Startup] Warning: Could not pre-generate Ankureet_Cheema_Research_Paper_6Pages.doc: {_doc_err}")
    try:
        generate_capstone_report_pdf(
            output_path=PROJECT_ROOT / "paper" / "Capstone_Project1_Report_Fake_News_Robustness.pdf"
        )
    except Exception as _cap_pdf_err:
        print(f"[Startup] Warning: Could not pre-generate Capstone_Project1_Report_Fake_News_Robustness.pdf: {_cap_pdf_err}")
    try:
        generate_capstone_report_doc(
            output_path=PROJECT_ROOT / "paper" / "Capstone_Project1_Report_Fake_News_Robustness.doc"
        )
    except Exception as _cap_err:
        print(f"[Startup] Warning: Could not pre-generate Capstone_Project1_Report_Fake_News_Robustness.doc: {_cap_err}")
    try:
        generate_gui_presentation_pptx(
            output_path=PROJECT_ROOT / "paper" / "Fake_News_Robustness_Capstone_9Slides.pptx"
        )
    except Exception as _ppt_err:
        print(f"[Startup] Warning: Could not pre-generate Fake_News_Robustness_Capstone_9Slides.pptx: {_ppt_err}")
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    print(f"\n================================================================================")
    print(f" AntiFake Robustness Framework - Web Research GUI")
    print(f" Scope: R0 to R3 (Random, Source-Disjoint, Event-Disjoint, Temporal)")
    print(f" Local URL:   http://localhost:{port} or http://127.0.0.1:{port}")
    print(f" Network URL: http://0.0.0.0:{port}")
    print(f"================================================================================\n")
    app.run(host=host, port=port, debug=False)
