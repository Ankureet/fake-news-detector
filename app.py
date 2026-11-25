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
from datetime import datetime, timezone
from pathlib import Path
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
from gui.predictor import get_available_models_info, predict_news_article
from gui.report_gen import generate_pdf_report
from gui.runner import ALLOWED_EXPERIMENTS, runner_manager

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "gui" / "templates"),
    static_folder=str(PROJECT_ROOT / "gui" / "static"),
)
app.config["SECRET_KEY"] = "anti-fake-robustness-research-2026-key"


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


@app.route("/test-article", methods=["GET", "POST"])
def test_article():
    """11. Test a News Article Interactive Veracity Prediction Page."""
    models_info = get_available_models_info()
    result = None
    input_text = ""
    selected_model = "r2"

    if "prediction_history" not in session:
        session["prediction_history"] = []

    if request.method == "POST":
        selected_model = request.form.get("model_id", "r2")
        input_text = request.form.get("article_text", "")

        # Check for uploaded .txt file
        if "article_file" in request.files:
            file = request.files["article_file"]
            if file and file.filename != "":
                if not file.filename.lower().endswith(".txt"):
                    result = {
                        "success": False,
                        "error": "Unsupported file format. Please upload a plain text (.txt) file.",
                    }
                else:
                    try:
                        content_bytes = file.read()
                        try:
                            input_text = content_bytes.decode("utf-8")
                        except UnicodeDecodeError:
                            input_text = content_bytes.decode("latin-1")
                    except Exception as e:
                        result = {
                            "success": False,
                            "error": f"Failed to read uploaded file: {str(e)}",
                        }

        if result is None:
            result = predict_news_article(input_text, model_id=selected_model)
            if result.get("success"):
                history_entry = {
                    "text_preview": input_text[:90] + "..." if len(input_text) > 90 else input_text,
                    "model_id": selected_model,
                    "model_short": result.get("model_name"),
                    "predicted_label": result.get("predicted_label"),
                    "confidence_pct": result.get("confidence_pct"),
                    "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                }
                hist = session.get("prediction_history", [])
                hist.insert(0, history_entry)
                session["prediction_history"] = hist[:10]
                session.modified = True

    return render_template(
        "test_article.html",
        active_page="test_article",
        models=models_info,
        result=result,
        input_text=input_text,
        selected_model=selected_model,
        history=session.get("prediction_history", []),
    )


# -----------------------------------------------------------------------------
# REST API Endpoints
# -----------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API for model-based article veracity prediction."""
    data = {}
    if request.is_json:
        data = request.get_json() or {}
    else:
        data = request.form.to_dict()

    text = data.get("text") or data.get("article_text") or ""
    model_id = data.get("model_id") or "r2"

    if "article_file" in request.files:
        file = request.files["article_file"]
        if file and file.filename != "":
            if not file.filename.lower().endswith(".txt"):
                return jsonify({"success": False, "error": "Only plain text (.txt) files are supported."}), 400
            try:
                content_bytes = file.read()
                try:
                    text = content_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    text = content_bytes.decode("latin-1")
            except Exception as e:
                return jsonify({"success": False, "error": f"File read error: {str(e)}"}), 400

    result = predict_news_article(text, model_id=model_id)

    if result.get("success"):
        if "prediction_history" not in session:
            session["prediction_history"] = []
        hist = session.get("prediction_history", [])
        hist.insert(0, {
            "text_preview": text[:90] + "..." if len(text) > 90 else text,
            "model_id": model_id,
            "model_short": result.get("model_name"),
            "predicted_label": result.get("predicted_label"),
            "confidence_pct": result.get("confidence_pct"),
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        })
        session["prediction_history"] = hist[:10]
        session.modified = True
        return jsonify(result), 200
    else:
        return jsonify(result), 400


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


# -----------------------------------------------------------------------------
# Main Runner
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    print(f"\n================================================================================")
    print(f" AntiFake Robustness Framework - Web Research GUI")
    print(f" Scope: R0 to R3 (Random, Source-Disjoint, Event-Disjoint, Temporal)")
    print(f" Local URL:   http://localhost:{port} or http://127.0.0.1:{port}")
    print(f" Network URL: http://0.0.0.0:{port}")
    print(f"================================================================================\n")
    app.run(host=host, port=port, debug=False)
