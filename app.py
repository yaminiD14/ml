"""
app.py
------
Flask web application for the Fake Job Posting Detection System.

Routes
------
  GET  /           → Home page with prediction form
  POST /predict    → Run prediction, return result page
  GET  /about      → About page explaining the project
  GET  /api/status → JSON status of model (loaded / not loaded)

Run:
    python app.py
Then open: http://127.0.0.1:5000
"""

import os
import sys

# Add project root to path so src.* imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, request, jsonify, redirect, url_for
import config
from src.prediction import predict, load_artifacts

app = Flask(__name__)

# ── Load model once at startup ────────────────────────────────────────────────
MODEL       = None
VECTORIZER  = None
MODEL_ERROR = None

def load_model():
    global MODEL, VECTORIZER, MODEL_ERROR
    try:
        MODEL, VECTORIZER = load_artifacts(config.MODEL_PATH, config.VECTORIZER_PATH)
        MODEL_ERROR = None
        print("[APP] Model loaded successfully.")
    except FileNotFoundError as e:
        MODEL_ERROR = str(e)
        print(f"[APP] Model not found — run python main.py first.\n{e}")

load_model()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    """Home page — shows the prediction form."""
    model_ready = MODEL is not None
    return render_template("index.html", model_ready=model_ready, error=MODEL_ERROR)


@app.route("/predict", methods=["POST"])
def predict_route():
    """Handle form submission and return prediction result."""
    if MODEL is None:
        return render_template("index.html",
                               model_ready=False,
                               error=MODEL_ERROR)

    # Collect form fields
    title           = request.form.get("title", "").strip()
    description     = request.form.get("description", "").strip()
    requirements    = request.form.get("requirements", "").strip()
    company_profile = request.form.get("company_profile", "").strip()
    benefits        = request.form.get("benefits", "").strip()

    # Combine all fields into one text (same order as training)
    combined = " ".join(
        part for part in [title, description, requirements, company_profile, benefits]
        if part
    )

    if not combined:
        return render_template("index.html",
                               model_ready=True,
                               form_error="Please fill in at least one field.")

    # Run prediction
    result = predict(combined, MODEL, VECTORIZER)

    return render_template(
        "result.html",
        title           = title or "—",
        description     = description or "—",
        requirements    = requirements or "—",
        company_profile = company_profile or "—",
        benefits        = benefits or "—",
        label           = result["label"],
        label_name      = result["label_name"],
        real_pct        = round(result["probability"]["Real"] * 100, 1),
        fake_pct        = round(result["probability"]["Fake"] * 100, 1),
        confidence      = round(max(result["probability"].values()) * 100, 1),
    )


@app.route("/about")
def about():
    """About page — explains the project."""
    return render_template("about.html")


@app.route("/api/status")
def api_status():
    """JSON endpoint — returns model status."""
    return jsonify({
        "model_loaded": MODEL is not None,
        "model_path":   config.MODEL_PATH,
        "error":        MODEL_ERROR,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint for programmatic access."""
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Run python main.py first."}), 503

    data = request.get_json(force=True, silent=True) or {}
    text = " ".join([
        data.get("title", ""),
        data.get("description", ""),
        data.get("requirements", ""),
        data.get("company_profile", ""),
        data.get("benefits", ""),
    ]).strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400

    result = predict(text, MODEL, VECTORIZER)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
