from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Resolve paths relative to this file, NOT the current working directory.
# Without this, running the app from VS Code's Code Runner (or any tool
# that launches python from a different folder) fails with
# FileNotFoundError, because "all_models.joblib" / "project4.csv" would
# be looked up relative to wherever the process happened to start.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "all_models.joblib")
CSV_PATH = os.path.join(BASE_DIR, "project4.csv")

# Load the trained model bundle once, at startup.
BUNDLE = joblib.load(BUNDLE_PATH)
DEFAULT_MODEL_NAME = "Gradient Boosting"

# Columns the full-feature pipeline expects, in the order the
# training script used (everything except participant_id,
# mental_health_risk, risk_category, survey_date).
FEATURE_COLUMNS = [
    "age", "gender", "country", "occupation", "work_hours_per_week",
    "screen_time_hours", "sleep_hours", "sleep_quality", "exercise_frequency",
    "stress_score", "anxiety_score", "depression_score", "social_support",
    "therapy_history", "family_history_mental_illness",
    "academic_or_job_pressure", "financial_stress_score",
]


@app.route('/')
def home():
    return "Hello world"


@app.route('/dashboard')
def dash():
    df = pd.read_csv(CSV_PATH)
    total_records = len(df)
    avg_age = round(df["age"].mean(), 2)
    avg_stress = round(df["stress_score"].mean(), 2)
    avg_anxiety = round(df["anxiety_score"].mean(), 2)
    avg_depression = round(df["depression_score"].mean(), 2)
    avg_work = round(df["work_hours_per_week"].mean(), 2)

    return render_template(
        "dashboard.html",
        avg_work=avg_work,
        avg_depression=avg_depression,
        avg_age=avg_age,
        avg_stress=avg_stress,
        avg_anxiety=avg_anxiety,
        total_records=total_records
    )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Expects a JSON body with the 17 fields in FEATURE_COLUMNS.
    Returns: {"risk_category": "...", "probabilities": {...}, "model": "..."}
    """
    payload = request.get_json(force=True) or {}
    model_name = payload.get("model", DEFAULT_MODEL_NAME)

    try:
        row = {col: payload[col] for col in FEATURE_COLUMNS}
    except KeyError as e:
        return jsonify({"error": f"Missing field: {e}"}), 400

    X = pd.DataFrame([row])

    # numeric fields must actually be numeric, not strings from the form
    numeric_cols = [
        "age", "work_hours_per_week", "screen_time_hours", "sleep_hours",
        "stress_score", "anxiety_score", "depression_score",
        "academic_or_job_pressure", "financial_stress_score",
    ]
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X[numeric_cols].isnull().any().any():
        return jsonify({"error": "One or more numeric fields could not be parsed."}), 400

    if model_name not in BUNDLE:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    model = BUNDLE[model_name]

    if model_name == "Baseline Logistic Regression (4 features)":
        base_cols = ["stress_score", "anxiety_score", "depression_score", "financial_stress_score"]
        le = BUNDLE["_label_encoder_baseline"]
        pred_enc = model.predict(X[base_cols])
        label = le.inverse_transform(pred_enc)[0]

        probabilities = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X[base_cols])[0]
            class_labels = le.inverse_transform(range(len(proba)))
            probabilities = {cls: round(float(p), 4) for cls, p in zip(class_labels, proba)}

        return jsonify({"risk_category": label, "probabilities": probabilities, "model": model_name})

    pred_label = model.predict(X)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(model.classes_, proba)}

    return jsonify({
        "risk_category": pred_label,
        "probabilities": probabilities,
        "model": model_name,
    })


@app.route('/api/models')
def api_models():
    """List available models and their training accuracy, for the dropdown."""
    return jsonify({
        "models": [k for k in BUNDLE if not k.startswith("_")],
        "accuracies": BUNDLE.get("_accuracy_results", {}),
        "default": DEFAULT_MODEL_NAME,
    })


if __name__ == '__main__':
    app.run(debug=True)
