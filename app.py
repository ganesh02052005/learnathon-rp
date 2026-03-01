"""
app.py  –  Full REST API backend for Employee Attrition Predictor
=================================================================
Routes:
  GET  /                          – serves the SPA (index.html)
  GET  /api/status                – health check & model availability
  GET  /api/dataset/stats         – dataset statistics summary
  GET  /api/eda/plots             – all EDA chart images (base64)
  GET  /api/eda/plots/<name>      – single chart image
  POST /api/predict               – predict attrition for one employee
  POST /api/predict/batch         – predict for multiple employees (CSV upload)
  GET  /api/models/compare        – model performance report
  GET  /api/features              – feature metadata for the form
"""

from flask import Flask, jsonify, request, render_template, send_from_directory
import numpy as np
import pandas as pd
import joblib, os, base64, json, traceback, pdfplumber
import matplotlib
matplotlib.use("Agg")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB upload

# ── Paths ────────────────────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE, "models")
PLOT_DIR   = os.path.join(BASE, "plots")
DATA_DIR   = os.path.join(BASE, "data")
REPORT_DIR = os.path.join(BASE, "reports")

MODEL_MAP = {
    "Random Forest":          "random_forest.pkl",
    "Logistic Regression":    "logistic_regression.pkl",
    "Decision Tree":          "decision_tree.pkl",
    "Support Vector Machine": "support_vector_machine.pkl",
}

# ── Helpers ──────────────────────────────────────────────────────────────────
def _model_ready():
    return all(os.path.exists(os.path.join(MODEL_DIR, f))
               for f in MODEL_MAP.values())

def _load(filename):
    return joblib.load(os.path.join(MODEL_DIR, filename))

def _encode_png(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def _risk(prob_leave):
    if prob_leave >= 0.70: return "High",      "#ef4444"
    if prob_leave >= 0.40: return "Moderate",  "#f59e0b"
    return "Low",                              "#22c55e"

def _predict_row(row_dict, clf, scaler, features, encoders=None):
    row_data = []
    for f in features:
        val = row_dict.get(f, 0)
        # If value is a string and we have an encoder for this column, transform it
        if isinstance(val, str) and encoders and f in encoders:
            try:
                # LabelEncoder.transform expects a list-like
                val = encoders[f].transform([str(val)])[0]
            except:
                val = 0  # Fallback for unknown categories
        row_data.append(float(val))

    vec = np.array(row_data)
    scaled = scaler.transform(vec.reshape(1, -1))
    pred = int(clf.predict(scaled)[0])
    prob = clf.predict_proba(scaled)[0].tolist() if hasattr(clf, "predict_proba") else [0.5, 0.5]
    risk, color = _risk(prob[1])
    return {
        "prediction":  pred,
        "label":       "Will Leave" if pred == 1 else "Will Stay",
        "stay_prob":   round(prob[0] * 100, 1),
        "leave_prob":  round(prob[1] * 100, 1),
        "risk":        risk,
        "risk_color":  color,
    }

# ── CORS helper (for dev; works with plain fetch) ────────────────────────────
@app.after_request
def _add_headers(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

# ── API: health / status ─────────────────────────────────────────────────────
@app.route("/api/status")
def api_status():
    models_ready = _model_ready()
    plots_count  = len([f for f in os.listdir(PLOT_DIR) if f.endswith(".png")]) if os.path.exists(PLOT_DIR) else 0
    dataset_path = os.path.join(DATA_DIR, "HR_Employee_Attrition.csv")
    return jsonify({
        "status":        "ok",
        "models_ready":  models_ready,
        "plots_count":   plots_count,
        "dataset_ready": os.path.exists(dataset_path),
        "available_models": list(MODEL_MAP.keys()),
    })

# ── API: dataset statistics ───────────────────────────────────────────────────
@app.route("/api/dataset/stats")
def api_dataset_stats():
    path = os.path.join(DATA_DIR, "HR_Employee_Attrition.csv")
    if not os.path.exists(path):
        return jsonify({"error": "Dataset not found. Run generate_dataset.py first."}), 404
    df = pd.read_csv(path)
    attrition_yes = int((df["Attrition"] == "Yes").sum())
    attrition_no  = int((df["Attrition"] == "No").sum())

    dept_counts = df["Department"].value_counts().to_dict()
    avg_income  = float(df["MonthlyIncome"].mean())
    avg_age     = float(df["Age"].mean())

    ot_yes = int((df["OverTime"] == "Yes").sum())
    ot_attr_rate = float(
        df[df["OverTime"] == "Yes"]["Attrition"].eq("Yes").mean() * 100
    )

    return jsonify({
        "total_employees":  len(df),
        "total_features":   df.shape[1] - 1,  # exclude target
        "attrition_yes":    attrition_yes,
        "attrition_no":     attrition_no,
        "attrition_rate":   round(attrition_yes / len(df) * 100, 1),
        "avg_monthly_income": round(avg_income, 0),
        "avg_age":           round(avg_age, 1),
        "overtime_employees": ot_yes,
        "overtime_attrition_rate": round(ot_attr_rate, 1),
        "departments":       dept_counts,
    })

# ── API: EDA plots list ──────────────────────────────────────────────────────
@app.route("/api/eda/plots")
def api_eda_plots():
    if not os.path.exists(PLOT_DIR):
        return jsonify([])
    plots = []
    eda_plots = sorted([f for f in os.listdir(PLOT_DIR)
                        if f.endswith(".png") and f[:2].isdigit()])
    for fname in eda_plots:
        path = os.path.join(PLOT_DIR, fname)
        plots.append({
            "id":    fname.replace(".png", ""),
            "name":  fname[3:].replace(".png","").replace("_"," ").title(),
            "image": _encode_png(path),
        })
    return jsonify(plots)

# ── API: single EDA plot ─────────────────────────────────────────────────────
@app.route("/api/eda/plots/<name>")
def api_single_plot(name):
    path = os.path.join(PLOT_DIR, name + ".png")
    if not os.path.exists(path):
        return jsonify({"error": "Plot not found"}), 404
    return jsonify({"image": _encode_png(path)})

# ── API: predict (single employee) ───────────────────────────────────────────
@app.route("/api/predict", methods=["POST", "OPTIONS"])
def api_predict():
    if request.method == "OPTIONS":
        return "", 204
    if not _model_ready():
        return jsonify({"error": "Models not trained yet. Run model_training.py first."}), 503

    data       = request.get_json(force=True)
    model_name = data.pop("model", "Random Forest")
    if model_name not in MODEL_MAP:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    try:
        clf      = _load(MODEL_MAP[model_name])
        scaler   = _load("scaler.pkl")
        features = _load("feature_names.pkl")
        encoders = _load("encoders.pkl") if os.path.exists(os.path.join(MODEL_DIR, "encoders.pkl")) else None
        result   = _predict_row(data, clf, scaler, features, encoders)
        result["model"] = model_name
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

# ── API: predict batch (CSV upload) ──────────────────────────────────────────
@app.route("/api/predict/batch", methods=["POST", "OPTIONS"])
def api_predict_batch():
    if request.method == "OPTIONS":
        return "", 204
    if not _model_ready():
        return jsonify({"error": "Models not ready"}), 503
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    model_name = request.form.get("model", "Random Forest")
    if model_name not in MODEL_MAP:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    try:
        clf      = _load(MODEL_MAP[model_name])
        scaler   = _load("scaler.pkl")
        features = _load("feature_names.pkl")
        encoders = _load("encoders.pkl") if os.path.exists(os.path.join(MODEL_DIR, "encoders.pkl")) else None

        file = request.files["file"]
        if not file.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Only PDF files are supported."}), 400

        # Extract data from PDF tables
        all_data = []
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    if not table or len(table) < 2: continue
                    # Deduplicate column names to prevent pandas errors
                    cols = []
                    seen = {}
                    for c in table[0]:
                        c_str = str(c) if c else "Unnamed"
                        if c_str in seen:
                            seen[c_str] += 1
                            cols.append(f"{c_str}_{seen[c_str]}")
                        else:
                            seen[c_str] = 0
                            cols.append(c_str)
                    
                    df_page = pd.DataFrame(table[1:], columns=cols)
                    all_data.append(df_page)

        if not all_data:
            return jsonify({"error": "No tables found in the PDF file."}), 400

        df = pd.concat(all_data, ignore_index=True)
        # Drop completely empty columns/rows
        df.dropna(how="all", axis=0, inplace=True)
        df.dropna(how="all", axis=1, inplace=True)
        
        results = []
        for i, row in df.iterrows():
            # Robust mapping: normalize column names to match features
            row_dict = {str(k).strip(): v for k, v in row.to_dict().items()}
            r = _predict_row(row_dict, clf, scaler, features, encoders)
            
            # Safe numeric conversion for EmployeeNumber
            raw_id = row_dict.get("EmployeeNumber")
            try:
                emp_id = int(float(raw_id)) if pd.notnull(raw_id) else (i + 1)
            except:
                emp_id = i + 1
            r["employee_id"] = emp_id
            results.append(r)

        leave_count = sum(1 for r in results if r["prediction"] == 1)
        return jsonify({
            "model":        model_name,
            "total":        len(results),
            "at_risk":      leave_count,
            "safe":         len(results) - leave_count,
            "attrition_rate": round(leave_count / len(results) * 100, 1) if results else 0,
            "predictions":  results,
        })
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

# ── API: model performance report ────────────────────────────────────────────
@app.route("/api/models/compare")
def api_models_compare():
    path = os.path.join(REPORT_DIR, "model_comparison.csv")
    if not os.path.exists(path):
        return jsonify({"error": "Report not found. Run model_evaluation.py first."}), 404
    df = pd.read_csv(path, encoding="utf-8")
    return jsonify(df.to_dict(orient="records"))

# ── API: model comparison charts ─────────────────────────────────────────────
@app.route("/api/models/charts")
def api_model_charts():
    chart_files = {
        "comparison_bar":   "model_comparison_bar.png",
        "roc_curves":       "roc_curves_all_models.png",
        "feature_importance": "feature_importance_rf.png",
        "cm_random_forest": "cm_random_forest.png",
        "cm_logistic_regression": "cm_logistic_regression.png",
        "cm_decision_tree": "cm_decision_tree.png",
        "cm_svm":           "cm_support_vector_machine.png",
    }
    result = {}
    for key, fname in chart_files.items():
        fpath = os.path.join(PLOT_DIR, fname)
        if os.path.exists(fpath):
            result[key] = _encode_png(fpath)
    return jsonify(result)

# ── API: feature metadata (for form building) ─────────────────────────────────
@app.route("/api/features")
def api_features():
    feature_path = os.path.join(MODEL_DIR, "feature_names.pkl")
    if not os.path.exists(feature_path):
        return jsonify({"error": "Feature list not found. Run the pipeline first."}), 404
    features = joblib.load(feature_path)
    return jsonify({"features": features, "count": len(features)})

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  🚀 Employee Attrition Prediction API")
    print("  → http://localhost:5000")
    print("  → Make sure pipeline has been run first!")
    print("=" * 55 + "\n")
    app.run(debug=True, port=5000)
