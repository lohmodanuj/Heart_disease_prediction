from flask import Flask, render_template, request
import numpy as np, joblib, os
from pathlib import Path

app = Flask(__name__)
BASE = Path(__file__).parent

MODEL_PATH = BASE / "model.joblib"
SCALER_PATH = BASE / "scaler.joblib"

# Load model & scaler if available; otherwise fallback to a simple rule-based model
model = None
scaler = None
use_rule_based = False
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    print("Could not load model/scaler:", e)
    use_rule_based = True

FEATURE_ORDER = [
    "age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"
]

def rule_based_predict(features_dict):
    # Simple heuristic fallback: score risk by age, chol, trestbps, thalach, oldpeak, exang
    score = 0.0
    age,chol,trestbps,thalach,oldpeak,exang = features_dict["age"], features_dict["chol"], features_dict["trestbps"], features_dict["thalach"], features_dict["oldpeak"], features_dict["exang"]
    score += max(0, (age - 45)) * 0.01
    score += max(0, (chol - 200)) * 0.002
    score += max(0, (trestbps - 120)) * 0.002
    score += max(0, (120 - thalach)) * 0.005
    score += oldpeak * 0.05
    score += 0.1 if exang==1 else 0.0
    return min(max(score,0.0),1.0)

def predict_proba_from_input(form):
    x = []
    for f in FEATURE_ORDER:
        val = form.get(f, "") 
        try:
            x.append(float(val))
        except:
            x.append(0.0)
    x = np.array(x).reshape(1,-1)
    if scaler is not None:
        x_scaled = scaler.transform(x)
    else:
        x_scaled = x
    if model is not None and not use_rule_based:
        prob = model.predict_proba(x_scaled)[0][1]
        # get feature importances if available
        fi = None
        try:
            importances = getattr(model, "feature_importances_", None)
            if importances is not None:
                # pair and sort
                pairs = list(zip(FEATURE_ORDER, importances))
                pairs.sort(key=lambda t: t[1], reverse=True)
                fi = pairs[:5]
        except Exception as e:
            fi = None
        return float(prob), fi
    else:
        # rule-based fallback
        features = dict(zip(FEATURE_ORDER, x.flatten().tolist()))
        prob = rule_based_predict(features)
        return float(prob), None

def bucketize(p):
    if p < 0.33:
        return "Low"
    elif p < 0.66:
        return "Medium"
    else:
        return "High"

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    prob, fi = predict_proba_from_input(request.form)
    bucket = bucketize(prob)
    return render_template("result.html", probability=round(prob,3), bucket=bucket, fi=fi, values=request.form)

if __name__ == "__main__":
    # allow run via `python app.py`
    app.run(host="127.0.0.1", port=5000, debug=True)