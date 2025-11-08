import numpy as np, pandas as pd, joblib, os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from pathlib import Path

BASE = Path(__file__).parent
DATA_CSV = BASE / "data" / "synthetic_heart.csv"
MODEL_PATH = BASE / "model.joblib"
SCALER_PATH = BASE / "scaler.joblib"

def make_synthetic(n=2000, random_state=42):
    np.random.seed(random_state)
    age = np.random.randint(29, 77, size=n)
    sex = np.random.binomial(1, 0.67, size=n)  # more males in sample
    cp = np.random.randint(0,4,size=n)  # chest pain type 0-3
    trestbps = np.random.normal(130,15,size=n).clip(90,200).astype(int)
    chol = np.random.normal(240,50,size=n).clip(100,400).astype(int)
    fbs = np.random.binomial(1, 0.15, size=n)
    restecg = np.random.randint(0,2,size=n)
    thalach = np.random.normal(150,22,size=n).clip(70,210).astype(int)
    exang = np.random.binomial(1, 0.33, size=n)
    oldpeak = np.round(np.abs(np.random.normal(1.0,1.0,size=n)),2)
    slope = np.random.randint(0,3,size=n)
    ca = np.random.randint(0,4,size=n)
    thal = np.random.randint(0,3,size=n)  # encoded 0-2

    # make a synthetic target with plausible relationships
    risk = ( (age-40)*0.02 + (chol-200)*0.002 + (trestbps-120)*0.002 + (exang*0.5) + (oldpeak*0.2) - (thalach-140)*0.003 )
    # logistic transform + noise
    prob = 1/(1+np.exp(-risk))
    prob = np.clip(prob + np.random.normal(0,0.08,size=n), 0,1)
    target = (prob > 0.5).astype(int) 

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal, "target": target
    })
    return df

def train_and_save():
    df = make_synthetic(n=2500)
    os.makedirs(BASE/"data", exist_ok=True)
    df.to_csv(DATA_CSV, index=False)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    clf = RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:,1]
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("AUC:", roc_auc_score(y_test, y_prob))
    print(classification_report(y_test, y_pred))
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Saved model to", MODEL_PATH)
    print("Saved scaler to", SCALER_PATH)

if __name__ == "__main__":
    try:
        train_and_save()
    except Exception as e:
        print("Training failed:", e)
        print("The app will still work using a rule-based fallback model.")