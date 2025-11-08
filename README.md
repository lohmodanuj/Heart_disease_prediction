# Heart Disease Prediction - Local Flask App

This repository contains a complete ML project that trains a model to predict heart disease risk from user-entered values, and serves a simple web app on `localhost` using Flask.

## Contents
- `train.py` - Generates a synthetic heart-dataset-like CSV, trains a RandomForest model, and saves `model.joblib` and `scaler.joblib`.
- `app.py` - Flask app that loads the trained model and serves a form to input patient data, returning a risk probability and simple explanation.
- `model.joblib`, `scaler.joblib` - Saved after running `python train.py` (included if training succeeded here).
- `templates/` and `static/` - HTML/CSS for the web UI.
- `test/` - A small unit test file demonstrating how to test predictions.
- `Dockerfile` - Simple Dockerfile to containerize the app (optional).
- `requirements.txt` - Python dependencies.

## Quickstart (local)
1. Create and activate a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate       # Windows PowerShell
```
2. Install requirements:
```bash
pip install -r requirements.txt
```
3. Train the model (creates `model.joblib` and `scaler.joblib`):
```bash
python train.py
```
(If `train.py` is unable to run due to missing packages, a fallback example model will already be included.)

4. Run the Flask app:
```bash
flask run --host=127.0.0.1 --port=5000
```
or
```bash
python app.py
```
Open http://127.0.0.1:5000 in your browser and enter values to get a heart-disease risk prediction.

## Notes
- The dataset used here is synthetic and designed to mimic the distribution of common heart-disease features (age, cholesterol, resting blood pressure, etc.). For production-quality models use a validated real dataset (e.g., UCI Cleveland) and clinical validation.
- The app returns a probability (0.0 - 1.0) and a simple risk bucket: Low / Medium / High.
- Interpretability: the app returns feature importances from the RandomForest model and shows which features most influenced the prediction.