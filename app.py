from flask import Flask, request, render_template, url_for
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__, template_folder='templates')


model_path = 'rf_churn_model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
    print(f"✅ Model loaded: {model_path}")
else:
    model = None
    print(f"⚠️ Run notebook first to generate {model_path}")

@app.route('/')
@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', error="Model not found. Run notebook first.")

    try:
        # Get form data (all 19 features)
        data = {
            'gender': request.form['gender'],
            'SeniorCitizen': int(request.form.get('SeniorCitizen', 0)),
            'Partner': request.form['Partner'],
            'Dependents': request.form['Dependents'],
            'tenure': int(request.form['tenure']),
            'PhoneService': request.form['PhoneService'],
            'MultipleLines': request.form['MultipleLines'],
            'InternetService': request.form['InternetService'],
            'OnlineSecurity': request.form['OnlineSecurity'],
            'OnlineBackup': request.form['OnlineBackup'],
            'DeviceProtection': request.form['DeviceProtection'],
            'TechSupport': request.form['TechSupport'],
            'StreamingTV': request.form['StreamingTV'],
            'StreamingMovies': request.form['StreamingMovies'],
            'Contract': request.form['Contract'],
            'PaperlessBilling': request.form['PaperlessBilling'],
            'PaymentMethod': request.form['PaymentMethod'],
            'MonthlyCharges': float(request.form['MonthlyCharges']),
            'TotalCharges': float(request.form['TotalCharges'])
        }
        
        # Predict
        df_input = pd.DataFrame([data])
        prob = model.predict_proba(df_input)[0, 1]
        risk = "High Risk 🚨 (>50%)" if prob > 0.5 else "Low Risk ✅"
        color = "red" if prob > 0.5 else "green"
        
        return render_template('index.html', 
                             prediction=f"{prob:.1%}", 
                             risk=risk,
                             color=color,
                             data=data)
    except Exception as e:
        return render_template('index.html', error=f"Prediction error: {str(e)}")

if __name__ == '__main__':
    print("🌐 Starting Telco Churn Predictor at http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)
