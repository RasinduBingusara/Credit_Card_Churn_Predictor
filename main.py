import pandas as pd
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load('xgb_model.pkl')
model_columns = joblib.load('columns.pkl')
def create_input_df(form_data):
    input_df = pd.DataFrame(0, index=[0], columns=model_columns)
    for col, value in form_data.items():
        if col in input_df.columns:
            input_df[col] = float(value)
        elif f'{col}_{value}' in input_df.columns:
            input_df[f'{col}_{value}'] = 1

    return input_df

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    form_data = request.form.to_dict()
    input_df = create_input_df(form_data)
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    result = "Loan Defaulted" if prediction == 1 else "Loan Not Defaulted"

    if prediction == 1:
        confidence = probabilities[1] * 100
    else:
        confidence = probabilities[0] * 100

    return render_template('result.html', prediction_text=result, confidence_score=confidence)

if __name__ == "__main__":
    app.run(debug=True)




