from flask import Flask, render_template, request
import pandas as pd
import joblib
import json

app = Flask(__name__)

# Load model and feature columns
model = joblib.load("models/fraud_model.pkl")
with open("models/feature_columns.json", "r") as f:
    feature_columns = json.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        amount = float(request.form['transaction_amount'])
        old_balance = float(request.form['old_balance'])
        new_balance = float(request.form['new_balance'])
        account_age = int(request.form['account_age'])
        international = 1 if request.form['is_international'] == 'Yes' else 0
        transaction_type = request.form['transaction_type']

        # Prepare dataframe
        input_df = pd.DataFrame(columns=feature_columns)
        input_df.loc[0] = 0  # set default 0

        input_df['transaction_amount'] = amount
        input_df['old_balance'] = old_balance
        input_df['new_balance'] = new_balance
        input_df['account_age'] = account_age
        input_df['is_international'] = international

        # One-hot encode transaction type
        type_col = f"transaction_type_{transaction_type}"
        if type_col in input_df.columns:
            input_df[type_col] = 1

        # Predict
        prediction = model.predict(input_df)[0]
        result = "Fraud" if prediction == 1 else "Non-Fraud"
        return render_template('index.html', prediction_text=f"Prediction: {result}")

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
