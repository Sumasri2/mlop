import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import json

# Load dataset
data = pd.read_csv("data/transactions.csv")

# Convert Yes/No to 1/0
data['is_international'] = data['is_international'].apply(lambda x: 1 if x.lower() == 'yes' else 0)

# One-hot encode transaction_type
data = pd.get_dummies(data, columns=['transaction_type'])

# Features and target
X = data.drop('fraud', axis=1)
y = data['fraud']

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, "models/fraud_model.pkl")

# Save feature columns
with open("models/feature_columns.json", "w") as f:
    json.dump(list(X.columns), f)

print("Model trained and saved successfully!")
