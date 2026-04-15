import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("new_fraud_data.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "fraud_model.pkl")

print("Fraud model retrained!")