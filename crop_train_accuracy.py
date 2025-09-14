import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("Crop_recommendation.csv")
X = df[["N","P","K","temperature","humidity","ph","rainfall"]]
y = df["label"]

# Load your trained model
model = joblib.load("crop_recommender.pkl")

# Predict on dataset
y_pred = model.predict(X)

# Accuracy
acc = accuracy_score(y, y_pred)
print(f"Training Accuracy: {acc:.2f}")

