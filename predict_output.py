import joblib

# Load trained model
model = joblib.load("crop_recommender.pkl")

# Ask user for inputs
print("🌱 Crop Recommendation System")
N = float(input("Enter Nitrogen value (N): "))
P = float(input("Enter Phosphorus value (P): "))
K = float(input("Enter Potassium value (K): "))
temperature = float(input("Enter Temperature (°C): "))
humidity = float(input("Enter Humidity (%): "))
ph = float(input("Enter pH value: "))   
rainfall = float(input("Enter Rainfall (mm): "))

# Prepare features
features = [[N, P, K, temperature, humidity, ph, rainfall]]

# Predict
prediction = model.predict(features)[0]

print(f"\n✅ Recommended Crop: {prediction}")
