import joblib
import numpy as np

model = joblib.load("models/heart_model.pkl")

sample = np.array([[50, 200, 120, 150, 1]])

print(model.predict(sample))