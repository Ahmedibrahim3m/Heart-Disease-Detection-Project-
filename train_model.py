import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

df = pd.read_csv("data/cleaned_data.csv")

X = df.drop("target", axis=1)
y = df["target"]

model = DecisionTreeClassifier(max_depth=4)
model.fit(X, y)

joblib.dump(model, "models/heart_model.pkl")