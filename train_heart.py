import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("data/heart.csv")
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df["thal"] = le.fit_transform(df["thal"])

print(df.head())

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestClassifier()

# Train
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, pred)

print("Accuracy =", acc)

# Save model
joblib.dump(model, "models/heart_model.pkl")

print("Heart Model Saved Successfully")