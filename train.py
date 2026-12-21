import pandas as pd

data = pd.read_csv("Iris.csv")

print(data.head())
print(data.shape)
print(data.describe())

from sklearn.model_selection import train_test_split

# Input features
X = data.drop(columns=["Id", "Species"])

# Target variable
y = data["Species"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.ensemble import RandomForestClassifier

# Create the AI model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the AI model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

from sklearn.metrics import accuracy_score, classification_report

# Make predictions on testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Detailed performance report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import joblib

# Save the trained AI model
joblib.dump(model, "model.pkl")

print("\nAI model saved successfully!")