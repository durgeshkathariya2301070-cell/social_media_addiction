import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------
# 1. Load Dataset
# ---------------------------
df = pd.read_csv("data/social_media_addiction.csv")  # change filename if different

# ---------------------------
# 2. Create Binary Target
# ---------------------------
df["Addicted"] = df["Addicted_Score"].apply(lambda x: 1 if x >= 7 else 0)

# ---------------------------
# 3. Select Features (numeric only)
# ---------------------------
X = df[
    [
        "Avg_Daily_Usage_Hours",
        "Sleep_Hours_Per_Night",
        "Mental_Health_Score",
        "Conflicts_Over_Social_Media"
    ]
]

y = df["Addicted"]

# ---------------------------
# 4. Train/Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. Train Model
# ---------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# 6. Evaluate
# ---------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ---------------------------
# 7. Save Model
# ---------------------------
joblib.dump(model, "addiction_classifier.pkl")

print("\nModel saved as addiction_classifier.pkl")
