import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────
# Load & clean dataset
# ─────────────────────────────────────────
df = pd.read_csv("student_placement_prediction_dataset_2026.csv")
df = df.dropna()

# Encode categorical columns
label_encoders = {}
categorical_cols = ['gender', 'stream']

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Separate salary before get_dummies (already numeric now)
salary_col = 'salary_package_lpa'
target_col = 'placement_status'

X = df.drop([target_col, salary_col], axis=1)
y = df[target_col]

feature_names = X.columns.tolist()
print("Features:", feature_names)

# ─────────────────────────────────────────
# Placement Classification Model
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Placement Model Accuracy: {acc:.2%}")
print(classification_report(y_test, y_pred))

# ─────────────────────────────────────────
# Salary Regression Model (placed students only)
# ─────────────────────────────────────────
df_salary = df[df[target_col] == 1].copy()
X_sal = df_salary[feature_names]
y_sal = df_salary[salary_col]

X_train_sal, X_test_sal, y_train_sal, y_test_sal = train_test_split(
    X_sal, y_sal, test_size=0.2, random_state=42
)

model_salary = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
model_salary.fit(X_train_sal, y_train_sal)
score = model_salary.score(X_test_sal, y_test_sal)
print(f"✅ Salary Model R² Score: {score:.4f}")

# ─────────────────────────────────────────
# Save everything
# ─────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/placement_model.pkl")
joblib.dump(model_salary, "models/salary_model.pkl")
joblib.dump(feature_names, "models/features.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")

# Save feature importances for display in app
importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
importances.to_csv("models/feature_importances.csv")

print("\n✅ All models saved to /models/")
