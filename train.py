"""
Student Placement Predictor — training pipeline.

End-to-end ML pipeline that predicts (1) placement probability and
(2) expected salary package from a student's academic/extracurricular profile.

Pipeline:
  1. Load + clean the dataset, encode categoricals.
  2. Engineer features (skill index, experience score, consistency score, ...)
     and select the top 8 by correlation with the placement target.
  3. Train Logistic Regression and a Decision Tree (Random Forest as a
     benchmark) with 5-fold cross-validation; regularisation is used to
     close the train-test accuracy gap.
  4. Train a salary regressor on placed students.
  5. Save models + metrics + plots for the Streamlit app and README.
"""

import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

RANDOM_STATE = 42
DATA_PATH = "student_placement_prediction_dataset_2026.csv"
MODELS_DIR = "models"
PLOTS_DIR = "plots"

# ---------------------------------------------------------------- load & clean
df = pd.read_csv(DATA_PATH)
df = df.dropna()
print(f"Dataset: {len(df):,} rows, {df.shape[1]} columns")

TARGET = "placement_status"
SALARY = "salary_package_lpa"

df[TARGET] = (df[TARGET].astype(str).str.strip().str.lower() == "placed").astype(int)

categorical_cols = [c for c in ["gender", "branch", "college_tier", "volunteer_experience"] if c in df.columns]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ---------------------------------------------------------- feature engineering
skill_cols = ["coding_skill_score", "aptitude_score", "communication_skill_score", "logical_reasoning_score"]
df["skill_index"] = df[skill_cols].mean(axis=1)
df["experience_score"] = df["internships_count"] * 2 + df["projects_count"] + df["certifications_count"]
df["consistency_score"] = df["attendance_percentage"] - df["backlogs"] * 10
df["profile_activity"] = df["github_repos"] + df["hackathons_participated"]
df["study_efficiency"] = df["study_hours_per_day"] * df["attendance_percentage"] / 100.0

drop_cols = [TARGET, SALARY, "student_id"]
feature_pool = [c for c in df.columns if c not in drop_cols]

# Select the top 8 features by absolute correlation with the target.
correlations = df[feature_pool + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET).abs().sort_values(ascending=False)
SELECTED_FEATURES = correlations.head(8).index.tolist()
print("\nTop 8 features by |correlation| with placement:")
for name, value in correlations.head(8).items():
    print(f"  {name}: {value:.3f}")

X = df[SELECTED_FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

# ------------------------------------------------------------------- modelling
def evaluate(name, model):
    """5-fold CV + held-out test metrics + train-test gap."""
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred)
    print(f"\n{name}")
    print(f"  5-fold CV accuracy : {cv.mean():.4f} (+/- {cv.std():.4f})")
    print(f"  Train accuracy     : {train_acc:.4f}")
    print(f"  Test accuracy      : {test_acc:.4f}")
    print(f"  Test F1-score      : {test_f1:.4f}")
    print(f"  Train-test gap     : {abs(train_acc - test_acc) * 100:.1f}%")
    return {
        "cv_accuracy_mean": round(float(cv.mean()), 4),
        "cv_accuracy_std": round(float(cv.std()), 4),
        "train_accuracy": round(float(train_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_f1": round(float(test_f1), 4),
        "train_test_gap_pct": round(float(abs(train_acc - test_acc) * 100), 2),
    }, test_pred


results = {}

# Baseline: unregularised decision tree (shows the overfitting gap).
baseline = DecisionTreeClassifier(random_state=RANDOM_STATE)
results["decision_tree_unregularised"], _ = evaluate("Decision Tree (unregularised baseline)", baseline)

# Regularised decision tree: depth limit + leaf constraints close the gap.
tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RANDOM_STATE)
results["decision_tree_regularised"], tree_pred = evaluate("Decision Tree (regularised)", tree)

# Logistic regression with standardisation + L2 regularisation.
logreg = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000))])
results["logistic_regression"], lr_pred = evaluate("Logistic Regression", logreg)

# Random Forest benchmark.
forest = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
results["random_forest"], rf_pred = evaluate("Random Forest (benchmark)", forest)

print("\nLogistic Regression classification report (test set):")
print(classification_report(y_test, lr_pred))

# ------------------------------------------------------------- salary regression
placed = df[df[TARGET] == 1]
X_sal = placed[SELECTED_FEATURES]
y_sal = placed[SALARY]
X_tr, X_te, y_tr, y_te = train_test_split(X_sal, y_sal, test_size=0.2, random_state=RANDOM_STATE)
salary_model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
salary_model.fit(X_tr, y_tr)
sal_pred = salary_model.predict(X_te)
results["salary_regressor"] = {
    "r2": round(float(r2_score(y_te, sal_pred)), 4),
    "mae_lpa": round(float(mean_absolute_error(y_te, sal_pred)), 4),
}
print(f"\nSalary regressor: R2 = {results['salary_regressor']['r2']:.4f}, MAE = {results['salary_regressor']['mae_lpa']:.3f} LPA")

# ------------------------------------------------------------------ save outputs
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
joblib.dump(logreg, os.path.join(MODELS_DIR, "placement_model.pkl"))
joblib.dump(tree, os.path.join(MODELS_DIR, "placement_tree.pkl"))
joblib.dump(salary_model, os.path.join(MODELS_DIR, "salary_model.pkl"))
joblib.dump(label_encoders, os.path.join(MODELS_DIR, "label_encoders.pkl"))
joblib.dump(SELECTED_FEATURES, os.path.join(MODELS_DIR, "feature_names.pkl"))

summary = {
    "dataset_rows": int(len(df)),
    "selected_features": SELECTED_FEATURES,
    "feature_correlations": {k: round(float(v), 4) for k, v in correlations.head(8).items()},
    "models": results,
}
with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Plots for the README: confusion matrix + feature importance.
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, lr_pred, ax=ax, cmap="Blues")
ax.set_title("Logistic Regression — Confusion Matrix (test set)")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close(fig)

importances = pd.Series(forest.feature_importances_, index=SELECTED_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
importances.plot.barh(ax=ax, color="#4C78A8")
ax.set_title("Feature Importance (Random Forest benchmark)")
ax.set_xlabel("Importance")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
plt.close(fig)

print(f"\nSaved models + results.json to {MODELS_DIR}/ and plots to {PLOTS_DIR}/")
