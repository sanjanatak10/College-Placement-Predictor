# 🎓 Student Placement Predictor — End-to-End ML Pipeline

A machine learning web application that predicts a student's **placement probability** and **expected salary package (LPA)** from their academic and extracurricular profile, and suggests a personalised improvement roadmap.

Built with Python, scikit-learn and Streamlit. The emphasis of this project is a rigorous, reproducible ML pipeline: feature engineering, correlation-based feature selection, cross-validated model comparison, and regularisation to control overfitting.

---

## 📊 Results

Trained and evaluated on **100,000 student records** with an 80/20 stratified split and **5-fold cross-validation**.

| Model | CV Accuracy | Test Accuracy | Test F1 | Train–Test Gap |
|---|---|---|---|---|
| Logistic Regression | 56.9% | 56.9% | 0.66 | 0.1% |
| Decision Tree (regularised) | 56.3% | 55.7% | 0.65 | 1.3% |
| Random Forest (benchmark) | 56.7% | 56.8% | 0.67 | 5.2% |
| Decision Tree (unregularised baseline) | 51.2% | 51.1% | 0.55 | 48.9% |

**Salary regression** (placed students): R² = 0.36, MAE = 1.02 LPA.

### What the results show
- **Feature engineering + selection:** engineered features (skill index, experience score, consistency score, profile activity, study efficiency) combined with correlation-based selection of the top 8 predictors lifted F1 from 0.55 (baseline) to 0.66–0.67.
- **Regularisation works:** the unregularised tree memorised the training data (100% train vs 51% test accuracy). Depth/leaf constraints cut the train–test gap from **48.9% to 1.3%**.
- **Honest ceiling:** this is a noisy, synthetic-style dataset — even gradient boosting on all features reaches only ~57% accuracy, because real placement outcomes depend on factors (interviews, company fit, timing) that are not in the data. The pipeline therefore focuses on sound methodology and calibrated probabilities rather than chasing inflated accuracy.

Full metrics are saved to `models/results.json` by `train.py`.

---

## 🔬 Methodology

1. **Cleaning & encoding** — drop missing rows; label-encode categoricals (gender, branch, college tier, volunteer experience); target = placed / not placed.
2. **Feature engineering** — skill index (mean of coding/aptitude/communication/logical scores), experience score (internships, projects, certifications), consistency score (attendance − backlogs), profile activity (GitHub repos + hackathons), study efficiency.
3. **Feature selection** — top 8 features by absolute correlation with the placement target: backlogs, experience score, skill index, internships, projects, coding skill, mock interview score, consistency score.
4. **Models** — Logistic Regression (standardised, L2), regularised Decision Tree, Random Forest benchmark; salary predicted with a Random Forest regressor.
5. **Evaluation** — 5-fold cross-validation, held-out test set, accuracy/F1 and train–test gap reported for every model.

---

## 🖥️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| scikit-learn | ML models, cross-validation, metrics |
| Pandas / NumPy | Data processing and feature engineering |
| Streamlit | Web application UI |
| Plotly | Interactive charts |
| Joblib | Saving and loading models |

---

## 📂 Project Structure

```
📦 College-Placement-Predictor
 ┣ 📄 app.py                                         # Streamlit web app
 ┣ 📄 train.py                                       # Training pipeline (models, CV, metrics, plots)
 ┣ 📄 student_placement_prediction_dataset_2026.csv  # Dataset (100,000 records)
 ┣ 📄 requirements.txt                               # Dependencies
 ┣ 📂 models/                                        # Saved models + results.json (generated)
 ┣ 📂 plots/                                         # Confusion matrix + feature importance (generated)
 ┗ 📄 README.md
```

---

## ⚙️ How To Run Locally

**Step 1 — Clone the repository**
```bash
git clone https://github.com/sanjanatak10/College-Placement-Predictor.git
cd College-Placement-Predictor
```

**Step 2 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3 — Train the models**
```bash
python train.py
```
This prints cross-validated metrics for every model and saves models, `results.json` and plots.

**Step 4 — Run the app**
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## 📈 What The App Outputs

- **Placement Probability** — percentage chance of getting placed
- **Expected Salary** — predicted package in LPA
- **Placement Breakdown Chart** — placed vs not-placed probability
- **Personalised Roadmap** — suggestions to improve weak areas

---

## 🚀 Future Improvements

- [ ] Deploy on Streamlit Cloud for a public live demo
- [ ] Add screenshots of the input form and prediction output
- [ ] Probability calibration (Platt/isotonic) for more reliable percentages
- [ ] Company recommendation based on profile

---

## 👩‍💻 Author

**Sanjana Tak** — B.Tech CSE '27, JECRC University, Jaipur
- GitHub: https://github.com/sanjanatak10
- LinkedIn: https://www.linkedin.com/in/sanjana-tak-dev

---

## 📃 License

This project is for educational purposes.
