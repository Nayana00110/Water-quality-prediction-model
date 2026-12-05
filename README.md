# Water Quality Prediction and Analysis

A machine learning project that predicts whether a water sample is **potable (safe to drink)** or **not potable** from nine chemical and physical measurements, and compares three classification models.

> **Disclaimer:** this is an educational project. The predictions are a weak screening signal and must **never** replace official laboratory testing of drinking water.

Built as the major project for **VOIS AICTE Batch 2 (2026–2027)**.

---

## Highlights

- Full workflow in one notebook: inspection, cleaning, visualization, modeling, evaluation, and saving models
- **Leakage-safe preprocessing:** missing values are imputed inside scikit-learn `Pipeline`s, so medians are learned from training data only
- Handles **class imbalance** (about 61% non-potable vs 39% potable) with class weights and F1-focused evaluation
- Compares **Logistic Regression, Decision Tree and Random Forest** using stratified 5-fold cross-validation and grid search
- Feature importance from both impurity-based and **permutation importance**
- Saved pipelines that accept a raw reading, including readings with missing values

## Dataset

| Item | Detail |
|---|---|
| Samples | 3,276 water samples |
| Features | 9 numeric measurements |
| Target | `Potability` (1 = potable, 0 = not potable) |
| Missing values | `ph` (491), `Sulfate` (781), `Trihalomethanes` (162) |
| Duplicates | 0 |

**Features:** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.

## Project Structure

```
.
├── Water_Quality_Prediction.ipynb   # Full analysis and modeling notebook
├── water_potability.xlsx            # Dataset
├── requirements.txt                 # Python dependencies
├── models/                          # Created when you run the notebook
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── metadata.json
└── README.md
```

## Methodology

1. **Inspect:** shape, types, missing values, duplicates, class balance, domain checks (pH must be between 0 and 14)
2. **Clean:** remove duplicates and fix types; imputation is deferred to the pipeline to avoid data leakage
3. **Visualize:** class balance, missingness, distributions and boxplots by class, correlation heatmap
4. **Train:** stratified 80/20 split; median imputation (plus scaling for Logistic Regression); `class_weight="balanced"`; 5-fold stratified cross-validation and `GridSearchCV` optimizing F1
5. **Evaluate:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices and feature importance on the held-out test set
6. **Deploy-ready:** predict on a new reading and save pipelines with `joblib`

## Results

Held-out test set (656 samples, random seed 42):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.601 | 0.490 | 0.582 | **0.532** | 0.630 |
| Random Forest | **0.654** | **0.568** | 0.473 | 0.516 | **0.663** |
| Logistic Regression | 0.524 | 0.415 | 0.531 | 0.466 | 0.547 |

Majority-class baseline accuracy: 0.610. Exact values may differ slightly across library versions.

**Key takeaways**
- The Decision Tree and Random Forest perform similarly; the Random Forest has higher accuracy and ROC-AUC, while the Decision Tree has slightly higher F1. Both clearly beat Logistic Regression.
- Accuracy is only modestly above the majority-class baseline. The two classes overlap heavily in every feature, so this is a genuinely hard dataset.
- `ph` and `Sulfate` were the most influential features according to permutation importance.

## Limitations

- Only nine measurements; real water safety also depends on bacteria, heavy metals, pesticides and more
- The dataset's origin and labeling method are not documented
- A false "potable" prediction is the dangerous error and is not controlled by F1 alone
- A single train/test split on about 3,000 rows is noisy, so small differences between models may not be meaningful

## Getting Started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook Water_Quality_Prediction.ipynb
```

Run all cells from top to bottom. Trained models are written to `models/`.

### Using a saved model

```python
import joblib
import pandas as pd

model = joblib.load("models/random_forest.joblib")

reading = pd.DataFrame([{
    "ph": 7.2, "Hardness": 195.0, "Solids": 20500.0, "Chloramines": 7.1,
    "Sulfate": 330.0, "Conductivity": 420.0, "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0, "Turbidity": 3.9,
}])

print(model.predict(reading)[0], model.predict_proba(reading)[0, 1])
```

Missing values (use `float("nan")`) are handled automatically by the pipeline.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter · joblib

## Possible Improvements

- Tune the decision threshold to favor precision, so unsafe water is rarely labeled safe
- Try gradient boosting (XGBoost, LightGBM) and model-based imputation
- Use repeated cross-validation for more reliable model comparison
- Add a small Streamlit app for interactive predictions

## Author

**Nayana** · B.E. AI and Data Science, Global Academy of Technology, Bengaluru
