# Binary Classification & Explainable Machine Learning

**Machine Learning course project · University of Messina · 2025**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-346A9C)
![SHAP](https://img.shields.io/badge/SHAP-7139A8)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

An end-to-end supervised learning coursework project exploring binary classification on a tabular dataset. The workflow compares nine classifiers, investigates the effects of feature engineering and hyperparameter tuning, and uses model interpretation to understand predictions.

Originally completed as university coursework in 2025; uploaded later as an academic portfolio entry. This repository preserves the original experimental outputs and includes an execution-oriented notebook with portability fixes.

## Project at a glance

| Dataset | Modeling | Evaluation | Interpretation |
| :--- | :--- | :--- | :--- |
| 9,000 observations | 9 classifiers | Stratified 80/20 split | SHAP summary and waterfall plots |
| 8 numerical + 2 categorical predictors | 51 engineered predictors | 5-fold cross-validation | Feature importance and error analysis |

## Dataset

The included [course dataset](final_project_dataset_complete.csv) contains eight numerical features, two categorical variables and a binary target (0 or 1). Feature names are generic; no application domain is specified in the notebook. The dataset includes 400 missing values in `feature_3` and 500 in `feature_6`.

## Methodology

1. **Exploratory analysis:** distributions, skewness, kurtosis, correlations and outlier inspection; Welch's t-tests and chi-square tests to explore associations with the target.
2. **Data preprocessing:** mean/median imputation, IQR-based clipping, standardization, ordinal encoding and one-hot encoding.
3. **Feature engineering:** interaction and ratio features, degree-two polynomial features and quantile binning.
4. **Model training:** Logistic Regression, K-Nearest Neighbors, Decision Tree, RBF SVM, Random Forest, Gradient Boosting, AdaBoost, XGBoost and a Stacking Classifier.
5. **Optimization:** five-fold GridSearchCV for five selected models using accuracy as the tuning objective.
6. **Interpretation:** comparison of default and tuned performance, tree-based feature importance, SHAP explanations and misclassification analysis.

## Recorded results

The following values come from the original notebook's saved outputs. All tuned results are from the same 1,800-row test partition; the original experiment has not been independently rerun for this documentation update.

| Model | Default accuracy | Tuned accuracy | Tuned F1 | Tuned ROC AUC |
| :--- | ---: | ---: | ---: | ---: |
| **Gradient Boosting** | 88.78% | **89.28%** | **0.8853** | 0.9616 |
| Logistic Regression | 88.94% | 89.17% | 0.8851 | 0.9593 |
| AdaBoost | 89.00% | 89.00% | 0.8817 | 0.9596 |
| XGBoost | 88.44% | 88.94% | 0.8813 | **0.9617** |
| Random Forest | 88.78% | 88.83% | 0.8799 | 0.9612 |
| Stacking Classifier | 88.78% | — | — | — |
| K-Nearest Neighbors | 86.28% | — | — | — |
| Decision Tree | 84.28% | — | — | — |
| RBF SVM | 52.44% | — | — | — |

Gradient Boosting produced the highest recorded F1 score and accuracy among the tuned models; XGBoost produced the highest tuned ROC AUC. The RBF SVM baseline had zero positive-class recall, illustrating why multiple evaluation metrics and feature-scale checks matter.

![Original and tuned model performance](figures/tuning-comparison.png)

[View the full baseline comparison](figures/baseline-model-comparison.png).

## Explainability and error analysis

SHAP values provide insight into the trained Gradient Boosting model's predictions. The original notebook also includes individual SHAP waterfall/dependence plots, feature importance comparisons and confusion matrices.

| SHAP global importance | Confusion matrix |
| :---: | :---: |
| ![SHAP global feature importance](figures/shap-summary.png) | ![Gradient Boosting confusion matrix](figures/confusion-matrix.png) |

All figures above were extracted directly from the saved coursework notebook.

## Repository structure

| File | Description |
| :--- | :--- |
| [Project.ipynb](Project.ipynb) | Original coursework notebook with saved outputs |
| [Project_clean.ipynb](Project_clean.ipynb) | Execution-oriented copy with relative paths and missing-variable fixes |
| [final_project_dataset_complete.csv](final_project_dataset_complete.csv) | Included course dataset |
| [requirements.txt](requirements.txt) | Python dependencies for a suggested environment |
| [figures/](figures/) | Selected figures from original notebook outputs |

## Running the project

Use Python 3.11 or 3.12 in a virtual environment. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Project_clean.ipynb
```

On Windows, activate with `.venv\Scripts\activate` instead. Run all cells in order. Training and grid search can take several minutes or longer, depending on hardware. The clean copy has not been fully rerun, so exact numerical reproduction is not guaranteed. The original notebook's outputs are retained for review.

## Limitations and future work

- The coursework fits preprocessing and target-informed feature selection before the train/test split, which can leak information into evaluation. The recorded scores are exploratory rather than an unbiased generalization estimate.
- A stronger follow-up would split raw data first and fit transformations and supervised feature selection within each training fold using a scikit-learn pipeline, then evaluate once on an untouched test set.
- Some interaction ratios may introduce extreme values; robust clipping or scaling and SVM-specific tuning would be useful follow-up experiments.
- Dataset provenance and a real-world application context are not documented in the supplied notebook. No external validation or publication is claimed.

**Dorsa Dastyafteh** · Computer Science & Data Analysis, University of Messina
