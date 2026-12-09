# Streaming Customer Analytics: Spend Forecasting, Churn Prediction & Segmentation

An end-to-end machine learning project analyzing **5,000 digital streaming subscribers** to forecast monthly revenue, detect at-risk churners early, and segment users into actionable retention personas.

[![Python](https://img.shields.io/badge/Python-3.9%2B-2E5E4E?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines-7BA08C?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Keras](https://img.shields.io/badge/Keras-ANN-D97757?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)

---

## Executive Summary & Key Findings

- **Falsified Initial Hypothesis:** We hypothesized that service friction (`Support_Tickets_Raised`) would be the leading indicator of declining spend. In reality, support ticket volume explained **only 1.8%** of spending variance ($R^2 = 0.0178$, $r = -0.16$), whereas **`Satisfaction_Score` alone explained 53.5%** ($R^2 = 0.5345$, $r = +0.72$).
- **Best Revenue Forecaster:** **Multivariate Linear Regression** achieved **$R^2 = 0.8861$** and **MAE = \$1.36/month**, outperforming both a 100-tree **Random Forest** ($R^2 = 0.8654$) and a regularized **Keras ANN** ($R^2 = 0.8743$)—a clear win for model parsimony on structured tabular data.
- **Best Churn Classifier:** Properly scaled **KNN + train-only SMOTE** achieved **0.972 AUC-ROC** and **92.0% churn recall** (catching 412 of 448 churners), outperforming linear **Logistic Regression** (0.896 AUC-ROC, 81.2% recall) by capturing strong non-linear churn boundaries.
- **Actionable Customer Personas:** **K-Means ($k = 4$)** partitioned subscribers into four balanced behavioral quadrants spanning a nearly **10x churn-rate gap**—from **7.7% churn** (*High-Spend Loyalists*) to **72.7% churn** (*Disengaged Low-Spenders*)—pinpointing **Dormant VIPs (42.9% churn, ~\$54/mo)** as the highest-ROI retention target.

---

## 1. Exploratory Data Analysis

The dataset comprises 5,000 subscribers across 12 features (`Age` and `Satisfaction_Score` have 10% missing values; `Churned` is 55.2% retained vs. 44.8% churned). All imputation, scaling, and resampling are performed strictly inside training pipelines to prevent data leakage.

![Feature Correlation Matrix](assets/correlation_heatmap.png)

---

## 2. Monthly Spend Forecasting (Regression)

We evaluated single-variable baselines (Linear & Degree-2 Polynomial), Multivariate Linear Regression, a mixed-feature Random Forest Regressor, and a Keras ANN (`Dense(128) → BatchNorm → Dropout(0.2) → Dense(64) → BatchNorm → Dense(1)` with `EarlyStopping`).

| Model | $R^2$ Score | MAE ($) | RMSE ($) |
| :--- | :---: | :---: | :---: |
| **Multivariate Linear Regression** | **0.8861** | **\$1.36** | **\$3.21** |
| Artificial Neural Network (Keras) | 0.8743 | \$1.71 | \$3.37 |
| Random Forest Regressor (Mixed) | 0.8654 | \$1.82 | \$3.49 |
| Single-Variable Linear (`Satisfaction_Score`) | 0.5345 | \$5.16 | \$6.49 |
| Single-Variable Polynomial (`Satisfaction_Score`, deg 2) | 0.5345 | \$5.16 | \$6.49 |
| Single-Variable Linear (`Support_Tickets_Raised`) | 0.0178 | \$7.60 | \$9.42 |

![Regression Model Comparison](assets/regression_comparison.png)

<details>
<summary>View ANN Training & Validation Convergence Curve</summary>

![ANN Convergence Curve](assets/ann_training_curve.png)

</details>

---

## 3. Churn Classification

Models were evaluated on a stratified 80/20 split using `StandardScaler` inside leakage-free pipelines. Because the target is only mildly imbalanced (55.2% / 44.8%), we benchmarked both **Baseline** and **Train-Only SMOTE** (`imblearn.pipeline.Pipeline`) to quantify the precision–recall tradeoff.

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 | AUC-ROC | Missed Churners (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN (Scaled, Baseline)** | **93.8%** | **96.4%** | 89.5% | **92.8%** | **0.9736** | 47 |
| **KNN (Scaled) + SMOTE** | 93.0% | 92.4% | **92.0%** | 92.2% | 0.9724 | **36** |
| Logistic Regression + SMOTE | 80.8% | 77.1% | 81.2% | 79.1% | 0.8958 | 84 |
| Logistic Regression (Baseline) | 80.5% | 78.7% | 77.5% | 78.1% | 0.8960 | 101 |

![ROC Curve & Confusion Matrices](assets/classification_roc_cm.png)

---

## 4. Customer Segmentation & Retention Personas

Comparing **K-Means ($k=4$)**, **Agglomerative Clustering (Ward & Complete, $k=4$)**, and **DBSCAN** on standardized `Monthly_Spend` and `Last_Activity`:
- **DBSCAN** collapsed 99.8% of users into a single cluster (`DB = 26.10`).
- **Agglomerative (Complete linkage)** isolated 5 extreme spend outliers into micro-clusters of sizes 2 and 3.
- **K-Means ($k=4$)** produced the strongest balanced segmentation (`Silhouette = 0.3661`, `DB = 0.8577`) with four clear behavioral quadrants:

| Segment Persona | Customers | Avg Monthly Spend | Avg Days Inactive | Observed Churn Rate | Recommended Action |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **High-Spend Loyalists** | 1,222 | \$54.88 | 93 days | **7.7%** | Protect experience; invite to referral & VIP tiers |
| **Dormant VIPs (High-Value Risk)** | 1,304 | \$53.62 | 273 days | **42.9%** | **Top retention ROI:** automated re-engagement & personalized content drops |
| **Active Budget Users** | 1,269 | \$39.14 | 88 days | **56.0%** | Targeted satisfaction surveys & value-bundle upgrades |
| **Disengaged Low-Spenders** | 1,205 | \$38.55 | 270 days | **72.7%** | Low-cost automated win-back campaigns |

![Customer Segments & Churn Rate](assets/customer_segments.png)

---

## Repository Structure

```text
streaming-customer-analytics/
├── README.md                                  # Executive summary, findings & visualizations
├── requirements.txt                           # Python dependencies
├── assets/                                    # Exported high-resolution figures
├── data/
│   ├── README.md                              # Dataset documentation & schema
│   └── streaming.csv                          # Streaming Service dataset (5,000 rows)
└── notebooks/
    └── streaming_customer_analytics.ipynb     # Full reproducible analysis notebook
```

## How to Reproduce

```bash
git clone https://github.com/kimlizette/streaming-customer-analytics.git
cd streaming-customer-analytics

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook notebooks/streaming_customer_analytics.ipynb
```
