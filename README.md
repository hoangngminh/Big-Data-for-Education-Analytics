# BDA Final Project — Student Dropout Risk Prediction

**Dataset:** Open University Learning Analytics Dataset (OULAD) — 32,593 students, 22 course presentations
**Link:** https://www.kaggle.com/datasets/thedevastator/open-university-learning-analytics-dataset 

## Quick Start
```
pip install -r requirements.txt

# Run phases in order
python FinalProject_Phase1.py   # Data pipeline → integrated_data.csv
python FinalProject_Phase2.py   # Feature engineering → integrated_data_v2.csv
python FinalProject_Phase3.py   # Model training → phase3_results.pkl + integrated_data_v3.csv
python FinalProject_Phase4.py   # Evaluation & comparison → charts
python -m streamlit run FinalProject_Phase5.py   # Interactive dashboard
python FinalProject_Phase6.py   # Ethics & bias analysis
```

**Dependencies:** `pyspark`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `streamlit`

## Pipeline Overview

### Phase 1 — Data Ingestion & Feature Engineering (`FinalProject_Phase1.py`)
Loads all 7 OULAD CSVs via PySpark (auto-falls back to pandas if Spark unavailable). Cleans, joins, and engineers 50+ features including `is_dropout` (binary) and `result_label` (4-class: Pass/Fail/Withdrawn/Distinction).

**Inputs:** `studentInfo.csv`, `studentAssessment.csv`, `studentVle.csv`, `assessments.csv`, `vle.csv`, `courses.csv`, `studentRegistration.csv`  
**Outputs:** `integrated_data.csv`, six PNG charts (`phase1_chart_01` – `phase1_chart_06`: feature completeness, target distribution, features vs dropout, correlation heatmap, features by outcome, demographic breakdown)

### Phase 2 — Advanced Feature Engineering (`FinalProject_Phase2.py`)
Adds temporal engagement features (early vs late semester click slope), score trajectory (TMA → CMA → Exam), and one-hot encoding cleanup.

**Inputs:** `integrated_data.csv`, `studentVle.csv`, `studentAssessment.csv`, `assessments.csv`  
**Outputs:** `integrated_data_v2.csv`, summary chart

### Phase 3 — Model Training (`FinalProject_Phase3.py`)
Trains three models with SMOTE oversampling and 5-fold stratified cross-validation (GridSearchCV):
- **Model A** — Binary dropout classifier (Logistic Regression → Random Forest → XGBoost)
- **Model B** — 4-class performance classifier (Pass/Fail/Withdrawn/Distinction)
- **Model C** — K-Means learning path clustering (K=3)

**Input:** `integrated_data_v2.csv`  
**Outputs:** `phase3_results.pkl`, `phase3_cluster_profiles.csv`, `phase3_model_metrics.csv`, `phase3_scaler.pkl`, `integrated_data_v3.csv`, `phase3_chart_cluster_selection.png`, `phase3_chart_cluster_pca.png`

### Phase 4 — Evaluation & Comparison (`FinalProject_Phase4.py`)
Generates ROC curves, confusion matrices, per-class F1 analysis, feature importance plots, and algorithm comparison bar charts.

**Inputs:** `phase3_results.pkl`, `phase3_model_metrics.csv`  
**Outputs:** evaluation charts (PNG)

### Phase 5 — Interactive Dashboard (`FinalProject_Phase5.py`)
Six-page Streamlit dashboard: Project Overview, Model A, Model B, Algorithm Comparison, Learning Path Clusters, and a live Student Risk Predictor.

**Inputs:** `phase3_results.pkl`, `phase3_model_metrics.csv`, `phase3_cluster_profiles.csv`, `integrated_data_v3.csv`, `phase3_scaler.pkl`

### Phase 6 — Ethics, Bias & GDPR Compliance (`FinalProject_Phase6.py`)
Demographic bias analysis (FPR/FNR/F1 by subgroup), disparate impact using the EEOC 80% rule, GDPR Articles 5 & 22 compliance discussion, and bias mitigation strategies.

**Inputs:** `integrated_data_v3.csv`, `phase3_results.pkl`, `phase3_scaler.pkl`  
**Outputs:** `phase6_chart_01_dropout_by_demographics.png`, `phase6_chart_02_fairness_by_subgroup.png`, `phase6_bias_summary.csv`

## Key Results

| Model | Algorithm | AUC-ROC | CV-F1 |
|-------|-----------|---------|-------|
| A (Binary dropout) | XGBoost | 0.9151 | 0.8826 |
| B (4-class) | XGBoost | 0.9096 | 0.6705 |
| C (K-Means, K=3) | — | silhouette: 0.3863 | — |

**Class distribution:** Pass 12,361 · Fail 7,052 · Withdrawn 10,156 · Distinction 3,024 (~31% dropout rate)

## Notes

- `studentVle.csv` is 453 MB (10.6M rows) — Spark mode gives significant speedup over pandas
- All OULAD files must be placed in the project root or `DATA_DIR` updated in each script
- Run phases strictly in order — each phase depends on the previous phase's output CSV
