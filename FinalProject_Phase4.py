
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)

warnings.filterwarnings('ignore')

OUTPUT_DIR = "."

print("=" * 80)
print("  BIG DATA FOR EDUCATION ANALYTICS — FINAL PROJECT")
print("  Phase 4: Evaluation & Comparison")
print("=" * 80)

# ============================================================================
# SECTION 1 : LOAD PHASE 3 RESULTS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 1: LOAD PHASE 3 RESULTS")
print("=" * 80)

pkl_path = os.path.join(OUTPUT_DIR, "phase3_results.pkl")
if not os.path.exists(pkl_path):
    print("[ERROR] phase3_results.pkl not found. Run FinalProject_Phase3.py first.")
    raise SystemExit(1)

with open(pkl_path, "rb") as f:
    RESULTS = pickle.load(f)

print(f"  Loaded phase3_results.pkl")
print(f"  Top-level keys: {list(RESULTS.keys())}")

metrics_path = os.path.join(OUTPUT_DIR, "phase3_model_metrics.csv")
metrics_df = pd.read_csv(metrics_path)
print(f"  Loaded phase3_model_metrics.csv  ({len(metrics_df)} rows)")

# Convenience aliases
ma = RESULTS["model_a"]   # keys: results, best, best_model, y_test, feature_imp, feature_names, X_test_sc
mb = RESULTS["model_b"]   # same structure + class_names

# results list: each entry is dict with name, cv_f1, accuracy, f1, precision, recall, auc, y_pred, y_prob
ma_results = ma["results"]   # list[dict]
mb_results = mb["results"]   # list[dict]
y_test_a   = ma["y_test"]    # np.ndarray, binary
y_test_b   = mb["y_test"]    # np.ndarray, 4-class

print(f"\n  Model A algorithms trained: {[r['name'] for r in ma_results]}")
print(f"  Model B algorithms trained: {[r['name'] for r in mb_results]}")
print(f"  Best Model A: {ma['best']['name']}  F1={ma['best']['f1']:.4f}  AUC={ma['best']['auc']:.4f}")
print(f"  Best Model B: {mb['best']['name']}  macro-F1={mb['best']['f1']:.4f}")

ALGO_COLORS = {
    "LogisticRegression": "#3498db",
    "RandomForest":       "#2ecc71",
    "XGBoost":            "#e74c3c",
}

# ============================================================================
# SECTION 2 : MODEL A — ROC CURVES + CONFUSION MATRIX
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 2: MODEL A — ROC CURVES + CONFUSION MATRIX")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# -- 2.1  ROC curves for all algorithms ---------------------------------------
print("\n[2.1] Generating ROC curves for Model A ...")
ax_roc = axes[0]

for r in ma_results:
    algo  = r["name"]
    y_prob = r["y_prob"]
    if y_prob is None:
        print(f"  [SKIP] {algo}: no y_prob available")
        continue
    # y_prob is 2-D array; column 1 = probability of positive class (Withdrawn)
    fpr, tpr, _ = roc_curve(y_test_a, y_prob[:, 1])
    roc_auc = auc(fpr, tpr)
    color = ALGO_COLORS.get(algo, "grey")
    ax_roc.plot(fpr, tpr, color=color, lw=2,
                label=f"{algo}  AUC={roc_auc:.4f}  F1={r['f1']:.4f}")
    print(f"    {algo:<22} AUC={roc_auc:.4f}")

ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
ax_roc.set_xlim([0, 1])
ax_roc.set_ylim([0, 1.02])
ax_roc.set_xlabel("False Positive Rate", fontsize=11)
ax_roc.set_ylabel("True Positive Rate", fontsize=11)
ax_roc.set_title("Model A — ROC Curves (Binary Dropout)", fontsize=12, fontweight="bold")
ax_roc.legend(loc="lower right", fontsize=9)
ax_roc.grid(alpha=0.3)

# -- 2.2  Confusion matrix for best Model A -----------------------------------
print(f"[2.2] Confusion matrix — best Model A ({ma['best']['name']}) ...")
y_pred_best_a = ma["best"]["y_pred"]
cm_a = confusion_matrix(y_test_a, y_pred_best_a)
disp_a = ConfusionMatrixDisplay(cm_a, display_labels=["Not Withdrawn", "Withdrawn"])
disp_a.plot(ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title(
    f"Model A — Confusion Matrix\n({ma['best']['name']}, Best test-F1={ma['best']['f1']:.4f})",
    fontsize=12, fontweight="bold"
)

plt.tight_layout()
out_a = os.path.join(OUTPUT_DIR, "phase4_chart_01_modelA_roc_cm.png")
plt.savefig(out_a, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_a}")

# ============================================================================
# SECTION 3 : MODEL B — CONFUSION MATRIX + PER-CLASS F1
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 3: MODEL B — CONFUSION MATRIX + PER-CLASS F1")
print("=" * 80)

CLASS_LABELS_B = mb.get("class_names", ["Pass", "Fail", "Withdrawn", "Distinction"])
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# -- 3.1  Confusion matrix ----------------------------------------------------
print(f"[3.1] Confusion matrix — best Model B ({mb['best']['name']}) ...")
y_pred_best_b = mb["best"]["y_pred"]
cm_b = confusion_matrix(y_test_b, y_pred_best_b)
disp_b = ConfusionMatrixDisplay(cm_b, display_labels=CLASS_LABELS_B)
disp_b.plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title(
    f"Model B — Confusion Matrix\n({mb['best']['name']}, Best macro-F1={mb['best']['f1']:.4f})",
    fontsize=12, fontweight="bold"
)
axes[0].tick_params(axis='x', rotation=20)

# -- 3.2  Per-class F1 bar chart ----------------------------------------------
print("[3.2] Per-class F1 bar chart ...")
report = classification_report(y_test_b, y_pred_best_b,
                                target_names=CLASS_LABELS_B, output_dict=True)
class_f1  = [report[cls]["f1-score"]  for cls in CLASS_LABELS_B]
class_prec= [report[cls]["precision"] for cls in CLASS_LABELS_B]
class_rec = [report[cls]["recall"]    for cls in CLASS_LABELS_B]

x = np.arange(len(CLASS_LABELS_B))
w = 0.25
bars1 = axes[1].bar(x - w,  class_f1,   w, label="F1",        color="#3498db", edgecolor="white")
bars2 = axes[1].bar(x,      class_prec, w, label="Precision",  color="#2ecc71", edgecolor="white")
bars3 = axes[1].bar(x + w,  class_rec,  w, label="Recall",     color="#e74c3c", edgecolor="white")

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.01,
                     f"{bar.get_height():.2f}",
                     ha="center", va="bottom", fontsize=7)

axes[1].set_xticks(x)
axes[1].set_xticklabels(CLASS_LABELS_B, fontsize=10)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("Score", fontsize=11)
axes[1].set_title(f"Model B — Per-Class Metrics ({mb['best']['name']})",
                   fontsize=12, fontweight="bold")
axes[1].legend(fontsize=9)
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
out_b = os.path.join(OUTPUT_DIR, "phase4_chart_02_modelB_cm_f1.png")
plt.savefig(out_b, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_b}")

# ============================================================================
# SECTION 4 : ALGORITHM COMPARISON CHARTS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4: ALGORITHM COMPARISON")
print("=" * 80)

print("[4.1] Algorithm comparison bar charts (F1, AUC, Precision, Recall) ...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

METRICS_PLOT = [
    ("f1",        "F1 Score (test set)"),
    ("auc",       "AUC-ROC"),
    ("precision", "Precision"),
    ("recall",    "Recall"),
]

algos = metrics_df["algorithm"].unique().tolist()
x = np.arange(len(algos))

for idx, (metric, title) in enumerate(METRICS_PLOT):
    ax = axes[idx // 2][idx % 2]
    sub_a = metrics_df[metrics_df["model"] == "MODEL_A"].set_index("algorithm").reindex(algos)
    sub_b = metrics_df[metrics_df["model"] == "MODEL_B"].set_index("algorithm").reindex(algos)

    bars_a = ax.bar(x - 0.2, sub_a[metric].fillna(0), 0.35,
                    label="Model A (Binary)",
                    color=[ALGO_COLORS.get(a, "grey") for a in algos],
                    edgecolor="white")
    bars_b = ax.bar(x + 0.2, sub_b[metric].fillna(0), 0.35,
                    label="Model B (4-class)",
                    color=[ALGO_COLORS.get(a, "grey") for a in algos],
                    edgecolor="white", alpha=0.5)

    for bar in list(bars_a) + list(bars_b):
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(title, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Algorithm Comparison — Model A vs Model B",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
out_comp = os.path.join(OUTPUT_DIR, "phase4_chart_03_algorithm_comparison.png")
plt.savefig(out_comp, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_comp}")

# -- 4.2  CV-F1 comparison ----------------------------------------------------
print("[4.2] Cross-validation F1 comparison ...")
fig, ax = plt.subplots(figsize=(10, 5))

for i, (model_id, label) in enumerate([("MODEL_A", "Model A (Binary)"),
                                         ("MODEL_B", "Model B (4-class)")]):
    sub = metrics_df[metrics_df["model"] == model_id].set_index("algorithm").reindex(algos)
    offset = (i - 0.5) * 0.35
    colors = [ALGO_COLORS.get(a, "grey") for a in algos]
    bars = ax.bar(x + offset, sub["cv_f1"].fillna(0), 0.35,
                  label=label, color=colors,
                  edgecolor="white", alpha=1.0 if i == 0 else 0.6)
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(algos, fontsize=10)
ax.set_ylim(0, 1.0)
ax.set_ylabel("5-Fold CV F1 Score", fontsize=11)
ax.set_title("5-Fold Cross-Validation F1 — All Algorithms",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
out_cv = os.path.join(OUTPUT_DIR, "phase4_chart_04_cv_comparison.png")
plt.savefig(out_cv, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_cv}")

# ============================================================================
# SECTION 5 : FEATURE IMPORTANCE
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 5: FEATURE IMPORTANCE")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# -- 5.1  Model A: best model is Logistic Regression → use abs(coef_) ----------
print(f"[5.1] Feature importance — Model A (best: {ma['best']['name']}) ...")
best_model_a = ma["best_model"]
feat_names_a = ma["feature_names"]
top_n = 15

if hasattr(best_model_a, "feature_importances_"):
    imp_a = best_model_a.feature_importances_
    imp_series_a = pd.Series(imp_a, index=feat_names_a)
    imp_label_a = "Feature Importance (Gini)"
elif hasattr(best_model_a, "coef_"):
    coef = best_model_a.coef_[0] if best_model_a.coef_.ndim > 1 else best_model_a.coef_
    imp_a = np.abs(coef)
    imp_series_a = pd.Series(imp_a, index=feat_names_a)
    imp_label_a = "|Coefficient| (Logistic Regression)"
else:
    imp_series_a = None
    imp_label_a = ""

if imp_series_a is not None:
    top_a = imp_series_a.nlargest(top_n).sort_values()
    axes[0].barh(top_a.index, top_a.values, color="#3498db", edgecolor="white")
    axes[0].set_xlabel(imp_label_a, fontsize=10)
    axes[0].set_title(f"Model A — {ma['best']['name']}\nTop {top_n} Features",
                       fontsize=12, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    print(f"  Top 5 features (Model A):")
    for feat, val in imp_series_a.nlargest(5).items():
        print(f"    {feat:<40} {val:.4f}")
else:
    axes[0].text(0.5, 0.5, "Feature importance\nnot available", ha="center",
                 va="center", transform=axes[0].transAxes, fontsize=12)

# -- 5.2  Model B: best model is XGBoost → use feature_importances_ -----------
print(f"[5.2] Feature importance — Model B (best: {mb['best']['name']}) ...")
best_model_b = mb["best_model"]
feat_names_b = mb["feature_names"]

if hasattr(best_model_b, "feature_importances_"):
    imp_series_b = pd.Series(best_model_b.feature_importances_, index=feat_names_b)
    imp_label_b = "Feature Importance (Gain)"
elif hasattr(best_model_b, "coef_"):
    coef = np.abs(best_model_b.coef_).mean(axis=0)
    imp_series_b = pd.Series(coef, index=feat_names_b)
    imp_label_b = "Mean |Coefficient|"
else:
    imp_series_b = None

if imp_series_b is not None:
    top_b = imp_series_b.nlargest(top_n).sort_values()
    axes[1].barh(top_b.index, top_b.values, color="#e74c3c", edgecolor="white")
    axes[1].set_xlabel(imp_label_b, fontsize=10)
    axes[1].set_title(f"Model B — {mb['best']['name']}\nTop {top_n} Features",
                       fontsize=12, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    print(f"  Top 5 features (Model B):")
    for feat, val in imp_series_b.nlargest(5).items():
        print(f"    {feat:<40} {val:.4f}")
else:
    axes[1].text(0.5, 0.5, "Feature importance\nnot available", ha="center",
                 va="center", transform=axes[1].transAxes, fontsize=12)

plt.suptitle("Feature Importance — Best Models (Model A & B)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
out_fi = os.path.join(OUTPUT_DIR, "phase4_chart_05_feature_importance.png")
plt.savefig(out_fi, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_fi}")

# -- 5.3  Phase 2 feature contribution (from Model B XGBoost) -----------------
print("\n[5.3] Phase 2 feature contribution analysis ...")
PHASE2_FEATURES = [
    "early_clicks", "late_clicks", "engagement_slope", "engagement_dropout_flag",
    "score_tma", "score_cma", "score_exam", "score_trajectory", "has_exam"
]
if imp_series_b is not None:
    p2_imp  = imp_series_b[[f for f in PHASE2_FEATURES if f in imp_series_b.index]].sum()
    total   = imp_series_b.sum()
    share   = 100 * p2_imp / total if total > 0 else 0
    print(f"  Phase 2 features combined importance (Model B {mb['best']['name']}): "
          f"{p2_imp:.4f} / {total:.4f} = {share:.1f}% of total")

# ============================================================================
# SECTION 6 : LIMITATIONS & DISCUSSION
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 6: LIMITATIONS & DISCUSSION")
print("=" * 80)

print("""
  [6.1] Model Performance Discussion
  ------------------------------------
  Model A (Binary Dropout):
    Best by test-F1  : Logistic Regression  (F1=0.758, AUC=0.898)
    Best by AUC      : XGBoost              (AUC=0.915, CV-F1=0.883)

    Insight: XGBoost dominates on cross-validation (CV-F1=0.883) and AUC,
    indicating stronger generalisation. Logistic Regression edges test-set F1
    slightly (0.758 vs 0.750) due to higher recall (0.834 vs 0.782).
    For an early-warning system, AUC is more appropriate (threshold-independent)
    making XGBoost the recommended production model for Model A.

  Model B (4-Class Performance):
    Best algorithm   : XGBoost (macro-F1=0.668, AUC=0.910)
    Hardest classes  : Fail (F1=0.54), Distinction (F1=0.61)

    Pass and Withdrawn are predicted with highest confidence (F1=0.80, 0.72).
    Fail and Distinction share overlapping feature distributions — Fail students
    sometimes show moderate engagement (attempting to pass), while some
    Distinction students have lower click counts but very high scores.

  [6.2] Identified Limitations
  ------------------------------------
  1. Temporal leakage: last_access_day and avg_submission_day span the full
     semester. A real early-warning system at week 4-6 would not have these
     values. Time-windowed snapshots are needed for production use.

  2. SMOTE on tabular data: synthetic minority samples are generated via linear
     interpolation. For highly discrete or skewed features, these may not
     represent realistic student profiles, inflating minority-class recall.

  3. Single dataset scope: OULAD covers 2013-2014 UK Open University data.
     Generalisability to other institutions, cultures, or post-COVID cohorts
     has not been validated.

  4. K-Means sensitivity: K-Means assumes spherical clusters and equal variance.
     The PCA scatter shows elongated cluster shapes, suggesting DBSCAN or
     Gaussian Mixture Models may yield more natural groupings.

  5. Model A selection ambiguity: Logistic Regression is "best" by test-F1
     but XGBoost is superior on every other metric (CV-F1, AUC, Precision).
     The test-set result is a single split — cross-validation is more reliable.

  [6.3] Improvements for Future Work
  ------------------------------------
  * Time-windowed features: week-4, week-8, week-12 snapshots for earlier alerts
  * Ensemble stacking: LR meta-learner on top of RF + XGBoost probabilities
  * SHAP values: per-student, per-feature explanations for educator trust
  * Module-specific models: different engagement patterns per subject area
  * External data: library usage, support contacts, financial aid records
  * Fairness auditing: equalised odds constraints to prevent IMD/disability bias
""")

# ============================================================================
# SECTION 7 : EXPORT SUMMARY
# ============================================================================
print("=" * 80)
print("SECTION 7: EXPORT SUMMARY")
print("=" * 80)

print("\n  Final metrics comparison table:")
summary = metrics_df[["model", "algorithm", "cv_f1", "f1", "auc"]].copy()
summary.columns = ["Model", "Algorithm", "CV-F1", "Test-F1", "AUC-ROC"]
print(summary.round(4).to_string(index=False))

best_a_row = metrics_df[metrics_df["model"] == "MODEL_A"].sort_values("auc", ascending=False).iloc[0]
best_b_row = metrics_df[metrics_df["model"] == "MODEL_B"].sort_values("f1", ascending=False).iloc[0]

print(f"""
  Recommended models for deployment:
    Model A (Binary dropout, by AUC)      : {best_a_row['algorithm']:<22} AUC={best_a_row['auc']:.4f}
    Model B (4-class performance, by F1)  : {best_b_row['algorithm']:<22} F1={best_b_row['f1']:.4f}
    Model C (Clustering, by silhouette)   : K=3  (Silhouette=0.3863)
      Clusters: Steady Learner (23% dropout) | High-Risk Disengaged (78%) | High Achiever (9%)
""")

charts = [
    ("phase4_chart_01_modelA_roc_cm.png",       "Model A ROC curves (3 algos) + confusion matrix"),
    ("phase4_chart_02_modelB_cm_f1.png",         "Model B confusion matrix + per-class F1/Prec/Rec"),
    ("phase4_chart_03_algorithm_comparison.png", "Algorithm comparison (F1, AUC, Precision, Recall)"),
    ("phase4_chart_04_cv_comparison.png",        "5-fold CV F1 comparison"),
    ("phase4_chart_05_feature_importance.png",   "Feature importance: LR coefficients (A), XGB (B)"),
]

print("  Phase 4 outputs:")
for fname, desc in charts:
    status = "OK" if os.path.exists(os.path.join(OUTPUT_DIR, fname)) else "MISSING"
    print(f"    [{status}] {fname:<50} <- {desc}")

print(f"""
{"=" * 80}
PHASE 4 SUMMARY
{"=" * 80}

  -- Charts Generated --------------------------------------------------------
  Chart 1 : Model A ROC curves (LR + RF + XGBoost overlaid) + confusion matrix
  Chart 2 : Model B confusion matrix + per-class F1/Precision/Recall bars
  Chart 3 : Algorithm comparison — F1, AUC, Precision, Recall side-by-side
  Chart 4 : 5-fold CV F1 for all 6 model-algorithm combinations
  Chart 5 : Feature importance — LR |coefficients| (A), XGBoost gain (B)

  -- Key Findings ------------------------------------------------------------
  Binary dropout (A) : XGBoost best overall (AUC=0.915, CV-F1=0.883)
  4-class (B)        : XGBoost best (macro-F1=0.668, AUC=0.910)
  Hardest class      : Fail (F1=0.54) — overlaps with Pass in feature space
  Top predictor      : avg_score dominates both models

  -- Next Steps --------------------------------------------------------------
  Phase 5 : Interactive Streamlit dashboard -> FinalProject_Phase5.py
{"=" * 80}
""")
print("  Phase 4 complete. Run FinalProject_Phase5.py to continue.")
print("=" * 80)
