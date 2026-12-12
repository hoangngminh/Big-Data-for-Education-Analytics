
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, cross_val_score)
from sklearn.preprocessing   import StandardScaler
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (accuracy_score, f1_score, precision_score,
                                     recall_score, roc_auc_score,
                                     classification_report, confusion_matrix)
from sklearn.cluster         import KMeans
from sklearn.decomposition   import PCA
from sklearn.metrics         import silhouette_score

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] xgboost not installed — XGBoost steps will be skipped.")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("[WARN] imbalanced-learn not installed — SMOTE will be skipped.")

warnings.filterwarnings('ignore')

DATA_DIR   = "."
OUTPUT_DIR = "."
RANDOM_STATE = 42

print("=" * 80)
print("  BIG DATA FOR EDUCATION ANALYTICS — FINAL PROJECT")
print("  Phase 3: Model Training")
print("=" * 80)

# ============================================================================
# SECTION 1 : LOAD & PREPROCESS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 1: LOAD & PREPROCESS")
print("=" * 80)

# -- 1.1  Load dataset --------------------------------------------------------
print("\n[1.1] Loading integrated_data_v2.csv ...")
v2_path = os.path.join(DATA_DIR, "integrated_data_v2.csv")
if not os.path.exists(v2_path):
    # Fall back to Phase 1 output if Phase 2 was not run
    v2_path = os.path.join(DATA_DIR, "integrated_data.csv")
    print("  [WARN] integrated_data_v2.csv not found — using integrated_data.csv")

try:
    df = pd.read_csv(v2_path)
except Exception:
    df = pd.read_csv(v2_path, engine="python", encoding="utf-8", on_bad_lines="skip")
# Convert bool columns to int (sklearn requires numeric arrays)
bool_cols = df.select_dtypes(include="bool").columns.tolist()
if bool_cols:
    df[bool_cols] = df[bool_cols].astype(int)
print(f"  Loaded : {len(df):,} rows x {len(df.columns)} columns")

# -- 1.2  Feature selection ---------------------------------------------------
print("\n[1.2] Selecting ML features ...")

# Columns to exclude: identifiers, raw text, targets, leakage columns
EXCLUDE = [
    "id_student", "code_module", "code_presentation",
    "final_result",                          # target leakage
    "imd_band", "age_band", "highest_education",  # raw text (already encoded)
    "is_dropout", "is_pass", "result_label", # targets — added back per model
    "date_unregistration",                   # future info / leakage
]
EXCLUDE = [c for c in EXCLUDE if c in df.columns]

ALL_FEATURES = [c for c in df.columns if c not in EXCLUDE]
print(f"  Total ML features available: {len(ALL_FEATURES)}")
print(f"  Excluded (identifiers/targets/leakage): {len(EXCLUDE)}")

# Ensure all feature columns are numeric; drop any remaining object columns
df_ml = df[ALL_FEATURES + ["is_dropout", "result_label"]].copy()
obj_cols = df_ml[ALL_FEATURES].select_dtypes(include="object").columns.tolist()
if obj_cols:
    print(f"  Dropping remaining object columns: {obj_cols}")
    ALL_FEATURES = [c for c in ALL_FEATURES if c not in obj_cols]

# Fill any residual NaN with 0
df_ml[ALL_FEATURES] = df_ml[ALL_FEATURES].fillna(0)

X = df_ml[ALL_FEATURES]
print(f"  Final feature matrix: {X.shape[0]:,} rows x {X.shape[1]} columns")

# -- 1.3  Shared train/test split ---------------------------------------------
print("\n[1.3] Train/test split (80/20, stratified by result_label) ...")
y_binary = df_ml["is_dropout"]
y_multi  = df_ml["result_label"]

X_train, X_test, y_train_b, y_test_b, y_train_m, y_test_m = train_test_split(
    X, y_binary, y_multi,
    test_size=0.2, random_state=RANDOM_STATE, stratify=y_binary
)
print(f"  Train : {len(X_train):,} rows  |  Test : {len(X_test):,} rows")
print(f"  Dropout rate — Train: {y_train_b.mean():.3f}  Test: {y_test_b.mean():.3f}")

# -- 1.4  Scaling -------------------------------------------------------------
print("\n[1.4] Scaling features (StandardScaler fit on training set only) ...")
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# -- 1.5  SMOTE for class imbalance -------------------------------------------
print("\n[1.5] Applying SMOTE to training set ...")
if SMOTE_AVAILABLE:
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_b_sm, y_train_b_sm = smote.fit_resample(X_train_sc, y_train_b)
    X_train_m_sm, y_train_m_sm = smote.fit_resample(X_train_sc, y_train_m)
    print(f"  Binary  — before: {dict(y_train_b.value_counts().sort_index())}")
    print(f"            after : {dict(pd.Series(y_train_b_sm).value_counts().sort_index())}")
    print(f"  4-class — before: {dict(y_train_m.value_counts().sort_index())}")
    print(f"            after : {dict(pd.Series(y_train_m_sm).value_counts().sort_index())}")
else:
    X_train_b_sm, y_train_b_sm = X_train_sc, y_train_b
    X_train_m_sm, y_train_m_sm = X_train_sc, y_train_m
    print("  [SKIP] SMOTE unavailable — using original class distribution.")

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Helper: evaluate a fitted classifier
def evaluate_model(name, model, X_tr, y_tr, X_te, y_te, multi_class=False):
    cv_f1 = cross_val_score(model, X_tr, y_tr,
                            cv=CV,
                            scoring="f1_macro" if multi_class else "f1",
                            n_jobs=-1).mean()
    y_pred = model.predict(X_te)
    acc  = accuracy_score(y_te, y_pred)
    f1   = f1_score(y_te, y_pred, average="macro" if multi_class else "binary")
    prec = precision_score(y_te, y_pred, average="macro" if multi_class else "binary",
                           zero_division=0)
    rec  = recall_score(y_te, y_pred, average="macro" if multi_class else "binary")

    auc = None
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)
        if not multi_class:
            auc = roc_auc_score(y_te, y_prob[:, 1])
        else:
            try:
                auc = roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro")
            except Exception:
                auc = None

    print(f"    {name:<22}  CV-F1={cv_f1:.4f}  Acc={acc:.4f}  "
          f"F1={f1:.4f}  Prec={prec:.4f}  Rec={rec:.4f}"
          + (f"  AUC={auc:.4f}" if auc else ""))

    return {"name": name, "cv_f1": cv_f1, "accuracy": acc, "f1": f1,
            "precision": prec, "recall": rec, "auc": auc,
            "y_pred": y_pred, "y_prob": y_prob}

# Storage for all results — used by Phase 4 & 5
RESULTS = {}

# ============================================================================
# SECTION 2 : MODEL A — BINARY DROPOUT CLASSIFIER
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 2: MODEL A — BINARY DROPOUT CLASSIFIER")
print("  Target: is_dropout  (1 = Withdrawn, 0 = Not Withdrawn)")
print("=" * 80)

model_a_results = []

# -- 2.1  Logistic Regression (baseline) --------------------------------------
print("\n[2.1] Logistic Regression (baseline) ...")
lr_a = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr_a.fit(X_train_b_sm, y_train_b_sm)
res = evaluate_model("LogisticRegression", lr_a,
                     X_train_b_sm, y_train_b_sm, X_test_sc, y_test_b)
model_a_results.append(res)

# -- 2.2  Random Forest + GridSearchCV ----------------------------------------
print("\n[2.2] Random Forest + GridSearchCV ...")
rf_params = {
    "n_estimators" : [100, 200],
    "max_depth"    : [None, 10, 20],
    "min_samples_split": [2, 5],
}
rf_grid_a = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    rf_params, cv=CV, scoring="f1", n_jobs=-1, verbose=0
)
rf_grid_a.fit(X_train_b_sm, y_train_b_sm)
rf_a = rf_grid_a.best_estimator_
print(f"  Best params: {rf_grid_a.best_params_}")
res = evaluate_model("RandomForest", rf_a,
                     X_train_b_sm, y_train_b_sm, X_test_sc, y_test_b)
model_a_results.append(res)

# -- 2.3  XGBoost + GridSearchCV ----------------------------------------------
if XGBOOST_AVAILABLE:
    print("\n[2.3] XGBoost + GridSearchCV ...")
    xgb_params = {
        "n_estimators" : [100, 200],
        "max_depth"    : [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample"    : [0.8, 1.0],
    }
    xgb_grid_a = GridSearchCV(
        XGBClassifier(eval_metric="logloss",
                      random_state=RANDOM_STATE),
        xgb_params, cv=CV, scoring="f1", n_jobs=-1, verbose=0
    )
    xgb_grid_a.fit(X_train_b_sm, y_train_b_sm)
    xgb_a = xgb_grid_a.best_estimator_
    print(f"  Best params: {xgb_grid_a.best_params_}")
    res = evaluate_model("XGBoost", xgb_a,
                         X_train_b_sm, y_train_b_sm, X_test_sc, y_test_b)
    model_a_results.append(res)

# -- 2.4  Best Model A summary ------------------------------------------------
best_a = max(model_a_results, key=lambda r: r["f1"])
print(f"\n  Best Model A: {best_a['name']}  (F1={best_a['f1']:.4f}, AUC={best_a['auc']:.4f})")
print("\n  Classification report (best model):")
print(classification_report(y_test_b, best_a["y_pred"],
                             target_names=["Not Withdrawn", "Withdrawn"]))

# Feature importance (best model A)
best_a_model = rf_a if best_a["name"] == "RandomForest" else \
               (xgb_a if XGBOOST_AVAILABLE and best_a["name"] == "XGBoost" else lr_a)

if hasattr(best_a_model, "feature_importances_"):
    imp_a = pd.Series(best_a_model.feature_importances_, index=ALL_FEATURES)
    top10_a = imp_a.nlargest(10)
    print("\n  Top 10 features (Model A):")
    for feat, val in top10_a.items():
        print(f"    {feat:<40} {val:.4f}")
else:
    imp_a = None
    top10_a = None

RESULTS["model_a"] = {
    "results"      : model_a_results,
    "best"         : best_a,
    "best_model"   : best_a_model,
    "y_test"       : y_test_b.values,
    "feature_imp"  : imp_a,
    "feature_names": ALL_FEATURES,
    "X_test_sc"    : X_test_sc,
}

# ============================================================================
# SECTION 3 : MODEL B — 4-CLASS PERFORMANCE CLASSIFIER
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 3: MODEL B — 4-CLASS PERFORMANCE CLASSIFIER")
print("  Target: result_label  (0=Pass, 1=Fail, 2=Withdrawn, 3=Distinction)")
print("=" * 80)

model_b_results = []
CLASS_NAMES = ["Pass", "Fail", "Withdrawn", "Distinction"]

# -- 3.1  Logistic Regression (baseline) --------------------------------------
print("\n[3.1] Logistic Regression (baseline) ...")
lr_b = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr_b.fit(X_train_m_sm, y_train_m_sm)
res = evaluate_model("LogisticRegression", lr_b,
                     X_train_m_sm, y_train_m_sm, X_test_sc, y_test_m,
                     multi_class=True)
model_b_results.append(res)

# -- 3.2  Random Forest + GridSearchCV ----------------------------------------
print("\n[3.2] Random Forest + GridSearchCV ...")
rf_grid_b = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    rf_params, cv=CV, scoring="f1_macro", n_jobs=-1, verbose=0
)
rf_grid_b.fit(X_train_m_sm, y_train_m_sm)
rf_b = rf_grid_b.best_estimator_
print(f"  Best params: {rf_grid_b.best_params_}")
res = evaluate_model("RandomForest", rf_b,
                     X_train_m_sm, y_train_m_sm, X_test_sc, y_test_m,
                     multi_class=True)
model_b_results.append(res)

# -- 3.3  XGBoost + GridSearchCV ----------------------------------------------
if XGBOOST_AVAILABLE:
    print("\n[3.3] XGBoost + GridSearchCV ...")
    xgb_grid_b = GridSearchCV(
        XGBClassifier(eval_metric="mlogloss",
                      random_state=RANDOM_STATE),
        xgb_params, cv=CV, scoring="f1_macro", n_jobs=-1, verbose=0
    )
    xgb_grid_b.fit(X_train_m_sm, y_train_m_sm)
    xgb_b = xgb_grid_b.best_estimator_
    print(f"  Best params: {xgb_grid_b.best_params_}")
    res = evaluate_model("XGBoost", xgb_b,
                         X_train_m_sm, y_train_m_sm, X_test_sc, y_test_m,
                         multi_class=True)
    model_b_results.append(res)

# -- 3.4  Best Model B summary ------------------------------------------------
best_b = max(model_b_results, key=lambda r: r["f1"])
print(f"\n  Best Model B: {best_b['name']}  (macro-F1={best_b['f1']:.4f})")
print("\n  Classification report (best model):")
print(classification_report(y_test_m, best_b["y_pred"], target_names=CLASS_NAMES))

best_b_model = rf_b if best_b["name"] == "RandomForest" else \
               (xgb_b if XGBOOST_AVAILABLE and best_b["name"] == "XGBoost" else lr_b)

if hasattr(best_b_model, "feature_importances_"):
    imp_b = pd.Series(best_b_model.feature_importances_, index=ALL_FEATURES)
    top10_b = imp_b.nlargest(10)
    print("\n  Top 10 features (Model B):")
    for feat, val in top10_b.items():
        print(f"    {feat:<40} {val:.4f}")
else:
    imp_b = None

RESULTS["model_b"] = {
    "results"      : model_b_results,
    "best"         : best_b,
    "best_model"   : best_b_model,
    "y_test"       : y_test_m.values,
    "feature_imp"  : imp_b,
    "feature_names": ALL_FEATURES,
    "X_test_sc"    : X_test_sc,
    "class_names"  : CLASS_NAMES,
}

# ============================================================================
# SECTION 4 : MODEL C — LEARNING PATH CLUSTERING (K-MEANS)
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4: MODEL C — LEARNING PATH CLUSTERING (K-MEANS)")
print("  Unsupervised: group students into learning profiles for recommendations")
print("=" * 80)

# -- 4.1  Select engagement-focused features for clustering -------------------
print("\n[4.1] Selecting clustering features ...")
CLUSTER_FEATURES = [
    "total_clicks", "days_active", "engagement_rate",
    "avg_score", "assessment_completion_rate",
    "socioeconomic_risk", "early_clicks", "late_clicks",
    "engagement_slope", "score_consistency",
]
if "resource_diversity" in df.columns:
    CLUSTER_FEATURES.append("resource_diversity")

CLUSTER_FEATURES = [c for c in CLUSTER_FEATURES if c in df.columns]
print(f"  Clustering features ({len(CLUSTER_FEATURES)}): {CLUSTER_FEATURES}")

X_cluster = df[CLUSTER_FEATURES].fillna(0)
scaler_c  = StandardScaler()
X_cluster_sc = scaler_c.fit_transform(X_cluster)

# -- 4.2  Elbow method + Silhouette to choose optimal K ----------------------
print("\n[4.2] Finding optimal K (elbow + silhouette, K=2..8) ...")
inertias    = []
sil_scores  = []
K_RANGE     = range(2, 9)

for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_cluster_sc)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_cluster_sc, labels))
    print(f"    K={k}  inertia={km.inertia_:>12,.1f}  silhouette={sil_scores[-1]:.4f}")

optimal_k = list(K_RANGE)[np.argmax(sil_scores)]
print(f"\n  Optimal K = {optimal_k}  (highest silhouette score = {max(sil_scores):.4f})")

# Elbow + Silhouette chart
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(K_RANGE), inertias, "bo-", linewidth=2, markersize=6)
axes[0].set_xlabel("Number of Clusters (K)", fontsize=11)
axes[0].set_ylabel("Inertia (Within-cluster SSE)", fontsize=11)
axes[0].set_title("Elbow Method", fontsize=12, fontweight="bold")
axes[0].grid(alpha=0.3)

axes[1].plot(list(K_RANGE), sil_scores, "rs-", linewidth=2, markersize=6)
axes[1].axvline(optimal_k, color="green", linestyle="--", label=f"Optimal K={optimal_k}")
axes[1].set_xlabel("Number of Clusters (K)", fontsize=11)
axes[1].set_ylabel("Silhouette Score", fontsize=11)
axes[1].set_title("Silhouette Score", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

plt.suptitle("K-Means Cluster Selection", fontsize=13, fontweight="bold")
plt.tight_layout()
out_elbow = os.path.join(OUTPUT_DIR, "phase3_chart_cluster_selection.png")
plt.savefig(out_elbow, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_elbow}")

# -- 4.3  Fit final K-Means model ---------------------------------------------
print(f"\n[4.3] Fitting K-Means with K={optimal_k} ...")
kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
df["cluster"] = kmeans.fit_predict(X_cluster_sc)

cluster_dist = df["cluster"].value_counts().sort_index()
print(f"  Cluster distribution:\n{cluster_dist.to_string()}")

# -- 4.4  Profile each cluster and assign descriptive labels ------------------
print("\n[4.4] Profiling clusters ...")
PROFILE_COLS = CLUSTER_FEATURES + ["is_dropout"]
if "final_result" in df.columns:
    PROFILE_COLS.append("final_result")

profile = df.groupby("cluster")[PROFILE_COLS].mean(numeric_only=True).round(2)
print(profile.to_string())

# Assign labels based on cluster characteristics
CLUSTER_LABELS = {}
CLUSTER_RECOMMENDATIONS = {}

for cid in range(optimal_k):
    row = profile.loc[cid]
    score   = row.get("avg_score", 0)
    clicks  = row.get("total_clicks", 0)
    dropout = row.get("is_dropout", 0)
    slope   = row.get("engagement_slope", 1)
    risk    = row.get("socioeconomic_risk", 0)

    if dropout >= 0.5:
        label = "High-Risk Disengaged"
        rec   = ("Immediate outreach recommended. Assign a peer mentor and provide "
                 "structured weekly check-ins. Offer flexible assessment deadlines.")
    elif score >= 65 and clicks >= clicks * 0.7 and dropout < 0.15:
        label = "High Achiever"
        rec   = ("On track for Pass/Distinction. Offer enrichment resources, "
                 "advanced reading, and leadership opportunities in study groups.")
    elif slope < 0.5 and dropout < 0.4:
        label = "Burnout Risk"
        rec   = ("Engagement declining in second half. Proactive mid-semester "
                 "welfare check recommended. Review workload and assignment spread.")
    elif score < 50 and dropout < 0.35:
        label = "Struggling Learner"
        rec   = ("Below-average scores with moderate engagement. Recommend "
                 "targeted tutoring, formative feedback, and skills workshops.")
    else:
        label = "Steady Learner"
        rec   = ("Consistent engagement and average scores. Encourage participation "
                 "in discussion forums and collaborative study sessions.")

    CLUSTER_LABELS[cid]          = label
    CLUSTER_RECOMMENDATIONS[cid] = rec
    print(f"\n  Cluster {cid}: '{label}'")
    print(f"    Dropout rate : {dropout:.1%}  Avg score : {score:.1f}  "
          f"Total clicks : {row.get('total_clicks', 0):,.0f}")
    print(f"    Recommendation: {rec[:80]}...")

df["cluster_label"] = df["cluster"].map(CLUSTER_LABELS)

# -- 4.5  Cluster recommendation table ---------------------------------------
print("\n[4.5] Generating cluster recommendation table ...")
rec_rows = []
for cid in range(optimal_k):
    row = profile.loc[cid]
    rec_rows.append({
        "Cluster"         : cid,
        "Label"           : CLUSTER_LABELS[cid],
        "N Students"      : int(cluster_dist.get(cid, 0)),
        "Dropout Rate"    : f"{row.get('is_dropout', 0):.1%}",
        "Avg Score"       : f"{row.get('avg_score', 0):.1f}",
        "Total Clicks"    : f"{row.get('total_clicks', 0):,.0f}",
        "Days Active"     : f"{row.get('days_active', 0):.1f}",
        "Engagement Slope": f"{row.get('engagement_slope', 0):.2f}",
        "Recommendation"  : CLUSTER_RECOMMENDATIONS[cid],
    })

cluster_profile_df = pd.DataFrame(rec_rows)
profile_path = os.path.join(OUTPUT_DIR, "phase3_cluster_profiles.csv")
cluster_profile_df.to_csv(profile_path, index=False)
print(f"  Saved -> {profile_path}")
print(cluster_profile_df[["Cluster", "Label", "N Students",
                           "Dropout Rate", "Avg Score"]].to_string(index=False))

# -- 4.6  PCA scatter plot of clusters ----------------------------------------
print("\n[4.6] Generating cluster scatter plot (PCA-reduced) ...")
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_cluster_sc)
var_explained = pca.explained_variance_ratio_

palette_c = plt.cm.tab10(np.linspace(0, 0.5, optimal_k))
fig, ax = plt.subplots(figsize=(10, 7))
for cid in range(optimal_k):
    mask = df["cluster"] == cid
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=[palette_c[cid]], label=f"C{cid}: {CLUSTER_LABELS[cid]}",
               alpha=0.4, s=10, edgecolors="none")

ax.set_xlabel(f"PC1 ({var_explained[0]:.1%} variance)", fontsize=11)
ax.set_ylabel(f"PC2 ({var_explained[1]:.1%} variance)", fontsize=11)
ax.set_title("Learning Path Clusters (PCA Projection)", fontsize=13, fontweight="bold")
ax.legend(fontsize=9, markerscale=3, loc="best")
ax.grid(alpha=0.2)
plt.tight_layout()
out_pca = os.path.join(OUTPUT_DIR, "phase3_chart_cluster_pca.png")
plt.savefig(out_pca, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved -> {out_pca}")

RESULTS["model_c"] = {
    "kmeans"              : kmeans,
    "optimal_k"           : optimal_k,
    "cluster_labels"      : CLUSTER_LABELS,
    "cluster_recommendations": CLUSTER_RECOMMENDATIONS,
    "cluster_profiles"    : cluster_profile_df,
    "inertias"            : inertias,
    "sil_scores"          : sil_scores,
    "k_range"             : list(K_RANGE),
    "pca"                 : pca,
    "scaler_c"            : scaler_c,
    "cluster_features"    : CLUSTER_FEATURES,
}

# ============================================================================
# SECTION 5 : SAVE RESULTS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 5: SAVE RESULTS")
print("=" * 80)

# -- 5.1  Save full results dict (models + predictions) for Phase 4 & 5 ------
results_path = os.path.join(OUTPUT_DIR, "phase3_results.pkl")
with open(results_path, "wb") as f:
    pickle.dump(RESULTS, f)
print(f"\n  Saved -> {results_path}  (models + predictions + metrics)")

# -- 5.2  Save metrics summary CSV for easy inspection -----------------------
metrics_rows = []
for model_key, label_col in [("model_a", "is_dropout"), ("model_b", "result_label")]:
    for r in RESULTS[model_key]["results"]:
        metrics_rows.append({
            "model"    : model_key.upper(),
            "algorithm": r["name"],
            "cv_f1"    : round(r["cv_f1"],    4),
            "accuracy" : round(r["accuracy"],  4),
            "f1"       : round(r["f1"],        4),
            "precision": round(r["precision"], 4),
            "recall"   : round(r["recall"],    4),
            "auc"      : round(r["auc"], 4) if r["auc"] else None,
        })

metrics_df = pd.DataFrame(metrics_rows)
metrics_path = os.path.join(OUTPUT_DIR, "phase3_model_metrics.csv")
metrics_df.to_csv(metrics_path, index=False)
print(f"  Saved -> {metrics_path}")
print(f"\n  Metrics Summary:\n{metrics_df.to_string(index=False)}")

# -- 5.3  Save dataset with cluster assignments for Phase 5 dashboard --------
out_v3 = os.path.join(OUTPUT_DIR, "integrated_data_v3.csv")
df.to_csv(out_v3, index=False)
print(f"\n  Saved -> {out_v3}  ({len(df):,} rows, includes cluster + cluster_label)")

# -- 5.4  Save scaler for Phase 5 (needed to transform new inputs) -----------
scaler_path = os.path.join(OUTPUT_DIR, "phase3_scaler.pkl")
with open(scaler_path, "wb") as f:
    pickle.dump({"scaler": scaler, "feature_names": ALL_FEATURES}, f)
print(f"  Saved -> {scaler_path}")

print(f"""
{"=" * 80}
PHASE 3 SUMMARY
{"=" * 80}

  -- Model A (Binary Dropout Classifier) ------------------------------------
  Best : {RESULTS['model_a']['best']['name']:<20}
         F1 = {RESULTS['model_a']['best']['f1']:.4f}   AUC = {RESULTS['model_a']['best']['auc']:.4f}

  -- Model B (4-Class Performance Classifier) --------------------------------
  Best : {RESULTS['model_b']['best']['name']:<20}
         macro-F1 = {RESULTS['model_b']['best']['f1']:.4f}

  -- Model C (Learning Path Clustering) --------------------------------------
  Optimal K = {RESULTS['model_c']['optimal_k']}  clusters
  Labels    : {list(RESULTS['model_c']['cluster_labels'].values())}

  -- Outputs -----------------------------------------------------------------
  phase3_results.pkl           <- models + predictions (Phase 4/5 input)
  phase3_model_metrics.csv     <- all algorithm metrics
  phase3_cluster_profiles.csv  <- per-cluster recommendations
  integrated_data_v3.csv       <- dataset with cluster assignments
  phase3_chart_cluster_selection.png
  phase3_chart_cluster_pca.png

  -- Next Steps ---------------------------------------------------------------
  Phase 4 : Evaluation & comparison  -> FinalProject_Phase4.py
{"=" * 80}
""")
print("  Phase 3 complete. Run FinalProject_Phase4.py to continue.")
print("=" * 80)
