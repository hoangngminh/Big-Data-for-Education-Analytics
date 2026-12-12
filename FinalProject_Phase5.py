
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    roc_curve, auc,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)

warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BDA Student Analytics",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "."
CLASS_LABELS = ["Pass", "Fail", "Withdrawn", "Distinction"]
ALGO_COLORS  = {"LogisticRegression": "#3498db",
                "RandomForest":       "#2ecc71",
                "XGBoost":            "#e74c3c"}

# ── Load all artefacts (cached) ───────────────────────────────────────────────
@st.cache_resource
def load_results():
    with open(os.path.join(DATA_DIR, "phase3_results.pkl"), "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_scaler():
    with open(os.path.join(DATA_DIR, "phase3_scaler.pkl"), "rb") as f:
        return pickle.load(f)   # dict: {"scaler": ..., "feature_names": [...]}

@st.cache_data
def load_metrics():
    return pd.read_csv(os.path.join(DATA_DIR, "phase3_model_metrics.csv"))

@st.cache_data
def load_cluster_profiles():
    return pd.read_csv(os.path.join(DATA_DIR, "phase3_cluster_profiles.csv"))

@st.cache_data
def load_dataset():
    path = os.path.join(DATA_DIR, "integrated_data_v3.csv")
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, engine="python", encoding="utf-8", on_bad_lines="skip")
    bool_cols = df.select_dtypes(include="bool").columns.tolist()
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype(int)
    return df

RESULTS  = load_results()
SCALER_D = load_scaler()
METRICS  = load_metrics()
PROFILES = load_cluster_profiles()
DF       = load_dataset()

ma = RESULTS["model_a"]
mb = RESULTS["model_b"]
mc = RESULTS["model_c"]
y_test_a = ma["y_test"]
y_test_b = mb["y_test"]

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("📚 BDA Student Analytics")
st.sidebar.markdown("**OULAD Dataset · 32,593 students**")
st.sidebar.markdown("Student ID: ITITWE21098")
st.sidebar.divider()

PAGE = st.sidebar.radio(
    "Navigate",
    [
        "1. Project Overview",
        "2. Model A — Binary Dropout",
        "3. Model B — 4-Class Performance",
        "4. Algorithm Comparison",
        "5. Learning Path Clusters",
        "6. Student Risk Predictor",
    ]
)

# ── Helper: matplotlib figure → st.pyplot ────────────────────────────────────
def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# =============================================================================
# PAGE 1 — PROJECT OVERVIEW
# =============================================================================
if PAGE == "1. Project Overview":
    st.title("Big Data for Education Analytics")
    st.markdown("### Predicting Student Dropout & Performance — OULAD Dataset")
    st.divider()

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Students",    "32,593")
    c2.metric("Dropout Rate",      "31.2%")
    c3.metric("Features Engineered", "52")
    c4.metric("Best Binary AUC",   "0.9151")
    c5.metric("Best 4-Class F1",   "0.6680")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Class Distribution")
        dist = pd.DataFrame({
            "Outcome": CLASS_LABELS,
            "Count":   [12361, 7052, 10156, 3024],
            "Pct":     [37.9, 21.6, 31.2, 9.3],
        })
        fig, ax = plt.subplots(figsize=(5, 3.5))
        colors = ["#3498db", "#e74c3c", "#e67e22", "#2ecc71"]
        bars = ax.bar(dist["Outcome"], dist["Count"], color=colors, edgecolor="white")
        for bar, pct in zip(bars, dist["Pct"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                    f"{pct}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel("Number of Students")
        ax.set_title("Student Outcome Distribution")
        ax.set_ylim(0, max(dist["Count"]) * 1.15)
        ax.grid(axis="y", alpha=0.3)
        show_fig(fig)

    with col2:
        st.subheader("Data Pipeline")
        st.markdown("""
| Phase | Description | Output |
|-------|-------------|--------|
| Phase 1 | PySpark ingestion + EDA | `integrated_data.csv` (61 cols) |
| Phase 2 | Temporal & trajectory features | `integrated_data_v2.csv` (63 cols) |
| Phase 3 | Model training (LR / RF / XGB) | `phase3_results.pkl` |
| Phase 4 | Evaluation & comparison | 5 evaluation charts |
| Phase 5 | Interactive dashboard | ← This app |
| Phase 6 | Ethics & GDPR | Bias analysis |
        """)

    st.divider()
    st.subheader("Key Engineered Features")
    feat_info = pd.DataFrame({
        "Feature": ["avg_score", "engagement_slope", "last_access_day",
                    "assessment_completion_rate", "score_trajectory",
                    "socioeconomic_risk", "early_clicks", "late_clicks"],
        "Phase": ["1", "2", "1", "1", "2", "1", "2", "2"],
        "Description": [
            "Mean assessment score across all submissions",
            "late_clicks / (early_clicks + 1) — engagement trend",
            "Last day student accessed the VLE",
            "Fraction of assessments submitted",
            "score_exam − score_tma — improvement over term",
            "Composite: IMD risk + disability + prev attempts",
            "VLE clicks in first half of semester (≤ day 130)",
            "VLE clicks in second half (> day 130)",
        ],
    })
    st.dataframe(feat_info, use_container_width=True, hide_index=True)

# =============================================================================
# PAGE 2 — MODEL A: BINARY DROPOUT
# =============================================================================
elif PAGE == "2. Model A — Binary Dropout":
    st.title("Model A — Binary Dropout Classifier")
    st.markdown("**Target:** `is_dropout` (1 = Withdrawn, 0 = Not Withdrawn)")
    st.divider()

    # Metric summary row
    for r in ma["results"]:
        pass   # iterate to find all
    col_m = st.columns(3)
    algo_map = {r["name"]: r for r in ma["results"]}
    for i, (algo, col) in enumerate(zip(["LogisticRegression","RandomForest","XGBoost"], col_m)):
        r = algo_map.get(algo, {})
        is_best = (algo == ma["best"]["name"])
        label = f"{'★ ' if is_best else ''}{algo}"
        col.metric(label,
                   f"F1 = {r.get('f1', 0):.4f}",
                   f"AUC = {r.get('auc', 0):.4f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("ROC Curves — All Algorithms")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for r in ma["results"]:
            if r["y_prob"] is not None:
                fpr, tpr, _ = roc_curve(y_test_a, r["y_prob"][:, 1])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, lw=2, color=ALGO_COLORS.get(r["name"], "grey"),
                        label=f"{r['name']}  AUC={roc_auc:.4f}")
        ax.plot([0,1],[0,1],"k--",lw=1, label="Random")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves (Binary Dropout)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        show_fig(fig)

    with col2:
        st.subheader(f"Confusion Matrix — {ma['best']['name']} (Best F1)")
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test_a, ma["best"]["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["Not Withdrawn","Withdrawn"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Best Model A: {ma['best']['name']}")
        show_fig(fig)

    st.divider()
    st.subheader("Feature Importance — Logistic Regression |Coefficients|")
    best_model_a = ma["best_model"]
    feat_names   = ma["feature_names"]
    if hasattr(best_model_a, "coef_"):
        coef = best_model_a.coef_[0] if best_model_a.coef_.ndim > 1 else best_model_a.coef_
        imp_a = pd.Series(np.abs(coef), index=feat_names).nlargest(20).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp_a.index, imp_a.values, color="#3498db", edgecolor="white")
        ax.set_xlabel("|Coefficient|"); ax.set_title("LR Feature Importance (Top 20)")
        ax.grid(axis="x", alpha=0.3)
        show_fig(fig)

    st.divider()
    st.subheader("Full Classification Report")
    report = classification_report(y_test_a, ma["best"]["y_pred"],
                                   target_names=["Not Withdrawn","Withdrawn"],
                                   output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

# =============================================================================
# PAGE 3 — MODEL B: 4-CLASS PERFORMANCE
# =============================================================================
elif PAGE == "3. Model B — 4-Class Performance":
    st.title("Model B — 4-Class Performance Classifier")
    st.markdown("**Target:** `result_label` (0=Pass · 1=Fail · 2=Withdrawn · 3=Distinction)")
    st.divider()

    algo_map_b = {r["name"]: r for r in mb["results"]}
    col_m = st.columns(3)
    for algo, col in zip(["LogisticRegression","RandomForest","XGBoost"], col_m):
        r = algo_map_b.get(algo, {})
        is_best = (algo == mb["best"]["name"])
        col.metric(f"{'★ ' if is_best else ''}{algo}",
                   f"macro-F1 = {r.get('f1', 0):.4f}",
                   f"AUC = {r.get('auc', 0):.4f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"Confusion Matrix — {mb['best']['name']} (Best macro-F1)")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        cm = confusion_matrix(y_test_b, mb["best"]["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=CLASS_LABELS).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Best Model B: {mb['best']['name']}")
        ax.tick_params(axis="x", rotation=20)
        show_fig(fig)

    with col2:
        st.subheader("Per-Class Metrics — F1 / Precision / Recall")
        report_b = classification_report(y_test_b, mb["best"]["y_pred"],
                                         target_names=CLASS_LABELS, output_dict=True)
        metrics_b = pd.DataFrame({
            cls: {
                "F1":        report_b[cls]["f1-score"],
                "Precision": report_b[cls]["precision"],
                "Recall":    report_b[cls]["recall"],
            } for cls in CLASS_LABELS
        }).T

        fig, ax = plt.subplots(figsize=(5.5, 4))
        x = np.arange(len(CLASS_LABELS)); w = 0.25
        ax.bar(x-w, metrics_b["F1"],        w, label="F1",        color="#3498db", edgecolor="white")
        ax.bar(x,   metrics_b["Precision"], w, label="Precision",  color="#2ecc71", edgecolor="white")
        ax.bar(x+w, metrics_b["Recall"],    w, label="Recall",     color="#e74c3c", edgecolor="white")
        for col_idx, metric_col in enumerate(["F1","Precision","Recall"]):
            for i, val in enumerate(metrics_b[metric_col]):
                ax.text(i + (col_idx-1)*w, val + 0.01, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(CLASS_LABELS)
        ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
        ax.set_title(f"Per-Class Metrics ({mb['best']['name']})")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
        show_fig(fig)

    st.divider()
    st.subheader("Feature Importance — XGBoost (Top 20)")
    best_model_b = mb["best_model"]
    feat_names_b = mb["feature_names"]
    if hasattr(best_model_b, "feature_importances_"):
        imp_b = pd.Series(best_model_b.feature_importances_, index=feat_names_b).nlargest(20).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp_b.index, imp_b.values, color="#e74c3c", edgecolor="white")
        ax.set_xlabel("Feature Importance (Gain)")
        ax.set_title("XGBoost Feature Importance (Top 20)")
        ax.grid(axis="x", alpha=0.3)
        show_fig(fig)

    st.divider()
    st.subheader("Full Classification Report")
    st.dataframe(pd.DataFrame(report_b).T.round(4), use_container_width=True)

# =============================================================================
# PAGE 4 — ALGORITHM COMPARISON
# =============================================================================
elif PAGE == "4. Algorithm Comparison":
    st.title("Algorithm Comparison")
    st.markdown("Logistic Regression · Random Forest · XGBoost across Model A and Model B")
    st.divider()

    # Full table
    st.subheader("All Metrics — Summary Table")
    display_df = METRICS.rename(columns={
        "model": "Model", "algorithm": "Algorithm",
        "cv_f1": "CV-F1", "accuracy": "Accuracy",
        "f1": "F1 (test)", "precision": "Precision",
        "recall": "Recall", "auc": "AUC-ROC"
    }).round(4)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()
    algos = METRICS["algorithm"].unique().tolist()
    x = np.arange(len(algos))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Test F1 Score")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sub_a = METRICS[METRICS["model"]=="MODEL_A"].set_index("algorithm").reindex(algos)
        sub_b = METRICS[METRICS["model"]=="MODEL_B"].set_index("algorithm").reindex(algos)
        colors = [ALGO_COLORS.get(a,"grey") for a in algos]
        b1 = ax.bar(x-0.2, sub_a["f1"].fillna(0), 0.35, label="Model A (Binary)",
                    color=colors, edgecolor="white")
        b2 = ax.bar(x+0.2, sub_b["f1"].fillna(0), 0.35, label="Model B (4-class)",
                    color=colors, edgecolor="white", alpha=0.55)
        for bar in list(b1)+list(b2):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(algos, fontsize=9)
        ax.set_ylim(0,1.0); ax.set_ylabel("F1 Score"); ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
        show_fig(fig)

    with col2:
        st.subheader("AUC-ROC")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        b1 = ax.bar(x-0.2, sub_a["auc"].fillna(0), 0.35, label="Model A",
                    color=colors, edgecolor="white")
        b2 = ax.bar(x+0.2, sub_b["auc"].fillna(0), 0.35, label="Model B",
                    color=colors, edgecolor="white", alpha=0.55)
        for bar in list(b1)+list(b2):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(algos, fontsize=9)
        ax.set_ylim(0.8, 0.95); ax.set_ylabel("AUC-ROC"); ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
        show_fig(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("5-Fold Cross-Validation F1")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        b1 = ax.bar(x-0.2, sub_a["cv_f1"].fillna(0), 0.35, label="Model A",
                    color=colors, edgecolor="white")
        b2 = ax.bar(x+0.2, sub_b["cv_f1"].fillna(0), 0.35, label="Model B",
                    color=colors, edgecolor="white", alpha=0.55)
        for bar in list(b1)+list(b2):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(algos, fontsize=9)
        ax.set_ylim(0, 1.08); ax.set_ylabel("CV-F1"); ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
        show_fig(fig)

    with col4:
        st.subheader("Precision vs Recall Trade-off")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for _, row in METRICS[METRICS["model"]=="MODEL_A"].iterrows():
            ax.scatter(row["recall"], row["precision"],
                       color=ALGO_COLORS.get(row["algorithm"], "grey"), s=120, zorder=5)
            ax.annotate(row["algorithm"], (row["recall"], row["precision"]),
                        xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Model A — Precision vs Recall")
        ax.margins(0.2)
        ax.grid(alpha=0.3)
        show_fig(fig)

# =============================================================================
# PAGE 5 — LEARNING PATH CLUSTERS
# =============================================================================
elif PAGE == "5. Learning Path Clusters":
    st.title("Learning Path Clusters (K-Means, K=3)")
    st.markdown("Students grouped by engagement + performance patterns for **personalised recommendations**")
    st.divider()

    cluster_colors = {"Steady Learner": "#3498db",
                      "High-Risk Disengaged": "#e74c3c",
                      "High Achiever": "#2ecc71"}

    # KPI cards per cluster
    cols = st.columns(3)
    for i, row in PROFILES.iterrows():
        label  = row["Label"]
        color  = cluster_colors.get(label, "grey")
        cols[i].markdown(
            f"""
            <div style='background-color:{color}22; border-left:5px solid {color};
                        padding:12px; border-radius:6px; margin-bottom:8px'>
                <h4 style='margin:0; color:{color}'>{label}</h4>
                <b>{int(row['N Students']):,} students</b><br>
                Dropout rate: <b>{row['Dropout Rate']}</b><br>
                Avg score: <b>{row['Avg Score']}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("PCA Cluster Scatter Plot")
        if "cluster" in DF.columns and "cluster_label" in DF.columns:
            CLUSTER_FEATURES = [c for c in [
                "total_clicks","days_active","engagement_rate","avg_score",
                "assessment_completion_rate","socioeconomic_risk",
                "early_clicks","late_clicks","engagement_slope",
                "score_consistency","resource_diversity"
            ] if c in DF.columns]

            from sklearn.preprocessing import StandardScaler as _SS
            from sklearn.decomposition import PCA as _PCA

            X_cl = DF[CLUSTER_FEATURES].fillna(0)
            sc   = _SS(); pca = _PCA(n_components=2, random_state=42)
            X_sc = sc.fit_transform(X_cl)
            X_pca= pca.fit_transform(X_sc)

            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            labels_unique = DF["cluster_label"].unique()
            for lbl in labels_unique:
                mask = DF["cluster_label"] == lbl
                ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                           c=cluster_colors.get(lbl, "grey"),
                           label=lbl, alpha=0.4, s=8, linewidths=0)
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
            ax.set_title("Learning Path Clusters (PCA Projection)")
            ax.legend(fontsize=9, markerscale=3); ax.grid(alpha=0.3)
            show_fig(fig)

    with col2:
        st.subheader("Avg Score vs Total Clicks")
        if "avg_score" in DF.columns and "total_clicks" in DF.columns:
            sample = DF.sample(min(3000, len(DF)), random_state=42)
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            for lbl in sample["cluster_label"].unique():
                m = sample["cluster_label"] == lbl
                ax.scatter(sample.loc[m, "total_clicks"],
                           sample.loc[m, "avg_score"],
                           c=cluster_colors.get(lbl, "grey"),
                           label=lbl, alpha=0.4, s=12, linewidths=0)
            ax.set_xlabel("Total VLE Clicks"); ax.set_ylabel("Average Score")
            ax.set_title("Score vs Engagement by Cluster (sample 3,000)")
            ax.legend(fontsize=9, markerscale=2); ax.grid(alpha=0.3)
            show_fig(fig)

    st.divider()
    st.subheader("Cluster Profile Summary")
    st.dataframe(PROFILES, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Personalised Learning Recommendations")
    rec_data = {
        "Cluster": ["Steady Learner", "High-Risk Disengaged", "High Achiever"],
        "Risk Level": ["Medium", "High", "Low"],
        "Intervention": [
            "Encourage peer discussion forum participation; nudge for early quiz attempts",
            "Immediate outreach: assign peer mentor, weekly progress check, structured week-by-week plan",
            "Offer enrichment resources, advanced reading, and optional extension assignments",
        ],
        "Priority": ["Moderate", "Urgent", "Optional"],
    }
    rec_df = pd.DataFrame(rec_data)
    st.dataframe(rec_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Engagement Slope Distribution by Cluster")
    if "engagement_slope" in DF.columns:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        for lbl in DF["cluster_label"].unique():
            vals = DF.loc[DF["cluster_label"]==lbl, "engagement_slope"].clip(0, 10)
            vals.plot.hist(ax=ax, bins=50, alpha=0.55,
                           color=cluster_colors.get(lbl,"grey"), label=lbl)
        ax.set_xlabel("Engagement Slope (late_clicks / early_clicks)")
        ax.set_title("Engagement Slope Distribution by Learning Cluster")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        show_fig(fig)

# =============================================================================
# PAGE 6 — STUDENT RISK PREDICTOR
# =============================================================================
elif PAGE == "6. Student Risk Predictor":
    st.title("Student Risk Predictor")
    st.markdown("Enter student profile values to get **live dropout risk** and **predicted outcome** using XGBoost.")
    st.divider()

    scaler      = SCALER_D["scaler"]
    feat_names  = SCALER_D["feature_names"]

    # Find XGBoost models in results
    xgb_a = next((r for r in ma["results"] if r["name"] == "XGBoost"), None)
    xgb_b = next((r for r in mb["results"] if r["name"] == "XGBoost"), None)
    # best_model objects (XGBoost is best for B, might be LR for A)
    model_a = ma["best_model"]   # LR — use for binary; override with XGB if available
    model_b = mb["best_model"]   # XGBoost

    # For live prediction we prefer XGBoost for both (gives probabilities + risk score)
    # Re-use best_model for Model A (it has predict_proba)
    st.subheader("Student Profile Input")

    with st.form("predictor_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Engagement**")
            total_clicks     = st.number_input("Total VLE Clicks",       0, 50000, 1000, 100)
            days_active      = st.number_input("Days Active",             0, 365,   50,   1)
            engagement_rate  = st.number_input("Engagement Rate",         0.0, 200.0, 18.0, 0.5)
            early_clicks     = st.number_input("Early Clicks (≤ day 130)",0, 30000, 600, 100)
            late_clicks      = st.number_input("Late Clicks (> day 130)", 0, 30000, 400, 100)
            last_access_day  = st.number_input("Last Access Day",         0, 365,   180,  1)

        with col2:
            st.markdown("**Assessment**")
            avg_score         = st.slider("Average Score",              0.0, 100.0, 65.0)
            assessment_cr     = st.slider("Assessment Completion Rate", 0.0, 4.0,   1.0, 0.1)
            score_consistency = st.slider("Score Consistency",          0.0, 1.0,   0.7, 0.05)
            score_exam        = st.number_input("Exam Score (0 if no exam)", 0.0, 100.0, 60.0)
            has_exam          = st.selectbox("Sat Final Exam?", [1, 0], index=0)
            avg_submission_day = st.number_input("Avg Submission Day",   0, 365,   90,   1)

        with col3:
            st.markdown("**Background**")
            studied_credits  = st.number_input("Studied Credits",         0, 600, 120, 30)
            education_level  = st.selectbox("Education Level (encoded)",
                                            [0,1,2,3,4,5], index=2,
                                            help="0=No formal quals … 5=Postgrad")
            socioeconomic_risk = st.slider("Socioeconomic Risk Score",  0.0, 10.0, 3.0, 0.5)
            num_prev_attempts  = st.number_input("Previous Attempts",   0, 10, 0)
            disability_flag    = st.selectbox("Disability Flag", [0, 1], index=0)

        submitted = st.form_submit_button("Predict Risk", type="primary")

    if submitted:
        # Build feature vector — start from training means so unspecified OHE
        # columns represent an average student rather than an impossible all-zero state
        input_vec = pd.Series(scaler.mean_, index=feat_names)
        input_vec["total_clicks"]               = total_clicks
        input_vec["days_active"]                = days_active
        input_vec["engagement_rate"]            = engagement_rate
        input_vec["early_clicks"]               = early_clicks
        input_vec["late_clicks"]                = late_clicks
        input_vec["avg_score"]                  = avg_score
        input_vec["assessment_completion_rate"] = assessment_cr
        input_vec["score_consistency"]          = score_consistency
        input_vec["studied_credits"]            = studied_credits
        input_vec["education_level"]            = education_level
        input_vec["socioeconomic_risk"]         = socioeconomic_risk
        input_vec["num_of_prev_attempts"]       = num_prev_attempts
        input_vec["engagement_slope"]           = late_clicks / (early_clicks + 1)
        input_vec["log_total_clicks"]           = np.log1p(total_clicks)

        if "last_access_day"    in feat_names: input_vec["last_access_day"]    = last_access_day
        if "avg_submission_day" in feat_names: input_vec["avg_submission_day"] = avg_submission_day
        if "score_exam"         in feat_names: input_vec["score_exam"]         = score_exam
        if "has_exam"           in feat_names: input_vec["has_exam"]           = has_exam
        if "disability_flag"    in feat_names: input_vec["disability_flag"]    = disability_flag

        X_input = scaler.transform(input_vec.values.reshape(1, -1))

        # Model A — binary dropout
        prob_a = model_a.predict_proba(X_input)[0]
        pred_a = model_a.predict(X_input)[0]
        dropout_prob = prob_a[1]

        # Model B — 4-class
        prob_b = model_b.predict_proba(X_input)[0]
        pred_b = model_b.predict(X_input)[0]

        st.divider()
        st.subheader("Prediction Results")
        r1, r2, r3 = st.columns(3)

        risk_label = ("HIGH RISK" if dropout_prob > 0.6
                      else "MEDIUM RISK" if dropout_prob > 0.35
                      else "LOW RISK")
        risk_color = ("#e74c3c" if dropout_prob > 0.6
                      else "#e67e22" if dropout_prob > 0.35
                      else "#2ecc71")

        r1.markdown(
            f"""<div style='background:{risk_color}22; border-left:5px solid {risk_color};
                padding:16px; border-radius:6px; text-align:center'>
                <h3 style='color:{risk_color}; margin:0'>{risk_label}</h3>
                <h2 style='margin:4px 0'>{dropout_prob*100:.1f}%</h2>
                <small>Dropout Probability</small></div>""",
            unsafe_allow_html=True
        )
        r2.markdown(
            f"""<div style='background:#3498db22; border-left:5px solid #3498db;
                padding:16px; border-radius:6px; text-align:center'>
                <h3 style='color:#3498db; margin:0'>Predicted Outcome</h3>
                <h2 style='margin:4px 0'>{CLASS_LABELS[pred_b]}</h2>
                <small>4-class prediction</small></div>""",
            unsafe_allow_html=True
        )

        # Engagement slope signal
        slope = late_clicks / (early_clicks + 1)
        slope_signal = "Improving" if slope > 0.8 else "Declining" if slope < 0.3 else "Stable"
        slope_color  = "#2ecc71" if slope > 0.8 else "#e74c3c" if slope < 0.3 else "#e67e22"
        r3.markdown(
            f"""<div style='background:{slope_color}22; border-left:5px solid {slope_color};
                padding:16px; border-radius:6px; text-align:center'>
                <h3 style='color:{slope_color}; margin:0'>Engagement Trend</h3>
                <h2 style='margin:4px 0'>{slope_signal}</h2>
                <small>Slope = {slope:.2f}</small></div>""",
            unsafe_allow_html=True
        )

        st.divider()
        col_prob1, col_prob2 = st.columns(2)

        with col_prob1:
            st.subheader("Binary Dropout Probability")
            fig, ax = plt.subplots(figsize=(4, 2.5))
            ax.barh(["Not Withdrawn","Withdrawn"], [prob_a[0], prob_a[1]],
                    color=["#2ecc71","#e74c3c"], edgecolor="white")
            for i, v in enumerate([prob_a[0], prob_a[1]]):
                ax.text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontsize=11)
            ax.set_xlim(0, 1.25); ax.grid(axis="x", alpha=0.3)
            show_fig(fig)

        with col_prob2:
            st.subheader("4-Class Outcome Probability")
            fig, ax = plt.subplots(figsize=(4, 2.5))
            colors_b = ["#3498db","#e74c3c","#e67e22","#2ecc71"]
            bars = ax.barh(CLASS_LABELS, prob_b, color=colors_b, edgecolor="white")
            for bar, v in zip(bars, prob_b):
                ax.text(v + 0.01, bar.get_y() + bar.get_height()/2,
                        f"{v*100:.1f}%", va="center", fontsize=10)
            ax.set_xlim(0, 1.25); ax.grid(axis="x", alpha=0.3)
            show_fig(fig)

        st.divider()
        st.subheader("Recommended Action")
        if dropout_prob > 0.6:
            st.error("**Immediate outreach recommended.** Assign a peer mentor, schedule a welfare check, "
                     "and provide a structured week-by-week study plan. Monitor VLE activity weekly.")
        elif dropout_prob > 0.35:
            st.warning("**Moderate risk — monitor closely.** Encourage participation in discussion forums "
                       "and ensure upcoming assessments are on track. Consider a mid-module check-in.")
        else:
            st.success("**Low dropout risk.** Student is on track. Offer enrichment resources and advanced "
                       "reading if aiming for Distinction.")
