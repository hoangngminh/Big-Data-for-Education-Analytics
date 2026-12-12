
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

DATA_DIR   = "."
OUTPUT_DIR = "."

print("=" * 80)
print("  BIG DATA FOR EDUCATION ANALYTICS — FINAL PROJECT")
print("  Phase 2: Advanced Feature Engineering")
print("=" * 80)

# ============================================================================
# SECTION 1 : LOAD DATA
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 1: LOAD DATA")
print("=" * 80)

# -- 1.1  Integrated dataset from Phase 1 -------------------------------------
print("\n[1.1] Loading integrated_data.csv (Phase 1 output) ...")
integrated_path = os.path.join(DATA_DIR, "integrated_data.csv")
if not os.path.exists(integrated_path):
    print("[ERROR] integrated_data.csv not found. Run FinalProject_Phase1.py first.")
    raise SystemExit(1)

try:
    df = pd.read_csv(integrated_path)
except Exception:
    df = pd.read_csv(integrated_path, engine="python", encoding="utf-8", on_bad_lines="skip")
bool_cols = df.select_dtypes(include="bool").columns.tolist()
if bool_cols:
    df[bool_cols] = df[bool_cols].astype(int)
print(f"  Loaded : {len(df):,} rows x {len(df.columns)} columns")

# -- 1.2  Raw OULAD files needed for new features -----------------------------
print("\n[1.2] Loading raw OULAD files ...")

def load_csv(filename):
    fpath = os.path.join(DATA_DIR, filename)
    if os.path.exists(fpath):
        try:
            frame = pd.read_csv(fpath)
        except Exception:
            frame = pd.read_csv(fpath, engine="python", encoding="utf-8", on_bad_lines="skip")
        print(f"  + {filename:<35} {len(frame):>10,} rows")
        return frame
    else:
        print(f"  - {filename:<35} NOT FOUND -- skipping dependent features")
        return None

sv  = load_csv("studentVle.csv")        # for temporal engagement slope
sa  = load_csv("studentAssessment.csv") # for score trajectory
asg = load_csv("assessments.csv")       # assessment type metadata (TMA/CMA/Exam)

# ============================================================================
# SECTION 2 : TEMPORAL ENGAGEMENT FEATURES
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 2: TEMPORAL ENGAGEMENT FEATURES")
print("=" * 80)
print("""
  Rationale: A student who engages heavily early but disappears later is at
  much higher dropout risk than one with steady or increasing engagement.
  The engagement slope captures this trajectory -- it cannot be derived from
  total_clicks or days_active alone, which are aggregated over the full term.
""")

# OULAD courses run ~260 days. Split at day 130 (midpoint of semester).
SEMESTER_SPLIT = 130

if sv is not None:
    print(f"[2.1] Splitting VLE interactions at day {SEMESTER_SPLIT} ...")

    sv_early = (sv[sv["date"] <= SEMESTER_SPLIT]
                .groupby("id_student")["sum_click"]
                .sum()
                .reset_index()
                .rename(columns={"sum_click": "early_clicks"}))

    sv_late  = (sv[sv["date"] > SEMESTER_SPLIT]
                .groupby("id_student")["sum_click"]
                .sum()
                .reset_index()
                .rename(columns={"sum_click": "late_clicks"}))

    temporal = sv_early.merge(sv_late, on="id_student", how="outer").fillna(0)

    # Engagement slope: >1 = engagement grew in second half, <1 = declined
    # +1 in denominator avoids division-by-zero for students who joined late
    temporal["engagement_slope"] = (
        temporal["late_clicks"] / (temporal["early_clicks"] + 1)
    )

    # Engagement drop flag: had early activity but zero activity in second half
    temporal["engagement_dropout_flag"] = (
        (temporal["early_clicks"] > 0) & (temporal["late_clicks"] == 0)
    ).astype(int)

    df = df.merge(
        temporal[["id_student", "early_clicks", "late_clicks",
                  "engagement_slope", "engagement_dropout_flag"]],
        on="id_student", how="left"
    )

    # Students with no VLE records at all -> fill with 0
    for col in ["early_clicks", "late_clicks", "engagement_slope",
                "engagement_dropout_flag"]:
        df[col] = df[col].fillna(0)

    print(f"  + early_clicks              -- total clicks in days <= {SEMESTER_SPLIT}")
    print(f"  + late_clicks               -- total clicks in days > {SEMESTER_SPLIT}")
    print(f"  + engagement_slope          -- late_clicks / (early_clicks + 1)")
    print(f"  + engagement_dropout_flag   -- had early activity but zero late activity")

    slope_by_outcome = df.groupby("final_result")["engagement_slope"].mean().round(3)
    print(f"\n  Mean engagement slope by outcome:\n{slope_by_outcome.to_string()}")

else:
    print("  [SKIP] studentVle.csv not available -- temporal features skipped.")

# ============================================================================
# SECTION 3 : ASSESSMENT SCORE TRAJECTORY
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 3: ASSESSMENT SCORE TRAJECTORY")
print("=" * 80)
print("""
  Rationale: A student's average score hides whether they improved or declined
  across the module. Tracking TMA (coursework) -> CMA (computer-marked) -> Exam
  score progression reveals trajectory -- a declining pattern predicts dropout
  better than a single average score alone.
""")

if sa is not None and asg is not None:
    print("[3.1] Joining studentAssessment with assessments metadata ...")

    sa = sa.copy()
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    sa = sa[sa["score"].isnull() | sa["score"].between(0, 100, inclusive="both")]

    sa_typed = sa.merge(
        asg[["id_assessment", "assessment_type"]], on="id_assessment", how="left"
    )

    types_found = sa_typed["assessment_type"].dropna().unique().tolist()
    print(f"  Assessment types found: {types_found}")

    print("\n[3.2] Aggregating scores per student per assessment type ...")

    traj = (sa_typed.groupby(["id_student", "assessment_type"])["score"]
            .mean()
            .unstack(level="assessment_type")
            .reset_index())

    rename_map = {col: f"score_{col.lower()}"
                  for col in traj.columns if col != "id_student"}
    traj = traj.rename(columns=rename_map)

    df = df.merge(traj, on="id_student", how="left")

    traj_cols = [c for c in traj.columns if c.startswith("score_")]
    for col in traj_cols:
        df[col] = df[col].fillna(0)
        print(f"  + {col}")

    # Score trajectory: exam score minus TMA average (positive = improved)
    if "score_exam" in df.columns and "score_tma" in df.columns:
        df["score_trajectory"] = (df["score_exam"] - df["score_tma"]).fillna(0)
        df["has_exam"] = (df["score_exam"] > 0).astype(int)
        print(f"  + score_trajectory          -- score_exam minus score_tma")
        print(f"  + has_exam                  -- 1 if student sat final exam")

        traj_by_outcome = df.groupby("final_result")["score_trajectory"].mean().round(2)
        print(f"\n  Mean score trajectory by outcome:\n{traj_by_outcome.to_string()}")

else:
    print("  [SKIP] studentAssessment.csv or assessments.csv not available -- skipped.")

# ============================================================================
# SECTION 4 : OHE CLEANUP (Fix Dummy Variable Trap)
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4: OHE CLEANUP")
print("=" * 80)
print("""
  Problem: Phase 1 used drop_first=False, creating:
    gender_F + gender_M   (perfect collinearity -- only need one)
    disability_N + disability_Y (redundant -- disability_flag already exists)
    13 region columns (one reference category must be dropped)
  Keeping perfectly correlated columns inflates feature count and biases
  linear models (dummy variable trap).
""")

# -- 4.1  Gender: drop gender_F, keep gender_M (1=Male, 0=Female) -------------
print("[4.1] Fixing gender encoding ...")
if "gender_F" in df.columns and "gender_M" in df.columns:
    df = df.drop(columns=["gender_F"])
    print("  + Dropped gender_F  (gender_M: 1=Male, 0=Female)")
elif "gender_F" in df.columns:
    df["gender_M"] = 1 - df["gender_F"]
    df = df.drop(columns=["gender_F"])
    print("  + Converted gender_F -> gender_M")

# -- 4.2  Disability: drop OHE columns, disability_flag is sufficient ---------
print("\n[4.2] Fixing disability encoding ...")
drop_dis = [c for c in ["disability_N", "disability_Y"] if c in df.columns]
if drop_dis:
    df = df.drop(columns=drop_dis)
    print(f"  + Dropped {drop_dis}  (disability_flag already captures this)")

# -- 4.3  Region: drop one reference category to break collinearity -----------
print("\n[4.3] Fixing region encoding ...")
region_cols = [c for c in df.columns if c.startswith("region_")]
if region_cols:
    ref_region = sorted(region_cols)[0]
    df = df.drop(columns=[ref_region])
    print(f"  + Dropped reference region: {ref_region}")
    print(f"  + Remaining region columns : {len(region_cols) - 1}")

# -- 4.4  Drop raw text columns (not usable by ML models) ---------------------
print("\n[4.4] Dropping raw categorical text columns ...")
RAW_TEXT_COLS = ["gender", "region", "disability"]
dropped_text = [c for c in RAW_TEXT_COLS if c in df.columns]
if dropped_text:
    df = df.drop(columns=dropped_text)
    print(f"  + Dropped: {dropped_text}")
else:
    print("  + Already absent -- no action needed")

print(f"\n  Dataset shape after OHE cleanup: {df.shape[0]:,} rows x {df.shape[1]} columns")

# ============================================================================
# SECTION 5 : EXPORT & SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 5: EXPORT & SUMMARY")
print("=" * 80)

# -- Feature inventory --------------------------------------------------------
NEW_TEMPORAL  = ["early_clicks", "late_clicks",
                 "engagement_slope", "engagement_dropout_flag"]
NEW_TRAJ      = [c for c in df.columns if c.startswith("score_")] + \
                ["has_exam", "score_trajectory"]

print("\n  New features added in Phase 2:")
for group, cols in [("Temporal engagement", NEW_TEMPORAL),
                    ("Score trajectory",    NEW_TRAJ)]:
    present = [c for c in cols if c in df.columns]
    if present:
        print(f"\n  {group}:")
        for c in present:
            pct_null = df[c].isnull().mean() * 100
            print(f"    * {c:<35} null: {pct_null:.1f}%")

# -- Summary chart: new features vs dropout -----------------------------------
print("\nGenerating Phase 2 summary chart ...")

plot_cols = [c for c in [
    "engagement_slope", "early_clicks", "late_clicks",
    "engagement_dropout_flag", "score_trajectory", "score_tma", "score_exam",
    "score_cma", "has_exam"
] if c in df.columns]

if plot_cols:
    palette = {0: "#2ecc71", 1: "#e74c3c"}
    ncols = 3
    nrows = (len(plot_cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for ax, feat in zip(axes, plot_cols):
        for val, color in palette.items():
            subset = df[df["is_dropout"] == val][feat].dropna()
            ax.hist(subset, bins=30, alpha=0.6, color=color,
                    edgecolor="none", density=True,
                    label="Withdrawn" if val == 1 else "Not Withdrawn")
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_ylabel("Density", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    for ax in axes[len(plot_cols):]:
        ax.set_visible(False)

    plt.suptitle("Phase 2 New Features: Dropout vs Not Withdrawn",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_chart = os.path.join(OUTPUT_DIR, "phase2_chart_new_features_vs_dropout.png")
    plt.savefig(out_chart, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out_chart}")

# -- Export -------------------------------------------------------------------
out_csv = os.path.join(OUTPUT_DIR, "integrated_data_v2.csv")
df.to_csv(out_csv, index=False)
print(f"\n  Exported -> {out_csv}")
print(f"  Shape    : {len(df):,} rows x {len(df.columns)} columns")

print(f"""
{"=" * 80}
PHASE 2 SUMMARY
{"=" * 80}

  Input  : integrated_data.csv     ({len(df):,} students from Phase 1)
  Output : integrated_data_v2.csv  ({len(df):,} students, {len(df.columns)} features)

  -- Features Added ----------------------------------------------------------
  Temporal : early_clicks, late_clicks, engagement_slope, engagement_dropout_flag
  Trajectory: score_tma, score_cma, score_exam, score_trajectory, has_exam
  OHE fix  : dropped gender_F, disability_N/Y, reference region, raw text cols

  -- Next Steps --------------------------------------------------------------
  Phase 3 : Model training (3 models, cross-val, tuning) -> FinalProject_Phase3.py
{"=" * 80}
""")
print("  Phase 2 complete. Run FinalProject_Phase3.py to continue.")
print("=" * 80)
