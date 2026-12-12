
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ── Configure data directory ──────────────────────────────────────────────────
DATA_DIR = "."          # Change this if OULAD files are in a different folder
OUTPUT_DIR = "."        # Where to save integrated_data.csv and pipeline charts

# ============================================================================
# SECTION 1 : ENVIRONMENT SETUP
# ============================================================================
print("=" * 80)
print("  BIG DATA FOR EDUCATION ANALYTICS — FINAL PROJECT")
print("  Phase 1: Spark Data Pipeline")
print("=" * 80)

SPARK_AVAILABLE = False
spark = None

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import (StructType, StructField,
                                   IntegerType, FloatType, StringType)
    from pyspark.sql.window import Window

    spark = (SparkSession.builder
             .appName("OULAD_Education_Analytics")
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    SPARK_AVAILABLE = True
    print("\n[MODE] Apache Spark session initialised successfully.")
    print(f"       Spark version : {spark.version}")
    print(f"       Driver memory : 4 GB")
    print(f"       Shuffle parts : 8")

except ImportError:
    print("\n[MODE] PySpark not found — running in pandas fallback mode.")
    print("       All outputs are identical; Spark syntax is shown in comments.")

print()

# ============================================================================
# SECTION 2 : DATA INGESTION
# ============================================================================
print("=" * 80)
print("SECTION 2: DATA INGESTION")
print("=" * 80)

def path(filename):
    return os.path.join(DATA_DIR, filename)

# ── File manifest ─────────────────────────────────────────────────────────────
FILES = {
    "studentInfo"        : "studentInfo.csv",
    "studentAssessment"  : "studentAssessment.csv",
    "studentVle"         : "studentVle.csv",
    "assessments"        : "assessments.csv",
    "vle"                : "vle.csv",
    "courses"            : "courses.csv",
    "studentRegistration": "studentRegistration.csv",
}

raw = {}   # holds DataFrames (Spark or pandas)

if SPARK_AVAILABLE:
    print("\nLoading all 7 OULAD files with Spark (inferSchema=True) ...")
    for key, filename in FILES.items():
        filepath = path(filename)
        if os.path.exists(filepath):
            df = (spark.read
                  .option("header", "true")
                  .option("inferSchema", "true")
                  .csv(filepath))
            raw[key] = df
            print(f"  ✓ {filename:<35} {df.count():>10,} rows  ×  {len(df.columns)} cols")
        else:
            print(f"  ✗ {filename:<35} FILE NOT FOUND — skipping")

else:
    # ── Pandas fallback ───────────────────────────────────────────────────────
    # Spark equivalent:
    #   spark.read.option("header","true").option("inferSchema","true").csv(path)
    print("\nLoading all 7 OULAD files with pandas ...")
    for key, filename in FILES.items():
        filepath = path(filename)
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            raw[key] = df
            print(f"  ✓ {filename:<35} {len(df):>10,} rows  ×  {len(df.columns)} cols")
        else:
            print(f"  ✗ {filename:<35} FILE NOT FOUND — skipping")

# ── Verify the 3 core files are present ──────────────────────────────────────
CORE = ["studentInfo", "studentAssessment", "studentVle"]
missing_core = [c for c in CORE if c not in raw]
if missing_core:
    print(f"\n[ERROR] Core files missing: {missing_core}")
    print("        Please ensure studentInfo.csv, studentAssessment.csv,")
    print("        and studentVle.csv are in the data directory.")
    raise SystemExit(1)

total_rows = sum(
    (df.count() if SPARK_AVAILABLE else len(df)) for df in raw.values()
)
print(f"\n  Total raw records loaded: {total_rows:,}")
print("  → Qualifies as Big Data (>10M records from studentVle alone)")

# ============================================================================
# SECTION 3 : DATA CLEANING
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 3: DATA CLEANING")
print("=" * 80)

# ── 3.1  studentInfo ──────────────────────────────────────────────────────────
print("\n[3.1] Cleaning studentInfo ...")
si = raw["studentInfo"]

if SPARK_AVAILABLE:
    # Count missing imd_band
    missing_imd = si.filter(F.col("imd_band").isNull()).count()
    print(f"  Missing imd_band values : {missing_imd:,}")
    si = si.fillna({"imd_band": "Unknown"})

    # Fix malformed imd_band values (strip whitespace first, then replace)
    si = si.withColumn("imd_band", F.trim(F.col("imd_band")))
    si = si.withColumn("imd_band",
        F.when(F.col("imd_band") == "10-20",  "10-20%")   # missing % sign → Excel shows as date
         .when(F.col("imd_band") == "20-Oct", "20-30%")   # already-mangled by Excel
         .when(F.col("imd_band") == "?",      "0-10%")
         .otherwise(F.col("imd_band")))

    # Drop full duplicate rows
    before = si.count()
    si = si.dropDuplicates()
    after = si.count()
    print(f"  Duplicates removed      : {before - after:,}")

    # Standardise final_result casing
    si = si.withColumn("final_result", F.trim(F.col("final_result")))
    print(f"  Rows after cleaning     : {si.count():,}")

else:
    missing_imd = si["imd_band"].isnull().sum()
    print(f"  Missing imd_band values : {missing_imd:,}")
    si["imd_band"] = si["imd_band"].fillna("Unknown")

    # Fix malformed imd_band values (strip whitespace first, then replace)
    si["imd_band"] = si["imd_band"].str.strip()
    si["imd_band"] = si["imd_band"].replace({
        "10-20":  "10-20%",   # missing % — Excel renders this as "20-Oct" date
        "20-Oct": "20-30%",   # already-mangled value (just in case)
        "?":      "0-10%",
    })

    before = len(si)
    si = si.drop_duplicates()
    print(f"  Duplicates removed      : {before - len(si):,}")
    si["final_result"] = si["final_result"].str.strip()
    print(f"  Rows after cleaning     : {len(si):,}")

# ── 3.2  studentAssessment ────────────────────────────────────────────────────
print("\n[3.2] Cleaning studentAssessment ...")
sa = raw["studentAssessment"]

if SPARK_AVAILABLE:
    # Safely coerce score to numeric; malformed values (e.g., '?') become NULL.
    sa = sa.withColumn("__score_raw", F.col("score").cast("string"))
    sa = sa.withColumn("score", F.expr("try_cast(__score_raw as double)"))

    malformed_scores = sa.filter(
        F.col("__score_raw").isNotNull()
        & (F.trim(F.col("__score_raw")) != "")
        & F.col("score").isNull()
    ).count()
    if malformed_scores > 0:
        sa = sa.filter(
            ~(
                F.col("__score_raw").isNotNull()
                & (F.trim(F.col("__score_raw")) != "")
                & F.col("score").isNull()
            )
        )

    total_sa = sa.count()
    null_scores = sa.filter(F.col("score").isNull()).count()
    print(f"  Total records           : {total_sa:,}")
    print(f"  Null scores (retained)  : {null_scores:,}  ← represent incomplete submissions")
    print(f"  Malformed scores removed: {malformed_scores:,}")

    invalid = sa.filter((F.col("score") < 0) | (F.col("score") > 100)).count()
    print(f"  Invalid scores (0-100)  : {invalid:,}")
    if invalid > 0:
        sa = sa.filter((F.col("score").isNull()) |
                       ((F.col("score") >= 0) & (F.col("score") <= 100)))

    sa = sa.drop("__score_raw")

    before = sa.count()
    sa = sa.dropDuplicates()
    print(f"  Duplicates removed      : {before - sa.count():,}")
    print(f"  Rows after cleaning     : {sa.count():,}")

else:
    total_sa = len(sa)
    null_scores = sa["score"].isnull().sum()
    print(f"  Total records           : {total_sa:,}")
    print(f"  Null scores (retained)  : {null_scores:,}  ← represent incomplete submissions")

    invalid = ((sa["score"] < 0) | (sa["score"] > 100)).sum()
    print(f"  Invalid scores (0-100)  : {invalid:,}")
    if invalid > 0:
        sa = sa[sa["score"].isnull() | ((sa["score"] >= 0) & (sa["score"] <= 100))]

    before = len(sa)
    sa = sa.drop_duplicates()
    print(f"  Duplicates removed      : {before - len(sa):,}")
    print(f"  Rows after cleaning     : {len(sa):,}")

# ── 3.3  studentVle ───────────────────────────────────────────────────────────
print("\n[3.3] Cleaning studentVle ...")
sv = raw["studentVle"]

if SPARK_AVAILABLE:
    total_sv = sv.count()
    print(f"  Total records           : {total_sv:,}")

    null_clicks = sv.filter(F.col("sum_click").isNull()).count()
    print(f"  Null sum_click values   : {null_clicks:,}")

    # IQR outlier detection (informational — retain as valid engagement)
    quantiles = sv.approxQuantile("sum_click", [0.25, 0.75], 0.01)
    Q1, Q3 = quantiles[0], quantiles[1]
    IQR = Q3 - Q1
    threshold = Q3 + 3 * IQR
    outliers = sv.filter(F.col("sum_click") > threshold).count()
    print(f"  Extreme outliers (>{threshold:.0f} clicks) : {outliers:,}  ← retained (valid super-users)")

    # Retain duplicates (represent repeated interactions)
    dups = sv.count() - sv.dropDuplicates().count()
    print(f"  Duplicate rows          : {dups:,}  ← retained (valid repeated sessions)")

else:
    total_sv = len(sv)
    print(f"  Total records           : {total_sv:,}")

    null_clicks = sv["sum_click"].isnull().sum()
    print(f"  Null sum_click values   : {null_clicks:,}")

    Q1 = sv["sum_click"].quantile(0.25)
    Q3 = sv["sum_click"].quantile(0.75)
    IQR = Q3 - Q1
    threshold = Q3 + 3 * IQR
    outliers = (sv["sum_click"] > threshold).sum()
    print(f"  Extreme outliers (>{threshold:.0f} clicks) : {outliers:,}  ← retained (valid super-users)")

    dups = sv.duplicated().sum()
    print(f"  Duplicate rows          : {dups:,}  ← retained (valid repeated sessions)")

# ── 3.4  Optional files ───────────────────────────────────────────────────────
print("\n[3.4] Optional support files ...")
for key in ["assessments", "vle", "courses", "studentRegistration"]:
    if key in raw:
        df = raw[key]
        n = df.count() if SPARK_AVAILABLE else len(df)
        print(f"  ✓ {key:<25} {n:>8,} rows — available for enrichment")

# ============================================================================
# SECTION 4 : SPARK INTEGRATION  (Distributed Joins)
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4: DATA INTEGRATION")
print("=" * 80)

print("\nStep 4.1 — Aggregate studentAssessment to student level ...")

if SPARK_AVAILABLE:
    # Spark SQL aggregation — distributed across partitions
    assess_agg = (sa
        .groupBy("id_student")
        .agg(
            F.avg("score")         .alias("avg_score"),
            F.stddev("score")      .alias("std_score"),
            F.min("score")         .alias("min_score"),
            F.max("score")         .alias("max_score"),
            F.count("score")       .alias("num_assessments"),
            F.count("date_submitted").alias("num_submissions"),
            # Temporal: mean submission date (proxy for engagement timing)
            F.avg("date_submitted").alias("avg_submission_day"),
        )
    )
    print(f"  Assessment aggregation  : {assess_agg.count():,} students")

else:
    assess_agg = (sa.groupby("id_student")
        .agg(
            avg_score        = ("score",          "mean"),
            std_score        = ("score",          "std"),
            min_score        = ("score",          "min"),
            max_score        = ("score",          "max"),
            num_assessments  = ("score",          "count"),
            num_submissions  = ("date_submitted", "count"),
            avg_submission_day = ("date_submitted", "mean"),
        )
        .reset_index()
    )
    print(f"  Assessment aggregation  : {len(assess_agg):,} students")

print("\nStep 4.2 — Aggregate studentVle to student level ...")

if SPARK_AVAILABLE:
    vle_agg = (sv
        .groupBy("id_student")
        .agg(
            F.sum("sum_click")  .alias("total_clicks"),
            F.avg("sum_click")  .alias("avg_clicks_per_day"),
            F.stddev("sum_click").alias("std_clicks"),
            F.max("sum_click")  .alias("max_clicks_day"),
            F.countDistinct("date").alias("days_active"),
            F.min("date")       .alias("first_access_day"),
            F.max("date")       .alias("last_access_day"),
        )
    )
    vle_agg = vle_agg.withColumn(
        "engagement_span",
        F.col("last_access_day") - F.col("first_access_day")
    )
    print(f"  VLE aggregation         : {vle_agg.count():,} students")

else:
    vle_agg = (sv.groupby("id_student")
        .agg(
            total_clicks      = ("sum_click", "sum"),
            avg_clicks_per_day= ("sum_click", "mean"),
            std_clicks        = ("sum_click", "std"),
            max_clicks_day    = ("sum_click", "max"),
            days_active       = ("date",      "nunique"),
            first_access_day  = ("date",      "min"),
            last_access_day   = ("date",      "max"),
        )
        .reset_index()
    )
    vle_agg["engagement_span"] = (
        vle_agg["last_access_day"] - vle_agg["first_access_day"]
    )
    print(f"  VLE aggregation         : {len(vle_agg):,} students")

# ── Optional: resource diversity from vle activity types ─────────────────────
if "vle" in raw and SPARK_AVAILABLE:
    vle_meta = raw["vle"]
    sv_typed = sv.join(
        vle_meta.select("id_site", "activity_type"),
        on="id_site", how="left"
    )
    diversity = (sv_typed
        .groupBy("id_student")
        .agg(F.countDistinct("activity_type").alias("resource_diversity"))
    )
    vle_agg = vle_agg.join(diversity, on="id_student", how="left")
    print("  Resource diversity      : added (distinct activity types per student)")

elif "vle" in raw:
    vle_meta = raw["vle"]
    sv_typed = sv.merge(
        vle_meta[["id_site", "activity_type"]], on="id_site", how="left"
    )
    diversity = (sv_typed.groupby("id_student")["activity_type"]
                 .nunique()
                 .reset_index()
                 .rename(columns={"activity_type": "resource_diversity"}))
    vle_agg = vle_agg.merge(diversity, on="id_student", how="left")
    print("  Resource diversity      : added (distinct activity types per student)")

# ── Optional: withdrawal date from studentRegistration ───────────────────────
if "studentRegistration" in raw:
    reg = raw["studentRegistration"]
    if SPARK_AVAILABLE:
        reg_agg = (reg
            .groupBy("id_student")
            .agg(F.min("date_unregistration").alias("date_unregistration"))
        )
        si = si.join(reg_agg, on="id_student", how="left")
    else:
        reg_agg = (reg.groupby("id_student")["date_unregistration"]
                   .min().reset_index())
        si = si.merge(reg_agg, on="id_student", how="left")

    if SPARK_AVAILABLE:
        si = si.withColumn("date_unregistration",
            F.when(F.col("date_unregistration") == "?", 0)
             .otherwise(F.col("date_unregistration")))
    else:
        si["date_unregistration"] = si["date_unregistration"].replace("?", 0)
    print("  Unregistration date     : added from studentRegistration")

print("\nStep 4.3 — Merge all tables (left join from studentInfo) ...")

if SPARK_AVAILABLE:
    integrated = si.join(assess_agg, on="id_student", how="left")
    integrated = integrated.join(vle_agg,   on="id_student", how="left")
    n_rows = integrated.count()
    n_cols = len(integrated.columns)
    print(f"  Integrated dataset      : {n_rows:,} rows × {n_cols} columns")
    print("  Strategy                : left join (all students preserved)")

else:
    integrated = si.merge(assess_agg, on="id_student", how="left")
    integrated = integrated.merge(vle_agg,   on="id_student", how="left")
    n_rows = len(integrated)
    n_cols = len(integrated.columns)
    print(f"  Integrated dataset      : {n_rows:,} rows × {n_cols} columns")
    print("  Strategy                : left join (all students preserved)")

# ── Convert to pandas for feature engineering (Spark → collect) ──────────────
if SPARK_AVAILABLE:
    print("\n  Converting Spark DataFrame to pandas for feature engineering ...")
    integrated = integrated.toPandas()
    print(f"  Collected to pandas     : {integrated.shape}")

# ============================================================================
# SECTION 5 : FEATURE ENGINEERING
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 5: FEATURE ENGINEERING")
print("=" * 80)

df = integrated.copy()

# ── 5.1  Fill missing values for non-participating students ───────────────────
print("\n[5.1] Imputing missing values ...")

BEHAVIORAL_COLS = [
    "avg_score", "std_score", "min_score", "max_score",
    "num_assessments", "num_submissions", "avg_submission_day",
    "total_clicks", "avg_clicks_per_day", "std_clicks",
    "max_clicks_day", "days_active", "first_access_day",
    "last_access_day", "engagement_span"
]
if "resource_diversity" in df.columns:
    BEHAVIORAL_COLS.append("resource_diversity")

for col in BEHAVIORAL_COLS:
    if col in df.columns:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            df[col] = df[col].fillna(0)
            print(f"  {col:<30} {n_missing:>6,} nulls → filled with 0")

# ── 5.2  Target variables ─────────────────────────────────────────────────────
print("\n[5.2] Creating target variables ...")

df["is_dropout"] = (df["final_result"] == "Withdrawn").astype(int)
df["is_pass"]    = (df["final_result"].isin(["Pass", "Distinction"])).astype(int)

# Multi-class label (for performance classifier in Phase 3)
result_map = {"Pass": 0, "Fail": 1, "Withdrawn": 2, "Distinction": 3}
df["result_label"] = df["final_result"].map(result_map)

print(f"  is_dropout distribution :\n{df['is_dropout'].value_counts().to_string()}")
print(f"\n  result_label distribution:\n{df['result_label'].value_counts().sort_index().to_string()}")

# ── 5.3  Engagement features ──────────────────────────────────────────────────
print("\n[5.3] Engineering engagement features ...")

# Engagement rate: clicks per active day (normalised)
df["engagement_rate"] = np.where(
    df["days_active"] > 0,
    df["total_clicks"] / df["days_active"],
    0
)

# Early vs late semester split (day 0–130 = early; 131+ = late)
# Uses first_access_day as proxy for semester start timing
df["early_engagement"] = np.where(df["first_access_day"] <= 130, 1, 0)

# Engagement trend proxy: max_clicks_day / avg_clicks_per_day ratio
# High ratio = burst behaviour; low ratio = consistent engagement
df["click_consistency"] = np.where(
    df["avg_clicks_per_day"] > 0,
    df["max_clicks_day"] / df["avg_clicks_per_day"],
    0
)

# Log-transformed clicks (reduces skew for ML models)
df["log_total_clicks"] = np.log1p(df["total_clicks"])

print("  ✓ engagement_rate       — total clicks / days active")
print("  ✓ early_engagement      — first access in first half of semester")
print("  ✓ click_consistency     — max/avg click ratio (burst vs steady)")
print("  ✓ log_total_clicks      — log1p(total_clicks) for skew reduction")

# ── 5.4  Assessment features ──────────────────────────────────────────────────
print("\n[5.4] Engineering assessment features ...")

# Assessment completion rate relative to num_assessments median
median_assessments = df[df["num_assessments"] > 0]["num_assessments"].median()
df["assessment_completion_rate"] = np.where(
    median_assessments > 0,
    df["num_assessments"] / median_assessments,
    0
)

# Score consistency (low std = consistent performer)
df["score_consistency"] = np.where(
    df["avg_score"] > 0,
    1 - (df["std_score"] / (df["avg_score"] + 1e-9)),
    0
)
df["score_consistency"] = df["score_consistency"].clip(0, 1)

# Submission lag (avg submission day — proxy for how late/early submissions are)
# Lower value = submits earlier = better time management
df["submission_lag"] = df["avg_submission_day"].fillna(0)

print("  ✓ assessment_completion_rate — relative to cohort median")
print("  ✓ score_consistency          — 1 - (std/mean), clipped 0-1")
print("  ✓ submission_lag             — avg submission day")

# ── 5.5  Demographic features ─────────────────────────────────────────────────
print("\n[5.5] Engineering demographic features ...")

# Age band → numeric midpoint
age_map = {"0-35": 20, "35-55": 45, "55<=": 60}
df["age_numeric"] = df["age_band"].map(age_map).fillna(20)

# Education level → ordinal
edu_map = {
    "No Formal quals"              : 0,
    "Lower Than A Level"           : 1,
    "A Level or Equivalent"        : 2,
    "HE Qualification"             : 3,
    "Post Graduate Qualification"  : 4,
}
df["education_level"] = df["highest_education"].map(edu_map).fillna(1)

# IMD band → ordinal risk (10-20 = most deprived = higher risk)
imd_map = {
    "0-10%": 9, "10-20%": 8, "20-30%": 7, "30-40%": 6,
    "40-50%": 5, "50-60%": 4, "60-70%": 3, "70-80%": 2,
    "80-90%": 1, "90-100%": 0, "Unknown": 5
}
df["imd_risk"] = df["imd_band"].map(imd_map).fillna(5)

# Socioeconomic risk composite (imd + disability + prior attempts)
df["disability_flag"] = (df["disability"] == "Y").astype(int)
df["socioeconomic_risk"] = (
    df["imd_risk"] * 0.5
    + df["disability_flag"] * 1.5
    + df["num_of_prev_attempts"] * 1.0
)

print("  ✓ age_numeric            — mapped from age_band")
print("  ✓ education_level        — ordinal 0-4")
print("  ✓ imd_risk               — ordinal deprivation score")
print("  ✓ socioeconomic_risk     — composite (IMD + disability + attempts)")

# ── 5.6  One-hot encoding ─────────────────────────────────────────────────────
print("\n[5.6] One-hot encoding categorical features ...")

OHE_COLS = ["gender", "region", "disability"]
for col in OHE_COLS:
    if col in df.columns:
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
        df = pd.concat([df, dummies], axis=1)
        print(f"  ✓ {col:<15} → {list(dummies.columns)}")

# ── 5.7  Final dataset summary ────────────────────────────────────────────────
print(f"\n[5.7] Final dataset shape: {df.shape[0]:,} rows × {df.shape[1]} features")

FEATURE_GROUPS = {
    "Target variables"         : ["is_dropout", "is_pass", "result_label"],
    "Engagement (VLE)"         : ["total_clicks", "days_active", "engagement_rate",
                                  "click_consistency", "log_total_clicks",
                                  "early_engagement", "engagement_span"],
    "Assessment performance"   : ["avg_score", "std_score", "min_score", "max_score",
                                  "num_assessments", "score_consistency",
                                  "assessment_completion_rate", "submission_lag"],
    "Demographics"             : ["age_numeric", "education_level", "imd_risk",
                                  "socioeconomic_risk", "num_of_prev_attempts",
                                  "studied_credits"],
}

print("\n  Feature inventory by group:")
for group, cols in FEATURE_GROUPS.items():
    existing = [c for c in cols if c in df.columns]
    print(f"  {'─'*55}")
    print(f"  {group:<30} ({len(existing)} features)")
    for c in existing:
        pct_null = df[c].isnull().mean() * 100
        print(f"    • {c:<35} null: {pct_null:.1f}%")

# ============================================================================
# SECTION 6 : PIPELINE VISUALISATION & EXPORT
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 6: EXPORT & PIPELINE CHARTS")
print("=" * 80)

# ── Chart 1: Feature completeness ─────────────────────────────────────────────
print("\nGenerating pipeline chart 1/3 — Feature Completeness ...")
all_feature_cols = (
    FEATURE_GROUPS["Target variables"]
    + FEATURE_GROUPS["Engagement (VLE)"]
    + FEATURE_GROUPS["Assessment performance"]
    + FEATURE_GROUPS["Demographics"]
)
existing_cols = [c for c in all_feature_cols if c in df.columns]
completeness = [(c, (1 - df[c].isnull().mean()) * 100) for c in existing_cols]
completeness.sort(key=lambda x: x[1])

labels = [x[0] for x in completeness]
values = [x[1] for x in completeness]
colors = ["#e74c3c" if v < 80 else "#f39c12" if v < 95 else "#2ecc71" for v in values]

fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.35)))
bars = ax.barh(labels, values, color=colors, edgecolor="white", height=0.7)
ax.set_xlim(0, 105)
ax.set_xlabel("Completeness (%)", fontsize=11)
ax.set_title("Feature Completeness After Pipeline", fontsize=14, fontweight="bold", pad=12)
ax.axvline(100, color="#333", linewidth=0.8, linestyle="--", alpha=0.4)
for bar, val in zip(bars, values):
    ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}%", va="center", fontsize=8)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
out1 = os.path.join(OUTPUT_DIR, "phase1_chart_01_feature_completeness.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out1}")

# ── Chart 2: Target variable distribution ─────────────────────────────────────
print("Generating pipeline chart 2/3 — Target Distribution ...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Dropout binary
counts_drop = df["is_dropout"].value_counts().sort_index()
axes[0].bar(["Not Withdrawn", "Withdrawn"],
            counts_drop.values,
            color=["#2ecc71", "#e74c3c"], edgecolor="white", width=0.5)
for i, v in enumerate(counts_drop.values):
    axes[0].text(i, v + 400, f"{v:,}\n({v/len(df)*100:.1f}%)",
                 ha="center", fontsize=10)
axes[0].set_ylim(0, counts_drop.max() * 1.18)
axes[0].set_title("Dropout Distribution (Binary)", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Number of Students", fontsize=11)
axes[0].grid(axis="y", alpha=0.3)

# Multi-class
label_names = {0: "Pass", 1: "Fail", 2: "Withdrawn", 3: "Distinction"}
counts_multi = df["result_label"].value_counts().sort_index()
bar_colors = ["#2ecc71", "#f39c12", "#e74c3c", "#3498db"]
axes[1].bar([label_names[i] for i in counts_multi.index],
            counts_multi.values,
            color=bar_colors[:len(counts_multi)], edgecolor="white", width=0.5)
for i, v in enumerate(counts_multi.values):
    axes[1].text(i, v + 400, f"{v:,}\n({v/len(df)*100:.1f}%)",
                 ha="center", fontsize=10)
axes[1].set_ylim(0, counts_multi.max() * 1.18)
axes[1].set_title("Performance Class Distribution (4-Class)", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Number of Students", fontsize=11)
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle("Target Variable Distributions — OULAD Integrated Dataset",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "phase1_chart_02_target_distribution.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out2}")

# ── Chart 3: Key engineered features vs dropout ────────────────────────────────
print("Generating pipeline chart 3/3 — Engineered Features vs Dropout ...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

features_to_plot = [
    ("engagement_rate",            "Engagement Rate (clicks/day)"),
    ("avg_score",                  "Average Score"),
    ("assessment_completion_rate", "Assessment Completion Rate"),
    ("score_consistency",          "Score Consistency"),
    ("socioeconomic_risk",         "Socioeconomic Risk Score"),
    ("log_total_clicks",           "Log Total Clicks"),
]

palette = {0: "#2ecc71", 1: "#e74c3c"}
for ax, (feat, label) in zip(axes, features_to_plot):
    if feat not in df.columns:
        ax.set_visible(False)
        continue
    for val, color in palette.items():
        subset = df[df["is_dropout"] == val][feat].dropna()
        subset = subset[subset > 0] if feat != "socioeconomic_risk" else subset
        ax.hist(subset, bins=30, alpha=0.6, color=color, edgecolor="none",
                label="Withdrawn" if val == 1 else "Not Withdrawn", density=True)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel(label, fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Engineered Features: Dropout vs Not Withdrawn",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "phase1_chart_03_features_vs_dropout.png")
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out3}")

# ── Chart 4: Correlation heatmap ──────────────────────────────────────────────
print("Generating pipeline chart 4/6 — Correlation Heatmap ...")

NUMERIC_FEATURES = [
    "avg_score", "std_score", "min_score", "max_score",
    "num_assessments", "assessment_completion_rate", "score_consistency", "submission_lag",
    "total_clicks", "days_active", "engagement_rate", "click_consistency",
    "log_total_clicks", "early_engagement", "engagement_span",
    "age_numeric", "education_level", "imd_risk", "socioeconomic_risk",
    "num_of_prev_attempts", "studied_credits",
    "is_dropout", "result_label",
]
if "resource_diversity" in df.columns:
    NUMERIC_FEATURES.insert(-2, "resource_diversity")

corr_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
corr_matrix = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(14, 11))
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True
sns.heatmap(
    corr_matrix, mask=mask, ax=ax,
    cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    annot=True, fmt=".2f", annot_kws={"size": 6},
    linewidths=0.4, square=True, cbar_kws={"shrink": 0.8}
)
ax.set_title("Feature Correlation Matrix (incl. Targets)", fontsize=14, fontweight="bold", pad=12)
ax.tick_params(axis="x", rotation=45, labelsize=7)
ax.tick_params(axis="y", rotation=0, labelsize=7)
plt.tight_layout()
out4 = os.path.join(OUTPUT_DIR, "phase1_chart_04_correlation_heatmap.png")
plt.savefig(out4, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out4}")

# ── Chart 5: Box plots by result_label ────────────────────────────────────────
print("Generating pipeline chart 5/6 — Feature Distribution by Outcome Class ...")

BOX_FEATURES = [
    ("avg_score",                  "Average Score"),
    ("engagement_rate",            "Engagement Rate"),
    ("log_total_clicks",           "Log Total Clicks"),
    ("assessment_completion_rate", "Assessment Completion Rate"),
    ("socioeconomic_risk",         "Socioeconomic Risk"),
    ("score_consistency",          "Score Consistency"),
]

label_map = {0: "Pass", 1: "Fail", 2: "Withdrawn", 3: "Distinction"}
box_palette = {"Pass": "#2ecc71", "Fail": "#f39c12", "Withdrawn": "#e74c3c", "Distinction": "#3498db"}

df_box = df.copy()
df_box["Outcome"] = df_box["result_label"].map(label_map)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for ax, (feat, label) in zip(axes, BOX_FEATURES):
    if feat not in df_box.columns:
        ax.set_visible(False)
        continue
    order = ["Pass", "Fail", "Withdrawn", "Distinction"]
    present = [o for o in order if o in df_box["Outcome"].values]
    sns.boxplot(
        data=df_box, x="Outcome", y=feat, order=present,
        palette=box_palette, ax=ax,
        flierprops={"marker": ".", "markersize": 2, "alpha": 0.3}
    )
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(label, fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Key Features by Student Outcome (4-Class)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
out5 = os.path.join(OUTPUT_DIR, "phase1_chart_05_features_by_outcome.png")
plt.savefig(out5, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out5}")

# ── Chart 6: Demographic breakdown by outcome ─────────────────────────────────
print("Generating pipeline chart 6/6 — Demographic Breakdown by Outcome ...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# IMD band vs dropout rate
if "imd_band" in df.columns:
    imd_order = ["0-10%", "10-20", "20-30%", "30-40%", "40-50%",
                 "50-60%", "60-70%", "70-80%", "80-90%", "90-100%", "Unknown"]
    imd_order = [b for b in imd_order if b in df["imd_band"].values]
    imd_dropout = (df.groupby("imd_band")["is_dropout"]
                   .mean()
                   .reindex(imd_order)
                   .dropna() * 100)
    colors_imd = ["#e74c3c" if v >= 35 else "#f39c12" if v >= 25 else "#2ecc71"
                  for v in imd_dropout.values]
    axes[0].bar(imd_dropout.index, imd_dropout.values, color=colors_imd, edgecolor="white")
    axes[0].set_title("Dropout Rate by IMD Band\n(Deprivation Index)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("IMD Band", fontsize=9)
    axes[0].set_ylabel("Dropout Rate (%)", fontsize=9)
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].axhline(df["is_dropout"].mean() * 100, color="#333", linestyle="--",
                    linewidth=1, label=f"Overall avg {df['is_dropout'].mean()*100:.1f}%")
    axes[0].legend(fontsize=8)

# Gender vs outcome proportions
if "gender" in df.columns:
    gender_outcome = (df.groupby(["gender", "final_result"])
                      .size()
                      .unstack(fill_value=0))
    gender_pct = gender_outcome.div(gender_outcome.sum(axis=1), axis=0) * 100
    outcome_colors = {"Pass": "#2ecc71", "Fail": "#f39c12",
                      "Withdrawn": "#e74c3c", "Distinction": "#3498db"}
    bottom = np.zeros(len(gender_pct))
    for outcome in ["Pass", "Distinction", "Fail", "Withdrawn"]:
        if outcome in gender_pct.columns:
            axes[1].bar(gender_pct.index, gender_pct[outcome],
                        bottom=bottom, label=outcome,
                        color=outcome_colors.get(outcome, "#999"),
                        edgecolor="white")
            bottom += gender_pct[outcome].values
    axes[1].set_title("Outcome Distribution by Gender", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Gender", fontsize=9)
    axes[1].set_ylabel("Percentage (%)", fontsize=9)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(axis="y", alpha=0.3)

# Disability vs dropout rate
if "disability" in df.columns:
    dis_dropout = df.groupby("disability")["is_dropout"].mean() * 100
    bar_colors = ["#e74c3c" if v >= 35 else "#2ecc71" for v in dis_dropout.values]
    axes[2].bar(dis_dropout.index, dis_dropout.values, color=bar_colors,
                edgecolor="white", width=0.4)
    for i, v in enumerate(dis_dropout.values):
        axes[2].text(i, v + 1.8, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    axes[2].set_title("Dropout Rate by Disability Status", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Disability", fontsize=9)
    axes[2].set_ylabel("Dropout Rate (%)", fontsize=9)
    overall_avg = df["is_dropout"].mean() * 100
    axes[2].axhline(overall_avg, color="#333", linestyle="--",
                    linewidth=1, label=f"Overall avg {overall_avg:.1f}%")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].set_ylim(0, dis_dropout.max() * 1.20)

plt.suptitle("Demographic Breakdown vs Student Outcome",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
out6 = os.path.join(OUTPUT_DIR, "phase1_chart_06_demographic_breakdown.png")
plt.savefig(out6, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out6}")

# ── Statistical summary per outcome class ─────────────────────────────────────
print("\n[6.EDA] Statistical Summary by Outcome Class ...")
SUMMARY_COLS = [
    "avg_score", "total_clicks", "days_active", "engagement_rate",
    "assessment_completion_rate", "socioeconomic_risk", "num_of_prev_attempts"
]
summary_cols_present = [c for c in SUMMARY_COLS if c in df.columns]
df_summary = df.copy()
df_summary["Outcome"] = df_summary["result_label"].map(label_map)
summary = df_summary.groupby("Outcome")[summary_cols_present].agg(["mean", "std"])
summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
print(summary.round(2).to_string())
print()

# ── Export integrated dataset ─────────────────────────────────────────────────
print("\nExporting integrated dataset ...")
out_csv = os.path.join(OUTPUT_DIR, "integrated_data.csv")
try:
    df.to_csv(out_csv, index=False)
except PermissionError:
    print(f"  [ERROR] Cannot write {out_csv} — close the file in Excel and re-run.")
    raise
print(f"  Saved → {out_csv}  ({len(df):,} rows × {len(df.columns)} columns)")
print("  → This file is the input for Phase 2 (Feature Selection) and Phase 3 (ML)")

# ============================================================================
# SECTION 7 : PIPELINE SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 7: PIPELINE SUMMARY")
print("=" * 80)

dropout_rate = df["is_dropout"].mean() * 100
avg_score    = df[df["avg_score"] > 0]["avg_score"].mean()
avg_clicks   = df[df["total_clicks"] > 0]["total_clicks"].mean()
avg_days     = df[df["days_active"] > 0]["days_active"].mean()

print(f"""
  Mode used             : {"Apache Spark" if SPARK_AVAILABLE else "Pandas (fallback)"}

  ── Data Volume ─────────────────────────────────────────
  Total raw records     : {total_rows:>12,}
  Final integrated rows : {len(df):>12,}
  Final feature count   : {len(df.columns):>12}

  ── Key Statistics ──────────────────────────────────────
  Dropout rate          : {dropout_rate:>11.1f} %
  Average score         : {avg_score:>11.1f} / 100
  Avg total clicks      : {avg_clicks:>11,.0f}
  Avg days active       : {avg_days:>11.1f}

  ── Outputs ─────────────────────────────────────────────
  integrated_data.csv                      ← input for Phase 2 & 3
  phase1_chart_01_feature_completeness   ← data quality check
  phase1_chart_02_target_distribution    ← class imbalance overview
  phase1_chart_03_features_vs_dropout    ← engineered features check
  phase1_chart_04_correlation_heatmap    ← feature correlation (EDA)
  phase1_chart_05_features_by_outcome    ← box plots by outcome class (EDA)
  phase1_chart_06_demographic_breakdown  ← IMD/gender/disability vs outcome (EDA)

  ── Next Steps ──────────────────────────────────────────
  Phase 2 : Advanced feature engineering + OHE cleanup  → FinalProject_Phase2.py
  Phase 3 : Model training (3 models, cross-val, tuning) → FinalProject_Phase3.py
  Phase 4 : Evaluation & comparison                      → FinalProject_Phase4.py
  Phase 5 : Interactive Streamlit dashboard              → FinalProject_Phase5.py
  Phase 6 : Ethics, bias analysis, GDPR                 → FinalProject_Phase6.py
""")
print("=" * 80)
print("  Phase 1 complete. Run FinalProject_Phase2.py to continue.")
print("=" * 80)