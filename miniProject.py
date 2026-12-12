import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("OPEN UNIVERSITY LEARNING ANALYTICS DATASET (OULAD)")
print("Data Preprocessing & Exploratory Data Analysis Pipeline")
print("="*80)

# ============================================================================
# STEP 1: DATA LOADING
# ============================================================================
print("\n" + "="*80)
print("STEP 1: DATA LOADING")
print("="*80)

# Load the three core datasets
print("\nLoading datasets...")
try:
    # Replace these paths with your actual file paths
    student_info = pd.read_csv('studentInfo.csv')
    student_assessment = pd.read_csv('studentAssessment.csv')
    student_vle = pd.read_csv('studentVle.csv')
    
    print(f"✓ studentInfo loaded: {student_info.shape}")
    print(f"✓ studentAssessment loaded: {student_assessment.shape}")
    print(f"✓ studentVle loaded: {student_vle.shape}")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please ensure CSV files are in the same directory as this script")
    exit()

# ============================================================================
# STEP 2: DATA CLEANING
# ============================================================================
print("\n" + "="*80)
print("STEP 2: DATA CLEANING")
print("="*80)

# 2.1 Handle Missing Values
print("\n2.1 Checking for Missing Values...")
print("\nstudentInfo missing values:")
print(student_info.isnull().sum())

print("\nstudentAssessment missing values:")
print(student_assessment.isnull().sum())

print("\nstudentVle missing values:")
print(student_vle.isnull().sum())

# Handle missing values in studentInfo
if student_info['imd_band'].isnull().sum() > 0:
    print(f"\nFilling {student_info['imd_band'].isnull().sum()} missing imd_band values with 'Unknown'")
    student_info['imd_band'].fillna('Unknown', inplace=True)

# 2.2 Handle Duplicates
print("\n2.2 Checking for Duplicates...")
duplicates_info = student_info.duplicated().sum()
duplicates_assessment = student_assessment.duplicated().sum()
duplicates_vle = student_vle.duplicated().sum()

print(f"studentInfo duplicates: {duplicates_info}")
print(f"studentAssessment duplicates: {duplicates_assessment}")
print(f"studentVle duplicates: {duplicates_vle}")

if duplicates_info > 0:
    student_info.drop_duplicates(inplace=True)
    print(f"Removed {duplicates_info} duplicate rows from studentInfo")

if duplicates_assessment > 0:
    student_assessment.drop_duplicates(inplace=True)
    print(f"Removed {duplicates_assessment} duplicate rows from studentAssessment")

# 2.3 Handle Noisy Data (Outliers)
print("\n2.3 Detecting Outliers in Assessment Scores...")

# Check for invalid scores (should be 0-100)
invalid_scores = student_assessment[(student_assessment['score'] < 0) | 
                                    (student_assessment['score'] > 100)]
print(f"Invalid scores found: {len(invalid_scores)}")

if len(invalid_scores) > 0:
    print(f"Removing {len(invalid_scores)} rows with invalid scores")
    student_assessment = student_assessment[
        (student_assessment['score'] >= 0) & 
        (student_assessment['score'] <= 100)
    ]

# Detect outliers using IQR method for sum_click in studentVle
Q1 = student_vle['sum_click'].quantile(0.25)
Q3 = student_vle['sum_click'].quantile(0.75)
IQR = Q3 - Q1
outlier_threshold = Q3 + 3 * IQR  # Using 3*IQR for extreme outliers

outliers = student_vle[student_vle['sum_click'] > outlier_threshold]
print(f"\nExtreme outliers in sum_click (>{outlier_threshold:.0f}): {len(outliers)}")
print(f"Keeping outliers as they represent valid high-engagement students")

# 2.4 Data Type Validation
print("\n2.4 Validating Data Types...")
print("\nstudentInfo data types:")
print(student_info.dtypes)

# ============================================================================
# STEP 3: DATA INTEGRATION
# ============================================================================
print("\n" + "="*80)
print("STEP 3: DATA INTEGRATION")
print("="*80)

# 3.1 Schema Mapping
print("\n3.1 Schema Mapping - Common Key: id_student")
print(f"Unique students in studentInfo: {student_info['id_student'].nunique()}")
print(f"Unique students in studentAssessment: {student_assessment['id_student'].nunique()}")
print(f"Unique students in studentVle: {student_vle['id_student'].nunique()}")

# 3.2 Create aggregated features from studentAssessment
print("\n3.2 Aggregating Assessment Data...")
assessment_agg = student_assessment.groupby('id_student').agg({
    'score': ['mean', 'std', 'min', 'max', 'count'],
    'date_submitted': 'count'
}).reset_index()

assessment_agg.columns = ['id_student', 'avg_score', 'std_score', 
                          'min_score', 'max_score', 'num_assessments', 
                          'num_submissions']
print(f"Assessment aggregation complete: {assessment_agg.shape}")

# 3.3 Create aggregated features from studentVle
print("\n3.3 Aggregating VLE Interaction Data...")
vle_agg = student_vle.groupby('id_student').agg({
    'sum_click': ['sum', 'mean', 'std', 'max'],
    'date': ['count', 'min', 'max']
}).reset_index()

vle_agg.columns = ['id_student', 'total_clicks', 'avg_clicks_per_day', 
                   'std_clicks', 'max_clicks_day', 'days_active', 
                   'first_access_day', 'last_access_day']

# Calculate engagement span
vle_agg['engagement_span'] = vle_agg['last_access_day'] - vle_agg['first_access_day']
print(f"VLE aggregation complete: {vle_agg.shape}")

# 3.4 Merge all datasets
print("\n3.4 Merging Datasets...")
# Merge studentInfo with assessment aggregation
integrated_data = student_info.merge(assessment_agg, on='id_student', how='left')
print(f"After merging with assessments: {integrated_data.shape}")

# Merge with VLE aggregation
integrated_data = integrated_data.merge(vle_agg, on='id_student', how='left')
print(f"After merging with VLE data: {integrated_data.shape}")

print(f"\n✓ Integration complete! Final dataset shape: {integrated_data.shape}")

# ============================================================================
# STEP 4: DATA TRANSFORMATION
# ============================================================================
print("\n" + "="*80)
print("STEP 4: DATA TRANSFORMATION")
print("="*80)

# 4.1 Feature Engineering
print("\n4.1 Feature Engineering...")

# Create binary target variable for dropout prediction
integrated_data['is_dropout'] = (integrated_data['final_result'] == 'Withdrawn').astype(int)
integrated_data['is_pass'] = (integrated_data['final_result'] == 'Pass').astype(int)

# Calculate engagement rate (clicks per day active)
integrated_data['engagement_rate'] = (
    integrated_data['total_clicks'] / integrated_data['days_active']
).fillna(0)

# Calculate assessment completion rate
integrated_data['assessment_variance'] = integrated_data['std_score'].fillna(0)

# Create age group categories
integrated_data['age_numeric'] = integrated_data['age_band'].map({
    '0-35': 20, '35-55': 45, '55<=': 60
})

# Create education level numeric
education_map = {
    'No Formal quals': 0,
    'Lower Than A Level': 1,
    'A Level or Equivalent': 2,
    'HE Qualification': 3,
    'Post Graduate Qualification': 4
}
integrated_data['education_level'] = integrated_data['highest_education'].map(education_map)

print(f"✓ Created new features:")
print(f"  - is_dropout, is_pass (target variables)")
print(f"  - engagement_rate")
print(f"  - age_numeric")
print(f"  - education_level")

# 4.2 Handle Missing Values in Integrated Dataset
print("\n4.2 Handling Missing Values in Integrated Dataset...")
missing_summary = integrated_data.isnull().sum()
missing_summary = missing_summary[missing_summary > 0]
print(f"\nMissing values after integration:")
print(missing_summary)

# Fill missing assessment scores with 0 (students who didn't take assessments)
assessment_cols = ['avg_score', 'std_score', 'min_score', 'max_score', 
                   'num_assessments', 'num_submissions']
for col in assessment_cols:
    if col in integrated_data.columns:
        integrated_data[col].fillna(0, inplace=True)

# Fill missing VLE data with 0 (students who didn't engage)
vle_cols = ['total_clicks', 'avg_clicks_per_day', 'std_clicks', 
            'max_clicks_day', 'days_active', 'engagement_rate']
for col in vle_cols:
    if col in integrated_data.columns:
        integrated_data[col].fillna(0, inplace=True)

print("✓ Filled missing values with 0 for non-participating students")

# 4.3 Encoding Categorical Variables
print("\n4.3 Encoding Categorical Variables...")
# One-hot encoding for selected categorical features
categorical_cols = ['gender', 'region', 'disability']
integrated_encoded = pd.get_dummies(integrated_data, columns=categorical_cols, 
                                    prefix=categorical_cols, drop_first=True)
print(f"✓ One-hot encoded: {categorical_cols}")
print(f"New dataset shape: {integrated_encoded.shape}")

# Save cleaned and integrated data
print("\n4.4 Saving Processed Data...")
integrated_data.to_csv('integrated_student_data.csv', index=False)
print("✓ Saved to 'integrated_student_data.csv'")

# ============================================================================
# STEP 5: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "="*80)
print("STEP 5: EXPLORATORY DATA ANALYSIS")
print("="*80)

# 5.1 Basic Statistics
print("\n5.1 Basic Statistics of Integrated Dataset")
print("\nDataset Shape:", integrated_data.shape)
print("\nFirst few rows:")
print(integrated_data.head())

print("\nNumerical Features Summary:")
numerical_cols = integrated_data.select_dtypes(include=[np.number]).columns
print(integrated_data[numerical_cols].describe())

print("\nCategorical Features Distribution:")
categorical_features = ['gender', 'region', 'highest_education', 
                        'disability', 'final_result']
for col in categorical_features:
    if col in integrated_data.columns:
        print(f"\n{col}:")
        print(integrated_data[col].value_counts())

# 5.2 Target Variable Analysis
print("\n5.2 Target Variable Analysis")
print("\nFinal Result Distribution:")
print(integrated_data['final_result'].value_counts())
print("\nDropout Rate:", f"{integrated_data['is_dropout'].mean()*100:.2f}%")
print("Pass Rate:", f"{integrated_data['is_pass'].mean()*100:.2f}%")

# 5.3 Correlation Analysis
print("\n5.3 Correlation Analysis")
correlation_cols = ['avg_score', 'num_assessments', 'total_clicks', 
                   'days_active', 'engagement_rate', 'studied_credits',
                   'num_of_prev_attempts', 'is_dropout']
correlation_cols = [col for col in correlation_cols if col in integrated_data.columns]
correlation_matrix = integrated_data[correlation_cols].corr()
print("\nTop correlations with dropout:")
dropout_corr = correlation_matrix['is_dropout'].sort_values(ascending=False)
print(dropout_corr)

# ============================================================================
# STEP 6: VISUALIZATIONS
# ============================================================================
print("\n" + "="*80)
print("STEP 6: CREATING VISUALIZATIONS")
print("="*80)

# 6.1 Distribution of Final Results
print("\nGenerating visualization 1/12: Distribution of Final Results...")
plt.figure(figsize=(10, 8))
result_counts = integrated_data['final_result'].value_counts()
colors = ['#2ecc71', '#e74c3c', '#f39c12', '#95a5a6']
plt.pie(result_counts.values, labels=result_counts.index, autopct='%1.1f%%',
        startangle=90, colors=colors)
plt.title('Distribution of Final Results', fontsize=16, fontweight='bold')
plt.savefig('viz_01_final_results_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.2 Dropout Rate by Gender
print("Generating visualization 2/12: Dropout Rate by Gender...")
plt.figure(figsize=(10, 6))
gender_dropout = integrated_data.groupby('gender')['is_dropout'].mean() * 100
gender_dropout.plot(kind='bar', color=['#3498db', '#e91e63'])
plt.title('Dropout Rate by Gender', fontsize=16, fontweight='bold')
plt.ylabel('Dropout Rate (%)', fontsize=12)
plt.xlabel('Gender', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_02_dropout_by_gender.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.3 Dropout Rate by Education Level
print("Generating visualization 3/12: Dropout Rate by Education Level...")
plt.figure(figsize=(10, 6))
edu_dropout = integrated_data.groupby('highest_education')['is_dropout'].mean() * 100
edu_dropout.plot(kind='barh', color='#9b59b6')
plt.title('Dropout Rate by Education Level', fontsize=16, fontweight='bold')
plt.xlabel('Dropout Rate (%)', fontsize=12)
plt.ylabel('Education Level', fontsize=12)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_03_dropout_by_education.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.4 Average Score Distribution
print("Generating visualization 4/12: Average Score Distribution...")
plt.figure(figsize=(10, 6))
integrated_data[integrated_data['avg_score'] > 0]['avg_score'].hist(
    bins=30, color='#1abc9c', edgecolor='black')
plt.title('Distribution of Average Assessment Scores', fontsize=16, fontweight='bold')
plt.xlabel('Average Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_04_score_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.5 Total Clicks Distribution (log scale)
print("Generating visualization 5/12: Total Clicks Distribution...")
plt.figure(figsize=(10, 6))
clicks_data = integrated_data[integrated_data['total_clicks'] > 0]['total_clicks']
plt.hist(np.log10(clicks_data + 1), bins=30, color='#e67e22', edgecolor='black')
plt.title('Distribution of Total Clicks (Log Scale)', fontsize=16, fontweight='bold')
plt.xlabel('Log10(Total Clicks)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_05_clicks_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.6 Days Active Distribution
print("Generating visualization 6/12: Days Active Distribution...")
plt.figure(figsize=(10, 6))
integrated_data[integrated_data['days_active'] > 0]['days_active'].hist(
    bins=30, color='#34495e', edgecolor='black')
plt.title('Distribution of Days Active', fontsize=16, fontweight='bold')
plt.xlabel('Days Active', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_06_days_active_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.7 Score vs Engagement
print("Generating visualization 7/12: Score vs Engagement Scatter Plot...")
plt.figure(figsize=(12, 8))
sample_data = integrated_data[
    (integrated_data['avg_score'] > 0) & 
    (integrated_data['total_clicks'] > 0)
].sample(min(5000, len(integrated_data)))
scatter = plt.scatter(sample_data['total_clicks'], sample_data['avg_score'],
                     c=sample_data['is_dropout'], cmap='RdYlGn_r', 
                     alpha=0.5, s=30)
plt.title('Assessment Score vs Total Clicks', fontsize=16, fontweight='bold')
plt.xlabel('Total Clicks', fontsize=12)
plt.ylabel('Average Score', fontsize=12)
plt.xscale('log')
plt.colorbar(scatter, label='Dropout (1) / Not Dropout (0)')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('viz_07_score_vs_engagement.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.8 Engagement Rate by Final Result
print("Generating visualization 8/12: Engagement Rate by Final Result...")
plt.figure(figsize=(10, 6))
result_order = ['Pass', 'Fail', 'Withdrawn', 'Distinction']
data_for_box = [
    integrated_data[integrated_data['final_result'] == result]['engagement_rate'].values
    for result in result_order
]
bp = plt.boxplot(data_for_box, labels=result_order, patch_artist=True)
for patch, color in zip(bp['boxes'], ['#2ecc71', '#f39c12', '#e74c3c', '#95a5a6']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
plt.title('Engagement Rate by Final Result', fontsize=16, fontweight='bold')
plt.ylabel('Engagement Rate (clicks/day)', fontsize=12)
plt.xlabel('Final Result', fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_08_engagement_by_result.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.9 Number of Previous Attempts vs Dropout
print("Generating visualization 9/12: Dropout Rate by Previous Attempts...")
plt.figure(figsize=(10, 6))
attempts_dropout = integrated_data.groupby('num_of_prev_attempts')['is_dropout'].mean() * 100
attempts_dropout.plot(kind='bar', color='#c0392b')
plt.title('Dropout Rate by Previous Attempts', fontsize=16, fontweight='bold')
plt.ylabel('Dropout Rate (%)', fontsize=12)
plt.xlabel('Number of Previous Attempts', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_09_dropout_by_attempts.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.10 Correlation Heatmap
print("Generating visualization 10/12: Correlation Heatmap...")
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
           center=0, cbar_kws={'shrink': 0.8}, linewidths=0.5)
plt.title('Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('viz_10_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.11 Assessment Count vs Final Result
print("Generating visualization 11/12: Average Assessments by Result...")
plt.figure(figsize=(10, 6))
result_assessments = integrated_data.groupby('final_result')['num_assessments'].mean()
result_assessments.plot(kind='bar', color=['#2ecc71', '#f39c12', '#e74c3c', '#95a5a6'])
plt.title('Average Number of Assessments by Result', fontsize=16, fontweight='bold')
plt.ylabel('Average Number of Assessments', fontsize=12)
plt.xlabel('Final Result', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_11_assessments_by_result.png', dpi=300, bbox_inches='tight')
plt.close()

# 6.12 Disability Status Impact
print("Generating visualization 12/12: Dropout Rate by Disability Status...")
plt.figure(figsize=(10, 6))
disability_dropout = integrated_data.groupby('disability')['is_dropout'].mean() * 100
disability_dropout.plot(kind='bar', color=['#16a085', '#d35400'])
plt.title('Dropout Rate by Disability Status', fontsize=16, fontweight='bold')
plt.ylabel('Dropout Rate (%)', fontsize=12)
plt.xlabel('Disability', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('viz_12_dropout_by_disability.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n✓ Successfully generated 12 individual visualization files!")
print("\nVisualization files created:")
for i in range(1, 13):
    print(f"  {i:2d}. viz_{i:02d}_*.png")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PREPROCESSING AND EDA COMPLETE!")
print("="*80)
print("\n📁 Output Files Generated:")
print("  • integrated_student_data.csv - Cleaned and integrated dataset")
print("  • viz_01_final_results_distribution.png")
print("  • viz_02_dropout_by_gender.png")
print("  • viz_03_dropout_by_education.png")
print("  • viz_04_score_distribution.png")
print("  • viz_05_clicks_distribution.png")
print("  • viz_06_days_active_distribution.png")
print("  • viz_07_score_vs_engagement.png")
print("  • viz_08_engagement_by_result.png")
print("  • viz_09_dropout_by_attempts.png")
print("  • viz_10_correlation_heatmap.png")
print("  • viz_11_assessments_by_result.png")
print("  • viz_12_dropout_by_disability.png")
print("="*80)