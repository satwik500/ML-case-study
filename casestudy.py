"""
Task 13: Classification – Fraudulent Claim on Cars Physical Damage
MVSR Engineering College | Machine Learning LAB | 2025-2026
Student: Narayana | Roll No: 2451-23-737-076 | Section: B
"""

# ─────────────────────────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────
# 2. LOAD DATASET
# ─────────────────────────────────────────────────────────────────
df = pd.read_csv('13__claim_fradulent_prediction.csv')
print("Dataset Shape:", df.shape)
print("\nColumn Names:\n", df.columns.tolist())
print("\nData Types:\n", df.dtypes)
print("\nFirst 5 rows:\n", df.head())

# ─────────────────────────────────────────────────────────────────
# 3. DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────────

# 3.1 Check Missing Values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 3.2 Outlier Fix – Age of Driver (typo: 229 should be 29)
df['age_of_driver'] = df['age_of_driver'].apply(
    lambda x: x - 200 if x > 100 else x
)
print("\nMax age after fix:", df['age_of_driver'].max())

# 3.3 Handle Missing Values
# Fill numeric NaN with median
for col in ['witness_present_ind', 'claim_est_payout', 'age_of_vehicle', 'marital_status']:
    median_val = df[col].median()
    df[col].fillna(median_val, inplace=True)

print("\nMissing values after imputation:")
print(df.isnull().sum())

# 3.4 Remove Duplicates
before = len(df)
df.drop_duplicates(inplace=True)
print(f"\nDuplicates removed: {before - len(df)}")

# 3.5 Encode Categorical Variables (for correlation analysis)
df_enc = df.copy()
le = LabelEncoder()
cat_cols = df_enc.select_dtypes(include='object').columns.tolist()
print("\nCategorical columns to encode:", cat_cols)
for col in cat_cols:
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))

# Drop non-informative columns
df_enc.drop(columns=['claim_number', 'zip_code', 'claim_date'], inplace=True)

# 3.6 Statistical Summary
print("\n--- Statistical Summary ---")
print(df.describe())

# 3.7 Fraud Distribution
print("\n--- Fraud Distribution ---")
print(df['fraud'].value_counts())
print("Fraud Rate:", round(df['fraud'].mean() * 100, 2), "%")

# ─────────────────────────────────────────────────────────────────
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': '#F8F9FA',
    'figure.facecolor': 'white',
    'axes.grid': True,
    'grid.color': '#DEE2E6',
})
FRAUD_C = '#C0392B'
LEGIT_C = '#2980B9'

# ── Figure 1: Target Variable Distribution ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Figure 1: Target Variable Distribution – Fraud vs Non-Fraud',
             fontsize=14, fontweight='bold')
counts = df['fraud'].value_counts()
labels = ['Non-Fraudulent (0)', 'Fraudulent (1)']

axes[0].pie(counts, labels=labels, colors=[LEGIT_C, FRAUD_C],
            autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Proportion of Fraud Claims')

bars = axes[1].bar(labels, counts.values, color=[LEGIT_C, FRAUD_C],
                   edgecolor='white', width=0.5)
for bar, val in zip(bars, counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 150,
                 f'{val:,}', ha='center', fontweight='bold')
axes[1].set_ylabel('Number of Claims')
axes[1].set_title('Count of Fraud vs Non-Fraud')
plt.tight_layout()
plt.savefig('fig1_target_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Figure 2: Correlation Heatmap ────────────────────────────────
corr = df_enc.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, linewidths=0.4, ax=ax, annot_kws={'size': 7},
            vmin=-1, vmax=1, cbar_kws={'label': 'Correlation Coefficient'})
ax.set_title('Figure 2: Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig2_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Figure 3: Age & Income Distribution by Fraud ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Figure 3: Driver Age & Annual Income Distribution by Fraud Status',
             fontsize=13, fontweight='bold')
for val, color, lbl in [(0, LEGIT_C, 'Non-Fraud'), (1, FRAUD_C, 'Fraud')]:
    axes[0].hist(df[df['fraud']==val]['age_of_driver'], bins=25,
                 alpha=0.65, color=color, label=lbl, edgecolor='white')
axes[0].set_title('Age of Driver Distribution')
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Frequency')
axes[0].legend()

for val, color, lbl in [(0, LEGIT_C, 'Non-Fraud'), (1, FRAUD_C, 'Fraud')]:
    axes[1].hist(df[df['fraud']==val]['annual_income']/1000, bins=25,
                 alpha=0.65, color=color, label=lbl, edgecolor='white')
axes[1].set_title('Annual Income Distribution (in $000s)')
axes[1].set_xlabel('Annual Income ($000s)')
axes[1].set_ylabel('Frequency')
axes[1].legend()
plt.tight_layout()
plt.savefig('fig3_age_income_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Figure 4: Categorical Features vs Fraud Rate ─────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Figure 4: Categorical Feature Analysis vs Fraud Rate',
             fontsize=14, fontweight='bold')
avg_fraud = df['fraud'].mean() * 100

cat_features = [('gender', 'Gender'), ('accident_site', 'Accident Site'),
                ('channel', 'Channel'), ('vehicle_category', 'Vehicle Category'),
                ('living_status', 'Living Status'), ('claim_day_of_week', 'Day of Week')]

for ax, (col, title) in zip(axes.flat, cat_features):
    grouped = df.groupby(col)['fraud'].mean().sort_values(ascending=False) * 100
    colors = [FRAUD_C if v > avg_fraud else LEGIT_C for v in grouped.values]
    bars = ax.bar(grouped.index, grouped.values, color=colors, edgecolor='white', alpha=0.85)
    ax.axhline(y=avg_fraud, color='black', linestyle='--', linewidth=1.2,
               label=f'Avg {avg_fraud:.1f}%')
    for bar, val in zip(bars, grouped.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', fontsize=8)
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel('Fraud Rate (%)')
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('fig4_categorical_fraud_rate.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Figure 5: Boxplots – Numerical Features by Fraud ─────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Figure 5: Boxplot Analysis – Numerical Features by Fraud Status',
             fontsize=14, fontweight='bold')
num_features = [('claim_est_payout', 'Estimated Payout ($)'),
                ('vehicle_price', 'Vehicle Price ($)'),
                ('safty_rating', 'Safety Rating'),
                ('liab_prct', 'Liability Percentage')]

for ax, (col, title) in zip(axes.flat, num_features):
    data_groups = [df[df['fraud']==0][col].dropna(), df[df['fraud']==1][col].dropna()]
    bp = ax.boxplot(data_groups, patch_artist=True, labels=['Non-Fraud', 'Fraud'],
                    medianprops={'color': 'yellow', 'linewidth': 2},
                    whiskerprops={'linewidth': 1.5})
    bp['boxes'][0].set_facecolor(LEGIT_C)
    bp['boxes'][1].set_facecolor(FRAUD_C)
    for box in bp['boxes']:
        box.set_alpha(0.75)
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel(title)
plt.tight_layout()
plt.savefig('fig5_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Figure 6: Binary Indicators vs Fraud Rate ────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Figure 6: Binary Indicator Features vs Fraud Rate',
             fontsize=13, fontweight='bold')
binary_features = [('witness_present_ind', 'Witness Present'),
                   ('policy_report_filed_ind', 'Policy Report Filed'),
                   ('address_change_ind', 'Address Changed')]

for ax, (col, title) in zip(axes, binary_features):
    tmp = df.groupby(col)['fraud'].mean() * 100
    colors = [FRAUD_C if v > avg_fraud else LEGIT_C for v in tmp.values]
    bars = ax.bar([str(k) for k in tmp.index], tmp.values,
                  color=colors, edgecolor='white', alpha=0.85, width=0.4)
    ax.axhline(y=avg_fraud, color='black', linestyle='--', linewidth=1.2,
               label=f'Avg {avg_fraud:.1f}%')
    for bar, val in zip(bars, tmp.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel('Fraud Rate (%)')
    ax.set_xlabel('Indicator (0=No, 1=Yes)')
    ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig('fig6_binary_indicators.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Top Correlated Features with Fraud ───────────────────────────
print("\n--- Top Features Correlated with Fraud ---")
print(corr['fraud'].abs().sort_values(ascending=False).head(10))
