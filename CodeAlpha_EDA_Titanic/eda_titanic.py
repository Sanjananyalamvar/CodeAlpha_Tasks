"""
CodeAlpha Data Analytics Internship - TASK 2: Exploratory Data Analysis (EDA)
Dataset: Titanic passengers (seaborn's copy, or your own titanic.csv)
Run:  python eda_titanic.py
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


def load_data():
    if os.path.exists("titanic.csv"):
        return pd.read_csv("titanic.csv")
    return sns.load_dataset("titanic")  # needs internet the first time


df = load_data()

# ------------------------------------------------------------------
# 1. QUESTIONS WE WANT TO ANSWER BEFORE LOOKING AT THE DATA
# ------------------------------------------------------------------
questions = [
    "Q1. What share of passengers survived?",
    "Q2. Did gender affect survival?",
    "Q3. Did passenger class (wealth) affect survival?",
    "Q4. Were children and older people treated differently?",
    "Q5. Is fare related to class and survival?",
    "Q6. Which columns have missing values or outliers?",
]
print("\n".join(questions))

# ------------------------------------------------------------------
# 2. DATA STRUCTURE
# ------------------------------------------------------------------
print("\nShape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nFirst rows:\n", df.head())
print("\nSummary statistics:\n", df.describe(include="all").T)

# ------------------------------------------------------------------
# 3. DATA QUALITY ISSUES
# ------------------------------------------------------------------
missing = df.isna().sum().sort_values(ascending=False)
missing_pct = (missing / len(df) * 100).round(2)
quality = pd.DataFrame({"missing": missing, "missing_%": missing_pct})
print("\nMissing values:\n", quality[quality["missing"] > 0])
print("\nDuplicate rows:", df.duplicated().sum())

plt.figure(figsize=(8, 4))
sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap="viridis")
plt.title("Missing values map (yellow = missing)")
plt.tight_layout()
plt.savefig(f"{OUT}/01_missing_values.png", dpi=150)
plt.close()

# Outliers in fare and age using the IQR rule
def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()

for col in ["age", "fare"]:
    if col in df.columns:
        print(f"Outliers in {col}: {iqr_outliers(df[col].dropna())}")

# Clean copy (we never overwrite the raw data)
clean = df.copy()
clean["age"] = clean["age"].fillna(clean.groupby(["pclass", "sex"])["age"].transform("median"))
if "embarked" in clean.columns:
    clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode()[0])
clean["age_group"] = pd.cut(
    clean["age"], [0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "Young adult", "Adult", "Senior"],
)

# ------------------------------------------------------------------
# 4. UNIVARIATE ANALYSIS
# ------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(clean["age"], kde=True, ax=ax[0]).set_title("Age distribution")
sns.histplot(clean["fare"], kde=True, ax=ax[1]).set_title("Fare distribution (right-skewed)")
sns.countplot(x="pclass", data=clean, ax=ax[2]).set_title("Passengers by class")
plt.tight_layout()
plt.savefig(f"{OUT}/02_univariate.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# 5. TRENDS AND PATTERNS (survival)
# ------------------------------------------------------------------
print("\nOverall survival rate: %.1f%%" % (clean["survived"].mean() * 100))
by_sex = clean.groupby("sex")["survived"].mean().mul(100).round(1)
by_class = clean.groupby("pclass")["survived"].mean().mul(100).round(1)
by_age = clean.groupby("age_group")["survived"].mean().mul(100).round(1)
print("\nSurvival % by sex:\n", by_sex)
print("\nSurvival % by class:\n", by_class)
print("\nSurvival % by age group:\n", by_age)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.barplot(x="sex", y="survived", data=clean, ax=ax[0]).set_title("Survival rate by sex")
sns.barplot(x="pclass", y="survived", data=clean, ax=ax[1]).set_title("Survival rate by class")
sns.barplot(x="age_group", y="survived", data=clean, ax=ax[2]).set_title("Survival rate by age group")
plt.tight_layout()
plt.savefig(f"{OUT}/03_survival_patterns.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
sns.heatmap(
    clean.pivot_table(values="survived", index="sex", columns="pclass", aggfunc="mean"),
    annot=True, fmt=".2f", cmap="YlGnBu",
)
plt.title("Survival rate: sex x class")
plt.tight_layout()
plt.savefig(f"{OUT}/04_sex_class_heatmap.png", dpi=150)
plt.close()

# Correlation of numeric columns
num = clean.select_dtypes(include=np.number)
plt.figure(figsize=(7, 5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig(f"{OUT}/05_correlation.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# 6. HYPOTHESIS TESTS
# ------------------------------------------------------------------
alpha = 0.05
results = []

# H1: survival depends on sex (chi-square test of independence)
chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(clean["sex"], clean["survived"]))
results.append(("Survival depends on sex (chi-square)", p))

# H2: survival depends on class (chi-square)
chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(clean["pclass"], clean["survived"]))
results.append(("Survival depends on class (chi-square)", p))

# H3: survivors paid higher fares (Welch t-test)
t, p = stats.ttest_ind(
    clean.loc[clean.survived == 1, "fare"],
    clean.loc[clean.survived == 0, "fare"],
    equal_var=False,
)
results.append(("Survivors paid different fares (t-test)", p))

# H4: survivors have a different age (Mann-Whitney, age is not normal)
u, p = stats.mannwhitneyu(
    clean.loc[clean.survived == 1, "age"],
    clean.loc[clean.survived == 0, "age"],
)
results.append(("Survivors differ in age (Mann-Whitney U)", p))

print("\nHYPOTHESIS TESTS (alpha = 0.05)")
for name, p in results:
    verdict = "SIGNIFICANT" if p < alpha else "not significant"
    print(f"- {name}: p = {p:.2e} -> {verdict}")

# ------------------------------------------------------------------
# 7. KEY FINDINGS (printed so you can paste them in the README / video)
# ------------------------------------------------------------------
print("""
KEY FINDINGS
1. Only about 38% of passengers survived.
2. Women survived far more often than men (roughly 74% vs 19%).
3. Survival fell sharply with class: 1st class about 63%, 3rd class about 24%.
4. Children had a better survival rate than other age groups.
5. Fare is strongly skewed with high-fare outliers; higher fares link to better survival.
6. Age has many missing values (about 20%) and deck/cabin is mostly missing.
   Age was filled with the median by class and sex.
""")
clean.to_csv(f"{OUT}/titanic_cleaned.csv", index=False)
print("Charts and cleaned data saved in ./outputs")
