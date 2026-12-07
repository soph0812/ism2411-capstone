"""
ISM2411 Capstone: Small-Business Loan Portfolio Analysis
Author: Sophia Iparraguirre
Date: December 2026

Business Questions:
1. How does the loan default rate vary across borrower credit-score bands?
2. Which borrower industries have the highest and lowest loan default rates?
3. How does average recorded profit per loan differ by loan status?

AI Disclosure:
ChatGPT was used to assist with data cleaning and data analysis.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "capstone_finance.csv"
CHART_DIR = BASE_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

# ── 1. LOAD ──
df = pd.read_csv(DATA_FILE)

print("Original shape:", df.shape)
print(df.head())
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nOriginal descriptive statistics:")
print(df.describe(include="all"))

# ── 2. CLEAN ──
# Standardize column names by making them lowercase and replacing spaces with underscores so they are easier to reference in Python.
df.columns = df.columns.str.lower().str.replace(" ", "_", regex=False)

# Convert application dates into datetime format.
# Invalid or missing dates are converted to NaT instead of causing errors.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Remove dollar signs and commas from financial values so loan amounts and profits can be analyzed as numbers.
for col in ["loan_amount", "profit"]:
    df[col] = pd.to_numeric(
        df[col].astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce"
    )

# Keep negative profit values because they represent financial losses.
# Standardize industry names by removing extra spaces and making capitalization consistent.
df["industry"] = (
    df["industry"].astype("string").str.strip().str.title()
)

# Correct known spelling errors in industry categories.
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Standardize region names and remove extra spaces.
df["region"] = (
    df["region"].astype("string").str.strip().str.title()
)

# Label missing regions as Unknown instead of deleting those records.
df["region"] = df["region"].fillna("Unknown")

# Remove exact duplicate rows to prevent counting the same record twice.
df = df.drop_duplicates().copy()

# Replace 9999 because it is an invalid placeholder for employee count.
df["employees"] = df["employees"].replace(9999, float("nan"))

# Fill missing employee counts with the median employee count.
df["employees"] = df["employees"].fillna(df["employees"].median())

# Fill missing credit scores with the median credit score so records can still be included in the analysis.
df["credit_score"] = df["credit_score"].fillna(
    df["credit_score"].median()
)

# Standardize loan status labels by removing extra spaces and making capitalization consistent.
df["loan_status"] = (
    df["loan_status"].astype("string").str.strip().str.title()
)

print("\nCleaned shape:", df.shape)
print("\nRemaining missing values:")
print(df.isnull().sum())

# ── 3. DERIVED COLUMNS ──
# Extract the month and year from application dates for future analysis.
# Group credit scores into categories to compare default rates.
# Create a True/False column identifying loans that are in default.
df["month"] = df["application_date"].dt.month
df["year"] = df["application_date"].dt.year

credit_bins = [0, 599, 649, 699, 749, 1000]
credit_labels = [
    "Below 600", "600–649", "650–699", "700–749", "750+"
]

df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=credit_bins,
    labels=credit_labels,
    right=True
)

df["is_default"] = df["loan_status"].eq("Default")

#  ── 4. DESCRIPTIVE SUMMARY ──
print("\nClean descriptive statistics:")
print(df.describe())

print("\nLoans by region:")
print(df.groupby("region").size())

print("\nLoans by industry:")
print(df.groupby("industry").size())

print("\nLoans by status:")
print(df.groupby("loan_status").size())

# ── 5. BUSINESS QUESTION 1 ──
# Question:
# How does the loan default rate vary across credit-score bands?

credit_summary = (
    df.groupby("credit_band", observed=False)
    .agg(
        loans=("loan_id", "size"),
        defaults=("is_default", "sum"),
        default_rate=("is_default", "mean")
    )
    .reset_index()
)

print("\nQ1: Default rate by credit-score band")
print(credit_summary.to_string(index=False))

plt.figure(figsize=(9, 5))

plt.bar(
    credit_summary["credit_band"].astype(str),
    credit_summary["default_rate"] * 100
)

plt.title("Default Rate by Borrower Credit Score Band")
plt.xlabel("Credit Score Band")
plt.ylabel("Loans in Default (%)")

plt.ylim(0, max(credit_summary["default_rate"] * 100) * 1.22)

for i, row in credit_summary.iterrows():
    plt.text(
        i,
        row["default_rate"] * 100 + 0.6,
        f'{row["default_rate"]:.1%}',
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    CHART_DIR / "question1_credit_score_default_rate.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: The below-600 credit-score group had a 27.3%
# default rate, compared with 3.3% for the 750+ group.

# ── 6. BUSINESS QUESTION 2 ──
# Question:
# Which industries have the highest and lowest default rates?

industry_summary = (
    df.groupby("industry")
    .agg(
        loans=("loan_id", "size"),
        defaults=("is_default", "sum"),
        default_rate=("is_default", "mean")
    )
    .sort_values("default_rate", ascending=False)
    .reset_index()
)

print("\nQ2: Default rate by industry")
print(industry_summary.to_string(index=False))

industry_plot = industry_summary.sort_values(
    "default_rate", ascending=True
)

plt.figure(figsize=(9, 5.5))

plt.barh(
    industry_plot["industry"],
    industry_plot["default_rate"] * 100
)

plt.title("Default Rate by Borrower Industry")
plt.xlabel("Loans in Default (%)")
plt.ylabel("Industry")

plt.xlim(0, max(industry_plot["default_rate"] * 100) * 1.22)

for i, row in enumerate(industry_plot.itertuples()):
    plt.text(
        row.default_rate * 100 + 0.25,
        i,
        f"{row.default_rate:.1%}",
        va="center"
    )

plt.tight_layout()

plt.savefig(
    CHART_DIR / "question2_industry_default_rate.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: Restaurants had the highest default rate at 19.8%,
# while Healthcare had the lowest at 5.0%.

# ── 7. BUSINESS QUESTION 3 ──
# Question:
# How does average recorded profit per loan differ by loan status?
status_summary = (
    df.groupby("loan_status")
    .agg(
        loans=("loan_id", "size"),
        average_profit=("profit", "mean"),
        median_profit=("profit", "median"),
        total_profit=("profit", "sum")
    )
    .reindex(["Current", "Late", "Paid Off", "Default"])
    .reset_index()
)

print("\nQ3: Profit by loan status")
print(status_summary.to_string(index=False))

plt.figure(figsize=(9, 5))

plt.bar(
    status_summary["loan_status"],
    status_summary["average_profit"]
)

plt.axhline(0, linewidth=1)

plt.title("Average Recorded Profit per Loan by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Average Profit per Loan (USD)")
plt.ylim(-65000, 15000)

for i, row in status_summary.iterrows():
    value = row["average_profit"]
    offset = 1200 if value >= 0 else -2500

    plt.text(
        i,
        value + offset,
        f'${value:,.0f}',
        ha="center",
        va="bottom" if value >= 0 else "top"
    )

plt.tight_layout()

plt.savefig(
    CHART_DIR / "question3_profit_by_status.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding: Defaulted loans had average recorded profit
# of approximately -$52,497 per loan.

# ── 8. SAVE CLEAN DATA ──
# Save the cleaned dataset as a separate CSV file so it can be reused without repeating the cleaning process.
df.drop(columns=["is_default"], errors="ignore").to_csv(
    DATA_FILE.parent / "clean_data.csv",
    index=False
)

print("\nCapstone complete.")
print("Clean data saved to data/clean_data.csv")
print("Charts saved to charts/")