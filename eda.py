"""
eda.py
------
Exploratory Data Analysis: generates and saves all key visualizations
to the plots/ folder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os, warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="Set2")
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
CLR_YES = "#E74C3C"   # Attrition = Yes (red)
CLR_NO  = "#2ECC71"   # Attrition = No  (green)

def _save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [✓] Saved → {path}")

def run_eda(filepath="data/HR_Employee_Attrition.csv"):
    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"Dataset shape : {df.shape}")
    print(f"Attrition rate: {(df['Attrition']=='Yes').mean()*100:.1f}%\n")

    # ── 1. Attrition Distribution (Pie + Bar) ─────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Attrition Distribution", fontsize=16, fontweight="bold")

    counts = df["Attrition"].value_counts()
    axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%",
                colors=[CLR_NO, CLR_YES], startangle=140,
                wedgeprops=dict(edgecolor="white", linewidth=2))
    axes[0].set_title("Proportion")

    sns.countplot(x="Attrition", data=df,
                  palette={"No": CLR_NO, "Yes": CLR_YES}, ax=axes[1])
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_height())}",
                         (p.get_x() + p.get_width() / 2, p.get_height() + 5),
                         ha="center", fontsize=12, fontweight="bold")
    axes[1].set_title("Count")
    _save(fig, "01_attrition_distribution.png")

    # ── 2. Age Distribution by Attrition ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, color in [("Yes", CLR_YES), ("No", CLR_NO)]:
        df[df["Attrition"] == label]["Age"].plot.hist(
            bins=20, alpha=0.65, color=color, ax=ax, label=f"Attrition={label}")
    ax.set_title("Age Distribution by Attrition", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.legend()
    _save(fig, "02_age_distribution.png")

    # ── 3. Attrition by Department ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    dept_attr = df.groupby(["Department", "Attrition"]).size().unstack(fill_value=0)
    dept_attr.plot(kind="bar", color=[CLR_NO, CLR_YES], edgecolor="white",
                   linewidth=0.8, ax=ax)
    ax.set_title("Attrition by Department", fontsize=14, fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("Count"); ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Attrition")
    _save(fig, "03_attrition_by_department.png")

    # ── 4. Monthly Income vs Attrition ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(x="Attrition", y="MonthlyIncome", data=df,
                palette={"No": CLR_NO, "Yes": CLR_YES}, ax=ax)
    ax.set_title("Monthly Income vs Attrition", fontsize=14, fontweight="bold")
    ax.set_xlabel("Attrition"); ax.set_ylabel("Monthly Income ($)")
    _save(fig, "04_income_vs_attrition.png")

    # ── 5. OverTime vs Attrition ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ot = df.groupby(["OverTime", "Attrition"]).size().unstack(fill_value=0)
    ot.plot(kind="bar", color=[CLR_NO, CLR_YES], edgecolor="white", ax=ax)
    ax.set_title("OverTime vs Attrition", fontsize=14, fontweight="bold")
    ax.set_xlabel("OverTime"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0); ax.legend(title="Attrition")
    _save(fig, "05_overtime_vs_attrition.png")

    # ── 6. Job Satisfaction vs Attrition ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    sat_attr = df.groupby(["JobSatisfaction", "Attrition"]).size().unstack(fill_value=0)
    sat_attr.plot(kind="bar", color=[CLR_NO, CLR_YES], edgecolor="white", ax=ax)
    ax.set_title("Job Satisfaction vs Attrition", fontsize=14, fontweight="bold")
    ax.set_xlabel("Job Satisfaction (1=Low, 4=High)"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0); ax.legend(title="Attrition")
    _save(fig, "06_job_satisfaction_vs_attrition.png")

    # ── 7. Correlation Heatmap ────────────────────────────────────────────────
    df_num = df.copy()
    df_num["Attrition"] = df_num["Attrition"].map({"Yes": 1, "No": 0})
    # label-encode remaining objects for correlation
    for col in df_num.select_dtypes("object").columns:
        df_num[col] = df_num[col].astype("category").cat.codes

    drop_cols = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
    df_num.drop(columns=[c for c in drop_cols if c in df_num], inplace=True)

    fig, ax = plt.subplots(figsize=(18, 14))
    corr = df_num.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.4, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    _save(fig, "07_correlation_heatmap.png")

    # ── 8. Years at Company vs Attrition ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(x="Attrition", y="YearsAtCompany", data=df,
                   palette={"No": CLR_NO, "Yes": CLR_YES}, inner="quartile", ax=ax)
    ax.set_title("Years at Company vs Attrition", fontsize=14, fontweight="bold")
    _save(fig, "08_years_at_company_vs_attrition.png")

    # ── 9. Work-Life Balance vs Attrition ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    wlb = df.groupby(["WorkLifeBalance", "Attrition"]).size().unstack(fill_value=0)
    wlb.plot(kind="bar", color=[CLR_NO, CLR_YES], edgecolor="white", ax=ax)
    ax.set_title("Work-Life Balance vs Attrition", fontsize=14, fontweight="bold")
    ax.set_xlabel("Work-Life Balance (1=Bad, 4=Best)"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0); ax.legend(title="Attrition")
    _save(fig, "09_worklifebalance_vs_attrition.png")

    # ── 10. Distance from Home ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(data=df[df["Attrition"] == "Yes"]["DistanceFromHome"],
                fill=True, color=CLR_YES, label="Yes", ax=ax)
    sns.kdeplot(data=df[df["Attrition"] == "No"]["DistanceFromHome"],
                fill=True, color=CLR_NO, label="No", alpha=0.6, ax=ax)
    ax.set_title("Distance from Home – Attrition KDE", fontsize=14, fontweight="bold")
    ax.set_xlabel("Distance from Home (km)"); ax.legend(title="Attrition")
    _save(fig, "10_distance_from_home_kde.png")

    print(f"\n[✓] All {10} plots saved to '{PLOT_DIR}/'")
    print("=" * 60)


if __name__ == "__main__":
    run_eda()
