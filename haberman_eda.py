"""
Haberman's Survival Dataset - Exploratory Data Analysis (EDA)

Practice project for learning EDA with Python. The analysis follows a guided
Data Science projects exercise; this script rewrites it as a reusable script,
replaces deprecated code, saves every plot, and adds a survival-rate-by-nodes
section. Dataset source: https://www.kaggle.com/gilsousa/habermans-survival-data-set

Dataset: 306 patients who had breast cancer surgery.
Columns:
    age    - age of the patient at the time of operation
    year   - year of operation (1958-1969, stored as 58-69)
    nodes  - number of positive axillary lymph nodes detected
    status - 1 = survived 5 years or longer, 2 = died within 5 years

Run:
    python haberman_eda.py           # prints the statistics and saves all plots to images/
    python haberman_eda.py --show    # also opens every plot in a window
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "haberman.csv"
IMAGES_DIR = BASE_DIR / "images"
SHOW_PLOTS = "--show" in sys.argv

LABELS = {1: "Survived 5+ years", 2: "Died within 5 years"}
PALETTE = {LABELS[1]: "#087E8B", LABELS[2]: "#E4572E"}

sns.set_style("whitegrid")


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def save(fig, name):
    """Save a matplotlib figure or a seaborn grid to images/ (and show it if --show)."""
    IMAGES_DIR.mkdir(exist_ok=True)
    fig.savefig(IMAGES_DIR / name, dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close("all")


# --------------------------------------------------------------------------
# 1. Load and inspect the data
# --------------------------------------------------------------------------
def load_data():
    df = pd.read_csv(DATA_PATH, names=["age", "year", "nodes", "status"])
    df["status_label"] = df["status"].map(LABELS)
    return df


def overview(df):
    section("1. DATA OVERVIEW")
    print("First 5 rows:")
    print(df[["age", "year", "nodes", "status"]].head())
    print(f"\nShape (rows, columns): {df.shape[0]}, 4")
    print("\nMissing values per column:")
    print(df[["age", "year", "nodes", "status"]].isna().sum())
    print("\nSummary statistics:")
    print(df[["age", "year", "nodes"]].describe().round(2))
    print("\nClass balance (status):")
    counts = df["status"].value_counts()
    for status, count in counts.items():
        print(f"  {LABELS[status]}: {count} patients ({count / len(df):.1%})")
    print(f"\nNote: {df.duplicated(subset=['age', 'year', 'nodes', 'status']).sum()} rows repeat "
          "another row exactly; they are kept because they can be different patients.")


# --------------------------------------------------------------------------
# 2. Scatter plots and pair plot
# --------------------------------------------------------------------------
def scatter_plots(df):
    # Plain scatter plot: all points share one colour, so it is hard to read.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    df.plot(kind="scatter", x="age", y="nodes", ax=ax, color="#555555")
    ax.set_title("Scatter plot of age vs nodes")
    save(fig, "01_scatter_age_vs_nodes.png")

    # Same plot coloured by survival status.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.scatterplot(data=df, x="age", y="nodes", hue="status_label", palette=PALETTE, ax=ax)
    ax.legend(title="Status")
    ax.set_title("Scatter plot of age vs nodes by status")
    save(fig, "02_scatter_by_status.png")

    # Pair plot: shows which pair of features separates the two classes best.
    grid = sns.pairplot(
        df[["age", "year", "nodes", "status_label"]],
        hue="status_label", palette=PALETTE, height=3,
    )
    grid.figure.suptitle("Pair plot of all features by status", y=1.02)
    grid._legend.set_title("Status")
    save(grid, "03_pairplot.png")


def one_d_plot(df):
    # 1-D plot of nodes: the points overlap heavily, so it is not very useful.
    fig, ax = plt.subplots(figsize=(8, 2.5))
    for status, color in zip(LABELS.values(), PALETTE.values()):
        values = df.loc[df["status_label"] == status, "nodes"]
        ax.plot(values, np.zeros_like(values), "o", color=color, alpha=0.6, label=status)
    ax.set_xlabel("nodes")
    ax.set_yticks([])
    ax.set_title("1-D plot of nodes")
    ax.legend()
    save(fig, "04_one_d_nodes.png")


# --------------------------------------------------------------------------
# 3. Histograms / PDFs for each feature
# --------------------------------------------------------------------------
def histograms(df):
    for number, feature in zip((5, 6, 7), ("age", "nodes", "year")):
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.histplot(
            data=df, x=feature, hue="status_label", palette=PALETTE,
            kde=True, stat="density", common_norm=False, ax=ax,
        )
        ax.set_title(f"Histogram and PDF of {feature}")
        ax.get_legend().set_title("Status")
        save(fig, f"{number:02d}_hist_{feature}.png")


# --------------------------------------------------------------------------
# 4. PDF and CDF of nodes for each class
# --------------------------------------------------------------------------
def pdf_cdf(values, title, filename):
    counts, bin_edges = np.histogram(values, bins=10, density=True)
    pdf = counts / counts.sum()
    cdf = np.cumsum(pdf)
    print(f"\n{title}")
    print("PDF:      ", np.round(pdf, 3))
    print("Bin edges:", np.round(bin_edges, 1))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(bin_edges[1:], pdf, label="PDF")
    ax.plot(bin_edges[1:], cdf, label="CDF")
    ax.set_xlabel("nodes")
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.legend()
    save(fig, filename)


# --------------------------------------------------------------------------
# 5. Descriptive statistics of nodes for each class
# --------------------------------------------------------------------------
def median_absolute_deviation(values):
    """Median absolute deviation, scaled so it is comparable to the standard deviation."""
    values = np.asarray(values)
    return np.median(np.abs(values - np.median(values))) / 0.6744897501960817


def statistics(survived, died):
    section("5. STATISTICS OF NODES (survived vs died)")
    groups = {"Survived 5+ years": survived, "Died within 5 years": died}
    for name, values in groups.items():
        print(f"\n{name}")
        print(f"  Mean:                        {np.mean(values):.2f}")
        print(f"  Standard deviation:          {np.std(values):.2f}")
        print(f"  Median:                      {np.median(values):.1f}")
        print(f"  Quartiles (0/25/50/75%):     {np.percentile(values, [0, 25, 50, 75])}")
        print(f"  95th percentile:             {np.percentile(values, 95):.1f}")
        print(f"  Median absolute deviation:   {median_absolute_deviation(values):.2f}")


# --------------------------------------------------------------------------
# 6. Box, violin and contour plots
# --------------------------------------------------------------------------
def distribution_plots(df):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.boxplot(data=df, x="status_label", y="nodes", hue="status_label",
                palette=PALETTE, legend=False, ax=ax)
    ax.set_xlabel("")
    ax.set_title("Box plot of nodes by status")
    save(fig, "10_boxplot_nodes.png")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.violinplot(data=df, x="status_label", y="nodes", hue="status_label",
                   palette=PALETTE, legend=False, ax=ax)
    ax.set_xlabel("")
    ax.set_title("Violin plot of nodes by status")
    save(fig, "11_violin_nodes.png")

    for number, (name, color) in zip((12, 13), PALETTE.items()):
        subset = df[df["status_label"] == name]
        grid = sns.jointplot(data=subset, x="age", y="nodes", kind="kde", color=color)
        grid.figure.suptitle(f"Contour plot of age vs nodes: {name}", y=1.02)
        save(grid, f"{number}_contour_{'survived' if number == 12 else 'died'}.png")


# --------------------------------------------------------------------------
# 7. Survival rate by number of nodes
# --------------------------------------------------------------------------
def survival_by_nodes(df):
    section("7. SURVIVAL RATE BY NUMBER OF NODES")
    groups = pd.cut(df["nodes"], bins=[-1, 0, 4, 9, 19, 100],
                    labels=["0", "1-4", "5-9", "10-19", "20+"])
    table = df.groupby(groups, observed=True)["status"].agg(
        patients="count", survived=lambda s: (s == 1).sum()
    )
    table["survival_rate_%"] = (table["survived"] / table["patients"] * 100).round(1)
    print(table)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(table.index.astype(str), table["survival_rate_%"], color="#087E8B")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Positive axillary nodes")
    ax.set_ylabel("5-year survival rate (%)")
    ax.set_title("Survival rate decreases as nodes increase")
    save(fig, "14_survival_rate_by_nodes.png")


def main():
    df = load_data()
    overview(df)

    section("2-4. PLOTS (saved to the images/ folder)")
    scatter_plots(df)
    one_d_plot(df)
    histograms(df)

    survived = df.loc[df["status"] == 1, "nodes"]
    died = df.loc[df["status"] == 2, "nodes"]
    section("PDF AND CDF OF NODES")
    pdf_cdf(survived, "PDF and CDF of nodes: survived 5+ years", "08_pdf_cdf_survived.png")
    pdf_cdf(died, "PDF and CDF of nodes: died within 5 years", "09_pdf_cdf_died.png")

    statistics(survived, died)
    distribution_plots(df)
    survival_by_nodes(df)

    section("CONCLUSION")
    print("nodes is the most informative feature: patients with few or no nodes\n"
          "survive far more often, while age and year of operation barely separate\n"
          "the two classes.")
    print(f"\nPlots saved in: {IMAGES_DIR}")


if __name__ == "__main__":
    main()
