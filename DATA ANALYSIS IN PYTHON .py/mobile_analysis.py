"""Mobile Sales Dataset Analysis (Questions 1-10).

Cleans, analyzes, summarizes, and visualizes `DATASET/Mobile_dataset.xlsx`,
saving summary tables to `outputs/Mobile_Analysis_Summary.xlsx` and charts
to `outputs/charts/`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_PATH = Path("DATASET/Mobile_dataset.xlsx")
OUTPUT_DIR = Path("Visualizations (OUTPUT)")
CHARTS_DIR = OUTPUT_DIR


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load the Sales sheet and clean text, units, and calculated columns."""
    df = pd.read_excel(path, sheet_name="Sales")

    # Strip trailing/leading whitespace in string columns
    for col in ["Brands", "Models", "Colors", "Mobile"]:
        df[col] = df[col].astype(str).str.strip()

    # Convert Memory to numeric and standardize MB entries to GB.
    # Entries >= 32 (e.g., 512, 768 MB) or >= 14 on feature phones (< 5000 INR)
    # represent MB rather than GB.
    df["Memory_num"] = pd.to_numeric(df["Memory"], errors="coerce")
    is_mb = (df["Memory_num"] >= 32) | (
        (df["Memory_num"] >= 14) & (df["Selling Price"] < 5000)
    )
    df["Memory_GB"] = np.where(is_mb, df["Memory_num"] / 1024.0, df["Memory_num"])

    # Standardize Storage: value 1 on flagship phones (e.g., iPhone 13 Pro) = 1 TB (1024 GB)
    df["Storage_GB"] = np.where(df["Storage"] == 1, 1024.0, df["Storage"].astype(float))

    # Calculated columns
    df["Discount_Pct"] = np.where(
        df["Original Price"] > 0,
        (df["Discount"] / df["Original Price"]) * 100.0,
        0.0,
    )
    df["Good_Product"] = (df["Rating"] >= 4.3).astype(int)
    df["Good_Product_4_0"] = (df["Rating"] >= 4.0).astype(int)

    return df


def minmax_series(series: pd.Series) -> pd.Series:
    """Min-max normalize a pandas Series to [0, 1]."""
    denom = series.max() - series.min()
    if denom == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.min()) / denom


def q1_brand_model_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Q1: Brand with the highest number of mobile models."""
    res = (
        df.groupby("Brands")
        .agg(
            Unique_Models=("Models", "nunique"),
            Total_Listings=("Models", "count"),
        )
        .sort_values("Unique_Models", ascending=False)
        .reset_index()
    )
    return res


def q2_top10_selling_price(df: pd.DataFrame) -> pd.DataFrame:
    """Q2: Top 10 unique mobile models based on selling price."""
    res = (
        df.sort_values("Selling Price", ascending=False)
        .drop_duplicates(subset=["Brands", "Models"])
        .head(10)[
            ["Brands", "Models", "Memory_GB", "Storage_GB", "Selling Price", "Original Price", "Rating"]
        ]
        .reset_index(drop=True)
    )
    return res


def q3_avg_price_by_brand(df: pd.DataFrame) -> pd.DataFrame:
    """Q3: Average selling price of mobiles for each brand (PivotTable style)."""
    res = (
        df.pivot_table(
            index="Brands",
            values="Selling Price",
            aggfunc=["count", "mean", "median", "min", "max"],
        )
    )
    res.columns = ["Count", "Avg_Selling_Price", "Median_Price", "Min_Price", "Max_Price"]
    return res.sort_values("Avg_Selling_Price", ascending=False).round(2).reset_index()


def q4_avg_discount_by_brand(df: pd.DataFrame) -> pd.DataFrame:
    """Q4: Brand offering the highest average discount (amount & percentage)."""
    res = (
        df.groupby("Brands")
        .agg(
            Avg_Discount=("Discount", "mean"),
            Max_Discount=("Discount", "max"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
        )
        .sort_values("Avg_Discount", ascending=False)
        .round(2)
        .reset_index()
    )
    return res


def q5_rating_vs_price_by_brand(df: pd.DataFrame) -> pd.DataFrame:
    """Q5: Brands with highest average customer rating vs average selling price."""
    res = (
        df.groupby("Brands")
        .agg(
            Count=("Rating", "count"),
            Avg_Rating=("Rating", "mean"),
            Avg_Selling_Price=("Selling Price", "mean"),
        )
        .sort_values("Avg_Rating", ascending=False)
        .round(2)
        .reset_index()
    )
    return res


def q6_storage_vs_price(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Q6: Effect of storage capacity on average selling price."""
    standard_storages = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    filtered = df[df["Storage_GB"].isin(standard_storages)]
    res = (
        filtered.groupby("Storage_GB")
        .agg(
            Count=("Selling Price", "count"),
            Avg_Selling_Price=("Selling Price", "mean"),
            Median_Price=("Selling Price", "median"),
        )
        .round(2)
        .reset_index()
    )
    corr = float(df["Storage_GB"].corr(df["Selling Price"]))
    return res, corr


def q7_highest_discount_models(df: pd.DataFrame) -> pd.DataFrame:
    """Q7: Top 10 unique mobile models with the highest discount amount & %."""
    res = (
        df.sort_values("Discount", ascending=False)
        .drop_duplicates(subset=["Brands", "Models"])
        .head(10)[
            ["Brands", "Models", "Original Price", "Selling Price", "Discount", "Discount_Pct"]
        ]
        .round(2)
        .reset_index(drop=True)
    )
    return res


def q8_memory_storage_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Q8: Best Memory + Storage combination balancing Selling Price and Rating.

    Assumption: Filter to common configurations (count >= 20) and compute an
    equal-weighted Balance Score:
      50% * normalized(Avg_Rating) + 50% * (1 - normalized(Avg_Selling_Price))
    """
    valid = df.dropna(subset=["Memory_GB"])
    grouped = (
        valid.groupby(["Memory_GB", "Storage_GB"])
        .agg(
            Count=("Rating", "count"),
            Avg_Price=("Selling Price", "mean"),
            Avg_Rating=("Rating", "mean"),
        )
        .reset_index()
    )
    common = grouped[grouped["Count"] >= 20].copy()
    common["Norm_Rating"] = minmax_series(common["Avg_Rating"])
    common["Norm_Price_Inv"] = 1.0 - minmax_series(common["Avg_Price"])
    common["Balance_Score"] = (0.50 * common["Norm_Rating"] + 0.50 * common["Norm_Price_Inv"]) * 100
    return common.sort_values("Balance_Score", ascending=False).round(2).reset_index(drop=True)


def q9_top10_value_for_money(df: pd.DataFrame) -> pd.DataFrame:
    """Q9: Top 10 best value-for-money models using a composite Value Score.

    Scoring Method (0-100):
      Value_Score = 100 * (
          0.25 * norm(Rating)
        + 0.25 * (1 - norm(Selling Price))
        + 0.20 * norm(Memory_GB)
        + 0.15 * norm(Storage_GB)
        + 0.15 * norm(Discount_Pct)
      )
    """
    valid = df.dropna(subset=["Memory_GB"]).copy()
    valid["Value_Score"] = (
        0.25 * minmax_series(valid["Rating"])
        + 0.25 * (1.0 - minmax_series(valid["Selling Price"]))
        + 0.20 * minmax_series(valid["Memory_GB"])
        + 0.15 * minmax_series(valid["Storage_GB"])
        + 0.15 * minmax_series(valid["Discount_Pct"])
    ) * 100.0

    res = (
        valid.sort_values("Value_Score", ascending=False)
        .drop_duplicates(subset=["Brands", "Models"])
        .head(10)[
            [
                "Brands",
                "Models",
                "Memory_GB",
                "Storage_GB",
                "Selling Price",
                "Discount",
                "Discount_Pct",
                "Rating",
                "Value_Score",
            ]
        ]
        .round(2)
        .reset_index(drop=True)
    )
    return res


def q10_good_product_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Q10: Analyze factors associated with a 'Good Product' (Rating >= 4.3).

    Assumption: Since the dataset has no explicit 'Good Product' column,
    we define Good_Product = 1 when Rating >= 4.3 (57.3% of dataset) and
    also verify sensitivity at Rating >= 4.0 (87.3%).
    """
    valid = df.dropna(subset=["Memory_GB"]).copy()
    factors = [
        "Rating",
        "Memory_GB",
        "Storage_GB",
        "Selling Price",
        "Original Price",
        "Discount",
        "Discount_Pct",
    ]

    corr_43 = valid[factors].corrwith(valid["Good_Product"]).rename("Corr_Rating_ge_4.3")
    corr_40 = valid[factors].corrwith(valid["Good_Product_4_0"]).rename("Corr_Rating_ge_4.0")
    corr_df = (
        pd.concat([corr_43, corr_40], axis=1)
        .sort_values("Corr_Rating_ge_4.3", ascending=False)
        .round(4)
        .reset_index()
        .rename(columns={"index": "Factor"})
    )

    means_df = valid.groupby("Good_Product")[factors].mean().round(2).T.reset_index()
    means_df.columns = ["Factor", "Not_Good (<4.3)", "Good_Product (>=4.3)"]
    return corr_df, means_df


def save_charts(
    q1: pd.DataFrame,
    q2: pd.DataFrame,
    q3: pd.DataFrame,
    q4: pd.DataFrame,
    q5: pd.DataFrame,
    q6: pd.DataFrame,
    q7: pd.DataFrame,
    q8: pd.DataFrame,
    q9: pd.DataFrame,
    q10_corr: pd.DataFrame,
) -> None:
    """Generate and save clean visualizations for the analysis."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Brand model counts
    plt.figure(figsize=(10, 6))
    sns.barplot(data=q1.head(10), x="Unique_Models", y="Brands", hue="Brands", palette="viridis", legend=False)
    plt.title("Q1: Top 10 Brands by Number of Unique Mobile Models")
    plt.xlabel("Unique Models")
    plt.ylabel("Brand")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q1_brand_model_counts.png", dpi=150)
    plt.close()

    # 2. Top 10 models by selling price
    plt.figure(figsize=(10, 6))
    q2_plot = q2.copy()
    q2_plot["Label"] = q2_plot["Brands"] + " " + q2_plot["Models"]
    sns.barplot(data=q2_plot, x="Selling Price", y="Label", hue="Label", palette="flare", legend=False)
    plt.title("Q2: Top 10 Mobile Models by Selling Price (INR)")
    plt.xlabel("Selling Price (INR)")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q2_top10_selling_price.png", dpi=150)
    plt.close()

    # 2. Average selling price by brand
    plt.figure(figsize=(10, 6))
    sns.barplot(data=q3, x="Avg_Selling_Price", y="Brands", hue="Brands", palette="magma", legend=False)
    plt.title("Q3: Average Selling Price by Brand (INR)")
    plt.xlabel("Average Selling Price (INR)")
    plt.ylabel("Brand")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q3_avg_price_by_brand.png", dpi=150)
    plt.close()

    # 3. Average discount by brand
    plt.figure(figsize=(10, 6))
    sns.barplot(data=q4, x="Avg_Discount", y="Brands", hue="Brands", palette="coolwarm", legend=False)
    plt.title("Q4: Average Discount Amount by Brand (INR)")
    plt.xlabel("Average Discount (INR)")
    plt.ylabel("Brand")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q4_avg_discount_by_brand.png", dpi=150)
    plt.close()

    # 4. Rating vs Selling Price by brand
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=q5, x="Avg_Selling_Price", y="Avg_Rating", size="Count", sizes=(60, 500), legend=False)
    for _, row in q5.iterrows():
        plt.text(row["Avg_Selling_Price"] + 800, row["Avg_Rating"], row["Brands"], fontsize=8)
    plt.title("Q5: Average Customer Rating vs. Average Selling Price by Brand")
    plt.xlabel("Average Selling Price (INR)")
    plt.ylabel("Average Rating")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q5_rating_vs_price_by_brand.png", dpi=150)
    plt.close()

    # 5. Storage vs Average Selling Price
    plt.figure(figsize=(10, 5))
    q6_plot = q6.copy()
    q6_plot["Storage_Label"] = q6_plot["Storage_GB"].apply(lambda x: "1 TB" if x == 1024 else f"{int(x)} GB")
    sns.barplot(data=q6_plot, x="Storage_Label", y="Avg_Selling_Price", hue="Storage_Label", palette="crest", legend=False)
    plt.title("Q6: Storage Capacity vs. Average Selling Price")
    plt.xlabel("Storage Capacity")
    plt.ylabel("Average Selling Price (INR)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q6_storage_vs_avg_price.png", dpi=150)
    plt.close()

    # 7. Top 10 models by highest discount amount
    plt.figure(figsize=(10, 6))
    q7_plot = q7.copy()
    q7_plot["Label"] = q7_plot["Brands"] + " " + q7_plot["Models"]
    ax = sns.barplot(data=q7_plot, x="Discount", y="Label", hue="Label", palette="YlOrRd_r", legend=False)
    for i, row in q7_plot.iterrows():
        ax.text(row["Discount"] + 800, i, f"{row['Discount_Pct']:.1f}%", va="center", fontsize=8)
    plt.title("Q7: Top 10 Mobile Models by Highest Discount Amount (INR)")
    plt.xlabel("Discount Amount (INR)")
    plt.ylabel("Model")
    plt.xlim(0, q7_plot["Discount"].max() * 1.15)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q7_highest_discount_models.png", dpi=150)
    plt.close()

    # 8. Memory & Storage balance (Top 10 combinations)
    plt.figure(figsize=(10, 6))
    q8_plot = q8.head(10).copy()
    q8_plot["Combo"] = q8_plot.apply(
        lambda r: f"{int(r['Memory_GB']) if r['Memory_GB'] >= 1 else r['Memory_GB']}GB RAM + {int(r['Storage_GB'])}GB",
        axis=1,
    )
    sns.barplot(data=q8_plot, x="Balance_Score", y="Combo", hue="Combo", palette="viridis", legend=False)
    plt.title("Q8: Top 10 Memory & Storage Combinations by Price-Rating Balance")
    plt.xlabel("Balance Score (0-100)")
    plt.ylabel("Configuration")
    plt.xlim(60, 78)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q8_memory_storage_balance.png", dpi=150)
    plt.close()

    # 6. Top 10 Value for Money Models
    plt.figure(figsize=(10, 6))
    q9_plot = q9.copy()
    q9_plot["Label"] = q9_plot["Brands"] + " " + q9_plot["Models"]
    sns.barplot(data=q9_plot, x="Value_Score", y="Label", hue="Label", palette="rocket", legend=False)
    plt.title("Q9: Top 10 Value-for-Money Mobile Models")
    plt.xlabel("Composite Value Score (0-100)")
    plt.ylabel("Model")
    plt.xlim(60, 75)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q9_top10_value_for_money.png", dpi=150)
    plt.close()

    # 7. Good Product Factor Correlations (excluding Rating itself)
    plt.figure(figsize=(8, 5))
    corr_features = q10_corr[q10_corr["Factor"] != "Rating"]
    sns.barplot(data=corr_features, x="Corr_Rating_ge_4.3", y="Factor", hue="Factor", palette="mako", legend=False)
    plt.title("Q10: Factor Correlation with 'Good Product' (Rating >= 4.3)")
    plt.xlabel("Pearson Correlation")
    plt.ylabel("Factor")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "q10_good_product_correlations.png", dpi=150)
    plt.close()


def export_summary_excel(tables: dict[str, pd.DataFrame]) -> None:
    """Export all summary tables to an Excel workbook."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "Mobile_Analysis_Summary.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, table in tables.items():
            table.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    print(f"Loaded and cleaned dataset: {df.shape[0]} rows, {df.shape[1]} columns\n")

    q1 = q1_brand_model_counts(df)
    q2 = q2_top10_selling_price(df)
    q3 = q3_avg_price_by_brand(df)
    q4 = q4_avg_discount_by_brand(df)
    q5 = q5_rating_vs_price_by_brand(df)
    q6, q6_corr = q6_storage_vs_price(df)
    q7 = q7_highest_discount_models(df)
    q8 = q8_memory_storage_balance(df)
    q9 = q9_top10_value_for_money(df)
    q10_corr, q10_means = q10_good_product_analysis(df)

    print("=== Q1: Brand Model Counts (Top 5) ===")
    print(q1.head(5).to_string(index=False), "\n")

    print("=== Q2: Top 10 Models by Selling Price ===")
    print(q2.to_string(index=False), "\n")

    print("=== Q3: Average Selling Price by Brand ===")
    print(q3.to_string(index=False), "\n")

    print("=== Q4: Average Discount by Brand (Top 5) ===")
    print(q4.head(5).to_string(index=False), "\n")

    print("=== Q5: Average Rating vs Average Selling Price (Top 5) ===")
    print(q5.head(5).to_string(index=False), "\n")

    print(f"=== Q6: Storage vs Average Selling Price (r = {q6_corr:.4f}) ===")
    print(q6.to_string(index=False), "\n")

    print("=== Q7: Top 10 Models by Highest Discount Amount ===")
    print(q7.to_string(index=False), "\n")

    print("=== Q8: Memory & Storage Balance (Top 5, count >= 20) ===")
    print(q8.head(5).to_string(index=False), "\n")

    print("=== Q9: Top 10 Value for Money Models ===")
    print(q9.to_string(index=False), "\n")

    print("=== Q10: Good Product (Rating >= 4.3) Factor Correlations ===")
    print(q10_corr.to_string(index=False), "\n")
    print("=== Q10: Good Product Group Means ===")
    print(q10_means.to_string(index=False), "\n")

    save_charts(q1, q2, q3, q4, q5, q6, q7, q8, q9, q10_corr)
    export_summary_excel(
        {
            "Q1_Brand_Counts": q1,
            "Q2_Top10_Price": q2,
            "Q3_Avg_Price_Brand": q3,
            "Q4_Avg_Discount": q4,
            "Q5_Rating_vs_Price": q5,
            "Q6_Storage_vs_Price": q6,
            "Q7_Highest_Discount": q7,
            "Q8_Mem_Storage_Balance": q8,
            "Q9_Top10_Value": q9,
            "Q10_Good_Product_Corr": q10_corr,
            "Q10_Good_Product_Means": q10_means,
        }
    )
    print(f"Saved charts to {CHARTS_DIR}/ and Excel summary to {OUTPUT_DIR / 'Mobile_Analysis_Summary.xlsx'}")


if __name__ == "__main__":
    main()
