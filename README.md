# Mobile Sales Dataset Analysis

Data cleaning, exploratory analysis, summarization, and visualization for the **Mobile Sales Dataset** (`DATASET/Mobile_dataset.xlsx`), answering all 10 analysis questions in `QUESTIONS/10 Questions to do data analysis upon.pdf`.

## Project Structure

```text
MOBILE-ANALYSIS/
├── DATA ANALYSIS IN PYTHON .py/
│   └── mobile_analysis.py
├── DATASET/
│   └── Mobile_dataset.xlsx
├── QUESTIONS/
│   └── 10 Questions to do data analysis upon.pdf
├── Visualizations (OUTPUT)/
│   ├── Mobile_Analysis_Summary.xlsx
│   ├── q1_brand_model_counts.png
│   ├── q2_top10_selling_price.png
│   ├── q3_avg_price_by_brand.png
│   ├── q4_avg_discount_by_brand.png
│   ├── q5_rating_vs_price_by_brand.png
│   ├── q6_storage_vs_avg_price.png
│   ├── q7_highest_discount_models.png
│   ├── q8_memory_storage_balance.png
│   ├── q9_top10_value_for_money.png
│   └── q10_good_product_correlations.png
└── README.md
```

## How to Run

```bash
pip install pandas numpy openpyxl matplotlib seaborn
python "DATA ANALYSIS IN PYTHON .py/mobile_analysis.py"
```

Running `mobile_analysis.py` prints all 10 answers to the console and saves summary tables (`Mobile_Analysis_Summary.xlsx`) and all 10 charts in `Visualizations (OUTPUT)/`.

## Data Cleaning & Assumptions

- **Whitespace trimming:** Leading/trailing spaces were stripped from `Brands`, `Models`, `Colors`, and `Mobile`.
- **Storage standardization (`Storage_GB`):** `Storage = 1` on flagship phones (e.g., iPhone 13 Pro / Pro Max, Galaxy S10 Plus) represents **1 TB (1024 GB)** and was converted to `1024.0`.
- **Memory standardization (`Memory_GB`):** Numeric `Memory` values `>= 32` (e.g., 512 MB, 768 MB) or `>= 14` on feature phones under ₹5,000 represent **MB** rather than **GB**, and were divided by `1024` to convert to GB.
- **Calculated columns:** `Discount_Pct` (`Discount / Original Price * 100`), `Good_Product` (`Rating >= 4.3`), and `Value_Score`.

## Scoring Methods for Advanced Questions (Q8–Q10)

### Q8: Memory & Storage Balance Score
Filtered to common configurations (`count >= 20`) and computed an equal-weighted balance score (0–100) using min-max normalization:
$$\text{Balance Score} = 100 \times \bigl(0.50 \cdot \text{Norm(Avg\_Rating)} + 0.50 \cdot (1 - \text{Norm(Avg\_Price)})\bigr)$$

### Q9: Value-for-Money Composite Score
Each metric is min-max normalized to $[0, 1]$ (with `Selling Price` inverted so lower prices score higher):
$$\text{Value Score} = 100 \times \bigl(0.25 \cdot \text{Norm(Rating)} + 0.25 \cdot (1 - \text{Norm(Selling Price)}) + 0.20 \cdot \text{Norm(Memory\_GB)} + 0.15 \cdot \text{Norm(Storage\_GB)} + 0.15 \cdot \text{Norm(Discount\_Pct)}\bigr)$$

### Q10: "Good Product" Classification
Because `Mobile_dataset.xlsx` does not include an explicit `Good Product` column, `Good_Product` is defined as **`Rating >= 4.3`** (57.3% of listings) and cross-checked against **`Rating >= 4.0`** (87.3%). Pearson correlation and group-mean comparisons show that **Rating** ($r = 0.7500$) and **Memory (RAM)** ($r = 0.3206$) have the strongest positive relationships, followed by **Price** ($r = 0.2367\text{–}0.2454$) and **Storage** ($r = 0.2282$), while **Discount** ($r = 0.1158$) and **Discount %** ($r = 0.0994$) have the weakest relationship.
