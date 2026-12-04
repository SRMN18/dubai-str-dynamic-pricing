# Dubai Short-Term Rental (STR) Dynamic Pricing & Asset Yield Scoring

## 📌 Project Overview
This end-to-end data science project builds a two-stage Machine Learning architecture to optimize nightly pricing (AED) and classify high-yield real estate assets in Dubai's Short-Term Rental market. 

This was not a clean Kaggle dataset. This project required deep **data shaping, forensic auditing, and heavy feature engineering** to overcome severe currency disorders, "zombie" asking prices, and structural missingness, transforming a chaotic raw dataset into a defensible, production-grade pricing engine.

---

## 🎯 The 4 Business Questions Addressed

**1. Sub-Market & Seasonal Demand Shift**
*How does occupancy shift between prime tourist hubs (Marina, Downtown, Palm) and high-turnover residential districts (Al Nahda, Al Rigga, JLT) across peak winter versus low summer?*
*   **Solution:** Engineered `geo_community` (recovering 70% of missing labels via Haversine distances) and mapped seasonality (`Peak`, `Shoulder`, `Summer_Dip`). Visualized in the Power BI dashboard, proving that residential districts like JLT maintain significantly higher net yields (8.39%) than luxury hubs like Downtown (4.64%) due to lower capital entry and overhead costs.

**2. Dynamic Rate & RevPAR Optimization**
*What is the optimal nightly rate (`optimal_adr`) adjusted by neighborhood, seasonality, and property attributes to maximize RevPAR without eroding occupancy?*
*   **Solution (Stage 2):** Built a **RidgeCV + LightGBM Ensemble** predicting `log1p(avg_daily_rate_aed)` strictly on market-clearing months. The ensemble beat the naive baseline by **18.6% (MAE 174.49 AED)**, successfully capturing ultra-luxury and NYE price spikes without eroding occupancy.

**3. Minimum Length-of-Stay (LOS) Strategy**
*In which neighborhoods and months should property managers pivot from short-term (2–5 nights) to monthly (28–30 nights) leases to protect cash flow?*
*   **Solution:** Through the seasonal `Summer_Dip` analysis, we proved that 2025 Summer occupancy crashed to 12.1% for the top quartile. The Power BI dashboard flags "Zombie" inventory in the summer months, recommending operators switch to 28-day minimums to avoid severe RevPAR degradation during the low season.

**4. Asset Yield & Experience Scoring**
*Which combination of operational factors and micro-location classifies a listing into the top-performing quartile (Tier A)?*
*   **Solution (Stage 1):** We benchmarked **Logistic Regression** (for interpretability) against **LightGBM** (for non-linear interactions). LightGBM won (PR-AUC 0.713 vs LR 0.613) and was used to classify `is_high_yield` (Tier A). The model relies heavily on `is_zombie_lag` and micro-location to identify undervalued assets.

---

## 📊 The "Real-World" Data Challenges (Forensic Audit)
The raw dataset consisted of **22,629 monthly panel rows** across **1,000 unique listings** (2021–2026). The data was heavily corrupted with real-world issues that required strict validation:

*   **The Currency Disorder:** The primary monetary columns (`avg_daily_rate`, `revenue`) were silently denominated in **USD** despite the `currency` column claiming AED. Proven by the `native_avg_daily_rate` ratio (3.6725 peg). Resolved by explicitly standardizing all downstream money to `_aed` columns.
*   **The "Zombie Pricing" Phenomenon:** 52.5% of lagged prices came from months with **0% occupancy**. Dubai hosts are highly price-sticky; they leave properties empty rather than drop their asking price. We engineered an `is_zombie_lag` feature to prevent the models from learning fake market signals.
*   **Unbalanced Panel Shaping:** 1,000 listings x 60 months = 60,000 possible cells, but only 22,629 observed rows (37.7% density). Handled via calendar-true reindexing (`freq='MS'`) to prevent look-ahead bias.

---

## 🏗️ Machine Learning Architecture

**Stage 1: Asset Yield Classifier**
*   **Target:** `is_high_yield` (Top 25% of Net RevPAR per season, calculated strictly on the Train split).
*   **Models Tested:** Logistic Regression vs. LightGBM.
*   **Winner:** **LightGBM** (ROC-AUC **0.876** | Precision **63.6%** at the Capital-Preservation threshold). Logistic Regression was kept as a transparent baseline but failed to capture the non-linear interactions of the "zombie" price stickiness.

**Stage 2: Dynamic Pricing Engine**
*   **Target:** `log1p(avg_daily_rate_aed)` filtered to market-clearing rows (`occupancy >= 0.25`).
*   **Models Tested:** RidgeCV (with log1p guards) vs. LightGBM vs. Ensemble.
*   **Winner:** **65% RidgeCV + 35% LightGBM Ensemble**. 
*   **Result:** **174.49 AED MAE** (18.6% lift over the naive last-month baseline) | **14.06% MAPE**. RidgeCV handled the smooth linear nature of real estate pricing, while LightGBM captured the December NYE spikes. Validated via a Listing-Clustered Bootstrap (1,000 draws).

---

## 📈 Key Findings (Power BI Dashboard)

The results are visualized in the included **`dubai_str_executive_dashboard.pbix`**:
1.  **The Yield Hierarchy:** **JLT (8.39%)** and **Business Bay (6.05%)** provide higher net operating yields than **Downtown (4.64%)** and **Palm Jumeirah (4.90%)**.
2.  **Luxury Tail Compression:** The models slightly under-predict ultra-luxury villas (>2,500 AED) due to high idiosyncratic variance in Palm Jumeirah (Jensen's Inequality).
3.  **Supply Flood:** From 2021 to 2025, active listings grew from 171 to 667. While asking prices rose (+44%), median occupancy crashed (from 96% to 54%), confirming the market has shifted to a highly competitive tenant market.

---

## 🛠️ Tech Stack
*   **Data Engineering:** `pandas`, `numpy`, `scipy` (Haversine), `pyarrow` (Parquet).
*   **Machine Learning:** `scikit-learn` (`RidgeCV`, `LogisticRegression`, Pipelines), `lightgbm`, `shap`.
*   **Visualization:** Power BI, `matplotlib`, `seaborn`.

---

## 📂 Repository Structure
*   `01_EDA_dubai_str.ipynb`: Forensic data audit, currency fixes, spatial engineering, calendar-true lags, and temporal splits.
*   `02_pricing_and_yield_scoring.ipynb`: Model ablation (LR vs LGBM, Ridge vs LGBM), leakage gates, SHAP explainability, and Yield Engine export.
*   `dubai_str_executive_dashboard.pbix`: The final interactive Power BI executive dashboard.
*   `data/processed/`: Final Parquet artifacts and Power BI Star Schema CSVs.
*   `reports/figures/`: SHAP beeswarm plots and feature importance charts.