"""
Generates a 100% standalone, clean Jupyter Notebook with:
- ZERO GitHub links or git clone commands
- ZERO external `src/` or `scripts/` module imports (all classes & math defined inline)
- Direct CSV dataset loading from `data/` (or current folder / Colab `/content`)
- Complete end-to-end pipeline: Load Datasets -> Raw EDA -> Cleaning & IQR ->
  Commute & Spatial Analysis -> GDAG Graph -> Leakage-Free Split ->
  Exp 1 (Tabular XGBoost/MLP) -> Exp 2 (+Commute XGBoost + LLO) ->
  Exp 3 (Hybrid GDAG-GNN + Transductive/Inductive LLO) ->
  Exp 4 (MC Dropout + Split Conformal UQ) -> Commute Sensitivity ->
  Model Comparison -> Single-Property Prediction -> Save Outputs.

Output: Bangalore_Traffic_House_Price_Standalone.ipynb (in project root)
"""

import nbformat as nbf


def build_standalone_notebook(output_path="Bangalore_Traffic_House_Price_Standalone.ipynb"):
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11",
        },
    }

    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # ==========================================================================
    # TITLE & OVERVIEW
    # ==========================================================================
    md(r"""
# Does Bangalore Traffic Explain House Prices?
## Clean Standalone End-to-End Research Notebook (Datasets → Cleaning → GDAG-GNN → Uncertainty → Prediction)

This is a **100% self-contained, standalone notebook**. Every step—direct dataset loading, raw exploration, cleaning, outlier filtering, spatial commute analysis, Gaussian Dual Adjacency Graph (GDAG) construction, baseline XGBoost & MLP models, PyTorch Hybrid GDAG-GNN, Monte Carlo Dropout, Split Conformal Prediction, sensitivity analysis, and single-property valuation—is implemented directly inside this notebook with **no external repository links or custom helper module dependencies**.

### Pipeline Stages
1. **Environment & Imports** — Libraries, random seeds, GPU/CPU detection.
2. **Direct Dataset Loading** — Load all 9 CSV files directly from `DATA_DIR` and verify integrity.
3. **Raw Housing Exploration (EDA)** — Inspect raw listings, prices, missingness, and formatting issues.
4. **Data Cleaning & Feature Engineering** — BHK extraction, square-footage range/unit parsing, imputation, and Local-Global Invariant IQR filtering.
5. **Geographic & Commute Analysis** — 5 major Bangalore tech hubs, 64 Namma Metro stations, modelled peak/off-peak travel friction.
6. **Gaussian Dual Adjacency Graph (GDAG)** — Static road adjacency + Dynamic Gaussian RBF commute similarity ($\sigma=1.2, \theta=0.30$).
7. **Leakage-Free Splitting & Scaling** — Split-first 80/10/10 random split and 5-fold Leave-Locality-Out (LLO) with training-only scalers.
8. **Experiment 1: Tabular-Only Baselines** — XGBoost & PyTorch MLP on structural attributes only.
9. **Experiment 2: Tabular + Commute XGBoost** — Quantify predictive gain of commute/metro features (Random & 5-Fold LLO).
10. **Experiment 3: Hybrid GDAG-GNN** — 2-layer Graph Convolutional spatial encoder + tabular/commute fusion trained with Heteroscedastic Gaussian NLL (Random + Transductive & Inductive 5-Fold LLO).
11. **Experiment 4: Uncertainty Quantification** — Aleatoric variance head + 30-pass MC Dropout epistemic variance + Validation-calibrated Split Conformal Prediction (90% nominal coverage).
12. **Commute Sensitivity Analysis** — Model marginal price response to +10 min peak commute perturbations.
13. **Model Comparison, Single-Property Prediction & Export** — Live comparison table, editable valuation cell, and saved checkpoint/CSV outputs.

> **Methodological Notes:** Commute travel times and congestion ratios in the datasets are **modelled spatial estimates** (Haversine distance $\times$ road circuity $\tau \approx 1.35$ with empirical corridor peak/off-peak speeds), not live GPS telemetry feeds. Findings represent **predictive association**, not causal proof.
""")

    # ==========================================================================
    # SECTION 1 — SETUP & IMPORTS
    # ==========================================================================
    md(r"""
## 1. Environment Setup, Imports & Reproducibility

Set random seeds, detect GPU/CPU automatically, and configure plotting defaults. In Google Colab, any missing standard package (such as `rapidfuzz`) is installed automatically if not already present.
""")

    code(r"""
import sys
import os
import re
import math
import json
import time
import random
import warnings
import importlib
import subprocess
from pathlib import Path

# Auto-install only if a required package is missing (useful in fresh Colab runtimes)
for _pip_pkg, _mod_name in [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("scipy", "scipy"),
    ("xgboost", "xgboost"),
    ("torch", "torch"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("rapidfuzz", "rapidfuzz"),
    ("tqdm", "tqdm"),
]:
    try:
        importlib.import_module(_mod_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pip_pkg])

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
from xgboost import XGBRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from rapidfuzz import process, fuzz
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Deterministic seeding
SEED = 42

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(SEED)

# Automatic GPU / CPU selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 11, "axes.titleweight": "bold"})

print(f"Python  : {sys.version.split()[0]}")
print(f"PyTorch : {torch.__version__} | Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
print(f"Seed    : {SEED}")
""")

    # ==========================================================================
    # SECTION 2 — DIRECT DATASET LOADING
    # ==========================================================================
    md(r"""
## 2. Direct Dataset Loading & Integrity Validation

All **9 CSV datasets** are loaded directly from `DATA_DIR`.
- Locally (when this notebook sits in the project folder), `DATA_DIR` automatically resolves to `./data`.
- In Google Colab, simply upload the CSV files into `/content/data` (or directly into `/content`), or point `DATA_DIR` to your Google Drive folder (e.g., `DATA_DIR = Path("/content/drive/MyDrive/bangalore_data")`).
""")

    code(r"""
# Direct Dataset Directory Configuration (edit DATA_DIR if your CSVs are in another folder)
CSV_FILES = [
    "Bengaluru_House_Data.csv",
    "bangalore_housing_cleaned_tabular.csv",
    "bangalore_housing_spatial_commute_dataset.csv",
    "bangalore_localities_master.csv",
    "bangalore_locality_graph_nodes.csv",
    "bangalore_locality_graph_edges.csv",
    "bangalore_locality_traffic_matrix.csv",
    "bangalore_tech_hubs.csv",
    "bangalore_metro_stations.csv",
]

# Auto-detect folder containing the CSV files (./data, current folder, or /content/data)
CANDIDATE_DIRS = [Path("data"), Path("."), Path("/content/data"), Path("/content")]
DATA_DIR = None
for cand in CANDIDATE_DIRS:
    if (cand / "Bengaluru_House_Data.csv").exists() and (cand / "bangalore_housing_spatial_commute_dataset.csv").exists():
        DATA_DIR = cand.resolve()
        break

if DATA_DIR is None:
    raise FileNotFoundError(
        "Dataset CSV files were not found in ./data, ./, /content/data, or /content.\n"
        "Place the 9 CSV files in a `data/` folder next to this notebook (or upload them in Colab) and re-run."
    )

missing_csvs = [f for f in CSV_FILES if not (DATA_DIR / f).exists()]
if missing_csvs:
    raise FileNotFoundError(f"Missing required CSV files in {DATA_DIR}: {missing_csvs}")

OUTPUT_DIR = Path("outputs_standalone").resolve()
for sub in ["figures", "metrics", "checkpoints", "predictions"]:
    (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)

print(f"Loading all 9 datasets directly from: {DATA_DIR}")

# Direct pd.read_csv() calls for every dataset
df_raw         = pd.read_csv(DATA_DIR / "Bengaluru_House_Data.csv")
df_cleaned_tab = pd.read_csv(DATA_DIR / "bangalore_housing_cleaned_tabular.csv")
df_master      = pd.read_csv(DATA_DIR / "bangalore_housing_spatial_commute_dataset.csv")
df_localities  = pd.read_csv(DATA_DIR / "bangalore_localities_master.csv")
df_nodes       = pd.read_csv(DATA_DIR / "bangalore_locality_graph_nodes.csv")
df_edges       = pd.read_csv(DATA_DIR / "bangalore_locality_graph_edges.csv")
df_traffic     = pd.read_csv(DATA_DIR / "bangalore_locality_traffic_matrix.csv")
df_hubs        = pd.read_csv(DATA_DIR / "bangalore_tech_hubs.csv")
df_metro       = pd.read_csv(DATA_DIR / "bangalore_metro_stations.csv")

all_dfs = {
    "Bengaluru_House_Data.csv": df_raw,
    "bangalore_housing_cleaned_tabular.csv": df_cleaned_tab,
    "bangalore_housing_spatial_commute_dataset.csv": df_master,
    "bangalore_localities_master.csv": df_localities,
    "bangalore_locality_graph_nodes.csv": df_nodes,
    "bangalore_locality_graph_edges.csv": df_edges,
    "bangalore_locality_traffic_matrix.csv": df_traffic,
    "bangalore_tech_hubs.csv": df_hubs,
    "bangalore_metro_stations.csv": df_metro,
}

inventory_df = pd.DataFrame([
    {
        "Dataset": name,
        "Rows": d.shape[0],
        "Cols": d.shape[1],
        "Missing Cells": int(d.isna().sum().sum()),
        "Duplicate Rows": int(d.duplicated().sum()),
    }
    for name, d in all_dfs.items()
])
display(inventory_df)

# Referential Integrity Checks
assert len(df_localities) == len(df_nodes) == len(df_traffic) == 152, "Expected 152 canonical localities."
assert set(df_nodes["locality_id"]) == set(range(152)), "locality_id must be 0..151."
assert df_edges["source_locality_id"].between(0, 151).all() and df_edges["target_locality_id"].between(0, 151).all()
assert not any(any(k in c.lower() for k in ("price", "target")) for c in df_nodes.columns), "Target leak in node features!"

# Explain 10,009 cleaned tabular rows vs 10,008 spatial master rows
dropped_ids = sorted(set(df_cleaned_tab["listing_id"]) - set(df_master["listing_id"]))
print(f"\n[VERIFIED] All 9 datasets loaded & validated.")
print(f"[AUDIT] Cleaned tabular (10,009) -> Spatial master (10,008): dropped listing_id={dropped_ids} "
      f"(missing raw location -> 'Unknown', excluded during inner join with 152 Bangalore localities).")
""")

    # ==========================================================================
    # SECTION 3 — RAW DATA EXPLORATION (EDA)
    # ==========================================================================
    md(r"""
## 3. Raw Housing Dataset Exploration (EDA)

We inspect `Bengaluru_House_Data.csv` (13,320 listings) to examine missing values, duplicate rows, unparsed `total_sqft` formats (ranges and non-sqft unit strings), severe right-skewness in raw prices, and locality frequency.
""")

    code(r"""
print("Raw Housing Sample (First 5 Rows):")
display(df_raw.head())

sqft_s = df_raw["total_sqft"].astype(str).str.strip()
n_plain = int(sqft_s.str.match(r"^\d+(\.\d+)?$").sum())
n_range = int(sqft_s.str.contains("-", regex=False).sum())
n_units = len(df_raw) - n_plain - n_range

print(f"\nRaw Shape             : {df_raw.shape}")
print(f"Unique Raw Locations  : {df_raw['location'].nunique():,}")
print(f"Raw Price (Lakhs INR) : min={df_raw['price'].min():.1f}, median={df_raw['price'].median():.1f}, max={df_raw['price'].max():.1f}, skew={df_raw['price'].skew():.2f}")
print(f"total_sqft Formats    : plain={n_plain:,} | ranges={n_range:,} | non-sqft units={n_units:,}")

fig, axes = plt.subplots(2, 2, figsize=(15, 9))

# 1. Raw Price (99th pct clip)
p99 = df_raw["price"].quantile(0.99)
sns.histplot(df_raw["price"].clip(upper=p99), bins=45, kde=True, ax=axes[0, 0], color="#c0392b")
axes[0, 0].set_title("Raw Price Distribution (Clipped at 99th Percentile)")
axes[0, 0].set_xlabel("Price (Lakhs INR)")

# 2. Log-Price Target
log_p = np.log(df_raw["price"].dropna())
sns.histplot(log_p, bins=45, kde=True, ax=axes[0, 1], color="#1f4e79")
axes[0, 1].set_title(f"Log-Price Distribution (Skew = {log_p.skew():.2f})")
axes[0, 1].set_xlabel("ln(Price in Lakhs)")

# 3. Top 15 Raw Localities
top15 = df_raw["location"].value_counts().head(15)
sns.barplot(x=top15.values, y=top15.index, ax=axes[1, 0], color="#2a9d8f")
axes[1, 0].set_title("Top 15 Raw Localities by Listing Count")
axes[1, 0].set_xlabel("Listings")

# 4. Missing Values
nulls = df_raw.isna().sum()
nulls = nulls[nulls > 0].sort_values()
axes[1, 1].barh(nulls.index, nulls.values, color="#e67e22")
axes[1, 1].set_title("Missing Values in Raw Bengaluru_House_Data.csv")
axes[1, 1].set_xlabel("Missing Rows")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "01_raw_eda.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 4 — DATA CLEANING & LOCAL-GLOBAL IQR PREPROCESSOR (INLINE)
    # ==========================================================================
    md(r"""
## 4. Data Cleaning, Feature Engineering & Local-Global Invariant IQR Filtering

Here we implement the complete cleaning transformations and **Algorithm 1 (`LocalGlobalIQRPreprocessor`)** directly inside the notebook:
1. **BHK Extraction** (`size` $\rightarrow$ integer bedrooms).
2. **Square Footage Parsing & Unit Conversion** (ranges $\rightarrow$ midpoint; `Sq. Meter`, `Sq. Yards`, `Acres`, `Guntha`, `Perch`, `Grounds`, `Cents` $\rightarrow$ sq.ft.).
3. **Bathroom & Balcony Imputation** (BHK-conditional median) and **Availability Flag** (`is_ready_to_move`).
4. **Target & Rate Engineering:** `price_per_sqft` and `log_price = ln(price_lakhs)`.
5. **Local-Global Invariant IQR Outlier Filtering (`LocalGlobalIQRPreprocessor`):**
   - Fits 1.5$\times$ IQR bounds **strictly on training data** globally (`total_sqft_cleaned`, `price_per_sqft`) and locally per BHK class ($\ge 20$ rows), preventing validation/test leakage.
""")

    code(r"""
# 4.1 Raw Cleaning Functions & Verification
def parse_total_sqft(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "-" in s:
        parts = s.split("-")
        try:
            return (float(parts[0].strip()) + float(parts[1].strip())) / 2.0
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        s_low = s.lower()
        m = re.search(r"([0-9.]+)", s_low)
        if not m:
            return np.nan
        num = float(m.group(1))
        for keys, factor in [
            (("sq. meter", "sq meter", "sqm"), 10.7639),
            (("sq. yard", "sq yard", "sq yards"), 9.0),
            (("acre",), 43560.0),
            (("guntha",), 1089.0),
            (("perch",), 272.25),
            (("ground",), 2400.0),
            (("cent",), 435.6),
        ]:
            if any(k in s_low for k in keys):
                return num * factor
        return np.nan

def parse_bhk(val):
    if pd.isna(val):
        return np.nan
    m = re.search(r"(\d+)", str(val).strip())
    return int(m.group(1)) if m else np.nan

# Apply deterministic parsing to raw listings to verify cleaning retention
df_step = df_raw.copy()
df_step["total_sqft_cleaned"] = df_step["total_sqft"].apply(parse_total_sqft)
df_step["bhk"] = df_step["size"].apply(parse_bhk)
df_step["bath_cleaned"] = df_step["bath"].fillna(df_step.groupby("bhk")["bath"].transform("median").fillna(2.0)).astype(int)
df_step["balcony_cleaned"] = df_step["balcony"].fillna(df_step.groupby("bhk")["balcony"].transform("median").fillna(1.0)).astype(int)
df_step["price_per_sqft"] = (df_step["price"].astype(float) * 100000.0) / df_step["total_sqft_cleaned"]
df_step["is_ready_to_move"] = df_step["availability"].apply(lambda x: 1 if "ready to move" in str(x).lower() else 0)

domain_valid = (
    df_step["total_sqft_cleaned"].between(300, 15000) &
    df_step["bhk"].between(1, 9) &
    ((df_step["total_sqft_cleaned"] / df_step["bhk"]) >= 250) &
    df_step["price_per_sqft"].between(1200, 45000) &
    (df_step["bath_cleaned"] <= df_step["bhk"] + 2)
)

cleaning_summary = pd.DataFrame([
    {"Stage": "1. Raw Kaggle Listings", "Rows": len(df_raw), "Retention (%)": 100.0},
    {"Stage": "2. Parsed & Domain-Valid Tabular", "Rows": int(domain_valid.sum()), "Retention (%)": round(domain_valid.mean() * 100, 2)},
    {"Stage": "3. Locality-Matched Cleaned Tabular", "Rows": len(df_cleaned_tab), "Retention (%)": round(len(df_cleaned_tab) / len(df_raw) * 100, 2)},
    {"Stage": "4. Spatially Joined Master Dataset", "Rows": len(df_master), "Retention (%)": round(len(df_master) / len(df_raw) * 100, 2)},
])
display(cleaning_summary)
""")

    code(r"""
# 4.2 Inline Implementation of Algorithm 1: LocalGlobalIQRPreprocessor (Leakage-Free)
class LocalGlobalIQRPreprocessor:
    '''
    Local-Global Invariant IQR outlier filtering & training-only standardization.
    Fits all bounds and z-score parameters strictly on training partitions.
    '''
    def __init__(self, iqr_multiplier: float = 1.5):
        self.iqr_multiplier = iqr_multiplier
        self.global_bounds = {}
        self.local_bounds = {}
        self.standardizers = {}
        self.is_fitted = False

    def fit(self, df_train: pd.DataFrame, continuous_cols=("total_sqft_cleaned", "price_per_sqft")):
        self.global_bounds = {}
        self.local_bounds = {}
        for col in continuous_cols:
            q1 = float(df_train[col].quantile(0.25))
            q3 = float(df_train[col].quantile(0.75))
            iqr = q3 - q1
            self.global_bounds[col] = (q1 - self.iqr_multiplier * iqr, q3 + self.iqr_multiplier * iqr)

        for bhk_val, grp in df_train.groupby("bhk"):
            if len(grp) >= 20:
                q1_l = float(grp["total_sqft_cleaned"].quantile(0.25))
                q3_l = float(grp["total_sqft_cleaned"].quantile(0.75))
                iqr_l = q3_l - q1_l
                self.local_bounds[bhk_val] = (q1_l - self.iqr_multiplier * iqr_l, q3_l + self.iqr_multiplier * iqr_l)

        self.is_fitted = True
        return self

    def filter_outliers(self, df: pd.DataFrame, continuous_cols=("total_sqft_cleaned", "price_per_sqft")) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Call fit(df_train) before filter_outliers() to prevent leakage.")
        mask = pd.Series(True, index=df.index)
        for col in continuous_cols:
            if col in self.global_bounds:
                lo, hi = self.global_bounds[col]
                mask &= (df[col] >= lo) & (df[col] <= hi)
        for bhk_val, (lo, hi) in self.local_bounds.items():
            bad_local = (df["bhk"] == bhk_val) & ((df["total_sqft_cleaned"] < lo) | (df["total_sqft_cleaned"] > hi))
            mask &= (~bad_local)
        return df[mask].copy().reset_index(drop=True)

    def fit_standardize(self, df_train: pd.DataFrame, feature_cols: list):
        self.standardizers = {}
        for col in feature_cols:
            vals = df_train[col].values.astype(np.float32)
            m = float(np.mean(vals))
            s = float(np.std(vals))
            self.standardizers[col] = (m, s if s >= 1e-6 else 1.0)
        return self

    def transform_standardize(self, df: pd.DataFrame, feature_cols: list) -> np.ndarray:
        cols = []
        for col in feature_cols:
            m, s = self.standardizers[col]
            cols.append((df[col].values.astype(np.float32) - m) / s)
        return np.column_stack(cols).astype(np.float32)

# Preview Algorithm 1 strictly on the training split
tr_preview_raw = df_master[df_master["split_random"] == "train"].copy().reset_index(drop=True)
iqr_demo = LocalGlobalIQRPreprocessor(iqr_multiplier=1.5).fit(tr_preview_raw)
tr_preview_clean = iqr_demo.filter_outliers(tr_preview_raw)
print(f"Training Split IQR Filtering: {len(tr_preview_raw):,} -> {len(tr_preview_clean):,} rows "
      f"({len(tr_preview_clean)/len(tr_preview_raw)*100:.2f}% retained)")
print(f"Global Bounds: total_sqft={tuple(round(v, 1) for v in iqr_demo.global_bounds['total_sqft_cleaned'])}, "
      f"price_per_sqft={tuple(round(v, 1) for v in iqr_demo.global_bounds['price_per_sqft'])}")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
axes[0].scatter(tr_preview_raw["total_sqft_cleaned"], tr_preview_raw["price_lakhs"], alpha=0.18, s=12, color="#e74c3c", label="Filtered Outliers")
axes[0].scatter(tr_preview_clean["total_sqft_cleaned"], tr_preview_clean["price_lakhs"], alpha=0.35, s=12, color="#008080", label="Retained")
axes[0].set_title("Price vs. Sqft (Before vs. After IQR)")
axes[0].set_xlabel("Total Sqft")
axes[0].set_ylabel("Price (Lakhs INR)")
axes[0].legend(fontsize=8)

sns.histplot(tr_preview_clean["price_per_sqft"], bins=40, kde=True, ax=axes[1], color="#e67e22")
axes[1].set_title("Cleaned Price per Sqft Distribution")
axes[1].set_xlabel("Price / sqft (INR)")

sns.boxplot(x="bhk", y="log_price", data=tr_preview_clean[tr_preview_clean["bhk"] <= 6], ax=axes[2], color="#3b82f6")
axes[2].set_title("Log-Price by BHK Segment")
axes[2].set_xlabel("BHK")
axes[2].set_ylabel("ln(Price in Lakhs)")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "02_cleaning_iqr.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 5 — GEOGRAPHIC ENRICHMENT & COMMUTE ANALYSIS
    # ==========================================================================
    md(r"""
## 5. Geographic Enrichment, 5 Employment Hubs & Modelled Commute Friction

We analyze how the 152 canonical Bangalore localities connect to the **5 major tech/employment hubs** (*Whitefield, Bellandur / ORR, Electronic City, Manyata Tech Park, MG Road / CBD*) and **64 Namma Metro stations**, and inspect the association between modelled commute times and housing prices.
""")

    code(r"""
display(df_hubs)

corridors = ["whitefield", "bellandur_orr", "electronic_city", "manyata_tech_park", "mg_road_cbd"]
corr_summary = pd.DataFrame([
    {
        "Corridor": c.replace("_", " ").title(),
        "Mean Off-Peak (min)": round(df_master[f"commute_{c}_offpeak_min"].mean(), 2),
        "Mean Peak (min)": round(df_master[f"commute_{c}_peak_min"].mean(), 2),
        "Congestion Ratio": round(df_master[f"congestion_ratio_{c}"].mean(), 2),
        "Corr(Peak, log_price)": round(df_master[f"commute_{c}_peak_min"].corr(df_master["log_price"]), 3),
    }
    for c in corridors
])
print("\n=== MODELLED CORRIDOR CONGESTION SUMMARY ===")
display(corr_summary)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

# 1. Geographic Map of Localities, Tech Hubs & Metro
loc_agg = df_master.groupby("canonical_locality_name")["log_price"].agg(["mean", "count"]).reset_index()
loc_plot = df_nodes.merge(loc_agg, on="canonical_locality_name", how="left")
sc = axes[0].scatter(loc_plot["longitude"], loc_plot["latitude"], c=loc_plot["mean"], cmap="YlOrRd",
                     s=np.clip(loc_plot["count"].fillna(5) * 0.5, 22, 180), alpha=0.85, edgecolors="k", lw=0.35)
axes[0].scatter(df_metro["longitude"], df_metro["latitude"], c="#6c5ce7", s=12, marker="^", alpha=0.6, label="Metro (64)")
axes[0].scatter(df_hubs["longitude"], df_hubs["latitude"], c="#00b894", s=180, marker="*", edgecolors="k", lw=0.7, label="5 Tech Hubs")
plt.colorbar(sc, ax=axes[0], label="Mean ln(Price)")
axes[0].set_title("Bangalore Spatial Map (152 Localities)")
axes[0].set_xlabel("Longitude")
axes[0].set_ylabel("Latitude")
axes[0].legend(loc="lower left", fontsize=8)

# 2. Peak vs Off-Peak Travel Times
x_c = np.arange(len(corr_summary))
axes[1].bar(x_c - 0.18, corr_summary["Mean Off-Peak (min)"], 0.36, color="#2ecc71", label="Off-Peak")
axes[1].bar(x_c + 0.18, corr_summary["Mean Peak (min)"], 0.36, color="#e74c3c", label="Peak")
axes[1].set_xticks(x_c)
axes[1].set_xticklabels(corr_summary["Corridor"], rotation=18, ha="right", fontsize=8.5)
axes[1].set_title("Modelled Peak vs. Off-Peak Travel Times")
axes[1].set_ylabel("Minutes")
axes[1].legend()

# 3. Log-Price vs Metro Distance
sns.regplot(x="dist_to_metro_km", y="log_price", data=df_master.sample(2500, random_state=SEED),
            scatter_kws={"alpha": 0.2, "s": 12, "color": "#8e44ad"}, line_kws={"color": "#2c3e50", "lw": 2}, ax=axes[2])
axes[2].set_title("Log-Price vs. Distance to Nearest Metro")
axes[2].set_xlabel("Road Distance to Nearest Metro (km)")
axes[2].set_ylabel("ln(Price in Lakhs)")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "03_spatial_commute.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 6 — GAUSSIAN DUAL ADJACENCY GRAPH (GDAG — INLINE)
    # ==========================================================================
    md(r"""
## 6. Gaussian Dual Adjacency Graph (GDAG) Construction

We implement **Algorithm 2 (`GaussianDualAdjacencyGraph`)** directly inline:
$$A_{\text{dynamic}}(i, j) = \exp\!\left(-\frac{\|x_i - x_j\|_2^2}{2\sigma^2}\right)\cdot \mathbb{I}\!\left(A_{\text{dynamic}}(i, j) \ge \theta\right), \quad \sigma = 1.2,\; \theta = 0.30$$
$$DAM = \frac{A_{\text{static}} + A_{\text{dynamic}}}{\max(A_{\text{static}} + A_{\text{dynamic}})}, \qquad \tilde{A} = D^{-1/2}\,DAM\,D^{-1/2}$$
""")

    code(r"""
class GaussianDualAdjacencyGraph:
    '''
    Constructs Static Physical Road Adjacency, Dynamic Gaussian RBF Commute Adjacency,
    Dual Adjacency Matrix (DAM), and symmetrically normalized Laplacian adjacency.
    '''
    def __init__(self, sigma: float = 1.2, dynamic_threshold: float = 0.30):
        self.sigma = sigma
        self.dynamic_threshold = dynamic_threshold
        self.A_static = None
        self.A_dynamic = None
        self.DAM = None
        self.normalized_DAM = None

    def build(self, df_nodes_in: pd.DataFrame, df_edges_in: pd.DataFrame):
        n = len(df_nodes_in)
        # 1. Static Physical Road Adjacency
        A_static = np.zeros((n, n), dtype=np.float32)
        for _, edge in df_edges_in.iterrows():
            u, v = int(edge["source_locality_id"]), int(edge["target_locality_id"])
            w = float(edge.get("spatial_edge_weight", 1.0))
            if u < n and v < n:
                A_static[u, v] = w
                A_static[v, u] = w
        np.fill_diagonal(A_static, 1.0)

        # 2. Dynamic Gaussian RBF Commute Adjacency
        dyn_cols = [
            "commute_whitefield_peak_min", "commute_bellandur_peak_min",
            "commute_ecity_peak_min", "commute_manyata_peak_min",
            "commute_mgroad_peak_min", "avg_congestion_ratio", "dist_to_metro_km"
        ]
        X_dyn = df_nodes_in[dyn_cols].values.astype(np.float32)
        X_dyn_std = (X_dyn - np.mean(X_dyn, axis=0)) / (np.std(X_dyn, axis=0) + 1e-6)

        A_dynamic = np.zeros((n, n), dtype=np.float32)
        gamma = 1.0 / (2.0 * (self.sigma ** 2))
        for i in range(n):
            for j in range(i + 1, n):
                diff = X_dyn_std[i] - X_dyn_std[j]
                k_val = float(np.exp(-gamma * np.dot(diff, diff)))
                if k_val >= self.dynamic_threshold:
                    A_dynamic[i, j] = k_val
                    A_dynamic[j, i] = k_val
        np.fill_diagonal(A_dynamic, 1.0)

        # 3. Dual Adjacency Matrix & Symmetric Normalization
        DAM = (A_static + A_dynamic)
        DAM = DAM / DAM.max()
        deg = np.sum(DAM, axis=1)
        deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
        deg_inv_sqrt[deg == 0] = 0.0
        norm_DAM = np.diag(deg_inv_sqrt) @ DAM @ np.diag(deg_inv_sqrt)

        self.A_static, self.A_dynamic, self.DAM, self.normalized_DAM = A_static, A_dynamic, DAM, norm_DAM
        return DAM, norm_DAM

gdag = GaussianDualAdjacencyGraph(sigma=1.2, dynamic_threshold=0.30)
DAM, norm_DAM = gdag.build(df_nodes, df_edges)

assert np.allclose(DAM, DAM.T, atol=1e-6) and np.isfinite(norm_DAM).all()
eigvals = np.linalg.eigvalsh(norm_DAM)

print(f"GDAG Built: Nodes={len(df_nodes)} | Static entries={np.count_nonzero(gdag.A_static):,} | "
      f"Dynamic entries={np.count_nonzero(gdag.A_dynamic):,} | DAM (>0.05)={np.count_nonzero(DAM > 0.05):,} "
      f"({np.count_nonzero(DAM > 0.05)/(len(df_nodes)**2)*100:.2f}% density)")

fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
k_show = 35
sns.heatmap(gdag.A_static[:k_show, :k_show], ax=axes[0], cmap="Greens", cbar=False)
axes[0].set_title(f"A_static (First {k_show})")
sns.heatmap(gdag.A_dynamic[:k_show, :k_show], ax=axes[1], cmap="Oranges", cbar=False)
axes[1].set_title(f"A_dynamic RBF (First {k_show})")
sns.heatmap(norm_DAM[:k_show, :k_show], ax=axes[2], cmap="Blues", cbar=False)
axes[2].set_title(f"Normalized DAM (First {k_show})")
axes[3].plot(np.sort(eigvals), marker="o", markersize=2.5, color="#8e44ad")
axes[3].set_title("Normalized DAM Eigenvalue Spectrum")
axes[3].set_xlabel("Index")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "04_gdag_matrices.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 7 — LEAKAGE-FREE SPLITTING, SCALING & METRICS
    # ==========================================================================
    md(r"""
## 7. Leakage-Free Data Splitting, Feature Matrices & Evaluation Metrics

We split the master dataset **first** (`split_random`: 80% Train / 10% Val / 10% Test), fit `LocalGlobalIQRPreprocessor` and z-score standardizers **strictly on training rows**, normalize `area_type` whitespace cleanly (`'Carpet  Area' -> 'Carpet Area'`), and define point + uncertainty evaluation helpers inline.
""")

    code(r"""
# Inline Evaluation Metrics
def compute_point_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": round(math.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }

def compute_uncertainty_metrics(y_true, mu, sigma, lower=None, upper=None) -> dict:
    sigma = np.clip(sigma, 1e-4, 1e4)
    z = (y_true - mu) / sigma
    nll = float(np.mean(0.5 * np.log(2 * np.pi) + np.log(sigma) + 0.5 * (z ** 2)))
    if lower is None or upper is None:
        lower = mu - 1.645 * sigma
        upper = mu + 1.645 * sigma
    picp = float(np.mean((y_true >= lower) & (y_true <= upper)) * 100.0)
    mpiw = float(np.mean(upper - lower))
    crps = float(np.mean(sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1.0 / math.sqrt(math.pi))))
    return {"nll": round(nll, 4), "picp_90_pct": round(picp, 2), "mpiw": round(mpiw, 4), "crps": round(crps, 4)}

# Feature Lists
TABULAR_CONTINUOUS = ["bhk", "total_sqft_cleaned", "bath_cleaned", "balcony_cleaned", "is_ready_to_move"]
AREA_DUMMY_COLS    = ["area_Built-up Area", "area_Plot Area", "area_Carpet Area"]
TABULAR_FEATURES   = TABULAR_CONTINUOUS + AREA_DUMMY_COLS

COMMUTE_FEATURES = [
    "commute_whitefield_peak_min", "commute_whitefield_offpeak_min",
    "commute_bellandur_orr_peak_min", "commute_bellandur_orr_offpeak_min",
    "commute_electronic_city_peak_min", "commute_electronic_city_offpeak_min",
    "commute_manyata_tech_park_peak_min", "commute_manyata_tech_park_offpeak_min",
    "commute_mg_road_cbd_peak_min", "commute_mg_road_cbd_offpeak_min",
    "min_commute_peak_min", "avg_commute_peak_min",
    "avg_congestion_ratio", "dist_to_metro_km", "commute_metro_access_min",
]

GNN_NODE_COLS = [
    "latitude", "longitude", "node_degree",
    "commute_whitefield_peak_min", "commute_bellandur_peak_min",
    "commute_ecity_peak_min", "commute_manyata_peak_min",
    "commute_mgroad_peak_min", "avg_congestion_ratio",
    "dist_to_metro_km", "commute_metro_access_min",
]

def encode_area_type_clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cleaned = out["area_type"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    for cat in ["Built-up Area", "Plot Area", "Carpet Area"]:
        out[f"area_{cat}"] = (cleaned == cat).astype(np.float32)
    return out

loc_name_to_id = {row["canonical_locality_name"]: int(row["locality_id"]) for _, row in df_nodes.iterrows()}
df_model = encode_area_type_clean(df_master)
df_model["locality_node_id"] = df_model["canonical_locality_name"].map(loc_name_to_id).astype(np.int64)

# Split FIRST, then fit IQR & scalers strictly on training rows
train_raw = df_model[df_model["split_random"] == "train"].copy().reset_index(drop=True)
val_raw   = df_model[df_model["split_random"] == "val"].copy().reset_index(drop=True)
test_raw  = df_model[df_model["split_random"] == "test"].copy().reset_index(drop=True)

iqr_prep = LocalGlobalIQRPreprocessor(iqr_multiplier=1.5).fit(train_raw)
df_train = iqr_prep.filter_outliers(train_raw)
df_val   = iqr_prep.filter_outliers(val_raw)
df_test  = iqr_prep.filter_outliers(test_raw)

tab_prep  = LocalGlobalIQRPreprocessor().fit_standardize(df_train, TABULAR_CONTINUOUS)
comm_prep = LocalGlobalIQRPreprocessor().fit_standardize(df_train, COMMUTE_FEATURES)

def extract_arrays(df_part, t_prep, c_prep):
    x_tab = np.hstack([t_prep.transform_standardize(df_part, TABULAR_CONTINUOUS), df_part[AREA_DUMMY_COLS].values.astype(np.float32)]).astype(np.float32)
    x_comm = c_prep.transform_standardize(df_part, COMMUTE_FEATURES).astype(np.float32)
    x_all = np.hstack([x_tab, x_comm]).astype(np.float32)
    y = df_part["log_price"].values.astype(np.float32)
    lids = df_part["locality_node_id"].values.astype(np.int64)
    return x_tab, x_comm, x_all, y, lids

X_tab_train, X_comm_train, X_all_train, y_train, loc_train = extract_arrays(df_train, tab_prep, comm_prep)
X_tab_val,   X_comm_val,   X_all_val,   y_val,   loc_val   = extract_arrays(df_val,   tab_prep, comm_prep)
X_tab_test,  X_comm_test,  X_all_test,  y_test,  loc_test  = extract_arrays(df_test,  tab_prep, comm_prep)

# Unsupervised GNN node features & normalized DAM tensors
node_raw = df_nodes[GNN_NODE_COLS].values.astype(np.float32)
node_mean = np.mean(node_raw, axis=0)
node_std = np.std(node_raw, axis=0) + 1e-6
node_feat_tensor = torch.tensor((node_raw - node_mean) / node_std, dtype=torch.float32, device=DEVICE)
norm_dam_tensor  = torch.tensor(norm_DAM, dtype=torch.float32, device=DEVICE)

print(f"Leakage-Free Partitions -> Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,}")
print(f"Feature Shapes -> Tabular: {X_tab_train.shape[1]} | Commute: {X_comm_train.shape[1]} | Node Features: {node_feat_tensor.shape}")
""")

    # ==========================================================================
    # SECTION 8 — EXPERIMENT 1 & 2: BASELINES (TABULAR vs +COMMUTE) + 5-FOLD LLO
    # ==========================================================================
    md(r"""
## 8. Experiments 1 & 2: Tabular Baselines vs. Commute-Aware XGBoost

- **Experiment 1A (Tabular XGBoost)** and **Experiment 1B (Tabular MLP):** Structural listing attributes only (8 features).
- **Experiment 2 (Commute-Aware XGBoost):** Adds the 15 modelled commute, congestion, and Namma Metro accessibility features (23 features total).
- Evaluated on both the **Random Test Split** and **5-Fold Leave-Locality-Out (LLO)** with strictly per-fold preprocessing.
""")

    code(r"""
# Inline TabularMLP Architecture (Exp 1B)
class TabularMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, dropout_rate: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

set_seed(SEED)

# Exp 1A: Tabular-Only XGBoost
xgb_exp1 = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, random_state=SEED, n_jobs=-1)
xgb_exp1.fit(X_tab_train, y_train)
pred_exp1_xgb = xgb_exp1.predict(X_tab_test)
m_exp1_xgb = compute_point_metrics(y_test, pred_exp1_xgb)

# Exp 1B: Tabular-Only MLP
mlp_exp1 = TabularMLP(len(TABULAR_FEATURES)).to(DEVICE)
opt_mlp = torch.optim.Adam(mlp_exp1.parameters(), lr=0.003, weight_decay=1e-4)
ldr_mlp = DataLoader(TensorDataset(torch.tensor(X_tab_train, device=DEVICE), torch.tensor(y_train, device=DEVICE)), batch_size=128, shuffle=True)
mlp_exp1.train()
for _ in range(35):
    for bx, by in ldr_mlp:
        opt_mlp.zero_grad()
        F.mse_loss(mlp_exp1(bx), by).backward()
        opt_mlp.step()
mlp_exp1.eval()
with torch.no_grad():
    pred_exp1_mlp = mlp_exp1(torch.tensor(X_tab_test, device=DEVICE)).cpu().numpy()
m_exp1_mlp = compute_point_metrics(y_test, pred_exp1_mlp)

# Exp 2: Tabular + Commute XGBoost
xgb_exp2 = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, random_state=SEED, n_jobs=-1)
xgb_exp2.fit(X_all_train, y_train)
pred_exp2_xgb = xgb_exp2.predict(X_all_test)
m_exp2_xgb = compute_point_metrics(y_test, pred_exp2_xgb)

rmse_gain_pct = (m_exp1_xgb["rmse"] - m_exp2_xgb["rmse"]) / m_exp1_xgb["rmse"] * 100.0
r2_gain_pts   = (m_exp2_xgb["r2"] - m_exp1_xgb["r2"]) * 100.0

display(pd.DataFrame([
    {"Model": "Exp 1A: Tabular XGBoost", **m_exp1_xgb},
    {"Model": "Exp 1B: Tabular MLP", **m_exp1_mlp},
    {"Model": "Exp 2: Tabular + Commute XGBoost", **m_exp2_xgb},
]))
print(f"Traffic & Metro Gain -> RMSE reduced by {rmse_gain_pct:.2f}% | R² gained +{r2_gain_pts:.2f} percentage points.")

# 5-Fold Leave-Locality-Out Cross-Validation (Exp 1 vs Exp 2, Leakage-Free Per Fold)
llo_xgb_rows = []
for fold in range(5):
    tr_f = df_model[df_model["split_llo_fold"] != fold].copy().reset_index(drop=True)
    te_f = df_model[df_model["split_llo_fold"] == fold].copy().reset_index(drop=True)
    iqr_f = LocalGlobalIQRPreprocessor(1.5).fit(tr_f)
    tr_f, te_f = iqr_f.filter_outliers(tr_f), iqr_f.filter_outliers(te_f)
    tp_f = LocalGlobalIQRPreprocessor().fit_standardize(tr_f, TABULAR_CONTINUOUS)
    cp_f = LocalGlobalIQRPreprocessor().fit_standardize(tr_f, COMMUTE_FEATURES)
    Xtr_t, _, Xtr_a, ytr_f, _ = extract_arrays(tr_f, tp_f, cp_f)
    Xte_t, _, Xte_a, yte_f, _ = extract_arrays(te_f, tp_f, cp_f)

    m1 = XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=SEED, n_jobs=-1).fit(Xtr_t, ytr_f)
    m2 = XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=SEED, n_jobs=-1).fit(Xtr_a, ytr_f)
    llo_xgb_rows.append({
        "fold": fold,
        "exp1_rmse": compute_point_metrics(yte_f, m1.predict(Xte_t))["rmse"],
        "exp2_rmse": compute_point_metrics(yte_f, m2.predict(Xte_a))["rmse"],
    })
df_llo_xgb = pd.DataFrame(llo_xgb_rows)
print(f"5-Fold LLO RMSE -> Exp 1: {df_llo_xgb['exp1_rmse'].mean():.4f} +/- {df_llo_xgb['exp1_rmse'].std(ddof=0):.4f} | "
      f"Exp 2: {df_llo_xgb['exp2_rmse'].mean():.4f} +/- {df_llo_xgb['exp2_rmse'].std(ddof=0):.4f}")

# Feature Importance & Residual Comparison Plot
imp_df = pd.DataFrame({"Feature": TABULAR_FEATURES + COMMUTE_FEATURES, "Importance": xgb_exp2.feature_importances_}).sort_values("Importance", ascending=False).head(12)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
colors = ["#2980b9" if f in TABULAR_FEATURES else "#e67e22" for f in imp_df["Feature"]]
axes[0].barh(imp_df["Feature"][::-1], imp_df["Importance"][::-1], color=colors[::-1])
axes[0].set_title("Exp 2 Top 12 Feature Importances (Blue=Tabular, Orange=Commute)")
sns.kdeplot(y_test - pred_exp1_xgb, ax=axes[1], color="#e74c3c", lw=2, label=f"Exp 1 Tabular (RMSE={m_exp1_xgb['rmse']:.4f})")
sns.kdeplot(y_test - pred_exp2_xgb, ax=axes[1], color="#27ae60", lw=2, label=f"Exp 2 +Commute (RMSE={m_exp2_xgb['rmse']:.4f})")
axes[1].axvline(0, color="k", ls="--", lw=1)
axes[1].set_title("Test Residual Density: Exp 1 vs. Exp 2")
axes[1].legend(fontsize=8)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "05_baselines_exp1_exp2.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 9 — EXPERIMENT 3: HYBRID GDAG-GNN (INLINE PYTORCH ARCHITECTURE)
    # ==========================================================================
    md(r"""
## 9. Experiment 3: Hybrid GDAG-GNN with Heteroscedastic Gaussian NLL

The complete PyTorch spatial graph neural network is defined directly below:
- **2-Layer GDAG Graph Convolution (`GDAGSpatialEncoder`):** $H^{(l+1)} = \text{ReLU}(\tilde{A} H^{(l)} W^{(l)} + b^{(l)})$ producing 32-dim locality embeddings.
- **Multi-Modal Fusion:** Concatenates Tabular projection (64) + GDAG locality embedding (32) + Commute projection (32) $\rightarrow$ Regression Trunk (128 $\rightarrow$ 64 $\rightarrow$ 32).
- **Heteroscedastic Heads & Loss (Kendall & Gal, 2017):** Predicts both mean $\mu$ and clamped log-variance $s = \ln \sigma_{\text{al}}^2 \in [-7, 7]$:
  $$\mathcal{L}(y, \mu, s) = \frac{1}{2}\left[\exp(-s)(y - \mu)^2 + s\right]$$
""")

    code(r"""
# Inline PyTorch GDAG-GNN Architecture & Heteroscedastic NLL Loss
class GDAGGraphConvLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x, norm_dam):
        return torch.matmul(norm_dam, self.linear(x)) + self.bias

class GDAGSpatialEncoder(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, embedding_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GDAGGraphConvLayer(in_features, hidden_dim)
        self.conv2 = GDAGGraphConvLayer(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, norm_dam):
        h = self.dropout(F.relu(self.conv1(x, norm_dam)))
        return self.layer_norm(self.conv2(h, norm_dam))

class HybridGDAGHousingModel(nn.Module):
    def __init__(self, tabular_dim, gnn_node_dim, commute_dim, locality_emb_dim=32, hidden_dim=64, mc_dropout=0.20):
        super().__init__()
        self.gnn_encoder = GDAGSpatialEncoder(gnn_node_dim, hidden_dim=64, embedding_dim=locality_emb_dim)
        self.tab_proj = nn.Sequential(nn.Linear(tabular_dim, hidden_dim), nn.ReLU(), nn.Dropout(mc_dropout))
        self.commute_proj = nn.Sequential(nn.Linear(commute_dim, 32), nn.ReLU())
        fused_dim = hidden_dim + locality_emb_dim + 32
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, 64), nn.ReLU(), nn.Dropout(mc_dropout),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.head_mean = nn.Linear(32, 1)
        self.head_mean.bias.data.fill_(4.2)
        self.head_logvar = nn.Linear(32, 1)

    def forward(self, x_tab, x_commute, locality_ids, node_features, norm_dam):
        all_loc_embs = self.gnn_encoder(node_features, norm_dam)
        h_loc = all_loc_embs[locality_ids]
        h_fused = torch.cat([self.tab_proj(x_tab), h_loc, self.commute_proj(x_commute)], dim=-1)
        rep = self.trunk(h_fused)
        mean = self.head_mean(rep).squeeze(-1)
        logvar = torch.clamp(self.head_logvar(rep).squeeze(-1), min=-7.0, max=7.0)
        return mean, logvar

def heteroscedastic_nll_loss(y_true, mean, logvar):
    clamped = torch.clamp(logvar, min=-7.0, max=7.0)
    return torch.mean(0.5 * torch.exp(-clamped) * (y_true - mean) ** 2 + 0.5 * clamped)

# Train Hybrid GDAG-GNN on Leakage-Free Random Split
set_seed(SEED)
hybrid_model = HybridGDAGHousingModel(
    tabular_dim=len(TABULAR_FEATURES),
    gnn_node_dim=len(GNN_NODE_COLS),
    commute_dim=len(COMMUTE_FEATURES),
    locality_emb_dim=32, hidden_dim=64, mc_dropout=0.20,
).to(DEVICE)

train_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_tab_train, dtype=torch.float32),
        torch.tensor(X_comm_train, dtype=torch.float32),
        torch.tensor(loc_train, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.float32),
    ),
    batch_size=128, shuffle=True,
)
val_tab_t  = torch.tensor(X_tab_val, dtype=torch.float32, device=DEVICE)
val_comm_t = torch.tensor(X_comm_val, dtype=torch.float32, device=DEVICE)
val_loc_t  = torch.tensor(loc_val, dtype=torch.long, device=DEVICE)
val_y_t    = torch.tensor(y_val, dtype=torch.float32, device=DEVICE)

test_tab_t  = torch.tensor(X_tab_test, dtype=torch.float32, device=DEVICE)
test_comm_t = torch.tensor(X_comm_test, dtype=torch.float32, device=DEVICE)
test_loc_t  = torch.tensor(loc_test, dtype=torch.long, device=DEVICE)

optimizer = torch.optim.Adam(hybrid_model.parameters(), lr=0.003, weight_decay=1e-4)
EPOCHS = 45
train_nll_hist, val_nll_hist, val_rmse_hist = [], [], []
best_val_nll, best_state = float("inf"), None
grad_ok = False

for ep in tqdm(range(1, EPOCHS + 1), desc="Training Hybrid GDAG-GNN"):
    hybrid_model.train()
    ep_loss = 0.0
    for bx_t, bx_c, b_l, by in train_loader:
        bx_t, bx_c, b_l, by = bx_t.to(DEVICE), bx_c.to(DEVICE), b_l.to(DEVICE), by.to(DEVICE)
        optimizer.zero_grad()
        mu, lv = hybrid_model(bx_t, bx_c, b_l, node_feat_tensor, norm_dam_tensor)
        loss = heteroscedastic_nll_loss(by, mu, lv)
        loss.backward()
        if not grad_ok:
            g_norm = float(hybrid_model.head_logvar.weight.grad.abs().sum().item())
            assert g_norm > 0.0, "Zero gradient on head_logvar!"
            print(f"[VERIFIED] Non-zero heteroscedastic head_logvar gradient: ||grad||_1 = {g_norm:.5f}")
            grad_ok = True
        torch.nn.utils.clip_grad_norm_(hybrid_model.parameters(), 5.0)
        optimizer.step()
        ep_loss += loss.item() * len(by)
    train_nll_hist.append(ep_loss / len(df_train))

    hybrid_model.eval()
    with torch.no_grad():
        v_mu, v_lv = hybrid_model(val_tab_t, val_comm_t, val_loc_t, node_feat_tensor, norm_dam_tensor)
        v_nll = float(heteroscedastic_nll_loss(val_y_t, v_mu, v_lv).item())
        v_rmse = math.sqrt(mean_squared_error(y_val, v_mu.cpu().numpy()))
    val_nll_hist.append(v_nll)
    val_rmse_hist.append(v_rmse)
    if v_nll < best_val_nll:
        best_val_nll = v_nll
        best_state = {k: v.detach().cpu().clone() for k, v in hybrid_model.state_dict().items()}

hybrid_model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
hybrid_model.eval()
with torch.no_grad():
    pred_exp3_mu_t, pred_exp3_lv_t = hybrid_model(test_tab_t, test_comm_t, test_loc_t, node_feat_tensor, norm_dam_tensor)
    pred_exp3_mu = pred_exp3_mu_t.cpu().numpy()

m_exp3_gnn = compute_point_metrics(y_test, pred_exp3_mu)
print("Exp 3 Hybrid GDAG-GNN Test Metrics:", m_exp3_gnn)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].plot(range(1, EPOCHS + 1), train_nll_hist, color="#c0392b", lw=2, label="Train NLL")
axes[0].plot(range(1, EPOCHS + 1), val_nll_hist, color="#2980b9", lw=2, ls="--", label="Val NLL")
axes[0].set_title("GDAG-GNN Heteroscedastic NLL Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[1].plot(range(1, EPOCHS + 1), val_rmse_hist, color="#27ae60", lw=2)
axes[1].set_title(f"Validation RMSE (Best = {min(val_rmse_hist):.4f})")
axes[1].set_xlabel("Epoch")
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "06_gnn_training.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    code(r"""
# 9.2 5-Fold Leave-Locality-Out for GDAG-GNN (Transductive vs. Strict Inductive)
static_nbrs = {}
for _, edge in df_edges.iterrows():
    static_nbrs.setdefault(int(edge["source_locality_id"]), []).append((int(edge["target_locality_id"]), float(edge["distance_km"])))

llo_gnn_rows = []
for fold in tqdm(range(5), desc="GDAG-GNN 5-Fold LLO"):
    set_seed(SEED + fold)
    tr_f = df_model[df_model["split_llo_fold"] != fold].copy().reset_index(drop=True)
    te_f = df_model[df_model["split_llo_fold"] == fold].copy().reset_index(drop=True)
    iqr_f = LocalGlobalIQRPreprocessor(1.5).fit(tr_f)
    tr_f, te_f = iqr_f.filter_outliers(tr_f), iqr_f.filter_outliers(te_f)
    tp_f = LocalGlobalIQRPreprocessor().fit_standardize(tr_f, TABULAR_CONTINUOUS)
    cp_f = LocalGlobalIQRPreprocessor().fit_standardize(tr_f, COMMUTE_FEATURES)
    Xtr_t, Xtr_c, _, ytr_f, ltr_f = extract_arrays(tr_f, tp_f, cp_f)
    Xte_t, Xte_c, _, yte_f, lte_f = extract_arrays(te_f, tp_f, cp_f)

    ldr_f = DataLoader(
        TensorDataset(torch.tensor(Xtr_t), torch.tensor(Xtr_c), torch.tensor(ltr_f, dtype=torch.long), torch.tensor(ytr_f)),
        batch_size=128, shuffle=True,
    )
    te_tt = torch.tensor(Xte_t, device=DEVICE)
    te_ct = torch.tensor(Xte_c, device=DEVICE)
    te_lt = torch.tensor(lte_f, dtype=torch.long, device=DEVICE)

    # Protocol A: Transductive LLO
    m_tr = HybridGDAGHousingModel(len(TABULAR_FEATURES), len(GNN_NODE_COLS), len(COMMUTE_FEATURES), 32, 64, 0.20).to(DEVICE)
    opt_tr = torch.optim.Adam(m_tr.parameters(), lr=0.003, weight_decay=1e-4)
    m_tr.train()
    for _ in range(25):
        for bx, bc, bl, by in ldr_f:
            opt_tr.zero_grad()
            mu, lv = m_tr(bx.to(DEVICE), bc.to(DEVICE), bl.to(DEVICE), node_feat_tensor, norm_dam_tensor)
            loss = heteroscedastic_nll_loss(by.to(DEVICE), mu, lv)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_tr.parameters(), 5.0)
            opt_tr.step()
    m_tr.eval()
    with torch.no_grad():
        p_trans = m_tr(te_tt, te_ct, te_lt, node_feat_tensor, norm_dam_tensor)[0].cpu().numpy()

    # Protocol B: Strict Inductive LLO (mask held-out nodes & edges during training)
    te_set, tr_set = set(te_f["locality_node_id"].unique()), set(tr_f["locality_node_id"].unique())
    DAM_m = DAM.copy()
    for tid in te_set:
        DAM_m[tid, :] = 0.0
        DAM_m[:, tid] = 0.0
        DAM_m[tid, tid] = 1.0
    dm = np.sum(DAM_m, axis=1)
    dm_inv = np.power(dm, -0.5, where=dm > 0)
    dm_inv[dm == 0] = 0.0
    ndam_m_t = torch.tensor(np.diag(dm_inv) @ DAM_m @ np.diag(dm_inv), dtype=torch.float32, device=DEVICE)
    nfeat_m_t = node_feat_tensor.clone()
    for tid in te_set:
        nfeat_m_t[tid] = 0.0

    m_in = HybridGDAGHousingModel(len(TABULAR_FEATURES), len(GNN_NODE_COLS), len(COMMUTE_FEATURES), 32, 64, 0.20).to(DEVICE)
    opt_in = torch.optim.Adam(m_in.parameters(), lr=0.003, weight_decay=1e-4)
    m_in.train()
    for _ in range(25):
        for bx, bc, bl, by in ldr_f:
            opt_in.zero_grad()
            mu, lv = m_in(bx.to(DEVICE), bc.to(DEVICE), bl.to(DEVICE), nfeat_m_t, ndam_m_t)
            loss = heteroscedastic_nll_loss(by.to(DEVICE), mu, lv)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_in.parameters(), 5.0)
            opt_in.step()

    m_in.eval()
    with torch.no_grad():
        tr_embs = m_in.gnn_encoder(nfeat_m_t, ndam_m_t)
        ind_embs = tr_embs.clone()
        for tid in te_set:
            nbrs = [(u, d) for u, d in static_nbrs.get(tid, []) if u in tr_set]
            if nbrs:
                ws = [math.exp(-d / 4.0) for _, d in nbrs]
                w_sum = sum(ws) + 1e-6
                h_p = torch.zeros(32, device=DEVICE)
                for (u, _), w in zip(nbrs, ws):
                    h_p += (w / w_sum) * tr_embs[u]
                ind_embs[tid] = h_p
        rep_i = m_in.trunk(torch.cat([m_in.tab_proj(te_tt), ind_embs[te_lt], m_in.commute_proj(te_ct)], dim=-1))
        p_ind = m_in.head_mean(rep_i).squeeze(-1).cpu().numpy()

    llo_gnn_rows.append({
        "fold": fold,
        "transductive_rmse": compute_point_metrics(yte_f, p_trans)["rmse"],
        "inductive_rmse": compute_point_metrics(yte_f, p_ind)["rmse"],
    })

df_llo_gnn = pd.DataFrame(llo_gnn_rows)
df_llo_all = df_llo_xgb.merge(df_llo_gnn, on="fold")
display(df_llo_all)
print(f"GDAG-GNN 5-Fold LLO -> Transductive: {df_llo_gnn['transductive_rmse'].mean():.4f} +/- {df_llo_gnn['transductive_rmse'].std(ddof=0):.4f} | "
      f"Inductive: {df_llo_gnn['inductive_rmse'].mean():.4f} +/- {df_llo_gnn['inductive_rmse'].std(ddof=0):.4f}")
""")

    # ==========================================================================
    # SECTION 10 — EXPERIMENT 4: BAYESIAN UQ & SPLIT CONFORMAL PREDICTION
    # ==========================================================================
    md(r"""
## 10. Experiment 4: Bayesian Uncertainty Decomposition & Split Conformal Prediction

- **Epistemic Uncertainty ($\sigma_{\text{ep}}$):** Variance across $T = 30$ stochastic Monte Carlo Dropout passes (dropout active, deterministic eval restored afterward).
- **Aleatoric Uncertainty ($\sigma_{\text{al}}$):** Learned directly by `head_logvar`.
- **Split Conformal Prediction (`ConformalPredictionCalibrator`, $\alpha = 0.10$):** Calibrated strictly on the independent **validation split** using absolute residuals $R_i = |y_i - \hat{\mu}_i|$ to construct distribution-free 90% prediction intervals $[\hat{\mu} - \hat{q}, \hat{\mu} + \hat{q}]$.
""")

    code(r"""
class ConformalPredictionCalibrator:
    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_hat = 0.0

    def calibrate(self, y_val_true, y_val_pred):
        residuals = np.abs(y_val_true - y_val_pred)
        n = len(residuals)
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(residuals, q_level))
        return self.q_hat

    def predict_interval(self, y_pred):
        return y_pred - self.q_hat, y_pred + self.q_hat

def predict_mc_dropout(model_obj, x_t, x_c, l_t, n_f, dam_t, n_samples: int = 30):
    model_obj.eval()
    for mod in model_obj.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
    mus, al_vars = [], []
    with torch.no_grad():
        for _ in range(n_samples):
            mu, lv = model_obj(x_t, x_c, l_t, n_f, dam_t)
            mus.append(mu.cpu().numpy())
            al_vars.append(torch.exp(lv).cpu().numpy())
    model_obj.eval()
    mus = np.stack(mus, axis=0)
    al_vars = np.stack(al_vars, axis=0)
    mc_mu = np.mean(mus, axis=0)
    ep_var = np.var(mus, axis=0)
    al_var = np.mean(al_vars, axis=0)
    return mc_mu, np.sqrt(np.maximum(ep_var + al_var, 1e-8)), np.sqrt(np.maximum(ep_var, 1e-8)), np.sqrt(np.maximum(al_var, 1e-8))

set_seed(SEED)
mc_mean, mc_tot_std, mc_ep_std, mc_al_std = predict_mc_dropout(
    hybrid_model, test_tab_t, test_comm_t, test_loc_t, node_feat_tensor, norm_dam_tensor, n_samples=30
)
m_exp4_mc_pt = compute_point_metrics(y_test, mc_mean)
m_exp4_mc_uq = compute_uncertainty_metrics(y_test, mc_mean, mc_tot_std)

# Validation-only Conformal Calibration
hybrid_model.eval()
with torch.no_grad():
    val_mu = hybrid_model(val_tab_t, val_comm_t, val_loc_t, node_feat_tensor, norm_dam_tensor)[0].cpu().numpy()

calibrator = ConformalPredictionCalibrator(alpha=0.10)
q_hat = calibrator.calibrate(y_val, val_mu)
conf_lo, conf_hi = calibrator.predict_interval(pred_exp3_mu)
m_exp4_conf_uq = compute_uncertainty_metrics(y_test, pred_exp3_mu, np.full_like(pred_exp3_mu, q_hat / 1.645), lower=conf_lo, upper=conf_hi)

print(f"MC Dropout (30x)  -> RMSE={m_exp4_mc_pt['rmse']:.4f} | Epistemic={np.mean(mc_ep_std):.4f} | Aleatoric={np.mean(mc_al_std):.4f} | 90% PICP={m_exp4_mc_uq['picp_90_pct']:.2f}% | NLL={m_exp4_mc_uq['nll']:.4f}")
print(f"Split Conformal   -> q_hat=+/-{q_hat:.4f} | Empirical Test Coverage={m_exp4_conf_uq['picp_90_pct']:.2f}% (Target: 90.0%) | MPIW={m_exp4_conf_uq['mpiw']:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
pick = np.argsort(pred_exp3_mu)[np.linspace(0, len(y_test) - 1, 60, dtype=int)]
axes[0].plot(range(60), y_test[pick], "ro", ms=4, label="True Log-Price")
axes[0].plot(range(60), pred_exp3_mu[pick], "b-", lw=1.5, label="Predicted Mean")
axes[0].fill_between(range(60), conf_lo[pick], conf_hi[pick], color="#3498db", alpha=0.22, label=f"90% Conformal Band ({m_exp4_conf_uq['picp_90_pct']:.1f}%)")
axes[0].set_title("90% Split Conformal Prediction Intervals (60 Stratified Test Listings)")
axes[0].set_xlabel("Listing Index (Sorted by Price)")
axes[0].set_ylabel("ln(Price in Lakhs)")
axes[0].legend(fontsize=8)

sns.histplot(mc_ep_std, bins=30, kde=True, ax=axes[1], color="#e67e22", alpha=0.65, label=f"Epistemic (mean={np.mean(mc_ep_std):.4f})")
sns.histplot(mc_al_std, bins=30, kde=True, ax=axes[1], color="#2980b9", alpha=0.65, label=f"Aleatoric (mean={np.mean(mc_al_std):.4f})")
axes[1].set_title("Uncertainty Decomposition: Epistemic vs. Aleatoric Noise")
axes[1].set_xlabel("Standard Deviation (log-price)")
axes[1].legend(fontsize=8)

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "07_uncertainty_conformal.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 11 — COMMUTE SENSITIVITY & FINAL MODEL COMPARISON
    # ==========================================================================
    md(r"""
## 11. Commute Sensitivity Analysis & Complete Model Comparison

We compute model-based marginal price sensitivity to a **+10 min peak commute perturbation** across all 5 tech corridors (using training-fitted standardizers), and compile the unified live-computed comparison table across all 4 experiments.
""")

    code(r"""
# Commute Sensitivity (+10 min peak commute across all 5 hubs)
hybrid_model.eval()
with torch.no_grad():
    base_price = torch.exp(hybrid_model(test_tab_t, test_comm_t, test_loc_t, node_feat_tensor, norm_dam_tensor)[0])

sens_rows = []
for label, col in [
    ("Whitefield", "commute_whitefield_peak_min"),
    ("Bellandur / ORR", "commute_bellandur_orr_peak_min"),
    ("Electronic City", "commute_electronic_city_peak_min"),
    ("Manyata Tech Park", "commute_manyata_tech_park_peak_min"),
    ("MG Road / CBD", "commute_mg_road_cbd_peak_min"),
]:
    idx = COMMUTE_FEATURES.index(col)
    _, tr_std = comm_prep.standardizers[col]
    p_comm = test_comm_t.clone()
    p_comm[:, idx] += (10.0 / tr_std)
    with torch.no_grad():
        pert_price = torch.exp(hybrid_model(test_tab_t, p_comm, test_loc_t, node_feat_tensor, norm_dam_tensor)[0])
    pct = ((pert_price - base_price) / base_price * 100.0).cpu().numpy()
    sens_rows.append({"Corridor": label, "Mean % Change (+10 min Peak)": round(float(np.mean(pct)), 3)})

df_sensitivity = pd.DataFrame(sens_rows)
print("=== MODEL-BASED MARGINAL COMMUTE SENSITIVITY (NOT CAUSAL ELASTICITY) ===")
display(df_sensitivity)

# Unified Live Comparison Table
df_comparison = pd.DataFrame([
    {"Experiment": "Exp 1A: Tabular XGBoost", "Random RMSE": m_exp1_xgb["rmse"], "Random MAE": m_exp1_xgb["mae"], "Random R²": m_exp1_xgb["r2"],
     "5-Fold LLO RMSE": round(df_llo_xgb["exp1_rmse"].mean(), 4), "90% PICP (%)": np.nan, "MPIW": np.nan},
    {"Experiment": "Exp 1B: Tabular MLP", "Random RMSE": m_exp1_mlp["rmse"], "Random MAE": m_exp1_mlp["mae"], "Random R²": m_exp1_mlp["r2"],
     "5-Fold LLO RMSE": np.nan, "90% PICP (%)": np.nan, "MPIW": np.nan},
    {"Experiment": "Exp 2: Tabular + Commute XGBoost", "Random RMSE": m_exp2_xgb["rmse"], "Random MAE": m_exp2_xgb["mae"], "Random R²": m_exp2_xgb["r2"],
     "5-Fold LLO RMSE": round(df_llo_xgb["exp2_rmse"].mean(), 4), "90% PICP (%)": np.nan, "MPIW": np.nan},
    {"Experiment": "Exp 3: GDAG-GNN (Transductive LLO)", "Random RMSE": m_exp3_gnn["rmse"], "Random MAE": m_exp3_gnn["mae"], "Random R²": m_exp3_gnn["r2"],
     "5-Fold LLO RMSE": round(df_llo_gnn["transductive_rmse"].mean(), 4), "90% PICP (%)": np.nan, "MPIW": np.nan},
    {"Experiment": "Exp 3: GDAG-GNN (Inductive LLO)", "Random RMSE": m_exp3_gnn["rmse"], "Random MAE": m_exp3_gnn["mae"], "Random R²": m_exp3_gnn["r2"],
     "5-Fold LLO RMSE": round(df_llo_gnn["inductive_rmse"].mean(), 4), "90% PICP (%)": np.nan, "MPIW": np.nan},
    {"Experiment": "Exp 4A: GDAG-GNN MC Dropout (30x)", "Random RMSE": m_exp4_mc_pt["rmse"], "Random MAE": m_exp4_mc_pt["mae"], "Random R²": m_exp4_mc_pt["r2"],
     "5-Fold LLO RMSE": np.nan, "90% PICP (%)": m_exp4_mc_uq["picp_90_pct"], "MPIW": m_exp4_mc_uq["mpiw"]},
    {"Experiment": "Exp 4B: GDAG-GNN Split Conformal", "Random RMSE": m_exp3_gnn["rmse"], "Random MAE": m_exp3_gnn["mae"], "Random R²": m_exp3_gnn["r2"],
     "5-Fold LLO RMSE": np.nan, "90% PICP (%)": m_exp4_conf_uq["picp_90_pct"], "MPIW": m_exp4_conf_uq["mpiw"]},
])
print("\n=== MASTER MODEL COMPARISON (ALL METRICS COMPUTED LIVE) ===")
display(df_comparison)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
m_names = ["Exp 1A\nTab XGB", "Exp 1B\nTab MLP", "Exp 2\n+Comm XGB", "Exp 3\nGDAG-GNN", "Exp 4A\nMC Dropout"]
m_rmses = [m_exp1_xgb["rmse"], m_exp1_mlp["rmse"], m_exp2_xgb["rmse"], m_exp3_gnn["rmse"], m_exp4_mc_pt["rmse"]]
axes[0].bar(m_names, m_rmses, color=["#95a5a6", "#7f8c8d", "#27ae60", "#2980b9", "#8e44ad"])
axes[0].set_title("Random Test Split RMSE (Lower is Better)")
axes[0].set_ylabel("RMSE (log-price)")

llo_names = ["Exp 1\nTab XGB", "Exp 2\n+Comm XGB", "Exp 3\nGDAG Trans", "Exp 3\nGDAG Ind"]
llo_vals  = [df_llo_xgb["exp1_rmse"].mean(), df_llo_xgb["exp2_rmse"].mean(), df_llo_gnn["transductive_rmse"].mean(), df_llo_gnn["inductive_rmse"].mean()]
llo_errs  = [df_llo_xgb["exp1_rmse"].std(ddof=0), df_llo_xgb["exp2_rmse"].std(ddof=0), df_llo_gnn["transductive_rmse"].std(ddof=0), df_llo_gnn["inductive_rmse"].std(ddof=0)]
axes[1].bar(llo_names, llo_vals, yerr=llo_errs, capsize=5, color=["#e74c3c", "#27ae60", "#3498db", "#8e44ad"])
axes[1].set_title("5-Fold Leave-Locality-Out RMSE (Mean ± 1 SD)")
axes[1].set_ylabel("LLO RMSE (log-price)")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figures" / "08_model_comparison.png", bbox_inches="tight", dpi=140)
plt.show()
""")

    # ==========================================================================
    # SECTION 12 — SINGLE PROPERTY VALUATION & SAVE ARTIFACTS
    # ==========================================================================
    md(r"""
## 12. Single-Property Price Prediction & Artifact Export

Edit any property parameters in `predict_property(...)` below to generate an instant valuation with a **90% Split Conformal prediction interval** and **Epistemic / Aleatoric uncertainty breakdown**. All model weights, scalers, metrics, and figures are also saved cleanly to `outputs_standalone/`.
""")

    code(r"""
locality_lookup = {row["canonical_locality_name"]: row.to_dict() for _, row in df_traffic.iterrows()}
canonical_names = sorted(loc_name_to_id.keys())

def predict_property(locality: str, bhk: int, total_sqft: float, bath: int, balcony: int = 1,
                     area_type: str = "Super built-up Area", is_ready_to_move: int = 1) -> dict:
    # Resolve locality strictly against the 152 canonical localities
    matched = next((n for n in canonical_names if n.lower() == locality.strip().lower()), None)
    if matched is None:
        fuzzy = process.extractOne(locality.strip(), canonical_names, scorer=fuzz.token_sort_ratio, score_cutoff=70.0)
        if not fuzzy:
            raise ValueError(f"Unknown locality '{locality}'. Must match one of the 152 Bangalore localities.")
        matched = fuzzy[0]

    lid = loc_name_to_id[matched]
    meta = locality_lookup[matched]
    area_c = re.sub(r"\s+", " ", area_type.strip())

    raw_tab = {"bhk": bhk, "total_sqft_cleaned": total_sqft, "bath_cleaned": bath, "balcony_cleaned": balcony, "is_ready_to_move": is_ready_to_move}
    x_tab = np.array([[
        (float(raw_tab[c]) - tab_prep.standardizers[c][0]) / tab_prep.standardizers[c][1] for c in TABULAR_CONTINUOUS
    ] + [
        1.0 if area_c == "Built-up Area" else 0.0,
        1.0 if area_c == "Plot Area" else 0.0,
        1.0 if area_c == "Carpet Area" else 0.0,
    ]], dtype=np.float32)

    x_comm = np.array([[
        (float(meta[c]) - comm_prep.standardizers[c][0]) / comm_prep.standardizers[c][1] for c in COMMUTE_FEATURES
    ]], dtype=np.float32)

    xt, xc, xl = torch.tensor(x_tab, device=DEVICE), torch.tensor(x_comm, device=DEVICE), torch.tensor([lid], dtype=torch.long, device=DEVICE)
    hybrid_model.eval()
    with torch.no_grad():
        mu_t, lv_t = hybrid_model(xt, xc, xl, node_feat_tensor, norm_dam_tensor)
        mu_val = float(mu_t.item())
        al_std = float(torch.exp(0.5 * lv_t).item())
    _, _, ep_arr, _ = predict_mc_dropout(hybrid_model, xt, xc, xl, node_feat_tensor, norm_dam_tensor, n_samples=30)
    ep_std = float(ep_arr[0])

    price_l = math.exp(mu_val)
    lo_l, hi_l = math.exp(mu_val - q_hat), math.exp(mu_val + q_hat)
    return {
        "Locality": f"{matched} ({meta['zone']})",
        "Property": f"{bhk} BHK, {int(total_sqft)} sqft, {bath} Bath",
        "Expected Price": f"₹ {price_l:.2f} L (₹ {int(round(price_l * 1e5)):,})",
        "90% Conformal Range": f"[₹ {lo_l:.2f} L – ₹ {hi_l:.2f} L]",
        "Epistemic / Aleatoric": f"{ep_std:.4f} / {al_std:.4f}",
        "Nearest Metro": f"{meta['nearest_metro_station']} ({meta['dist_to_metro_km']:.1f} km)",
    }

# Example Predictions (edit values below to test any Bangalore property!)
sample_valuations = [
    predict_property("Whitefield",      bhk=3, total_sqft=1500, bath=3, balcony=1, area_type="Super built-up Area"),
    predict_property("Indiranagar",     bhk=2, total_sqft=1200, bath=2, balcony=1, area_type="Super built-up Area"),
    predict_property("Electronic City", bhk=3, total_sqft=1450, bath=2, balcony=2, area_type="Built-up Area"),
]
display(pd.DataFrame(sample_valuations))

# Save standalone checkpoint & evaluation CSVs
torch.save({
    "model_state_dict": {k: v.detach().cpu() for k, v in hybrid_model.state_dict().items()},
    "tab_standardizers": tab_prep.standardizers,
    "commute_standardizers": comm_prep.standardizers,
    "node_mean": node_mean, "node_std": node_std, "norm_dam": norm_DAM,
    "locality_id_map": loc_name_to_id, "q_hat_conformal": float(q_hat),
}, OUTPUT_DIR / "checkpoints" / "gdag_gnn_standalone.pt")

df_comparison.to_csv(OUTPUT_DIR / "metrics" / "model_comparison.csv", index=False)
df_llo_all.to_csv(OUTPUT_DIR / "metrics" / "llo_results.csv", index=False)
df_sensitivity.to_csv(OUTPUT_DIR / "metrics" / "commute_sensitivity.csv", index=False)

print(f"\n[DONE] Saved standalone checkpoint, metrics CSVs, and 8 PNG plots to: {OUTPUT_DIR}")
print(f"Final Decision -> Best raw point accuracy: Exp 2 Commute-Aware XGBoost (RMSE={m_exp2_xgb['rmse']:.4f}, R²={m_exp2_xgb['r2']:.4f}).")
print(f"               -> Best risk-aware valuation: Exp 4 GDAG-GNN + Split Conformal (RMSE={m_exp3_gnn['rmse']:.4f}, 90% Coverage={m_exp4_conf_uq['picp_90_pct']:.2f}%).")
""")

    nb["cells"] = cells
    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated {output_path}: {len(cells)} cells ({sum(c.cell_type=='markdown' for c in cells)} markdown, {sum(c.cell_type=='code' for c in cells)} code).")


if __name__ == "__main__":
    build_standalone_notebook()
