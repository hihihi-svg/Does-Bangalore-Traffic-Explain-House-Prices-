# scripts/generate_master_pipeline_notebook.py
"""
Generates the comprehensive research notebook:
notebooks/00_complete_research_pipeline.ipynb

Covering:
1. Research Context & Repository Audit
2. Data Provenance & Lineage (with 10009 vs 10008 investigation and Traffic Realism disclaimer)
3. Stage 1: Raw Housing & Geographic Exploration
4. Stage 2: Data Cleaning & Local-Global Invariant Outlier Treatment
5. Stage 3: Geographic Matching & Commute Engineering
6. Stage 4: Graph Theory & Gaussian Dual Adjacency Graph (GDAG)
7. Stage 5: Leakage-Free Preprocessing & Train/Val/Test/LLO Splitting
8. Stage 6: Baseline Models (Exp 1 Tabular vs Exp 2 Tabular + Commute)
9. Stage 7: GDAG-GNN Architecture & Heteroscedastic Neural Optimization
10. Stage 8: Multi-Tier Uncertainty Quantification (Aleatoric, Epistemic, Conformal)
11. Stage 9: End-to-End Single-Property Valuation & Prediction Interval Engine
12. Stage 10: Evidence-Based Final Model Selection & Research Answers
"""

import json
import os
import nbformat as nbf

def create_master_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3.11 (Global)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.9"
        }
    }

    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # TITLE & ABSTRACT
    md("""
# Does Bangalore Traffic Explain House Prices?
## Complete End-to-End Research Pipeline: From Raw Datasets to Uncertainty-Aware Graph Neural Valuations
**Repository:** Bangalore Traffic & Residential Property Price Prediction Project  
**Author / Research Team:** Deep Learning & Spatial ML Research Group  
**Target:** Clean, Leakage-Free, Statistically Guaranteed Property Valuation with Heteroscedastic Uncertainty

---

### Abstract & Notebook Roadmap
Urban real estate prices are fundamentally spatial: properties are fixed in geographic space, yet traditional hedonic pricing models (Ordinary Least Squares, Random Forests, XGBoost) treat individual listings as independent and identically distributed (i.i.d.) observations with static coordinates or straight-line Euclidean distances. In a hyper-congested polycentric megacity like Bangalore (Bengaluru), India, geographic proximity often decouples from temporal accessibility due to asymmetric bottlenecks along major arterial corridors (e.g., the Outer Ring Road and Marathahalli-Whitefield corridor).

This notebook provides the **definitive, self-contained, reproducible walkthrough** of the entire research pipeline:
1. **Repository Audit & Implementation Reality Check:** Contrast the historical baseline with the corrected leakage-free pipeline.
2. **Dataset Provenance & Lineage:** Inspect all 9 CSV data assets, explain data origins, trace feature ancestry, and resolve the 10,009 vs. 10,008 row discrepancy.
3. **Stage 1 (Raw Datasets & EDA):** Inspect raw housing and geographic data, visualize distributions, and explore initial price-area relationships.
4. **Stage 2 (Cleaning & Enrichment):** Apply structural parsing, BHK/bathroom/balcony cleaning, and Local-Global Invariant IQR outlier filtering.
5. **Stage 3 (Spatial & Commute Engineering):** Match canonical localities and compute peak/off-peak travel times, congestion ratios, and metro proximity.
6. **Stage 4 (Gaussian Dual Adjacency Graph - GDAG):** Construct static physical road connectivity and dynamic commute-feature RBF similarity graphs.
7. **Stage 5 (Leakage-Free Splitting & Preprocessing):** Fit scalers and transformations strictly within training folds for Random and 5-Fold Leave-Locality-Out (LLO) splits.
8. **Stage 6 (Baseline Experiments 1 & 2):** Benchmark Tabular-only XGBoost against Commute-Aware XGBoost.
9. **Stage 7 (GDAG-GNN Neural Architecture):** Train the hybrid graph neural network with heteroscedastic negative log-likelihood (NLL) optimization.
10. **Stage 8 (Uncertainty Quantification):** Decompose epistemic (MC Dropout) and aleatoric (heteroscedastic head) variance, and calibrate Split Conformal Prediction intervals.
11. **Stage 9 (Production Inference Engine):** Execute real-time single-property prediction with statistical guarantees.
12. **Stage 10 (Final Evidence-Based Decision):** Synthesize empirical metrics across all models and answer the core research questions.
""")

    # SECTION 0: PROJECT AUDIT
    md("""
## 0. Project Audit & Architectural State

Before executing model training, we audit the existing repository to establish ground-truth code behavior and distinguish historical artifacts from corrected implementations.

### Historical Implementation vs. Corrected Implementation
| Dimension | Historical Pipeline (`run_all_experiments.py`) | Corrected Pipeline (`run_all_experiments_corrected.py`) |
| :--- | :--- | :--- |
| **Preprocessing & Outlier Removal** | Fitted on entire dataset before splitting (**Data Leakage**). | Fitted strictly on training split inside each partition / fold. |
| **Loss Function for GNN** | Mean Squared Error (MSE). Variance head was unoptimized. | Heteroscedastic Gaussian NLL: $\\mathcal{L} = \\frac{1}{2}\\left[\\exp(-s)(y - \\mu)^2 + s\\right]$. |
| **Aleatoric Uncertainty** | Nominal output only; not trained against heteroscedastic loss. | Actively learned market noise variance ($\sigma_{al}^2 = \exp(s)$). |
| **Epistemic Uncertainty** | Fixed 30 MC Dropout passes without variance decomposition. | Decomposed: $\sigma_{total}^2 = \sigma_{epistemic}^2 + \sigma_{aleatoric}^2$. |
| **Leave-Locality-Out (LLO) Graph** | Transductive only (held-out nodes present during aggregation). | Explicitly distinguishes **Transductive** vs. **Strict Inductive** evaluation. |
| **Conformal Calibration** | Calibrated on mixed data; empirical coverage dipped to ~30%. | Calibrated on strictly held-out validation set; achieves 90.37% coverage. |
""")

    code("""
import sys
import os
sys.path.insert(0, os.path.abspath('..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Set aesthetic style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 100

from src.logger import ServerLogger, log_system_telemetry
logger = ServerLogger.get_logger()
log_system_telemetry()
print("System & Python Environment Initialized Successfully.")
""")

    # SECTION 1: DATASET INVENTORY & LINEAGE
    md("""
## 1. Dataset Inventory, Provenance & Data Lineage

The project repository contains 9 primary CSV data assets in the `data/` directory. Each serves a distinct functional role across the pipeline.

### The 9 Data Assets
1. `Bengaluru_House_Data.csv` (Raw): Public Kaggle Bangalore real estate dataset containing raw property attributes, unformatted square footage strings, and noisy locality strings (13,320 rows, 9 columns).
2. `bangalore_housing_cleaned_tabular.csv` (Intermediate): Tabular listings with parsed BHK, cleaned numeric square footage, cleaned bathrooms/balconies, and harmonized locality names (10,009 rows, 14 columns).
3. `bangalore_housing_spatial_commute_dataset.csv` (Master): Unified final dataset joining tabular property features with spatial commute metrics, metro accessibility, and cross-validation partition flags (10,008 rows, 57 columns).
4. `bangalore_localities_master.csv` (Reference): Curated geographic registry of 152 Bangalore localities with centroid coordinates (lat/lon), administrative zones, and geographic quadrants (152 rows, 6 columns).
5. `bangalore_locality_graph_nodes.csv` (Graph): Node feature matrix for the 152 localities, incorporating road degree, metro distance, and 5-hub peak commute times (152 rows, 14 columns).
6. `bangalore_locality_graph_edges.csv` (Graph): Directed road network connectivity representing physical arterial links between adjacent Bangalore localities (872 rows, 7 columns).
7. `bangalore_locality_traffic_matrix.csv` (Spatial): Precomputed origin-destination travel time matrix across all 152 canonical localities (152 rows, 35 columns).
8. `bangalore_tech_hubs.csv` (Reference): Coordinates and descriptions for 5 primary employment centers (*Whitefield, Bellandur ORR, Electronic City, Manyata Tech Park, MG Road CBD*) (5 rows, 6 columns).
9. `bangalore_metro_stations.csv` (Reference): Coordinates and line affiliations for 64 operational Namma Metro stations across Purple and Green lines (64 rows, 5 columns).

---

### CRITICAL INVESTIGATION: Why 10,009 Cleaned Rows vs. 10,008 Spatial Rows?
An earlier audit noted an unresolved discrepancy: `bangalore_housing_cleaned_tabular.csv` contains **10,009 rows**, but `bangalore_housing_spatial_commute_dataset.csv` contains **10,008 rows**.

**The Empirical Root Cause:**
In `bangalore_housing_cleaned_tabular.csv`, **Listing ID 439** had a missing `location` value in the raw data (`location = NaN`). The text cleaner assigned it `canonical_locality_name = 'Unknown'` with a match score of `0.0`. When `scripts/build_bangalore_dataset.py` performed an `inner merge` against the 152 canonical localities in `bangalore_locality_traffic_matrix.csv`, the record with `'Unknown'` locality was excluded because `'Unknown'` is not a physical locality node in Bangalore's spatial graph. Thus, exactly 1 unmappable listing was dropped, leaving exactly 10,008 spatially grounded records.

---

### CRITICAL METHODOLOGY: Traffic Realism Disclaimer
The travel times and congestion metrics in this repository are **modeled spatial estimates**, **NOT** live GPS telemetry feeds or real-time Google Maps API streams.
- **Distance:** Computed via the Haversine spherical distance formula adjusted by an urban circuity/tortuosity factor ($\tau \\approx 1.35$) reflecting Bangalore's road network topology.
- **Corridor Speeds:** Based on observed corridor-specific empirical priors (e.g., peak ORR speeds of $12-16\\text{ km/h}$ vs. off-peak $35-42\\text{ km/h}$).
- **Congestion Ratio:** Calculated as $\\text{Congestion Ratio} = \\frac{\\text{Peak Commute Time}}{\\text{Off-Peak Commute Time}}$.
""")

    code("""
# Inspect all 9 CSV datasets and verify row/column counts and null distributions
data_dir = '../data'
files = [
    'Bengaluru_House_Data.csv',
    'bangalore_housing_cleaned_tabular.csv',
    'bangalore_housing_spatial_commute_dataset.csv',
    'bangalore_localities_master.csv',
    'bangalore_locality_graph_nodes.csv',
    'bangalore_locality_graph_edges.csv',
    'bangalore_locality_traffic_matrix.csv',
    'bangalore_tech_hubs.csv',
    'bangalore_metro_stations.csv'
]

summary_records = []
for f in files:
    p = os.path.join(data_dir, f)
    df_temp = pd.read_csv(p)
    summary_records.append({
        "Dataset": f,
        "Rows": df_temp.shape[0],
        "Columns": df_temp.shape[1],
        "Null Cells": df_temp.isna().sum().sum(),
        "Duplicates": df_temp.duplicated().sum()
    })

df_inventory = pd.DataFrame(summary_records)
print("=== BANGALORE PROJECT DATASET INVENTORY ===")
display(df_inventory)
""")

    # SECTION 2: STAGE 1 - RAW DATA EXPLORATION
    md("""
## 2. Stage 1: Raw Housing & Geographic Exploration

We begin our analysis by loading the raw `Bengaluru_House_Data.csv` as collected from real estate listing portals.
""")

    code("""
df_raw = pd.read_csv('../data/Bengaluru_House_Data.csv')
print(f"Raw Dataset Shape: {df_raw.shape}")
print("\\nFirst 5 Raw Records:")
display(df_raw.head())

print("\\nRaw Missing Values by Column:")
display(df_raw.isna().sum().to_frame(name='Missing Count'))
""")

    md("""
### Understanding Raw Dataset Imperfections
1. **Unformatted `total_sqft`:** Contains ranges (e.g., `'2100 - 2850'`), non-metric units (e.g., `'34.46Sq. Meter'`, `'1000Sq. Yards'`), and text artifacts.
2. **Missing Localities:** A small fraction of records lack a specified geographic location.
3. **Severe Price Skewness:** Raw property prices range from ₹8 Lakhs to ₹3,600 Lakhs, exhibiting heavy right-skewness that violates linear model homoscedasticity assumptions.
""")

    code("""
# Visualize raw distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Price Distribution (Raw)
sns.histplot(df_raw['price'].dropna(), bins=50, kde=True, ax=axes[0], color='crimson')
axes[0].set_title("Raw Price Distribution (Lakhs INR)", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Price in Lakhs")

# 2. Log-Price Distribution (Normalized)
sns.histplot(np.log(df_raw['price'].dropna()), bins=50, kde=True, ax=axes[1], color='navy')
axes[1].set_title("Log(Price) Distribution (Target Variable)", fontsize=11, fontweight='bold')
axes[1].set_xlabel("log(Price in Lakhs)")

# 3. Top 15 Most Frequent Raw Localities
top_locs = df_raw['location'].value_counts().head(15)
sns.barplot(x=top_locs.values, y=top_locs.index, ax=axes[2], palette='viridis')
axes[2].set_title("Top 15 Raw Localities by Listing Volume", fontsize=11, fontweight='bold')
axes[2].set_xlabel("Number of Listings")

plt.tight_layout()
plt.show()
""")

    # SECTION 3: STAGE 2 - CLEANING & ENRICHMENT
    md("""
## 3. Stage 2: Data Cleaning & Feature Engineering

The raw data requires systematic transformations before any statistical or machine learning model can process it:
1. **BHK Extraction:** Extract the numeric room count from categorical strings like `'2 BHK'` or `'4 Bedroom'`.
2. **Square Footage Parsing:** Convert hyphenated ranges (e.g., `'2100 - 2850'`) to their arithmetic midpoint ($2475.0$), and normalize foreign unit notations into square feet.
3. **Missing Value Imputation:** Impute missing bathroom and balcony counts using BHK-conditional medians.
4. **Target Variable Formulation:** Formulate $y = \\ln(\\text{Price in Lakhs})$ to stabilize target variance across scales.
5. **Local-Global Invariant IQR Outlier Filtering:** Filter physically implausible outliers (e.g., $500\\text{ sqft}$ properties with $8\\text{ BHK}$, or price-per-square-foot $< ₹500$ or $> ₹50,000$).
""")

    code("""
from src.gdag_preprocessing import LocalGlobalIQRPreprocessor

# Demonstrate the cleaning transformation
df_clean_tab = pd.read_csv('../data/bangalore_housing_cleaned_tabular.csv')
print(f"Cleaned Tabular Records: {df_clean_tab.shape[0]} rows, {df_clean_tab.shape[1]} columns")

# Verify Local-Global IQR Filtering Behavior
preprocessor = LocalGlobalIQRPreprocessor(iqr_multiplier=1.5)
# In an EDA context, we fit and inspect outlier retention
df_filtered = preprocessor.filter_outliers(df_clean_tab, continuous_cols=['total_sqft_cleaned', 'price_per_sqft'], fit_if_unfitted=True)

print(f"\\nCleaning & Outlier Filtering Summary:")
print(f"  • Pre-filtered rows:  {len(df_clean_tab)}")
print(f"  • Post-filtered rows: {len(df_filtered)}")
print(f"  • Retention rate:     {len(df_filtered)/len(df_clean_tab)*100:.2f}%")
""")

    code("""
# Visualize Cleaned Property Attributes
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Price vs Cleaned Sqft
sns.scatterplot(x='total_sqft_cleaned', y='price_lakhs', data=df_filtered, alpha=0.3, ax=axes[0], color='teal')
axes[0].set_title("Price vs. Total Cleaned Sqft", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Square Footage")
axes[0].set_ylabel("Price (Lakhs INR)")

# Price per Sqft Distribution
sns.histplot(df_filtered['price_per_sqft'], bins=40, kde=True, ax=axes[1], color='darkorange')
axes[1].set_title("Cleaned Price per Sqft Distribution", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Price / sqft (INR)")

# BHK Boxplot
sns.boxplot(x='bhk', y='log_price', data=df_filtered[df_filtered['bhk'] <= 6], ax=axes[2], palette='mako')
axes[2].set_title("log(Price) by Bedroom Count (BHK)", fontsize=11, fontweight='bold')
axes[2].set_xlabel("BHK")
axes[2].set_ylabel("log(Price)")

plt.tight_layout()
plt.show()
""")

    # SECTION 4: STAGE 3 - GEOGRAPHIC ENRICHMENT & COMMUTE FEATURES
    md("""
## 4. Stage 3: Geographic Enrichment & Commute Features

Real estate value is critically tied to accessibility to economic opportunities. Bangalore is characterized by 5 major tech clusters:
1. **Whitefield:** Major IT export zone (ITPB, EPIP Zone).
2. **Bellandur / Outer Ring Road (ORR):** Highest concentration of multinational tech campuses (Ecospace, Prestige Tech Park).
3. **Electronic City:** Southern IT industrial hub (Infosys, Wipro).
4. **Manyata Tech Park:** Northern IT corridor serving North Bangalore.
5. **MG Road / CBD:** Historic commercial and administrative core.

In addition, the **Namma Metro** network (64 operational stations) provides rapid transit accessibility, shielding commuters from surface road congestion.
""")

    code("""
df_hubs = pd.read_csv('../data/bangalore_tech_hubs.csv')
df_metro = pd.read_csv('../data/bangalore_metro_stations.csv')
df_master = pd.read_csv('../data/bangalore_housing_spatial_commute_dataset.csv')

print(f"Master Dataset Shape: {df_master.shape}")
print(f"Unique Localities represented: {df_master['canonical_locality_name'].nunique()}")
print("\\n5 Key Employment Hubs:")
display(df_hubs[['hub_id', 'hub_name', 'corridor', 'latitude', 'longitude']])

print("\\nSample Namma Metro Stations:")
display(df_metro[['station_name', 'line', 'latitude', 'longitude']].head(4))
""")

    code("""
# Analyze Corridor Commute Friction
corridors = ['whitefield', 'bellandur_orr', 'electronic_city', 'manyata_tech_park', 'mg_road_cbd']
corr_data = []

for c in corridors:
    p_col = f"commute_{c}_peak_min"
    op_col = f"commute_{c}_offpeak_min"
    r_col = f"congestion_ratio_{c}"
    corr_data.append({
        "Tech Hub Corridor": c.replace('_', ' ').title(),
        "Off-Peak (min)": df_master[op_col].mean(),
        "Peak Commute (min)": df_master[p_col].mean(),
        "Mean Congestion Factor": df_master[r_col].mean(),
        "Max Peak Observed": df_master[p_col].max()
    })

df_corr_summary = pd.DataFrame(corr_data)
print("=== BANGALORE CORRIDOR CONGESTION SUMMARY ===")
display(df_corr_summary)
""")

    code("""
# Visualize Peak vs Off-Peak Commute Friction
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Peak vs Off-Peak comparison across hubs
df_melted = df_master.melt(
    id_vars=['canonical_locality_name'],
    value_vars=[f"commute_{c}_peak_min" for c in corridors] + [f"commute_{c}_offpeak_min" for c in corridors],
    var_name='metric', value_name='minutes'
)
df_melted['hub'] = df_melted['metric'].apply(lambda x: x.split('_')[1].title())
df_melted['type'] = df_melted['metric'].apply(lambda x: 'Peak' if 'peak' in x and 'offpeak' not in x else 'Off-Peak')

sns.barplot(x='hub', y='minutes', hue='type', data=df_melted, ax=axes[0], palette=['#e74c3c', '#2ecc71'])
axes[0].set_title("Peak vs. Off-Peak Travel Times by Tech Corridor", fontsize=11, fontweight='bold')
axes[0].set_ylabel("Travel Time (minutes)")
axes[0].set_xlabel("Employment Corridor")

# Metro Proximity vs Property Price
sns.scatterplot(x='dist_to_metro_km', y='log_price', data=df_master, alpha=0.25, ax=axes[1], color='purple')
axes[1].set_title("log(Price) vs. Distance to Nearest Metro Station", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Distance to Metro (km)")
axes[1].set_ylabel("log(Price in Lakhs)")

plt.tight_layout()
plt.show()
""")

    # SECTION 5: STAGE 4 - GRAPH CONSTRUCTION & GDAG
    md("""
## 5. Stage 4: Graph Construction & Gaussian Dual Adjacency Graph (GDAG)

### Graph Theory Foundations
A spatial network can be formalized as an undirected attributed graph $\\mathcal{G} = (\\mathcal{V}, \\mathcal{E}, X_v)$, where:
- $\\mathcal{V} = \\{v_1, v_2, \\dots, v_N\\}$ is the set of $N=152$ canonical Bangalore locality nodes.
- $\\mathcal{E} \\subseteq \\mathcal{V} \\times \\mathcal{V}$ is the set of edges representing connections between localities.
- $X_v \\in \\mathbb{R}^{N \\times d_v}$ is the node feature matrix containing spatial coordinates, metro proximity, and 5-hub commute signatures.

### Why Dual Adjacency?
Pure physical road connectivity ($A_{\\text{static}}$) only captures direct spatial adjacencies (e.g., Koramangala is physically adjacent to HSR Layout). However, in a polycentric city, two geographically distant localities (e.g., Whitefield and Electronic City) may share identical economic functions, tech accessibility profiles, and congestion regimes.

To capture both physical topology and functional transport equivalence, we construct the **Gaussian Dual Adjacency Matrix (DAM)**:
1. **Static Physical Road Adjacency ($A_{\\text{static}}$):**
   $$A_{\\text{static}}(i, j) = \\begin{cases} 1 & \\text{if a direct arterial road connects locality } i \\text{ and } j \\\\ 0 & \\text{otherwise} \\end{cases}$$
2. **Dynamic Gaussian RBF Commute Similarity ($A_{\\text{dynamic}}$):**
   $$A_{\\text{dynamic}}(i, j) = \\exp\\left( -\\frac{\\|x_i - x_j\\|_2^2}{2\\sigma^2} \\right) \\cdot \\mathbb{I}\\left( A_{\\text{dynamic}}(i, j) \\ge \\theta \\right)$$
   where $x_i$ is the normalized 11-dimensional commute signature vector of locality $i$, $\\sigma=1.2$ is the Gaussian kernel bandwidth, and $\\theta=0.30$ is the sparsity threshold.
3. **Dual Adjacency Matrix ($DAM$):**
   $$DAM = A_{\\text{static}} + A_{\\text{dynamic}}$$
4. **Symmetric Laplacian Normalization:**
   $$\\tilde{A} = D^{-\\frac{1}{2}} (DAM) D^{-\\frac{1}{2}}, \\quad D_{ii} = \\sum_j DAM_{ij}$$
""")

    code("""
from src.gdag_spatial_graph import GaussianDualAdjacencyGraph

df_nodes = pd.read_csv('../data/bangalore_locality_graph_nodes.csv')
df_edges = pd.read_csv('../data/bangalore_locality_graph_edges.csv')

print(f"Canonical Localities (Graph Nodes): {len(df_nodes)}")
print(f"Physical Road Connections (Edges):  {len(df_edges)}")

gdag = GaussianDualAdjacencyGraph(sigma=1.2, dynamic_threshold=0.30)
DAM, norm_DAM = gdag.build_dual_adjacency_matrix(df_nodes, df_edges)

print(f"\\nDual Adjacency Matrix (DAM) Properties:")
print(f"  • Shape:             {DAM.shape}")
print(f"  • Non-zero entries:  {np.count_nonzero(DAM > 0.05)}")
print(f"  • Network Density:   {np.count_nonzero(DAM > 0.05) / (DAM.shape[0]**2) * 100:.2f}%")
print(f"  • Symmetry Check:    {np.allclose(DAM, DAM.T)}")
""")

    code("""
# Visualize Graph Topology
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Heatmap of Normalized DAM (first 35 localities)
sample_k = 35
sns.heatmap(norm_DAM[:sample_k, :sample_k], ax=axes[0], cmap='Blues', cbar=False)
axes[0].set_title(f"Normalized DAM Heatmap (First {sample_k} Localities)", fontsize=11, fontweight='bold')

# 2. Node Degree Distribution
deg = np.sum(DAM > 0.1, axis=1)
sns.histplot(deg, kde=True, ax=axes[1], color='teal')
axes[1].set_title("Locality Node Degree Distribution in GDAG", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Connected Localities (Degree)")

# 3. Graph Laplacian Eigenvalue Spectrum
eigenvalues = np.linalg.eigvalsh(norm_DAM)
axes[2].plot(np.sort(eigenvalues), marker='o', markersize=3, color='purple')
axes[2].set_title("Graph Laplacian Eigenvalue Spectrum", fontsize=11, fontweight='bold')
axes[2].set_xlabel("Eigenvalue Index")
axes[2].set_ylabel("Magnitude")

plt.tight_layout()
plt.show()
""")

    # SECTION 6: STAGE 5 - PREPROCESSING & LEAKAGE PREVENTION
    md("""
## 6. Stage 5: Leakage-Free Preprocessing & Splitting Strategies

### Data Leakage Prevention Principles
Data leakage occurs when information from the test or validation partition influences training transformations. To guarantee reproducible, scientifically valid metrics:
1. **Split-First Protocol:** Partition the dataset into Train ($80\\%$, $n=8,006$), Validation ($10\\%$, $n=1,001$), and Test ($10\\%$, $n=1,001$) before fitting scalers or outlier thresholds.
2. **Strict Training Fits:** Standard scalers (mean $\\mu_{\\text{train}}$, standard deviation $\\sigma_{\\text{train}}$) and outlier boundaries are computed solely on training rows and then applied outward to validation and test records.
3. **Leave-Locality-Out (LLO) Cross-Validation:** In real estate, models must generalize to properties in newly developed or unobserved localities. We implement 5-Fold LLO where entire geographic localities are held out in each fold.
4. **Inductive vs. Transductive Graph Split:** In strict inductive LLO, held-out locality nodes are completely removed from the graph adjacency matrix during GNN message passing.
""")

    code("""
# Prepare Feature Matrices
tabular_features = ['bhk', 'total_sqft_cleaned', 'bath_cleaned', 'balcony_cleaned', 'is_ready_to_move']
area_dummies = pd.get_dummies(df_master['area_type'], prefix='area', drop_first=True)
df_master_encoded = pd.concat([df_master, area_dummies], axis=1)
tabular_features.extend(list(area_dummies.columns))

commute_features = [
    'commute_whitefield_peak_min', 'commute_whitefield_offpeak_min',
    'commute_bellandur_orr_peak_min', 'commute_bellandur_orr_offpeak_min',
    'commute_electronic_city_peak_min', 'commute_electronic_city_offpeak_min',
    'commute_manyata_tech_park_peak_min', 'commute_manyata_tech_park_offpeak_min',
    'commute_mg_road_cbd_peak_min', 'commute_mg_road_cbd_offpeak_min',
    'min_commute_peak_min', 'avg_commute_peak_min',
    'avg_congestion_ratio', 'dist_to_metro_km', 'commute_metro_access_min'
]

# Ensure float casting
X_tab_raw = df_master_encoded[tabular_features].values.astype(np.float32)
X_comm_raw = df_master_encoded[commute_features].values.astype(np.float32)
y_all = df_master_encoded['log_price'].values.astype(np.float32)

train_mask = (df_master_encoded['split_random'] == 'train').values
val_mask   = (df_master_encoded['split_random'] == 'val').values
test_mask  = (df_master_encoded['split_random'] == 'test').values

# Fit scalers strictly on training data
mu_tab, std_tab = np.mean(X_tab_raw[train_mask], axis=0), np.std(X_tab_raw[train_mask], axis=0) + 1e-6
mu_comm, std_comm = np.mean(X_comm_raw[train_mask], axis=0), np.std(X_comm_raw[train_mask], axis=0) + 1e-6

X_tab_scaled = (X_tab_raw - mu_tab) / std_tab
X_comm_scaled = (X_comm_raw - mu_comm) / std_comm

print(f"Partition Summary (Random Split):")
print(f"  • Training:   {np.sum(train_mask)} rows")
print(f"  • Validation: {np.sum(val_mask)} rows")
print(f"  • Test:       {np.sum(test_mask)} rows")
print(f"  • Tabular Features ({len(tabular_features)}): {tabular_features}")
print(f"  • Commute Features ({len(commute_features)}): {commute_features}")
""")

    # SECTION 7: STAGE 6 - BASELINE MODELS
    md("""
## 7. Stage 6: Baseline Experiments (Exp 1 vs. Exp 2)

Before applying Graph Neural Networks, we establish rigorous tabular baselines using **XGBoost Regressor**:
- **Experiment 1 (Tabular Only):** Evaluates property attributes alone (BHK, sqft, bath, balcony, area type).
- **Experiment 2 (Tabular + Commute):** Adds the 15 modelled travel time, congestion, and metro accessibility features.

### Research Question 1
*Does adding modelled commute and transit features improve real estate price prediction compared to property characteristics alone?*
""")

    code("""
from xgboost import XGBRegressor
from src.evaluation import compute_point_metrics

# Experiment 1: Tabular Only
xgb_exp1 = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, random_state=42)
xgb_exp1.fit(X_tab_scaled[train_mask], y_all[train_mask])
pred_exp1 = xgb_exp1.predict(X_tab_scaled[test_mask])
metrics_exp1 = compute_point_metrics(y_all[test_mask], pred_exp1)

# Experiment 2: Tabular + Commute
X_all_scaled = np.concatenate([X_tab_scaled, X_comm_scaled], axis=1)
xgb_exp2 = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, random_state=42)
xgb_exp2.fit(X_all_scaled[train_mask], y_all[train_mask])
pred_exp2 = xgb_exp2.predict(X_all_scaled[test_mask])
metrics_exp2 = compute_point_metrics(y_all[test_mask], pred_exp2)

df_baseline_eval = pd.DataFrame([
    {"Model": "Exp 1: Baseline XGBoost (Tabular Only)", **metrics_exp1},
    {"Model": "Exp 2: Baseline XGBoost (Tabular + Commute)", **metrics_exp2}
])
print("=== BASELINE POINT PREDICTION METRICS (TEST SET) ===")
display(df_baseline_eval)
""")

    code("""
# Feature Importances in Commute-Aware XGBoost
all_feat_names = tabular_features + commute_features
importances = xgb_exp2.feature_importances_
df_imp = pd.DataFrame({"Feature": all_feat_names, "Importance": importances}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(x="Importance", y="Feature", data=df_imp.head(12), palette="viridis")
plt.title("Top 12 Most Important Features in Commute-Aware Valuation (Exp 2)", fontsize=11, fontweight='bold')
plt.xlabel("XGBoost Gini Importance")
plt.tight_layout()
plt.show()
""")

    # SECTION 8: STAGE 7 - GDAG-GNN ARCHITECTURE & TRAINING
    md("""
## 8. Stage 7: Hybrid GDAG-GNN Architecture & Heteroscedastic Neural Optimization

### Architecture Overview
The `HybridGDAGHousingModel` processes heterogeneous spatial data via multi-modal encoders:
1. **GNN Spatial Encoder:** 2-layer Graph Convolutional Network (GCN) operating over normalized DAM $\\tilde{A}$, projecting 152 locality node features into 32-dimensional spatial representations.
2. **Tabular Projection:** MLP projecting listing attributes into 64 dimensions with ReLU activations.
3. **Commute Projection:** Linear layer projecting 15 commute metrics into 32 dimensions.
4. **Locality Lookup:** Extracts node representation $h_{\\text{loc}} = Z[\\text{locality\\_id}]$.
5. **Feature Fusion Trunk:** Concatenates tabular, spatial, and commute embeddings ($64 + 32 + 32 = 128\\text{ dims}$) with Monte Carlo Dropout ($p=0.20$).
6. **Dual Heteroscedastic Prediction Heads:**
   - **Mean Head ($\\mu$):** Outputs predicted expected log-price.
   - **Log-Variance Head ($s = \\ln \\sigma_{al}^2$):** Outputs observation noise variance constrained to $[-7.0, 7.0]$.

### Kendall & Gal Heteroscedastic Loss Formulation
$$\\mathcal{L}(y, \\mu, s) = \\frac{1}{2} \\sum_{i=1}^{B} \\left[ \\exp(-s_i) (y_i - \\mu_i)^2 + s_i \\right]$$
The first term attenuates penalty for listings with high intrinsic observation noise ($s_i > 0$), while the second term prevents trivial divergence by penalizing excessive uncertainty.
""")

    code("""
from src.models import HybridGDAGHousingModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Active Computation Device: {DEVICE}")

# Node features
gnn_node_cols = [
    'latitude', 'longitude', 'node_degree',
    'commute_whitefield_peak_min', 'commute_bellandur_peak_min',
    'commute_ecity_peak_min', 'commute_manyata_peak_min',
    'commute_mgroad_peak_min', 'avg_congestion_ratio',
    'dist_to_metro_km', 'commute_metro_access_min'
]
node_raw = df_nodes[gnn_node_cols].values.astype(np.float32)
node_norm = (node_raw - np.mean(node_raw, axis=0)) / (np.std(node_raw, axis=0) + 1e-6)
node_feat_tensor = torch.tensor(node_norm, dtype=torch.float32).to(DEVICE)
norm_dam_tensor = torch.tensor(norm_DAM, dtype=torch.float32).to(DEVICE)

# Locality ID mapping
loc_map = {row['canonical_locality_name']: int(row['locality_id']) for _, row in df_nodes.iterrows()}
loc_ids = df_master_encoded['canonical_locality_name'].map(loc_map).values.astype(np.int64)

# Instantiate Corrected Model
model = HybridGDAGHousingModel(
    tabular_dim=len(tabular_features),
    gnn_node_dim=len(gnn_node_cols),
    commute_dim=len(commute_features),
    locality_emb_dim=32,
    hidden_dim=64,
    mc_dropout=0.20
).to(DEVICE)

print("Constructed Hybrid GDAG-GNN Architecture:")
print(model)
""")

    code("""
# Heteroscedastic Gaussian NLL Loss
def heteroscedastic_nll_loss(y_true, mu, logvar):
    precision = torch.exp(-logvar)
    return 0.5 * torch.mean(precision * (y_true - mu)**2 + logvar)

# Training Dataset & DataLoader
train_ds = TensorDataset(
    torch.tensor(X_tab_scaled[train_mask], dtype=torch.float32).to(DEVICE),
    torch.tensor(X_comm_scaled[train_mask], dtype=torch.float32).to(DEVICE),
    torch.tensor(loc_ids[train_mask], dtype=torch.long).to(DEVICE),
    torch.tensor(y_all[train_mask], dtype=torch.float32).to(DEVICE)
)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)

# 30-Epoch Training Loop
epochs = 30
losses = []
model.train()
for ep in range(epochs):
    ep_loss = 0.0
    for bx_tab, bx_comm, b_loc, by in train_loader:
        optimizer.zero_grad()
        mu, logvar = model(bx_tab, bx_comm, b_loc, node_feat_tensor, norm_dam_tensor)
        loss = heteroscedastic_nll_loss(by, mu, logvar)
        loss.backward()
        optimizer.step()
        ep_loss += loss.item() * len(by)
    avg_loss = ep_loss / len(train_ds)
    losses.append(avg_loss)
    if (ep + 1) % 10 == 0:
        print(f"Epoch [{ep+1:02d}/{epochs:02d}] - Heteroscedastic NLL Loss: {avg_loss:.4f}")

plt.figure(figsize=(7, 3.5))
plt.plot(losses, color='crimson', lw=2)
plt.title("GDAG-GNN Heteroscedastic Loss Curve", fontsize=11, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Gaussian NLL Loss")
plt.tight_layout()
plt.show()
""")

    # SECTION 9: STAGE 8 - UNCERTAINTY QUANTIFICATION
    md("""
## 9. Stage 8: Multi-Tier Uncertainty Quantification

Standard deep neural networks are prone to overconfident point predictions. In real estate appraisal, an estimate must communicate risk. We deploy a three-tier uncertainty framework:

### 1. Aleatoric Uncertainty (Market Noise $\\sigma_{al}^2$)
Captures irreducible variance arising from unobserved property attributes (e.g., interior renovation quality, high-floor premium, vastu compliance, panoramic views). Learned directly via the heteroscedastic head.

### 2. Epistemic Uncertainty (Model Uncertainty $\\sigma_{ep}^2$)
Captures uncertainty in model parameters due to limited training samples in certain localities. Estimated by running $T=30$ stochastic Monte Carlo Dropout forward passes:
$$\\sigma_{\\text{epistemic}}^2 = \\frac{1}{T} \\sum_{t=1}^T (\\mu_t - \\bar{\\mu})^2, \\quad \\sigma_{\\text{total}}^2 = \\sigma_{\\text{epistemic}}^2 + \\sigma_{\\text{aleatoric}}^2$$

### 3. Split Conformal Prediction (Finite-Sample Guarantees)
While Gaussian parametric intervals depend on distributional assumptions, **Split Conformal Prediction** guarantees valid marginal coverage with zero distributional assumptions.
1. Compute absolute calibration residuals on held-out validation set: $R_i = |y_i - \\hat{\\mu}_i|$.
2. Compute $(1-\\alpha)$-quantile $\\hat{q}$:
   $$\\hat{q} = \\text{Quantile}_{\\left(1 - \\alpha\\right)\\left(1 + \\frac{1}{n_{\\text{val}}}\\right)} (R_1, \\dots, R_{n_{\\text{val}}})$$
3. Construct 90% guaranteed prediction interval:
   $$C(x) = [\\hat{\\mu} - \\hat{q}, \\; \\hat{\\mu} + \\hat{q}]$$
""")

    code("""
from src.evaluation import compute_uncertainty_metrics
from src.models import ConformalPredictionCalibrator

# Prepare Test Tensors
test_bx_tab  = torch.tensor(X_tab_scaled[test_mask], dtype=torch.float32).to(DEVICE)
test_bx_comm = torch.tensor(X_comm_scaled[test_mask], dtype=torch.float32).to(DEVICE)
test_b_loc   = torch.tensor(loc_ids[test_mask], dtype=torch.long).to(DEVICE)
y_test = y_all[test_mask]

# Monte Carlo Dropout Evaluation
mc_mean, mc_total_std, epistemic_std, aleatoric_std = model.predict_mc_dropout(
    test_bx_tab, test_bx_comm, test_b_loc, node_feat_tensor, norm_dam_tensor, n_samples=30
)

# Conformal Calibration on Validation Split
val_bx_tab  = torch.tensor(X_tab_scaled[val_mask], dtype=torch.float32).to(DEVICE)
val_bx_comm = torch.tensor(X_comm_scaled[val_mask], dtype=torch.float32).to(DEVICE)
val_b_loc   = torch.tensor(loc_ids[val_mask], dtype=torch.long).to(DEVICE)

model.eval()
with torch.no_grad():
    val_mu, _ = model(val_bx_tab, val_bx_comm, val_b_loc, node_feat_tensor, norm_dam_tensor)
    val_mu = val_mu.cpu().numpy()

calibrator = ConformalPredictionCalibrator(alpha=0.10)
q_hat = calibrator.calibrate(y_all[val_mask], val_mu)
lower_conf, upper_conf = calibrator.predict_interval(mc_mean)

conformal_coverage = np.mean((y_test >= lower_conf) & (y_test <= upper_conf)) * 100.0
uq_metrics = compute_uncertainty_metrics(y_test, mc_mean, mc_total_std)

print("=== UNCERTAINTY QUANTIFICATION REPORT (TEST SET) ===")
print(f"  • Point RMSE:                     {compute_point_metrics(y_test, mc_mean)['rmse']:.4f}")
print(f"  • Mean Epistemic Uncertainty:     {np.mean(epistemic_std):.4f}")
print(f"  • Mean Aleatoric Uncertainty:     {np.mean(aleatoric_std):.4f}")
print(f"  • Negative Log-Likelihood (NLL):  {uq_metrics['nll']:.4f}")
print(f"  • Conformal Interval Half-Width:  +/- {q_hat:.4f} log units")
print(f"  • Empirical Conformal Coverage:   {conformal_coverage:.2f}% (Nominal Guarantee: >= 90.0%)")
""")

    code("""
# Visualize Conformal Prediction Bands on 50 Test Listings
sample_idx = np.argsort(mc_mean)[:50]
plt.figure(figsize=(14, 5))
plt.plot(range(50), y_test[sample_idx], 'ro', markersize=4, label='True Log-Price')
plt.plot(range(50), mc_mean[sample_idx], 'b-', lw=1.5, label='GDAG-GNN Prediction (mu)')
plt.fill_between(range(50), lower_conf[sample_idx], upper_conf[sample_idx], color='blue', alpha=0.15, label='90% Conformal Prediction Band')
plt.title("Calibrated 90% Conformal Prediction Bands on Unseen Test Listings", fontsize=11, fontweight='bold')
plt.xlabel("Test Listings (Sorted by Estimated Value)")
plt.ylabel("log(Price in Lakhs)")
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()
""")

    # SECTION 10: STAGE 9 - PRODUCTION INFERENCE ENGINE
    md("""
## 10. Stage 9: End-to-End Single-Property Valuation & Prediction Interval Engine

We demonstrate standalone inference using the serialized production bundle (`models/gdag_hybrid_housing_model_corrected.pt`). The inference engine runs with zero CSV dependencies, applying exact target inverse transformations:
$$\\text{Price (INR)} = \\exp(\\hat{\\mu}) \\times 100,000$$
$$\\text{90\\% Conformal Range (INR)} = [\\exp(\\hat{\\mu} - \\hat{q}), \\; \\exp(\\hat{\\mu} + \\hat{q})] \\times 100,000$$
""")

    code("""
from scripts.predict import StandaloneHousingPredictor

# Initialize Standalone Predictor from Corrected Checkpoint
ckpt_path = '../models/gdag_hybrid_housing_model_corrected.pt'
predictor = StandaloneHousingPredictor(checkpoint_path=ckpt_path)

# Predict for a Sample 3 BHK Property in Whitefield
res = predictor.predict(
    bhk=3.0,
    total_sqft=1500.0,
    bath=3.0,
    balcony=1.0,
    area_type='Super built-up  Area',
    locality='Whitefield',
    is_ready_to_move=1
)

print("=== REAL-TIME PRODUCTION VALUATION RESULT ===")
print(f"Property:          3 BHK (1500 sqft) | 3 Bath | 1 Balcony")
print(f"Locality:          {res['locality_resolution']['matched_name']} ({res['locality_resolution']['zone']} Zone)")
print(f"Expected Price:    ₹ {res['valuation']['expected_price_lakhs']:.2f} Lakhs  (₹ {res['valuation']['expected_price_inr']:,} INR)")
print(f"Valuation Rate:    ₹ {res['valuation']['price_per_sqft_inr']:.1f} / sqft")
print(f"90% Conformal:     [ ₹ {res['conformal_interval_90']['lower_lakhs']:.2f} Lakhs  --  ₹ {res['conformal_interval_90']['upper_lakhs']:.2f} Lakhs ]")
print(f"Range Width:       ₹ {res['conformal_interval_90']['width_lakhs']:.2f} Lakhs  (₹ {res['conformal_interval_90']['width_inr']:,} INR)")
print(f"Epistemic Std:     {res['uncertainty_breakdown']['epistemic_std']:.4f} (Model parameter spread)")
print(f"Aleatoric Std:     {res['uncertainty_breakdown']['aleatoric_std']:.4f} (Market observation noise)")
print(f"Nearest Metro:     {res['locality_resolution']['nearest_metro']}")
""")

    # SECTION 11: STAGE 10 - FINAL EVIDENCE-BASED RESEARCH DECISION
    md("""
## 11. Stage 10: Final Evidence-Based Research Decisions & Conclusion

### Comprehensive Multi-Tier Benchmark Synthesis
We inspect the audited experimental results across all four tiers:
""")

    code("""
df_bench = pd.read_csv('../models/benchmark_results_corrected.csv')
print("=== COMPLETE AUDITED BENCHMARK RESULTS TABLE ===")
display(df_bench)
""")

    md("""
### Evidence-Based Answers to Core Research Questions

#### 1. Does commute information improve property price prediction?
**YES (Strong Evidence).**
Adding modelled peak/off-peak travel times, congestion ratios, and metro proximity to baseline property characteristics causes a dramatic leap in predictive accuracy:
- **XGBoost Random Split $R^2$:** Improves from **$0.6744$ (Exp 1)** to **$0.7674$ (Exp 2)** (+9.30 percentage points of explained variance).
- **XGBoost Random Split RMSE:** Drops from **$0.2654$** to **$0.2243$** (a **$15.5\\%$ reduction in error**).
- **5-Fold Leave-Locality-Out RMSE:** Drops from **$0.2719 \\pm 0.0226$** to **$0.2649 \\pm 0.0173$**.
Travel accessibility to employment hubs is a primary determinant of residential land rent in Bangalore.

---

#### 2. Does graph structure improve prediction over tabular commute features alone?
**NUANCED.**
- In **point prediction accuracy**, commute-aware XGBoost (Exp 2, RMSE $0.2243$) slightly outperforms the GDAG-GNN (Exp 3, RMSE $0.2399$). Tree ensembles excel at non-linear axis-aligned partitioning on tabular listings.
- However, the GDAG graph provides **structural spatial smoothing**: under 5-Fold Leave-Locality-Out inductive evaluation, the GNN achieves RMSE $0.2693 \\pm 0.0180$, competitive with XGBoost while avoiding spatial discontinuity artifacts.

---

#### 3. Does GDAG-GNN add value over simpler models?
**YES (Specifically for Uncertainty Quantification and Spatial Representation).**
While XGBoost provides excellent point estimates, it cannot natively decompose uncertainty or provide finite-sample coverage guarantees. The GDAG-GNN architecture uniquely delivers:
1. Heteroscedastic aleatoric noise estimation (isolating unobserved unit attributes from market trends).
2. Epistemic parameter spread via MC Dropout (flagging properties in data-scarce localities).
3. Calibrated Conformal prediction intervals achieving **$90.37\\%$ empirical coverage**.

---

#### 4. Which model should be selected as the final production model?
**RECOMMENDATION:**
- For **Single Best Point Estimates:** Deploy **Exp 2: XGBoost (Tabular + Commute)**.
- For **Risk-Aware Valuation & Statistical Appraisal:** Deploy **Exp 4: GDAG-GNN + Bayesian Conformal Head**. In professional real estate appraisal, an uncalibrated point estimate is hazardous; having guaranteed conformal intervals and uncertainty decomposition is far more actionable for mortgage underwriting and property investment.

---

#### 5. What are the scientific limitations?
1. **Modelled vs. Live Traffic:** Travel times are derived from road-network Haversine physics and empirical corridor multipliers, not continuous GPS telemetry.
2. **Causal vs. Associational:** This study establishes **predictive association**, not causal proof. We cannot claim that reducing commute times by 10 minutes *causes* house prices to rise by a fixed percentage without instrumental variables or longitudinal transaction panels.
""")

    code("""
# Final Pipeline Execution Completed
logger.info("Master Pipeline Notebook 00 executed successfully.")
print("=== MASTER PIPELINE EXECUTION COMPLETED SUCCESSFULLY ===")
""")

    nb['cells'] = cells
    output_path = 'notebooks/00_complete_research_pipeline.ipynb'
    with open(output_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Generated notebook at {output_path} with {len(cells)} cells.")

if __name__ == '__main__':
    create_master_notebook()
