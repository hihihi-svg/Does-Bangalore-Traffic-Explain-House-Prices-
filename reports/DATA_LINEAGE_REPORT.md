# Data Lineage, Provenance & Feature Ancestry Report

**Project:** Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads  
**Repository Directory:** `C:\Users\lalan\Desktop\Deep Learning`  
**Execution Timestamp:** 2026-11-30  
**Status:** Verified & Code-Audited  

---

## 1. Executive Summary

This report establishes the complete provenance, dependency chain, and transformation ancestry for every dataset and engineered feature in the repository. It resolves historical ambiguities regarding row count discrepancies and establishes clear methodological boundaries regarding traffic realism.

---

## 2. Complete Inventory of Repository Data Assets

| # | Dataset Filename | Provenance / Source | Functional Role | Rows | Cols | Missing Cells | Duplicates | Downstream Consumer |
|---|---|---|---|---:|---:|---:|---:|---|
| **1** | `Bengaluru_House_Data.csv` | Public Kaggle Bangalore Housing Dataset | Raw real estate listings containing uncleaned strings, unit ranges, and noisy localities. | 13,320 | 9 | 6,201 | 529 | `scripts/build_bangalore_dataset.py` (Stage 1) |
| **2** | `bangalore_housing_cleaned_tabular.csv` | Output of Tabular Preprocessing | Parsed BHK, numeric square footage, median-imputed baths/balconies, and harmonized localities. | 10,009 | 14 | 1 | 0 | Geographic merge step in data builder |
| **3** | `bangalore_housing_spatial_commute_dataset.csv` | Unified Master Research Dataset | Final joined dataset pairing listings with 5-hub commute metrics, metro proximity, and fold partitions. | 10,008 | 57 | 3,941 | 0 | All baseline models, GNN training, and benchmark evaluation |
| **4** | `bangalore_localities_master.csv` | BBMP GIS / Curated OpenStreetMap Centroids | Registry of 152 canonical Bangalore localities with lat/lon centroids, zones, and quadrants. | 152 | 6 | 0 | 0 | Locality harmonization & graph node construction |
| **5** | `bangalore_locality_graph_nodes.csv` | Spatial Graph Feature Engineering | 152 graph nodes with road degree, metro distance, and 5-hub peak travel time signatures. | 152 | 14 | 0 | 0 | GDAG GNN Spatial Encoder (`src/gdag_spatial_graph.py`) |
| **6** | `bangalore_locality_graph_edges.csv` | Bangalore Arterial Road Network GIS | Directed physical road connectivity between adjacent localities (Ring roads, radial arterials). | 872 | 7 | 0 | 0 | Static adjacency matrix $A_{\text{static}}$ construction |
| **7** | `bangalore_locality_traffic_matrix.csv` | Origin-Destination Circuity & Speed Model | Precomputed O-D matrix across 152 canonical localities with peak/off-peak travel times. | 152 | 35 | 0 | 0 | Spatial enrichment in `scripts/build_bangalore_dataset.py` |
| **8** | `bangalore_tech_hubs.csv` | Curated Bangalore IT Corridors | Centroids and descriptions for 5 major employment clusters (Whitefield, Bellandur, E-City, Manyata, CBD). | 5 | 6 | 0 | 0 | Commute feature generation & corridor friction analysis |
| **9** | `bangalore_metro_stations.csv` | BMRCL Namma Metro Operational Network | Coordinates and line affiliations for 64 operational stations (Purple and Green lines). | 64 | 5 | 0 | 0 | Nearest-station Haversine and transit accessibility calculation |

---

## 3. Investigation & Resolution of Dataset Discrepancies

### A. The 10,009 Cleaned Rows vs. 10,008 Spatial Rows Discrepancy
An earlier project audit identified that `bangalore_housing_cleaned_tabular.csv` has **10,009 rows**, whereas `bangalore_housing_spatial_commute_dataset.csv` has **10,008 rows**.

**Empirical Investigation Findings:**
1. Cross-referencing `listing_id` between both files reveals that exactly one listing is omitted: **Listing ID 439**.
2. Inspecting Listing ID 439 in `bangalore_housing_cleaned_tabular.csv`:
   - `listing_id`: 439
   - `location`: `NaN` (Missing in raw Kaggle listing)
   - `canonical_locality_name`: `'Unknown'`
   - `locality_match_score`: `0.0`
   - `bhk`: 3.0, `total_sqft_cleaned`: 1600.0, `price_lakhs`: 86.0
3. In `scripts/build_bangalore_dataset.py` (Line 849):
   ```python
   df_merged = df_clean.merge(df_loc_traffic, on="canonical_locality_name", how="inner")
   ```
4. Because `'Unknown'` is not a valid geographic node in the 152 Bangalore locality registry (`bangalore_locality_traffic_matrix.csv`), Listing 439 dropped during the inner join.
5. **Conclusion:** This is not a random defect or indexing error. It is a necessary and mathematically sound exclusion: listings lacking geographic coordinates cannot be assigned road graph connectivity or commute features.

### B. Missing Value Distribution in Master Dataset (`nulls = 3,941`)
The master dataset has 3,941 missing cells distributed across exactly three columns:
- `society`: 3,507 nulls (raw housing developer/society string retained for archival reference).
- `bath`: 57 nulls (raw uncleaned bathroom column from Kaggle).
- `balcony`: 377 nulls (raw uncleaned balcony column from Kaggle).

**Critical Validation:** All engineered and model-consumed attributes (`bath_cleaned`, `balcony_cleaned`, `total_sqft_cleaned`, `log_price`, all commute features, and graph IDs) have **0 null values** across all 10,008 rows.

---

## 4. Traffic Realism & Methodology Disclosure

> [!IMPORTANT]
> The travel times and congestion metrics in this repository are **modeled spatial estimates**, **NOT** live GPS telemetry feeds, Uber movement panels, or continuous Google Maps API scrapes.

### Physical & Mathematical Formulation of Commute Times:
1. **Haversine Distance ($d_H$):**
   $$d_H(i, j) = 2 R \arcsin \sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos \phi_i \cos \phi_j \sin^2\left(\frac{\Delta \lambda}{2}\right)}$$
   where $R = 6371\text{ km}$.
2. **Road Circuity / Tortuosity Factor ($\tau$):**
   Bangalore's radial-concentric road network deviates significantly from Euclidean straight lines. Distance is scaled by an urban circuity factor:
   $$d_{\text{road}}(i, j) = \tau \times d_H(i, j), \quad \tau \approx 1.35$$
3. **Corridor-Specific Speeds & Congestion Multipliers:**
   Each of the 5 tech hub corridors is parameterized with empirical off-peak speeds ($v_{\text{offpeak}} \approx 32 - 42\text{ km/h}$) and peak bottleneck congestion multipliers ($\gamma_{\text{peak}} \approx 2.1 - 2.65$):
   $$t_{\text{offpeak}} = \frac{d_{\text{road}}}{v_{\text{offpeak}}} \times 60, \quad t_{\text{peak}} = t_{\text{offpeak}} \times \gamma_{\text{corridor}}$$
4. **Congestion Ratio:**
   $$\text{Congestion Ratio} = \frac{t_{\text{peak}}}{t_{\text{offpeak}}}$$

---

## 5. Master Feature Lineage Table

| Final Feature Name | Original Source | Transformation / Derivation | Purpose / Scientific Role | Consumed By |
|---|---|---|---|---|
| `bhk` | `Bengaluru_House_Data.csv` (`size`) | Regex pattern extraction: `(\d+)\s*(?:BHK\|Bedroom)` | Core hedonic room capacity | Baselines, GNN Tabular Encoder, CLI Predictor |
| `total_sqft_cleaned` | `Bengaluru_House_Data.csv` (`total_sqft`) | Midpoint parsing of ranges (`2100-2850` $\rightarrow 2475$), unit conversion | Primary physical property scale | Baselines, GNN Tabular Encoder, CLI Predictor |
| `bath_cleaned` | `Bengaluru_House_Data.csv` (`bath`) | Median imputation conditional on BHK | Functional utility capacity | Baselines, GNN Tabular Encoder, CLI Predictor |
| `balcony_cleaned` | `Bengaluru_House_Data.csv` (`balcony`) | Median imputation conditional on BHK | Amenity indicator | Baselines, GNN Tabular Encoder, CLI Predictor |
| `is_ready_to_move` | `Bengaluru_House_Data.csv` (`availability`) | Binary indicator (`1` if 'Ready To Move', else `0`) | Possession immediacy premium | Baselines, GNN Tabular Encoder, CLI Predictor |
| `area_type_*` | `Bengaluru_House_Data.csv` (`area_type`) | One-hot dummy encoding (Super built-up, Plot, Carpet) | Architectural space classification | Baselines, GNN Tabular Encoder, CLI Predictor |
| `log_price` | `Bengaluru_House_Data.csv` (`price`) | Natural log: $y = \ln(\text{price\_lakhs})$ | **Target Variable**: Variance-stabilized target | All Model Losses & Evaluation |
| `price_per_sqft` | Derived (`price_lakhs`, `total_sqft_cleaned`) | $(\text{price} \times 100,000) / \text{sqft}$ | Outlier boundary filtering | LocalGlobalIQRPreprocessor |
| `canonical_locality_name`| `Bengaluru_House_Data.csv` (`location`) | RapidFuzz token sort matching against 152 master localities | Spatial grounding & graph node linking | Graph Join, LLO Split, Visualization |
| `locality_match_score` | Locality Cleaner | RapidFuzz similarity score ($[0, 100]$) | Quality assurance & provenance audit | Spatial QA |
| `commute_*_peak_min` (5 Hubs) | Master Locality Matrix & Hub Centroids | $\tau \times d_H / v_{\text{peak}}$ across Whitefield, Bellandur, E-City, Manyata, CBD | Peak travel friction to major employment centers | Exp 2 XGBoost, GNN Commute Encoder |
| `commute_*_offpeak_min` (5 Hubs) | Master Locality Matrix & Hub Centroids | $\tau \times d_H / v_{\text{offpeak}}$ | Base physical travel time | Exp 2 XGBoost, GNN Commute Encoder |
| `congestion_ratio_*` (5 Hubs) | Derived (`peak_min` / `offpeak_min`) | Ratio of peak to off-peak duration | Peak bottleneck friction penalty | Correlation & EDA |
| `min_commute_peak_min` | Derived | $\min_{h} (t_{\text{peak}, h})$ | Proximity to nearest tech hub | Exp 2 XGBoost, EDA |
| `avg_commute_peak_min` | Derived | $\frac{1}{5} \sum_{h=1}^5 t_{\text{peak}, h}$ | City-wide employment accessibility | Exp 2 XGBoost, GNN Commute Encoder |
| `dist_to_metro_km` | `bangalore_metro_stations.csv` | Minimum Haversine distance to nearest of 64 stations | Rapid transit accessibility | Exp 2 XGBoost, GNN Node Features |
| `commute_metro_access_min` | Derived (`dist_to_metro_km`) | First-mile access time ($d_{\text{metro}} / 20\text{ km/h} \times 60$) | Transit friction penalty | Exp 2 XGBoost, GNN Node Features |
| `split_random` | Data Builder Partition | Random $80/10/10$ stratification into train/val/test | Standard i.i.d. evaluation | All Benchmark Experiments |
| `split_llo_fold` | Data Builder Partition | Locality-level hash into 5 folds ($k \in \{0, 1, 2, 3, 4\}$) | Spatial cross-validation on unseen localities | 5-Fold LLO Cross-Validation |
