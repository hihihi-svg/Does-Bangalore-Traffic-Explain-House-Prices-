# Notebook Consolidation & Validation Report
## `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb`

**Validation Date:** 2026-12-06  
**Validated Deliverable:** `Bangalore_Traffic_House_Price_Prediction_Complete.ipynb` (51 cells: 18 Markdown, 33 Code)  
**Validation Status:** **PASSED** — Full `nbformat` Schema Validation, Python AST Syntax Validation, and 100% End-to-End Execution (33/33 Code Cells, 0 Errors)

---

## 1. Source Notebooks & Repository Modules Inspected

All five original project notebooks and all core Python source modules were inspected in full prior to consolidation:

### Source Notebooks Inspected (in order)
1. `notebooks/00_complete_research_pipeline.ipynb` (36 cells — master reference pipeline)
2. `notebooks/01_bangalore_gdag_preprocessing_and_eda.ipynb` (12 cells — Algorithm 1 Local-Global IQR & corridor congestion EDA)
3. `notebooks/02_gaussian_dual_adjacency_graph_gdag.ipynb` (10 cells — Algorithm 2 GDAG, DAM, eigenvalue spectrum & PyG tensors)
4. `notebooks/03_baseline_models_exp1_and_exp2.ipynb` (10 cells — Exp 1 Tabular vs. Exp 2 Commute-Aware XGBoost + 5-fold LLO)
5. `notebooks/04_gdag_gnn_and_bayesian_uncertainty_exp3_exp4.ipynb` (14 cells — Hybrid GDAG-GNN, MC Dropout, Split Conformal intervals & Whitefield commute perturbation)

### Repository Modules & Scripts Inspected
- `src/gdag_preprocessing.py` (`LocalGlobalIQRPreprocessor`)
- `src/gdag_spatial_graph.py` (`GaussianDualAdjacencyGraph`)
- `src/models.py` (`TabularMLP`, `GDAGGraphConvLayer`, `GDAGSpatialEncoder`, `HybridGDAGHousingModel`, `ConformalPredictionCalibrator`, `heteroscedastic_nll_loss`)
- `src/evaluation.py` (`compute_point_metrics`, `compute_uncertainty_metrics`, `log_evaluation_summary`)
- `src/logger.py` (`ServerLogger`, `log_system_telemetry`)
- `scripts/build_bangalore_dataset.py`, `scripts/run_all_experiments_corrected.py`, `scripts/predict.py`

---

## 2. Dataset & Module Dependencies Verified

All **9 CSV datasets** and **5 source modules** are tracked in the project GitHub repository (`https://github.com/hihihi-svg/Does-Bangalore-Traffic-Explain-House-Prices-.git`) and verified programmatically by Section 2.1 and Section 3.3 of the notebook:

- **Housing CSVs:** `Bengaluru_House_Data.csv` (13,320×9), `bangalore_housing_cleaned_tabular.csv` (10,009×14), `bangalore_housing_spatial_commute_dataset.csv` (10,008×57).
- **Geographic & Graph CSVs:** `bangalore_localities_master.csv` (152×6), `bangalore_locality_graph_nodes.csv` (152×14), `bangalore_locality_graph_edges.csv` (872×7).
- **Traffic & Transit CSVs:** `bangalore_locality_traffic_matrix.csv` (152×35), `bangalore_tech_hubs.csv` (5×6), `bangalore_metro_stations.csv` (64×5).
- **Row Count Discrepancy Verified:** Confirmed that Listing ID `439` (`location = NaN` → `'Unknown'`) accounts for the exact difference between 10,009 cleaned tabular rows and 10,008 spatially joined rows.
- **Zero Target Leakage in Graph Nodes Verified:** Automated assertion confirms no price-derived columns exist in `bangalore_locality_graph_nodes.csv`.

---

## 3. Original Research Methodology Preserved

- **Algorithm 1 (`LocalGlobalIQRPreprocessor`):** 1.5× IQR global bounds (`total_sqft_cleaned`, `price_per_sqft`) + local BHK sub-environment bounds ($\ge 20$ samples), fitted strictly on training data.
- **Algorithm 2 (`GaussianDualAdjacencyGraph`):** $\sigma = 1.2$, `dynamic_threshold = 0.30`, $A_{\text{static}} + A_{\text{dynamic}}$ normalized by max weight, and symmetric normalization $\tilde{A} = D^{-1/2}\,DAM\,D^{-1/2}$.
- **Feature Definitions:** Exact 8 tabular features, 15 commute & metro features, and 11 GNN node features.
- **Model Architectures:** Exact `TabularMLP`, `XGBRegressor` baselines, and `HybridGDAGHousingModel` (2-layer GCN spatial encoder 11→64→32, tabular projection 8→64, commute projection 15→32, fusion trunk 128→64→32, dual mean and clamped log-variance heads).
- **Loss & UQ Methods:** Heteroscedastic Gaussian NLL ($\mathcal{L} = \frac{1}{2}[\exp(-s)(y-\mu)^2 + s]$), 30-pass Monte Carlo Dropout epistemic/aleatoric variance decomposition, and validation-calibrated Split Conformal Prediction ($\alpha = 0.10$).
- **Evaluation Protocols:** 80/10/10 `split_random` + 5-fold Leave-Locality-Out (`split_llo_fold`) under both **Transductive** and **Strict Inductive** (node/edge masked + road-neighbor projection) graph settings.

---

## 4. Bugs & Inconsistencies Corrected During Consolidation

| # | Source Location | Issue Discovered | Resolution Applied in Unified Notebook |
|---|---|---|---|
| **1** | Notebooks `03`, `04` | Standardized features on the full dataset before splitting and skipped training-only IQR filtering, causing test/val preprocessing leakage. | Implemented split-first protocol: `LocalGlobalIQRPreprocessor` and z-score standardizers are fitted exclusively on training partitions (both Random Split and inside every LLO fold). |
| **2** | Notebook `04` | Trained `HybridGDAGHousingModel` using `nn.MSELoss()`, leaving `head_logvar` completely untrained. | Switched to verified `heteroscedastic_nll_loss` from `src/models.py`, added gradient clipping, validation best-checkpoint selection, and an explicit assertion verifying non-zero gradients on `head_logvar`. |
| **3** | Notebook `04` | Markdown referred to "Conformal Prediction (CQR Calibrated Intervals)" while code ran absolute-residual Split Conformal Prediction. | Preserved `ConformalPredictionCalibrator` and accurately documented it as distribution-free Split Conformal Prediction with absolute residuals. |
| **4** | `scripts/run_all_experiments_corrected.py` | `encode_area_type()` matched `'Carpet Area'` (one space), whereas `Bengaluru_House_Data.csv` stores `'Carpet  Area'` (two spaces), leaving all 67 Carpet Area records unencoded as 0. | Added `normalize_and_encode_area_type()` collapsing repeated internal whitespace cleanly across training and single-property inference. |
| **5** | `src/models.py` (`predict_mc_dropout`) | Called `self.train()` without restoring `self.eval()` after stochastic passes. | Wrapped MC Dropout in `run_mc_dropout_safe()` that enables `train()` strictly on `nn.Dropout` layers and always restores `model.eval()` afterward. |
| **6** | Notebook `04` (Cell 13) | Whitefield commute perturbation scaled `+10 min` by full-dataset `np.std(df[...])` over only 100 samples. | Scaled perturbation using training-fitted `comm_prep.standardizers[col]` across all test listings and expanded to all 5 employment corridors plus a sweep curve. |
| **7** | Notebooks `00`–`04` | Hardcoded local relative paths (`../data/...`, `../models/...`). | Replaced with dynamic `PROJECT_ROOT` resolution supporting Google Colab (GitHub clone or ZIP upload) and local root execution with zero `../` references. |

---

## 5. Syntax & Schema Validation Results

- **`nbformat.validate(nb)` (v4 schema):** **PASSED**
- **Python `ast.parse()` across all 33 code cells:** **PASSED (33/33 valid)**
- **Relative `../` path scan:** **0 occurrences**
- **Placeholder (`TODO` / `FIXME`) scan:** **0 occurrences**

---

## 6. Full End-to-End Execution Validation Results

Executed from Cell 1 through Section 17 using `nbconvert.preprocessors.ExecutePreprocessor` on **CPU** (`Python 3.11.9`, `PyTorch 2.6.0+cpu`, `XGBoost 2.1.4`, `SEED = 42`):

- **Total Execution Time (CPU):** `698.7 seconds` (~11.6 minutes; ~1.5–2.5 minutes on Colab T4 GPU)
- **Code Cells Executed:** `33 / 33` (`execution_count` 1..33, **0 null cells**, **0 exceptions**)
- **Embedded Figures Verified:** `10 / 10` high-DPI PNG figures rendered and saved inside both the `.ipynb` and `outputs_colab_pipeline/figures/`
- **Saved Artifact Bundle:** 16 files verified in `outputs_colab_pipeline/` (`gdag_hybrid_housing_model_colab.pt`, 3 metrics CSVs, test predictions CSV, `execution_config.json`, 10 PNGs)

### Actual Live-Computed Metrics (Zero Hardcoded Values)

| Experiment | Features | Random RMSE | Random MAE | Random MAPE (%) | Random $R^2$ | 5-Fold LLO RMSE (Mean ± SD) | 90% PICP (%) | MPIW | NLL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1A: Tabular XGBoost** | 8 Tabular | 0.2670 | 0.2078 | 5.09% | 0.6706 | 0.2721 ± 0.0232 | — | — | — |
| **Exp 1B: Tabular MLP** | 8 Tabular | 0.3024 | 0.2399 | 5.72% | 0.5775 | — | — | — | — |
| **Exp 2: Tabular + Commute XGBoost** | 23 (Tab + Comm) | **0.2219** | **0.1682** | **4.12%** | **0.7723** | **0.2649 ± 0.0159** | — | — | — |
| **Exp 3: Hybrid GDAG-GNN (Transductive LLO)** | 23 + 152-Node GDAG | 0.2299 | 0.1807 | 4.41% | 0.7556 | 0.2731 ± 0.0184 | — | — | — |
| **Exp 3: Hybrid GDAG-GNN (Inductive LLO)** | 23 + Masked GDAG | 0.2299 | 0.1807 | 4.41% | 0.7556 | 0.2706 ± 0.0164 | — | — | — |
| **Exp 4A: GDAG-GNN MC Dropout (30x)** | 23 + GDAG + UQ | 0.2294 | 0.1808 | 4.42% | 0.7569 | — | 90.96% | 0.7663 | -0.0867 |
| **Exp 4B: GDAG-GNN Split Conformal ($\alpha=0.10$)** | 23 + GDAG + Conformal | 0.2299 | 0.1807 | 4.41% | 0.7556 | — | **90.73%** | 0.7688 | -0.0508 |

- **Uncertainty Decomposition:** Learned Aleatoric Std = `0.2241`, MC Dropout Epistemic Std = `0.0600`, Split Conformal $\hat{q} = \pm 0.3844$.
- **Commute Sensitivity (+10 min peak across test set):** MG Road / CBD `-1.259%`, Bellandur / ORR `-0.762%`, Manyata Tech Park `-0.040%`, Electronic City `+0.170%`, Whitefield `+0.658%`.

---

## 7. Remaining Limitations & Unverified Environments

1. **Colab Cloud-Specific Hooks Not Live-Tested Locally:** Execution was fully verified on the local Windows CPU environment (`IN_COLAB = False`). The `google.colab.drive.mount()` and `google.colab.files.upload()` branches inside `if IN_COLAB:` are syntactically validated and follow standard Google Colab APIs, but require a live Google Colab session to trigger interactively.
2. **CUDA GPU Path:** Verified automatic fallback to CPU; CUDA execution (`torch.cuda.is_available()`) could not be exercised on this CPU-only host machine, though all tensors and models consistently target `DEVICE`.
3. **Interactive Widget Clicks:** `ipywidgets` UI constructed without error in headless execution; interactive click callbacks require a live Jupyter/Colab frontend.
4. **Scientific Data Limitations:** Commute times remain physics/corridor-modelled estimates rather than live GPS probe telemetry, and cross-sectional asking prices support predictive association rather than causal inference.
