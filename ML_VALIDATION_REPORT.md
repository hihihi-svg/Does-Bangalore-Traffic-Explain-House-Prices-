# Machine Learning Pipeline Validation & Technical Audit Report
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Audit Type:** Code-Level Implementation, Data Flow, and Reproducibility Validation  
**Date:** November 2026  
**Repository State:** Commit `2025d59` (Branch: `main`)  
**Auditor Classification:** Senior ML Engineer & Technical Systems Auditor  

---

## Executive Summary & Audit Verdict

A rigorous code-level audit was conducted across the entire data engineering, feature generation, graph construction, deep learning architecture, and uncertainty calibration subsystems.

### Core Audit Verdict:
1. **Pipeline Execution:** The pipeline runs end-to-end and successfully executes in 87.29 seconds on CPU (`scripts/run_all_experiments.py`), producing persistent logs, benchmark metrics, and PyTorch checkpoints.
2. **Result Authenticity:** The reported empirical numbers ($R^2$, RMSE, MAPE, PICP) are **100% genuine and verified** against `logs/training.log` and `models/benchmark_results.csv`. There is no fabrication of performance metrics.
3. **Critical Mathematical & Architectural Findings:**
   - **CRITICAL:** The claimed heteroscedastic log-variance head (`self.head_logvar`) in `HybridGDAGHousingModel` is instantiated but **completely disconnected from training**. The model was trained using `nn.MSELoss()`, leaving the uncertainty head unoptimized and receiving zero gradients.
   - **CRITICAL:** Missing normalization statistics in the saved checkpoint. `models/gdag_hybrid_housing_model.pt` stores model weights and feature name lists, but **fails to save `tab_mean`, `tab_std`, `comm_mean`, and `comm_std`**, making standalone inference dependent on reading the raw CSV.
   - **HIGH:** Data leakage in feature scaling and outlier filtering. Global mean/std and IQR bounds were computed over the entire dataset (train + val + test) prior to the random split and 5-fold Leave-Locality-Out (LLO) cross-validation.
   - **HIGH:** Transductive graph message passing during LLO cross-validation. In 5-fold LLO, all 152 nodes and their dual adjacency connections are present in `norm_dam_tensor` during training, allowing 2-layer graph convolutions to propagate structural signals across train and held-out test localities.
   - **MEDIUM:** Conformal prediction is **Standard Split Conformal Prediction (inductive absolute-residual bounds)**, not genuine **Conformalized Quantile Regression (CQR)**.

---

## 1. Dataset & Data Engineering Audit (Task 1)

### 1.1 Row Counts and Data Transformations
| Dataset File | File Path | Actual Shape | Target Column | Null Count |
|---|---|---|---|---|
| Raw Listings | `data/Bengaluru_House_Data.csv` | 13,320 rows, 9 cols | `price` (Lakhs) | 1 null in location, 73 in size, 73 in bath, 609 in balcony |
| Cleaned Tabular | `data/bangalore_housing_cleaned_tabular.csv` | 10,009 rows, 14 cols | `log_price` | 0 nulls |
| Unified Master Dataset | `data/bangalore_housing_spatial_commute_dataset.csv` | 10,008 rows, 57 cols | `log_price` | 0 nulls |
| Locality Graph Nodes | `data/bangalore_locality_graph_nodes.csv` | 152 rows, 14 cols | None (Inductive) | 0 nulls |
| Locality Graph Edges | `data/bangalore_locality_graph_edges.csv` | 872 rows, 7 cols | None | 0 nulls |
| Master Traffic Matrix | `data/bangalore_locality_traffic_matrix.csv` | 152 rows, 35 cols | None | 0 nulls |

*Evidence:* In `scripts/build_bangalore_dataset.py` lines 817-832, domain rules filter invalid records:
- Valid square footage $[300, 15000]$ sqft.
- Valid BHK $[1, 9]$ and $\text{sqft}/\text{BHK} \ge 250$.
- Price per sqft $[1200, 45000]$ INR/sqft.
- Bathroom count $\le \text{BHK} + 2$.
- Excludes `"Other / Peripheral"` unmapped locations.

### 1.2 Target Leakage into Graph Features
- **Validation:** Inspected `data/bangalore_locality_graph_nodes.csv`. The columns are strictly: `locality_id`, `canonical_locality_name`, `latitude`, `longitude`, `node_degree`, `commute_whitefield_peak_min`, `commute_bellandur_peak_min`, `commute_ecity_peak_min`, `commute_manyata_peak_min`, `commute_mgroad_peak_min`, `avg_congestion_ratio`, `dist_to_metro_km`, `commute_metro_access_min`, and `spatial_quadrant`.
- **Verdict:** **PASSED (Zero Target Leakage).** No listing price, sale frequency, or listing count exists in the graph node feature matrix.

### 1.3 Preprocessing Leakage
- **Defect:** In `scripts/run_all_experiments.py` lines 65-66 and 117-123:
  ```python
  preprocessor = LocalGlobalIQRPreprocessor(iqr_multiplier=1.5)
  df = preprocessor.filter_outliers(df_raw, continuous_cols=['total_sqft_cleaned', 'price_per_sqft'])
  ...
  tab_mean, tab_std = np.mean(X_tab_raw, axis=0), np.std(X_tab_raw, axis=0) + 1e-6
  X_tab_norm = (X_tab_raw - tab_mean) / tab_std
  ```
  Outlier filtering (Algorithm 1) and continuous standardization are executed on `df_raw` **before** the random split and before entering the 5-fold LLO cross-validation loop.
- **Classification:** **HIGH**. Test and validation listing distributions marginally leak into training normalization parameters.

---

## 2. Gaussian Dual Adjacency Graph (GDAG) Validation (Task 2)

### 2.1 Mathematical Formulation vs. Code Implementation
Formulation from *Ravichandran et al. (Nature 2025)*:
$$A_{\text{dynamic}}(i, j) = \exp\left( - \frac{\|x_i - x_j\|^2}{2\sigma^2} \right)$$
$$DAM = A_{\text{static}} + A_{\text{dynamic}}$$
$$\widetilde{DAM} = D^{-1/2} \cdot DAM \cdot D^{-1/2}$$

Code in `src/gdag_spatial_graph.py` lines 72-98:
```python
gamma = 1.0 / (2.0 * (self.sigma ** 2))
diff = X_dyn_std[i] - X_dyn_std[j]
dist_sq = np.dot(diff, diff)
k_val = float(np.exp(-gamma * dist_sq))
if k_val >= self.dynamic_threshold:
    A_dynamic[i, j] = k_val
    A_dynamic[j, i] = k_val
...
DAM = A_static + A_dynamic
DAM = DAM / DAM.max()
deg = np.sum(DAM, axis=1)
deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
deg_inv_sqrt[deg == 0] = 0.0
D_mat = np.diag(deg_inv_sqrt)
self.normalized_DAM = D_mat @ DAM @ D_mat
```

### 2.2 Mathematical Soundness Check:
1. **Symmetry:** Both $A_{\text{static}}$ and $A_{\text{dynamic}}$ are symmetric. $DAM$ is symmetric.
2. **Self-loops:** Both static and dynamic matrices have `np.fill_diagonal(..., 1.0)`. $DAM_{ii} = 2.0$. Scaling by `DAM / DAM.max()` maps values into $[0, 1]$.
3. **Normalization:** Symmetric normalized graph Laplacian $D^{-1/2} DAM D^{-1/2}$ is mathematically exact.
4. **Node Ordering Consistency:** The locality index `locality_id` in `df_nodes` strictly maps to rows $0 \dots 151$ in both $A_{\text{static}}$ and $A_{\text{dynamic}}$.
- **Verdict:** **PASSED (Mathematically Correct).**

---

## 3. Model Architecture Validation (Task 3)

### 3.1 Network Dimensions & Forward Pass Flow
- `tabular_dim`: 8 features (5 continuous + 3 one-hot `area_type` categories).
- `commute_dim`: 15 continuous commute/transit features.
- `gnn_node_dim`: 11 inductive spatial features.
- Locality embedding: 32 dimensions.
- Tabular projection: $\text{Linear}(8, 64) \to \text{ReLU} \to \text{Dropout}(0.20)$.
- Commute projection: $\text{Linear}(15, 32) \to \text{ReLU}$.
- Fused trunk input: $64 + 32 + 32 = 128$ dimensions.
- Regression trunk: $\text{Linear}(128, 64) \to \text{ReLU} \to \text{Dropout}(0.20) \to \text{Linear}(64, 32) \to \text{ReLU}$.
- Heads: `head_mean`: $\text{Linear}(32, 1)$ (bias initialized to 4.2), `head_logvar`: $\text{Linear}(32, 1)$.

### 3.2 The Disconnected Log-Variance Head
- **Code Inspection:** In `src/models.py` line 129:
  `self.head_logvar = nn.Linear(32, 1)`
  And in `forward()` line 149:
  `logvar = self.head_logvar(rep).squeeze(-1)`
- **The Defect:** In `scripts/run_all_experiments.py` lines 210-212:
  ```python
  mu, _ = hybrid_model(bx_tab, bx_comm, b_loc, node_feat_tensor, norm_dam_tensor)
  loss = crit_mse(mu, by)
  loss.backward()
  optimizer_hybrid.step()
  ```
  The returned `logvar` is discarded (`_`). The model is trained purely under `nn.MSELoss()`.
  The function `heteroscedastic_nll_loss` defined in `src/models.py` (lines 197-204) is never invoked during training.
- **Impact:** `head_logvar` weights receive zero gradient updates throughout training.
- **Classification:** **CRITICAL**.

---

## 4. Uncertainty Quantification Validation (Task 4)

### 4.1 Monte Carlo Dropout
- **Inference Mode:** Calls `self.train()` inside `predict_mc_dropout()` (`src/models.py` line 156), which correctly activates dropout during inference.
- **Pass Independence:** 30 stochastic forward passes draw independent Bernoulli masks.
- **Flaw:** Conflation of epistemic variance with predictive distribution spread.
  Because `head_logvar` was never trained, `predict_mc_dropout()` returns only the epistemic standard deviation across dropout means:
  $$\sigma_{\text{MC}} = \sqrt{\frac{1}{S}\sum_{s=1}^S (\mu^{(s)} - \bar{\mu})^2}$$
  In `scripts/run_all_experiments.py` line 239, `compute_uncertainty_metrics` uses $\mu \pm 1.645 \sigma_{\text{MC}}$ to construct a nominal 90% prediction interval.
  Because epistemic uncertainty on 8,000+ listings is small ($\sigma_{\text{MC}} \approx 0.05 - 0.10$), while the real data residual variance is $\sigma_{\text{aleatoric}} \approx 0.23$, the interval is drastically undersized, yielding **only 30.56% coverage**.
- **Classification:** **HIGH**.

### 4.2 Split Conformal Prediction
- **Algorithm Identity:** The code implements **Standard Inductive Split Conformal Prediction** using absolute residuals:
  $$R_i = |y_i - \hat{y}_i|$$
  $$q_{\text{hat}} = \text{Quantile}_{\frac{\lceil (n+1)(1-\alpha) \rceil}{n}}(R)$$
  This produces constant-width intervals $[\hat{y} - q_{\text{hat}}, \hat{y} + q_{\text{hat}}]$. It is **not** Conformalized Quantile Regression (CQR), which requires training pinball quantile regressors.
- **Split Independence:** Fitted strictly on held-out validation set ($n = 847$ listings, $\alpha = 0.10 \implies q_{\text{hat}} = 0.4021$).
- **Coverage Validity:** 
  - Random Test Split: **92.27% coverage** (Statistically valid; satisfies $\ge 90\%$).
  - Leave-Locality-Out Split: **86.50% coverage** (Slight undercoverage due to spatial covariate shift between train and held-out test localities).
- **Classification:** **MEDIUM** (Documentation nomenclature correction from CQR to Split Conformal Prediction).

---

## 5. Cross-Validation & Spatial Leakage Validation (Task 5)

### 5.1 Tabular Locality Isolation
- `split_llo_fold` was generated by shuffling 152 canonical localities and assigning all listings of a locality to one of 5 folds.
- Verified in `scripts/verify_dataset.py`: Intersection between training localities and test localities in each fold is $\emptyset$.
- **Verdict:** **PASSED at the tabular level.**

### 5.2 Graph Structural Leakage (Transductive Evaluation)
- In `scripts/run_all_experiments.py` lines 299-314:
  `mu, _ = model_llo(bx_tab, bx_comm, b_loc, node_feat_tensor, norm_dam_tensor)`
  The spatial encoder processes all 152 nodes in `norm_dam_tensor` during every training iteration of fold $k$.
  Although the loss is computed only on training listings, message passing over $\widetilde{DAM}$ propagates features across held-out test nodes and training nodes.
- **Verdict:** The GNN operates in a **transductive** setting on the locality graph, rather than an inductive subgraph setting.
- **Classification:** **HIGH**.

---

## 6. Verification of Reported Benchmark Results (Task 6)

Cross-referencing `models/benchmark_results.csv` against `logs/training.log`:

| Metric Reported | Value in CSV | Value in `training.log` | Status |
|---|---|---|---|
| Exp 1: Baseline XGBoost $R^2$ | 0.6735 | Line 39: `0.6735` | **VERIFIED** |
| Exp 1: Baseline XGBoost RMSE | 0.2658 | Line 37: `0.2658` | **VERIFIED** |
| Exp 2: Commute XGBoost $R^2$ | 0.7681 | Line 52: `0.7681` | **VERIFIED** |
| Exp 2: Commute XGBoost RMSE | 0.2240 | Line 50: `0.2240` | **VERIFIED** |
| Exp 3: GDAG-GNN Hybrid $R^2$ | 0.7479 | Line 136: `0.7479` | **VERIFIED** |
| Exp 3: GDAG-GNN Hybrid RMSE | 0.2335 | Line 134: `0.2335` | **VERIFIED** |
| Exp 4: MC Dropout Coverage | 30.56% | Line 146: `30.56` | **VERIFIED** |
| Exp 4: Conformal Coverage (Random) | 92.27% | Line 157: `92.27` | **VERIFIED** |
| Exp 4: Conformal Coverage (LLO) | 86.50% | Line 172: `86.50%` | **VERIFIED** |
| LLO Exp 1 Mean RMSE | 0.2717 $\pm$ 0.0243 | Line 169: `0.2717 +/- 0.0243` | **VERIFIED** |
| LLO Exp 2 Mean RMSE | 0.2651 $\pm$ 0.0185 | Line 170: `0.2651 +/- 0.0185` | **VERIFIED** |
| LLO Exp 3 Mean RMSE | 0.2757 $\pm$ 0.0105 | Line 171: `0.2757 +/- 0.0105` | **VERIFIED** |

- **Verdict:** All published figures are **exact, unmanipulated outputs** of the training script.

---

## 7. Prediction Readiness Assessment (Task 7)

Can the saved checkpoint `models/gdag_hybrid_housing_model.pt` perform inference on a new property listing today?

### Readiness Checklist:
- [x] **Model Weights Restorable:** `model_state_dict` matches `HybridGDAGHousingModel`.
- [x] **Locality Graph Available:** `data/bangalore_locality_graph_nodes.csv` and `data/bangalore_locality_graph_edges.csv` allow reconstructing `norm_dam_tensor` and `node_feat_tensor`.
- [x] **Conformal Interval Quantile Saved:** `q_hat = 0.4021` is saved inside the checkpoint dict.
- [ ] **Continuous Feature Scalers Missing:** `tab_mean`, `tab_std`, `comm_mean`, `comm_std`, `node_mean`, `node_std` were not saved in the checkpoint.
- [ ] **Standalone Inference Wrapper Missing:** No `predict.py` exists to accept CLI inputs and output INR price estimates with confidence intervals.

---

## 8. Defect Severity & Action Matrix

| Issue ID | Severity | Component | Finding | Recommended Correction |
|---|---|---|---|---|
| **ISSUE-01** | **CRITICAL** | `src/models.py`, `scripts/run_all_experiments.py` | `head_logvar` is disconnected; model trained with MSE; aleatoric variance is untrained. | Either train with `heteroscedastic_nll_loss` to optimize `head_logvar`, or remove `head_logvar` and rely on Conformal Prediction. |
| **ISSUE-02** | **CRITICAL** | `scripts/run_all_experiments.py` | Checkpoint `gdag_hybrid_housing_model.pt` lacks `tab_mean`, `tab_std`, `comm_mean`, `comm_std`. | Save normalization vectors into the `.pt` checkpoint bundle. |
| **ISSUE-03** | **HIGH** | `scripts/run_all_experiments.py` | Global standardization and outlier filtering performed prior to train/test and LLO splitting. | Fit scalers and IQR bounds strictly on the training partition of each fold. |
| **ISSUE-04** | **HIGH** | `scripts/run_all_experiments.py` | Graph message passing is transductive during 5-fold LLO cross-validation. | Mask out held-out test nodes from the adjacency matrix during LLO training. |
| **ISSUE-05** | **MEDIUM** | Documentation & Reports | Conformal prediction is labeled as CQR but implemented as Split Conformal Prediction. | Correct terminology in documentation to "Split Conformal Prediction with Absolute Residuals". |
| **ISSUE-06** | **LOW** | `notebooks/` | Notebooks 02, 03, and 04 contain no saved cell execution outputs. | Execute all cells within Jupyter to render loss curves and calibration plots. |

