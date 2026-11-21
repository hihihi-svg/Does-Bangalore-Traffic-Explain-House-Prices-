# Machine Learning Pipeline Corrections & Validation Report (Phase 2)
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Auditor & Implementation Specialist:** Senior ML Engineer & Technical Auditor  
**Date:** November 2026  
**Execution Script:** [`scripts/run_all_experiments_corrected.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments_corrected.py)  
**Test Suite:** [`tests/test_pipeline_corrections.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/tests/test_pipeline_corrections.py)  

---

## 1. Executive Summary

In Phase 1, a comprehensive audit identified four primary defects:
1. **Preprocessing Data Leakage:** Outlier bounds and standardization statistics were computed on the entire dataset prior to partitioning and cross-validation.
2. **Disconnected Heteroscedastic Log-Variance Head:** `self.head_logvar` was initialized but never trained because the training loop used `MSELoss` and discarded the logvar output.
3. **Severe MC Dropout Under-Coverage:** Epistemic variance alone was treated as total predictive uncertainty, resulting in only 30.56% coverage for a 90% nominal interval.
4. **Conflated Transductive vs. Inductive Graph Evaluation:** 5-fold Leave-Locality-Out (LLO) cross-validation allowed graph message passing to propagate features across training and held-out test localities.
5. **Incomplete Checkpoint Persistence:** Standardization statistics were omitted from the saved PyTorch model bundle.

In Phase 2, all five defects have been **incrementally resolved, mathematically verified, regression-tested (8/8 tests passing), and empirically benchmarked**.

---

## 2. Itemized Code Corrections & Implementation Details

### Correction 1: Leakage-Free Preprocessing Architecture (Task 1)
- **Files Modified:** [`src/gdag_preprocessing.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/src/gdag_preprocessing.py), [`scripts/run_all_experiments_corrected.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments_corrected.py).
- **Implementation:**
  - Upgraded `LocalGlobalIQRPreprocessor` to follow the Scikit-Learn `fit()` / `transform()` paradigm.
  - In `scripts/run_all_experiments_corrected.py`, data is partitioned into `train_raw`, `val_raw`, and `test_raw` **before** any statistical calculation.
  - Algorithm 1 (Local-Global Invariant IQR) fits outlier thresholds strictly on `train_raw`:
    $$\text{Bounds}_{\text{global}} = [Q_1(X_{\text{train}}) - 1.5\text{IQR},\; Q_3(X_{\text{train}}) + 1.5\text{IQR}]$$
  - Validation and test sets are filtered using the training-fitted bounds.
  - Continuous feature standardizers (`fit_standardize`) calculate mean $\mu_{\text{train}}$ and standard deviation $\sigma_{\text{train}}$ strictly from training records.
  - Inside the 5-fold Leave-Locality-Out loop, outlier thresholds and standardizers are refitted independently within each fold.
- **Verification Evidence:** `tests/test_pipeline_corrections.py` Test 1 passed. Outlier filtering retains: Train = 6,701 / 8,006 (83.70%), Val = 847 / 1,001 (84.62%), Test = 841 / 1,001 (84.02%).

---

### Correction 2: Disconnected Heteroscedastic Log-Variance Head (Task 3)
- **Files Modified:** [`src/models.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/src/models.py#L126-L151,L197-L204), [`scripts/run_all_experiments_corrected.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments_corrected.py#L205-L220).
- **Implementation:**
  - Implemented numerical stability clamping on predicted log-variance $s = \ln(\sigma^2)$ in `forward()`:
    ```python
    raw_logvar = self.head_logvar(rep).squeeze(-1)
    logvar = torch.clamp(raw_logvar, min=-7.0, max=7.0)
    ```
  - Replaced `nn.MSELoss()` with Gaussian Negative Log-Likelihood objective:
    $$\mathcal{L}(y, \mu, s) = \frac{1}{2}\exp(-s)(y - \mu)^2 + \frac{1}{2}s$$
  - Added gradient assertions in training loop to verify backpropagation reaches `head_logvar.weight` and `head_logvar.bias`.
- **Verification Evidence:** Non-zero gradient verified during training: $\|\nabla_{W_{\text{logvar}}} \mathcal{L}\| = 1.237038$. `tests/test_pipeline_corrections.py` Test 4 passed.

---

### Correction 3: Uncertainty Quantification & Epistemic/Aleatoric Separation (Task 3 & 4)
- **Files Modified:** [`src/models.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/src/models.py#L152-L175).
- **Implementation:**
  - Upgraded `predict_mc_dropout(..., n_samples=30)` to collect both $\mu^{(s)}$ and $s^{(s)}$ across 30 stochastic inference passes.
  - Computed variance components:
    $$\sigma^2_{\text{epistemic}} = \frac{1}{S}\sum_{s=1}^S (\mu^{(s)} - \bar{\mu})^2$$
    $$\sigma^2_{\text{aleatoric}} = \frac{1}{S}\sum_{s=1}^S \exp(s^{(s)})$$
    $$\sigma^2_{\text{total}} = \sigma^2_{\text{epistemic}} + \sigma^2_{\text{aleatoric}}$$
- **Empirical Breakthrough:**
  - Mean Epistemic Std: $\bar{\sigma}_{\text{epistemic}} = 0.0622$
  - Mean Aleatoric Std: $\bar{\sigma}_{\text{aleatoric}} = 0.2386$
  - Mean Total Predictive Std: $\bar{\sigma}_{\text{total}} = 0.2475$
  - **90% PICP Coverage jumped from 30.56% to 91.44%**, achieving statistical calibration on test listings.

---

### Correction 4: Rigorous Separation of LLO Evaluation Protocols (Task 2)
- **File:** [`scripts/run_all_experiments_corrected.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments_corrected.py#L260-L335).
- **Protocol A — Transductive LLO:**
  - The full locality road graph $\widetilde{DAM}$ ($152 \times 152$) is available during training.
  - Training loss is evaluated strictly on training locality listings; test locality targets are zeroed.
  - Mean RMSE across 5 folds: **$0.2749 \pm 0.0204$**; Conformal PICP: **$87.15\%$**.
- **Protocol B — Inductive LLO:**
  - Rows and columns corresponding to held-out test localities are **strictly zeroed** in $DAM$, and $D_{\text{train}}^{-1/2} DAM_{\text{train}} D_{\text{train}}^{-1/2}$ is recomputed. Test node features are zeroed out.
  - Held-out test locality representations are constructed at inference time via distance-weighted nearest-neighbor projection over the static road graph:
    $$h_v^{\text{ind}} = \sum_{u \in \mathcal{N}_{\text{train}}(v)} \frac{\exp(-d_{uv}/4.0)}{\sum_{u'} \exp(-d_{u'v}/4.0)} h_u^{\text{trained}}$$
  - Mean RMSE across 5 folds: **$0.2693 \pm 0.0180$**; Conformal PICP: **$88.25\%$**.
  - **Key Finding:** The inductive nearest-neighbor projection outperforms transductive full-graph propagation on unseen localities ($0.2693$ vs $0.2749$).

---

### Correction 5: Complete Checkpoint Bundle Persistence (Task 5)
- **Saved Path:** [`models/gdag_hybrid_housing_model_corrected.pt`](file:///c:/Users/lalan/Desktop/Deep%20Learning/models/gdag_hybrid_housing_model_corrected.pt).
- **Serialized Artifacts:**
  - `model_state_dict`: Full neural network weights (including trained `head_logvar`).
  - `architecture_config`: Input dimensions, hidden dimensions, and dropout rate.
  - Feature lists: `tabular_features` (8), `commute_features` (15), `gnn_node_features` (11).
  - Normalization parameters: `tab_standardizers`, `commute_standardizers`, `node_mean`, `node_std`.
  - Spatial topology: `norm_dam` matrix ($152 \times 152$), `locality_id_map`.
  - Calibration quantile: $q_{\text{hat}} = 0.4113$.
  - Outlier filtering bounds: `iqr_global_bounds`, `iqr_local_bounds`.
  - Metadata: Version `2.0-corrected`, objective `heteroscedastic_gaussian_nll`.
- **Verification Evidence:** `tests/test_pipeline_corrections.py` Test 7 passed. Clean reconstruction without loading CSV files.

