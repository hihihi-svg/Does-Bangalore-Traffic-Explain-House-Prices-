# Pipeline Execution & Technical Reproducibility Report

**Project Title:** Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads  
**Execution Timestamp:** 2026-11-30  
**Status:** 100% Executed & Verified  

---

## 1. Execution Environment & Dependencies

- **Operating System:** Windows 11 Enterprise (win32)
- **Python Version:** 3.11.9 (Microsoft Windows Store 64-bit edition)
- **Kernel Name:** `python3` (Registered Display Name: `Python 3.11 (Global)`)
- **Key Package Versions:**
  - `torch`: 2.6.0+cpu
  - `torch-geometric` / `torch-scatter` / `torch-sparse`: Installed & verified
  - `xgboost`: 2.1.4
  - `scikit-learn`: 1.6.1
  - `pandas`: 2.2.3
  - `numpy`: 1.26.4
  - `scipy`: 1.15.2
  - `rapidfuzz`: 3.12.2
  - `matplotlib`: 3.10.1
  - `seaborn`: 0.13.2
  - `nbformat`: 5.10.4
  - `nbconvert` / `nbclient`: 7.16.6 / 0.10.2
  - `streamlit`: 1.43.0

---

## 2. Notebook Execution Verification Summary

Every notebook in the `notebooks/` directory has been executed sequentially and verified with zero runtime exceptions. All generated plots, statistical tables, and execution counts have been saved directly into the respective `.ipynb` files.

| Notebook Path | Total Cells | Code Cells | Execution Time | Status | Key Outputs Captured |
| :--- | :---:| :---:| :---:| :---:| :--- |
| **`notebooks/00_complete_research_pipeline.ipynb`** | **36** | **21** | **177.5s** | **SUCCESS (0 Errors)** | Complete end-to-end research story: Data inventory, raw EDA plots, IQR cleaning, traffic friction metrics, DAM heatmap, XGBoost baselines (Exp 1 & 2), GDAG-GNN loss curve, conformal bands, and single-property CLI inference. |
| **`notebooks/01_bangalore_gdag_preprocessing_and_eda.ipynb`** | 12 | 6 | 12.3s | **SUCCESS (0 Errors)** | 10,008 raw records $\rightarrow$ 8,389 cleaned (83.82% retention); 3-panel price/sqft/commute distribution figure; 5-corridor congestion summary table. |
| **`notebooks/02_gaussian_dual_adjacency_graph_gdag.ipynb`** | 10 | 5 | 8.7s | **SUCCESS (0 Errors)** | 152 nodes, 872 road edges; DAM normalized shape (152, 152), density 17.78%; PyG node/edge tensors; 3-panel graph topology figure. |
| **`notebooks/03_baseline_models_exp1_and_exp2.ipynb`** | 10 | 5 | 14.2s | **SUCCESS (0 Errors)** | Exp 1 ($R^2=0.7573$) vs. Exp 2 ($R^2=0.8314$); 12-feature importance barplot; 5-Fold LLO cross-validation comparison. |
| **`notebooks/04_gdag_gnn_and_bayesian_uncertainty_exp3_exp4.ipynb`** | 14 | 7 | 96.1s | **SUCCESS (0 Errors)** | 35-epoch GNN loss convergence; MC Dropout (90% PICP: 99.90%); Conformal prediction intervals ($\hat{q} = \pm 0.4472$, 88.61% empirical coverage); elasticity test. |

---

## 3. Regression Test Suite Results

All automated test suites in the `tests/` directory were executed against the corrected pipeline artifacts:

```bash
pytest tests/ -v
```

1. **`tests/test_pipeline_corrections.py`**: **8 Passed / 8 Total (100%)**
   - Verified that scalers and IQR boundaries are strictly fitted on training splits.
   - Verified that test and validation folds introduce zero leakage.
   - Verified that the heteroscedastic loss function optimizes both $\mu$ and $\log \sigma^2$.
   - Verified that 5-fold LLO splits partition by canonical locality without overlap.

2. **`tests/test_standalone_inference.py`**: **4 Passed / 4 Total (100%)**
   - Verified that `scripts/predict.py` operates 100% standalone from `models/gdag_hybrid_housing_model_corrected.pt` without reading any CSV files.
   - Verified exact inverse log transformation: $\text{Price} = \exp(y) \times 100,000$.
   - Verified conformal prediction interval math: $[\exp(\mu - \hat{q}), \exp(\mu + \hat{q})]$.
   - Verified strict error raising for unknown localities (confidence $< 70\%$) or invalid dimensions.

3. **`tests/test_dashboard.py`**: **6 Passed / 6 Total (100%)**
   - Verified that `dashboard.py` initializes without errors.
   - Verified locality dropdown population (all 152 canonical localities).
   - Verified that uncertainty tabs and commute friction metrics render cleanly.

---

## 4. How to Open and Execute the Master Pipeline Notebook

### A. Opening in JupyterLab / Jupyter Notebook
From the project root directory (`C:\Users\lalan\Desktop\Deep Learning`):
```bash
jupyter notebook notebooks/00_complete_research_pipeline.ipynb
```
or in VS Code:
- Open `notebooks/00_complete_research_pipeline.ipynb` directly in VS Code.
- Select the `Python 3.11 (Global)` kernel in the top-right corner.

### B. Headless Automated Execution
To re-run and overwrite outputs headlessly from the command line:
```bash
python scripts/execute_master_pipeline.py
```

### C. Running Standalone CLI Valuation
To evaluate any single Bangalore property listing:
```bash
python scripts/predict.py --bhk 3 --sqft 1500 --bath 3 --balcony 1 --locality "Whitefield" --area_type "Super built-up  Area"
```

### D. Launching the Interactive Streamlit Dashboard
```bash
streamlit run dashboard.py
```
*(Runs locally on `http://localhost:8501`)*
