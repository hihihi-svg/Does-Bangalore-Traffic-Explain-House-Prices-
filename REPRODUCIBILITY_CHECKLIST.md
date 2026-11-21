# Project Reproducibility Checklist & Audit
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Audited Subsystems:** Master Orchestrator, Data Pipelines, Checkpoints, and Logs  
**Date:** November 2026  

---

## 1. System & Environment Baseline

| Parameter | Recorded System Baseline (from `logs/server.log`) | Requirement / Tolerance |
|---|---|---|
| Operating System | Windows 11 (64-bit, `win32`) | Windows 10/11, Linux (Ubuntu 20.04+), macOS |
| Python Runtime | `3.11.9` | `3.10.x` or `3.11.x` |
| PyTorch Version | `>= 2.0.0` | CPU or CUDA |
| Execution Device | CPU (`Intel 10 cores / 12 logical threads`) | Compatible with standard consumer laptops |
| Execution Time | **87.29 seconds** (full pipeline, Exp 1-4 + 5-Fold LLO) | Under 120 seconds on modern CPU |
| Memory Footprint | ~4.0 GB RAM utilized during graph construction | Minimum 8 GB Host RAM recommended |

---

## 2. Determinism & Seed Configuration

In [`scripts/run_all_experiments.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments.py#L41-L44):
```python
# Set deterministic seeds
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
- In [`scripts/build_bangalore_dataset.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/build_bangalore_dataset.py#L856): `np.random.seed(42)` ensures fixed random splits and fixed LLO locality assignments.
- In `XGBRegressor`: `random_state=42` is explicitly pinned for both Exp 1 and Exp 2.
- **Reproducibility Verdict:** **PASSED.** Execution produces deterministic benchmark results across runs on identical hardware.

---

## 3. Asset Integrity Verification

Run the automated verification script before starting any experiment:
```powershell
python scripts/verify_dataset.py
```

Expected verification criteria:
- [x] All 10 required dataset files present in `data/`.
- [x] Master dataset contains exactly 10,008 rows and 57 columns.
- [x] Critical columns (`bhk`, `total_sqft_cleaned`, `price_lakhs`, `log_price`, commute metrics) have 0 NaN values.
- [x] Zero locality overlap across all 5 Leave-Locality-Out (LLO) folds.
- [x] Zero target price keywords leaked into graph node feature matrix (`bangalore_locality_graph_nodes.csv`).
- [x] PyTorch Geometric tensor bundle (`bangalore_graph_pyg.pt`) contains 152 nodes, 872 edges, and 0 NaNs.

---

## 4. End-to-End Execution Sequence

To reproduce the complete research results from scratch without altering any source files:

### Step 1: Verify Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Dataset Verification
```bash
python scripts/verify_dataset.py
```

### Step 3: Execute Master Experiment Runner
```bash
python scripts/run_all_experiments.py
```

### Step 4: Validate Exported Metrics
Inspect the generated metrics summary:
```bash
# Windows PowerShell
Get-Content models/benchmark_results.csv
```

### Expected Output Match:
```csv
Experiment,Split,rmse,mape_pct,r2,nll,picp_90_pct,mpiw,crps
Exp 1: Baseline XGBoost (Tabular),Random,0.2658,5.09,0.6735,,,,
Exp 1: Baseline MLP (Tabular),Random,0.3013,5.67,0.5804,,,,
Exp 2: XGBoost (+ Commute),Random,0.224,4.2,0.7681,,,,
Exp 3: GDAG-GNN Hybrid,Random,0.2335,4.49,0.7479,,,,
Exp 4: MC Dropout,Random,0.2336,4.49,0.7477,8.3196,30.56,0.1965,0.1567
Exp 4: Conformal Prediction,Random,0.2335,4.49,0.7479,-0.0334,92.27,0.8042,0.1306
```

---

## 5. Known Reproducibility & Deployment Gotchas

1. **Jupyter Notebook Kernel Path:**
   Notebooks in `notebooks/` use `sys.path.insert(0, os.path.abspath('..'))` to import `src.*`. Running notebooks from directories other than `notebooks/` may trigger import errors unless `PYTHONPATH` includes the repository root.
2. **Missing Normalization Vectors in PyTorch Checkpoint:**
   `models/gdag_hybrid_housing_model.pt` contains weights but lacks continuous mean and standard deviation scalars. To reproduce standalone single-listing inference, the evaluation script must compute feature scalers from `data/bangalore_housing_spatial_commute_dataset.csv`.
3. **Dense Matrix Multiplications on CPU vs. GPU:**
   The implementation uses dense `torch.matmul(norm_dam, support)` over a $[152, 152]$ matrix. It is optimized for standard CPU execution. On a CUDA device, minor floating-point differences ($< 10^{-5}$) may occur due to GPU non-deterministic matrix operations.

