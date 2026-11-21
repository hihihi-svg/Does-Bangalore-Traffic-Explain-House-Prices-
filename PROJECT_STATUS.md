# Project Status Overview
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Date:** November 2026  
**Current State:** Fully Reproducible Research Pipeline (ML Core Complete, Interactive Serving Planned)

---

## 1. What the Project Is
The project is a **multi-modal spatial-economic deep learning system** that predicts residential property prices in Bangalore by fusing structural house features with road-network graph topology, Namma Metro transit accessibility, and peak-hour commute congestion to 5 primary tech clusters. It incorporates the **Gaussian Dual Adjacency Graph (GDAG)** formulation from *Nature Scientific Reports* (Ravichandran et al., 2025) and quantifies prediction uncertainty using **Conformal Prediction** and **Monte Carlo Dropout**.

---

## 2. What Is Working
- [x] **Complete Data Pipeline:** Raw Kaggle dataset (13,320 rows) parsed, cleaned, and enriched with 15 commute vectors, 64 metro stations, and 152 canonical localities.
- [x] **Zero Spatial Leakage Verification:** Verified 5-Fold Leave-Locality-Out (LLO) splits where test localities never leak into training sets (`scripts/verify_dataset.py`).
- [x] **Dual Adjacency Graph Engine:** Static road adjacency (872 edges) combined with dynamic Gaussian RBF commute similarity (`src/gdag_spatial_graph.py`).
- [x] **All 4 Modeling Tiers Implemented & Evaluated:**
  - Exp 1: Baseline Tabular XGBoost ($R^2 = 0.6744$) & MLP ($R^2 = 0.5754$).
  - Exp 2: Commute-Aware XGBoost ($R^2 = 0.7674$, $RMSE = 0.2243$, 15.7% relative error reduction).
  - Exp 3: Hybrid GDAG-GNN Heteroscedastic ($R^2 = 0.7340$, $RMSE = 0.2399$).
  - Exp 4: Uncertainty Quantification via Heteroscedastic MC Dropout (91.44% PICP coverage) & Split Conformal Prediction (90.37% empirical coverage).
- [x] **Master Experiment Runner:** Runs corrected, leakage-free pipeline and exports benchmark tables and PyTorch checkpoints (`scripts/run_all_experiments_corrected.py`).
- [x] **Standalone Single-Listing Inference CLI:** Production-grade CLI (`scripts/predict.py`) operating 100% standalone from `models/gdag_hybrid_housing_model_corrected.pt` without requiring raw dataset CSVs.
- [x] **Interactive Real Estate Analytics Dashboard:** Comprehensive Streamlit application (`dashboard.py` / `app.py`) with Plotly charts, spatial graph mapping, epistemic vs aleatoric uncertainty breakdowns, and commute accessibility profiles.
- [x] **Comprehensive Automated Test Suite:** 18 automated regression tests across pipeline corrections, standalone inference, and the interactive dashboard (100% passing).
- [x] **Production-Grade Telemetry:** Dual console + file logging to `logs/server.log` and `logs/training.log`.
- [x] **Notebook 01 Executed:** EDA and IQR outlier filtering notebook executed with rendered figures.

---

## 3. What Is Incomplete
- [ ] **Jupyter Notebooks 02, 03, and 04:** The code cells are completely written and generated in `notebooks/`, but they have not been run interactively within Jupyter to save cell visual outputs and loss curves.

---

## 4. What Is Broken or Obsolete
- **Broken / Non-Existent:** None. All modules, scripts, inference engines, dashboards, and test suites are functioning with 100% test pass rate.
- **Obsolete Files:** `notebooks/logs/` duplicates the primary `logs/` directory, created when running notebook 01 from within the `notebooks` directory.

---

## 5. Current Development Milestone

| Phase | Milestone Description | Completion Status | Evidence |
|---|---|---|---|
| **Phase 1** | Data Ingestion, Harmonization & Road Graph Modeling | **100% COMPLETE** | `data/*.csv`, `data/*.pt`, `scripts/build_bangalore_dataset.py` |
| **Phase 2** | Preprocessing (Algorithm 1) & Graph Engine (Algorithm 2) | **100% COMPLETE** | `src/gdag_preprocessing.py`, `src/gdag_spatial_graph.py` |
| **Phase 3** | Baseline & Spatial GNN Model Training (Exp 1–3) | **100% COMPLETE** | `src/models.py`, `scripts/run_all_experiments_corrected.py`, `models/*.pt` |
| **Phase 4** | Uncertainty Quantification & Conformal Calibrator (Exp 4) | **100% COMPLETE** | `src/evaluation.py`, `models/benchmark_results_corrected.csv` |
| **Phase 5** | Academic Deck & Final Technical Report | **100% COMPLETE** | `bangalore_housing_gnn_report_final.pdf`, `bangalore_traffic_house_price_deck.pptx` |
| **Phase 6** | Standalone Single-Listing Inference CLI (`scripts/predict.py`) | **100% COMPLETE** | `scripts/predict.py`, `tests/test_standalone_inference.py` (4/4 passed) |
| **Phase 7** | Interactive Real Estate Analytics Dashboard (`dashboard.py`) | **100% COMPLETE** | `dashboard.py`, `app.py`, `tests/test_dashboard.py` (6/6 passed) |
| **Phase 8** | Notebook Execution & Visual Persistence | **25% COMPLETE** | Notebook 01 executed; Notebooks 02–04 pending execution. |

---

## 6. Immediate Next Actions
1. **Execute Notebooks 02, 03, and 04:** Run all cells in Jupyter so that notebooks contain interactive loss curves, attention/adjacency heatmaps, and conformal calibration intervals.
2. **Add a Quick Inference Script (`predict.py`):** Provide a user-friendly CLI to query the trained model checkpoint (`models/gdag_hybrid_housing_model.pt`).
3. **Review Viva Questions:** Review the 5 core conceptual viva questions regarding spatial autocorrelation, Gaussian dual adjacency, and conformal coverage.

