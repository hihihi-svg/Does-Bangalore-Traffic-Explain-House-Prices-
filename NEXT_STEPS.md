# Project Next Steps & Implementation Roadmap
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*

---

## 1. Roadmap Overview & Immediate Priorities

The core machine learning pipeline, dataset generation, mathematical algorithms from the Nature (2025) paper, and evaluation logging are **100% complete and working**. The immediate priorities focus on persistence of notebook outputs, interactive model serving, and preparing for project defense / viva.

```
Priority 1: Immediate Academic Deliverables (Execute Notebooks 02-04)
    │
    ▼
Priority 2: Interactive Inference CLI (`predict.py`)
    │
    ▼
Priority 3: Web-Based Demonstration Dashboard (Streamlit / Gradio)
    │
    ▼
Priority 4: Empirical Real-Time Traffic Ingestion (OSRM / TomTom API)
```

---

## 2. Priority 1 — Complete Notebook Execution & Visual Artifacts
**Goal:** Persist interactive plots, loss curves, and evaluation outputs inside notebooks 02, 03, and 04.

| Task ID | Task Description | Relevant Files | Dependencies |
|---|---|---|---|
| **T1.1** | Run and save outputs for Notebook 02 (`02_gaussian_dual_adjacency_graph_gdag.ipynb`). | `notebooks/02_gaussian_dual_adjacency_graph_gdag.ipynb`, `src/gdag_spatial_graph.py` | `jupyter`, `torch`, `matplotlib` |
| **T1.2** | Run and save outputs for Notebook 03 (`03_baseline_models_exp1_and_exp2.ipynb`). | `notebooks/03_baseline_models_exp1_and_exp2.ipynb`, `src/models.py` | `xgboost`, `scikit-learn` |
| **T1.3** | Run and save outputs for Notebook 04 (`04_gdag_gnn_and_bayesian_uncertainty_exp3_exp4.ipynb`). | `notebooks/04_gdag_gnn_and_bayesian_uncertainty_exp3_exp4.ipynb`, `src/models.py` | `torch`, `scipy` |

---

## 3. Priority 2 — Single-Listing Inference CLI
**Goal:** Create a lightweight CLI script that loads the trained PyTorch checkpoint `models/gdag_hybrid_housing_model.pt` and evaluates any custom property listing.

| Task ID | Task Description | Relevant Files | Dependencies |
|---|---|---|---|
| **T2.1** | Create `scripts/predict.py` taking arguments: `--bhk`, `--sqft`, `--bath`, `--locality`, `--area_type`. | `scripts/predict.py`, `models/gdag_hybrid_housing_model.pt` | `torch`, `pandas`, `rapidfuzz` |
| **T2.2** | Implement locality lookup: match input locality to the 152-node graph, extract precomputed commute vectors, and format input tensors. | `scripts/predict.py`, `data/bangalore_locality_traffic_matrix.csv` | `pandas`, `rapidfuzz` |
| **T2.3** | Apply conformal prediction interval bounds ($q_{\text{hat}} = 0.4021$) to output price in Lakhs INR with 90% confidence range. | `scripts/predict.py`, `src/models.py` | `torch`, `numpy` |

---

## 4. Priority 3 — Web Demonstration Dashboard
**Goal:** Build an interactive visual dashboard for academic presentations or client demonstrations.

| Task ID | Task Description | Relevant Files | Dependencies |
|---|---|---|---|
| **T3.1** | Build a Streamlit application (`app.py`) with a Bangalore map showing the 152 locality nodes and 872 road edges. | `app.py`, `data/bangalore_locality_graph_*.csv` | `streamlit`, `folium` / `pydeck` |
| **T3.2** | Add an interactive "Commute Simulator": allow users to adjust peak congestion on Outer Ring Road or Silk Board and visualize predicted property price changes. | `app.py`, `models/gdag_hybrid_housing_model.pt` | `streamlit`, `torch` |
| **T3.3** | Display prediction intervals and reliability curves comparing Tabular vs. Commute-Aware vs. GNN models. | `app.py`, `models/benchmark_results.csv` | `plotly`, `pandas` |

---

## 5. Priority 4 — Optional Real-World Enhancements
**Goal:** Elevate empirical rigor beyond modeled commute times.

| Task ID | Task Description | Relevant Files | Dependencies |
|---|---|---|---|
| **T4.1** | Connect to Open Source Routing Machine (OSRM) or OpenStreetMap (OSM) routing engine to replace Haversine/tortuosity commute times with live street-routing distances. | `scripts/build_bangalore_dataset.py` | `requests`, `osmnx` |
| **T4.2** | Benchmark Deep Ensembles (5 independent hybrid models) in Exp 4 to compare against MC Dropout epistemic variance. | `src/models.py`, `scripts/run_all_experiments.py` | `torch` |

