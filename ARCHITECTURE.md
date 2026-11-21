# Technical Architecture Specification
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*

---

## 1. Actual System Architecture

The architecture consists of four tightly-coupled subsystems:
1. **Spatial Ingestion & Road Graph Engine:** Cleans listing tabular attributes, standardizes locality names, computes urban travel times across 5 tech hubs and 64 metro stations, and constructs the Bangalore locality road graph.
2. **Mathematical Preprocessing & Dual Adjacency Engine (Nature 2025 Formulations):** Executes Algorithm 1 (Local-Global Invariant IQR) and Algorithm 2 (Gaussian Dual Adjacency Matrix combining physical topology with Gaussian RBF commute similarity).
3. **Multi-Modal Hybrid Model (`HybridGDAGHousingModel`):** A dual-stream neural network combining 2-layer GDAG graph convolutions, tabular attribute projections, and explicit commute vector projections.
4. **Calibration & Uncertainty Head:** Computes epistemic variance via Monte Carlo Dropout and calculates distribution-free prediction intervals via Split Conformal Prediction (CQR).

---

## 2. Mermaid Architecture Diagram

```mermaid
flowchart TD
    subgraph Data_Layer["1. Data Acquisition & Spatial Graph Generation"]
        D1["Raw Kaggle Listings<br/>(13,320 rows)"]
        D2["Master Bangalore Localities<br/>(152 Canonical Centroids)"]
        D3["BMRCL Namma Metro<br/>(64 Stations)"]
        D4["5 Primary Tech Hubs<br/>(Whitefield, ORR, E-City, Manyata, CBD)"]
        
        D1 & D2 & D3 & D4 --> S1["scripts/build_bangalore_dataset.py<br/>• RapidFuzz Matcher<br/>• 1.32x Tortuosity Urban Commute Model<br/>• K-NN Road Adjacency (k=6, d <= 9km)"]
        S1 --> OUT_DATA["data/bangalore_housing_spatial_commute_dataset.csv<br/>(10,008 samples, 57 features)<br/>+ bangalore_locality_graph_nodes.csv<br/>+ bangalore_locality_graph_edges.csv"]
    end

    subgraph Algo_Layer["2. Nature (2025) Mathematical Formulation"]
        OUT_DATA --> P1["src/gdag_preprocessing.py<br/><b>Algorithm 1: Local-Global IQR</b><br/>Filters 1,619 outliers<br/>Retains 8,389 valid records"]
        OUT_DATA --> P2["src/gdag_spatial_graph.py<br/><b>Algorithm 2: Gaussian Dual Adjacency</b><br/>A_static (Road Network)<br/>+ A_dynamic (Gaussian RBF on Commute)<br/>Normalized DAM = D^-1/2 * DAM * D^-1/2"]
    end

    subgraph Model_Layer["3. Hybrid Neural & Tree Architectures (src/models.py)"]
        P1 & P2 --> EXP1["<b>Exp 1: Baseline Non-Spatial</b><br/>Tabular XGBoost & MLP<br/>(BHK, sqft, bath, area type)"]
        P1 & P2 --> EXP2["<b>Exp 2: Commute-Aware Tabular</b><br/>XGBoost Regressor<br/>(Tabular + 15 Commute Vectors)"]
        
        P1 & P2 --> GNN_ENC["<b>GDAG Spatial Encoder</b><br/>2-Layer Graph Convolution:<br/>H^(l+1) = ReLU(DAM * H^(l) * W)<br/>Locality Embedding h_v in R^32"]
        P1 --> TAB_PROJ["Tabular Projection<br/>Linear(8, 64) -> ReLU"]
        P1 --> COMM_PROJ["Commute Projection<br/>Linear(15, 32) -> ReLU"]

        GNN_ENC & TAB_PROJ & COMM_PROJ --> FUSION["Trunk Fusion Layer<br/>[h_tab || h_v || h_comm] in R^128<br/>Dense -> ReLU -> Dropout"]
        FUSION --> HEAD["Prediction Heads<br/>• Mean (log-price mu)<br/>• Log-Variance (heteroscedastic)"]
    end

    subgraph UQ_Layer["4. Uncertainty Quantification & Calibration"]
        HEAD --> UQ_MC["<b>Monte Carlo Dropout</b><br/>30 Stochastic Passes (Dropout=0.20)<br/>Epistemic Uncertainty Estimation"]
        HEAD --> UQ_CONF["<b>Conformal Prediction Calibrator</b><br/>Residual Quantile q_hat on Val Set<br/>Interval: [mu - q_hat, mu + q_hat]<br/>Guaranteed >= 90% PICP Coverage"]
    end

    subgraph Eval_Layer["5. Evaluation, Telemetry & Export"]
        UQ_MC & UQ_CONF & EXP1 & EXP2 --> EVAL["src/evaluation.py<br/>• RMSE, MAPE, R^2<br/>• NLL, PICP, MPIW, CRPS<br/>• 5-Fold Leave-Locality-Out (LLO)"]
        EVAL --> LOGS["logs/server.log<br/>logs/training.log"]
        EVAL --> BENCH["models/benchmark_results.csv"]
        EVAL --> CKPT["models/gdag_hybrid_housing_model.pt"]
    end
```

---

## 3. Module Descriptions & Responsibilities

| Module Path | Core Responsibilities | Key Dependencies |
|---|---|---|
| `scripts/build_bangalore_dataset.py` | Standalone dataset synthesizer. Parses raw Kaggle property data, harmonizes messy location strings against 152 canonical localities using RapidFuzz, applies urban commute speed models, builds the 872-edge spatial graph, and generates cross-validation split flags. | `pandas`, `rapidfuzz`, `torch`, `math` |
| `scripts/verify_dataset.py` | Quality assurance engine. Tests all generated assets, validates that no price targets leak into GNN node features, confirms 0 spatial overlap across all 5 Leave-Locality-Out (LLO) folds, and validates PyTorch Geometric graph tensors. | `torch`, `pandas` |
| `src/logger.py` | Enterprise telemetry system. Implements a thread-safe singleton logger streaming formatted messages to stdout and persisting structured log lines to `logs/server.log` and `logs/training.log`. Logs host RAM and CPU utilization. | `logging`, `psutil`, `sys` |
| `src/gdag_preprocessing.py` | Implements Algorithm 1 from Ravichandran et al. (Nature 2025). Calculates interquartile ranges globally and within local BHK sub-environments to trim price-per-sqft and square footage outliers without losing distribution tail fidelity. | `numpy`, `pandas`, `src.logger` |
| `src/gdag_spatial_graph.py` | Implements Algorithm 2 from the Nature paper. Builds static adjacency matrix $A_{\text{static}}$, calculates dynamic Gaussian RBF matrix $A_{\text{dynamic}}$ over commute vectors, computes normalized dual adjacency matrix $\widetilde{DAM}$, and exports PyG tensors. | `numpy`, `torch`, `src.logger` |
| `src/models.py` | Neural and tree model definitions: `TabularMLP`, `GDAGGraphConvLayer`, `GDAGSpatialEncoder`, `HybridGDAGHousingModel`, and `ConformalPredictionCalibrator`. | `torch`, `xgboost`, `src.logger` |
| `src/evaluation.py` | Comprehensive metrics calculator. Evaluates point accuracy (RMSE, MAPE, $R^2$) and probabilistic calibration (Gaussian NLL, 90% PICP coverage, MPIW interval width, Continuous Ranked Probability Score CRPS). | `scipy.stats`, `sklearn.metrics`, `numpy` |
| `scripts/run_all_experiments.py` | Master experiment orchestrator. Loads data, fits Algorithm 1 and 2, trains and benchmarks Exp 1, Exp 2, Exp 3, and Exp 4 on Random Splits and 5-Fold LLO, saves model weights, and writes `benchmark_results.csv`. | `torch`, `xgboost`, `pandas`, `numpy`, `src.*` |
| `scripts/generate_notebooks.py` | Programmatic generator for the 4 project Jupyter notebooks conforming to the nbformat v4 standard. | `nbformat` |

---

## 4. End-to-End Data Flow

1. **Step 1: Listing Sanitization:** Raw price strings (`120` or `120 - 150`) and square footage strings (`1050 - 1150` or unit conversions from Sq. Yards / Acres) are cleaned into floating-point numbers.
2. **Step 2: Canonical Locality Linking:** Kaggle location strings (e.g., `"sarjapur  road"`, `"electronics city phase 1"`) are mapped via exact alias dictionaries and RapidFuzz token matching to one of 152 canonical Bangalore localities.
3. **Step 3: Commute Distance & Friction Computation:** Each locality centroid is linked to 5 tech hubs and 64 metro stations via road tortuosity factors ($1.32\times$) and peak vs. off-peak corridor speeds, yielding travel time minutes and congestion ratios.
4. **Step 4: Outlier Trimming:** Algorithm 1 filters 1,619 listings lying outside $[Q_1 - 1.5\text{IQR}, Q_3 + 1.5\text{IQR}]$, retaining 8,389 validated properties.
5. **Step 5: Spatial Graph Convolution:** The locality node attributes (coordinates, commute times, metro proximity, node degree) are transformed through two layers of dual adjacency graph convolutions to produce 32-dimensional locality latent representations $h_v$.
6. **Step 6: Multi-Modal Fusion:** Intrinsic property features $x_{\text{tab}}$, locality latent representation $h_v$, and directional commute features $x_{\text{comm}}$ are concatenated in the regression trunk to predict log-price $\hat{y}$.
7. **Step 7: Conformal Calibration:** Residuals on the validation set determine non-conformity threshold $q_{\text{hat}}$, yielding prediction intervals $[\hat{y} - q_{\text{hat}}, \hat{y} + q_{\text{hat}}]$ with guaranteed 90% coverage on test listings.

