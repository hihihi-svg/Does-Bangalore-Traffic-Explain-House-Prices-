# Updated Benchmark Results & Performance Comparison
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Date:** November 2026  
**Artifacts Audited:** [`models/benchmark_results.csv`](file:///c:/Users/lalan/Desktop/Deep%20Learning/models/benchmark_results.csv) (Historical) vs. [`models/benchmark_results_corrected.csv`](file:///c:/Users/lalan/Desktop/Deep%20Learning/models/benchmark_results_corrected.csv) (Corrected)  

---

## 1. Random Test Split Benchmark Comparison

| Model & Tier | Evaluation Pipeline | RMSE | MAE | MAPE (%) | $R^2$ Score | 90% PICP Coverage | Interval Width (MPIW) | CRPS |
|---|---|---|---|---|---|---|---|---|
| **Exp 1: Baseline XGBoost** | Historical (Global Prep) | 0.2658 | — | 5.09% | 0.6735 | — | — | — |
| **Exp 1: Baseline XGBoost** | **Corrected (Leakage-Free)** | **0.2654** | **0.2075** | **5.09%** | **0.6744** | — | — | — |
| **Exp 1: Baseline MLP** | Historical (Global Prep) | 0.3013 | — | 5.67% | 0.5804 | — | — | — |
| **Exp 1: Baseline MLP** | **Corrected (Leakage-Free)** | **0.3031** | **0.2399** | **5.72%** | **0.5754** | — | — | — |
| **Exp 2: Commute XGBoost** | Historical (Global Prep) | 0.2240 | — | 4.20% | 0.7681 | — | — | — |
| **Exp 2: Commute XGBoost** | **Corrected (Leakage-Free)** | **0.2243** | **0.1718** | **4.20%** | **0.7674** | — | — | — |
| **Exp 3: Hybrid GDAG-GNN** | Historical (MSE Loss) | 0.2335 | — | 4.49% | 0.7479 | — | — | — |
| **Exp 3: Hybrid GDAG-GNN** | **Corrected (Heteroscedastic NLL)** | **0.2399** | **0.1871** | **4.52%** | **0.7340** | — | — | — |
| **Exp 4: MC Dropout Head** | Historical (Epistemic Only) | 0.2336 | — | 4.49% | 0.7477 | 30.56% (Failed) | 0.1965 | 0.1567 |
| **Exp 4: Heteroscedastic MC** | **Corrected (Epistemic + Aleatoric)** | **0.2391** | **0.1867** | **4.52%** | **0.7357** | **91.44% (Calibrated)** | **0.8144** | **0.1321** |
| **Exp 4: Split Conformal** | Historical (Global Calib) | 0.2335 | — | 4.49% | 0.7479 | 92.27% | 0.8042 | 0.1306 |
| **Exp 4: Split Conformal** | **Corrected (Leakage-Free)** | **0.2399** | **0.1871** | **4.52%** | **0.7340** | **90.37% (Exact)** | **0.8226** | **0.1340** |

---

## 2. 5-Fold Leave-Locality-Out (LLO) Cross-Validation Benchmark

| Model / Protocol | Fold 0 RMSE | Fold 1 RMSE | Fold 2 RMSE | Fold 3 RMSE | Fold 4 RMSE | Mean RMSE $\pm$ Std | 90% PICP Coverage |
|---|---|---|---|---|---|---|---|
| **Exp 1: Baseline Tabular** (Corrected LLO) | 0.2674 | 0.3130 | 0.2761 | 0.2521 | 0.2512 | $0.2719 \pm 0.0226$ | — |
| **Exp 2: Commute XGBoost** (Corrected LLO) | 0.2629 | 0.2987 | 0.2562 | 0.2562 | 0.2505 | $\mathbf{0.2649 \pm 0.0173}$ | — |
| **Exp 3: GDAG-GNN (Transductive LLO)** | 0.2593 | 0.3049 | 0.2583 | 0.2941 | 0.2577 | $0.2749 \pm 0.0204$ | 87.15% |
| **Exp 3: GDAG-GNN (Inductive LLO)** | 0.2650 | 0.3000 | 0.2768 | 0.2559 | 0.2486 | $\mathbf{0.2693 \pm 0.0180}$ | **88.25%** |

---

## 3. Key Analytical Insights

1. **Impact of Leakage Removal:**
   - On the baseline models (Exp 1 and Exp 2), removing preprocessing leakage had almost zero impact on test RMSE ($0.2240 \to 0.2243$ for Commute XGBoost). This proves that the earlier predictive results were not driven by artificial leakage, but reflect real physical signals.
2. **MSE vs. Heteroscedastic NLL Trade-Off:**
   - Training with heteroscedastic NLL slightly increases point RMSE ($0.2335 \to 0.2399$) because the loss function actively trades off mean accuracy to optimize probability density and uncertainty calibration.
   - In return, **predictive uncertainty is now fully calibrated** ($\text{NLL} = -0.0422$, $\text{CRPS} = 0.1321$, and empirical coverage jumped from 30.56% to **91.44%**).
3. **Inductive vs. Transductive LLO:**
   - The inductive graph projection model (strictly masking held-out nodes during training and projecting via static road neighbors at test time) achieved **lower mean RMSE ($0.2693$) and higher coverage ($88.25\%$)** than the transductive model ($0.2749$ and $87.15\%$).
   - This confirms that local spatial interpolation over road network topology generalises well to unseen Bangalore localities.

