# Model Checkpoint Specification & Inference Interface
**File Path:** [`models/gdag_hybrid_housing_model_corrected.pt`](file:///c:/Users/lalan/Desktop/Deep%20Learning/models/gdag_hybrid_housing_model_corrected.pt)  
**Format:** PyTorch Serialized Python Dictionary (`torch.save`)  
**Version:** `2.0-corrected`  
**Date Created:** November 2026  

---

## 1. Overview & Standalone Capability

The corrected checkpoint bundle `gdag_hybrid_housing_model_corrected.pt` is **100% self-contained**. Unlike the historical checkpoint, it stores every parameter, continuous scaler, spatial topology matrix, and calibration threshold required to execute inference on an arbitrary new property listing **without loading any dataset CSV files**.

---

## 2. Checkpoint Dictionary Keys & Data Types

| Key | Type | Description |
|---|---|---|
| `model_state_dict` | `dict[str, Tensor]` | Complete PyTorch state dictionary for `HybridGDAGHousingModel` (including trained `head_logvar` weights). |
| `architecture_config` | `dict[str, int/float]` | Hyperparameters: `tabular_dim=8`, `gnn_node_dim=11`, `commute_dim=15`, `locality_emb_dim=32`, `hidden_dim=64`, `mc_dropout=0.20`. |
| `tabular_features` | `list[str]` | Complete ordered list of 8 tabular input feature names. |
| `tabular_continuous` | `list[str]` | 5 continuous property attribute names (`bhk`, `total_sqft_cleaned`, `bath_cleaned`, `balcony_cleaned`, `is_ready_to_move`). |
| `area_dummy_cols` | `list[str]` | 3 one-hot categories for property area type. |
| `commute_features` | `list[str]` | Complete ordered list of 15 directional commute and transit access features. |
| `gnn_node_features` | `list[str]` | Complete ordered list of 11 inductive locality node features. |
| `tab_standardizers` | `dict[str, tuple[float, float]]` | Dictionary mapping each continuous tabular feature to `(mean, std)`. |
| `commute_standardizers` | `dict[str, tuple[float, float]]` | Dictionary mapping each commute feature to `(mean, std)`. |
| `node_mean` | `np.ndarray` (shape: `[11]`) | Empirical mean vector for the 11 inductive graph node features. |
| `node_std` | `np.ndarray` (shape: `[11]`) | Empirical standard deviation vector for the 11 inductive graph node features. |
| `norm_dam` | `np.ndarray` (shape: `[152, 152]`) | Normalized Dual Adjacency Matrix $\widetilde{DAM}$ derived from Algorithm 2 of *Nature (2025)*. |
| `locality_id_map` | `dict[str, int]` | Canonical mapping of Bangalore locality names to integer node IDs ($0 \dots 151$). |
| `q_hat_conformal` | `float` | Non-conformity residual quantile ($q_{\text{hat}} = 0.4113$) providing exact 90% finite-sample confidence intervals. |
| `iqr_global_bounds` | `dict[str, tuple[float, float]]` | Global outlier filtering bounds $[Q_1 - 1.5\text{IQR},\; Q_3 + 1.5\text{IQR}]$ from Algorithm 1. |
| `iqr_local_bounds` | `dict[int, tuple[float, float]]` | Local BHK-specific outlier bounds from Algorithm 1. |
| `metadata` | `dict[str, str]` | Version tracking, training loss objective (`heteroscedastic_gaussian_nll`), and creation timestamp. |

---

## 3. Python Verification & Inference Loading Snippet

```python
import torch
import numpy as np

# 1. Load self-contained bundle
checkpoint = torch.load("models/gdag_hybrid_housing_model_corrected.pt", weights_only=False)

# 2. Reconstruct architecture
from src.models import HybridGDAGHousingModel
model = HybridGDAGHousingModel(**checkpoint["architecture_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 3. Retrieve precomputed scalers and conformal threshold
tab_stats = checkpoint["tab_standardizers"]
q_hat = checkpoint["q_hat_conformal"]
norm_dam = torch.tensor(checkpoint["norm_dam"], dtype=torch.float32)

print(f"Successfully loaded model bundle version {checkpoint['metadata']['version']}")
print(f"Conformal prediction half-width: +/- {q_hat:.4f} log-price units")
```

