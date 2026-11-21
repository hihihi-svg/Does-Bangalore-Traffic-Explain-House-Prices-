# Model Architecture & Neural Subsystem Verification
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Audited File:** [`src/models.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/src/models.py), [`scripts/run_all_experiments.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments.py)  
**Date:** November 2026  

---

## 1. Architectural Component Breakdown

The codebase implements four model classes in `src/models.py`:
1. `TabularMLP`: Non-spatial tabular multi-layer perceptron.
2. `GDAGGraphConvLayer`: Custom graph convolution layer operating over the normalized Gaussian Dual Adjacency Matrix $\widetilde{DAM}$.
3. `GDAGSpatialEncoder`: 2-layer spatial encoder extracting locality latent representations.
4. `HybridGDAGHousingModel`: Multi-modal fusion trunk combining tabular attributes, locality embeddings, and explicit commute vectors.

---

## 2. Layer-by-Layer Dimension Tracing

### 2.1 TabularMLP (Exp 1 Baseline)
```
Input: x in R^[batch_size, 8]
  │
  ▼ Linear(8, 64) -> BatchNorm1d(64) -> ReLU() -> Dropout(0.20)
Hidden 1: R^[batch_size, 64]
  │
  ▼ Linear(64, 32) -> BatchNorm1d(32) -> ReLU() -> Dropout(0.20)
Hidden 2: R^[batch_size, 32]
  │
  ▼ Linear(32, 1) -> Squeeze(-1)
Output: R^[batch_size] (Predicted log-price)
```
- **Observations:** Cleanly defined. BatchNorm1d correctly stabilizes optimization during training on normalized tabular inputs.

---

### 2.2 GDAGGraphConvLayer (Nature 2025 Formulations)
Implemented in lines 48-70:
```python
class GDAGGraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def forward(self, x, norm_dam):
        # x: [num_nodes, in_features]
        # norm_dam: [num_nodes, num_nodes]
        support = self.linear(x)
        out = torch.matmul(norm_dam, support) + self.bias
        return out
```
- **Mathematical Form:**
  $$H^{(l+1)} = \widetilde{DAM} \cdot H^{(l)} \cdot W + b$$
- **Weight Initialization:** Xavier uniform initialization via `nn.init.xavier_uniform_(self.linear.weight)`. Bias initialized to zero.
- **Verification:** Implements standard Kipf-Welling graph convolution extended to the dense normalized dual adjacency matrix $\widetilde{DAM} \in \mathbb{R}^{152 \times 152}$.

---

### 2.3 GDAGSpatialEncoder
Implemented in lines 71-88:
```python
class GDAGSpatialEncoder(nn.Module):
    def __init__(self, in_features, hidden_dim=64, embedding_dim=32, dropout=0.2):
        super().__init__()
        self.conv1 = GDAGGraphConvLayer(in_features, hidden_dim)
        self.conv2 = GDAGGraphConvLayer(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, norm_dam):
        h = F.relu(self.conv1(x, norm_dam))
        h = self.dropout(h)
        h = self.conv2(h, norm_dam)
        h = self.layer_norm(h)
        return h  # [152, 32]
```
- **Inputs:** `x` $\in \mathbb{R}^{152 \times 11}$ (11 inductive locality features), `norm_dam` $\in \mathbb{R}^{152 \times 152}$.
- **Output:** Latent locality embedding matrix $H_{\text{loc}} \in \mathbb{R}^{152 \times 32}$.
- **Verification:** LayerNorm stabilizes node embedding scale prior to fusion with tabular features.

---

### 2.4 HybridGDAGHousingModel (Exp 3 & 4)
Implemented in lines 92-167:
```
Inputs:
├── x_tab:        [batch_size, 8]
├── x_commute:    [batch_size, 15]
├── locality_ids: [batch_size] (Integer index in range 0..151)
├── node_features:[152, 11]
└── norm_dam:     [152, 152]

Forward Execution:
1. Spatial Embedding Extraction:
   all_loc_embs = gnn_encoder(node_features, norm_dam)     --> [152, 32]
   h_loc = all_loc_embs[locality_ids]                      --> [batch_size, 32]

2. Feature Projections:
   h_tab  = tab_proj(x_tab)       (Linear(8, 64) -> ReLU -> Dropout) --> [batch_size, 64]
   h_comm = commute_proj(x_comm)  (Linear(15, 32) -> ReLU)          --> [batch_size, 32]

3. Trunk Fusion:
   h_fused = Concat([h_tab, h_loc, h_comm], dim=-1)        --> [batch_size, 128]
   rep = trunk(h_fused) (128 -> 64 -> ReLU -> Dropout -> 64 -> 32 -> ReLU) --> [batch_size, 32]

4. Prediction Heads:
   mean   = head_mean(rep).squeeze(-1)    --> [batch_size] (Expected log-price)
   logvar = head_logvar(rep).squeeze(-1)  --> [batch_size] (Aleatoric uncertainty)
```

---

## 3. Critical Anomaly: Disconnection of `head_logvar`

### Evidence from Code:
In `src/models.py` lines 126-130:
```python
# Heteroscedastic prediction heads: Mean and Log-Variance for UQ
self.head_mean = nn.Linear(32, 1)
self.head_mean.bias.data.fill_(4.2)
self.head_logvar = nn.Linear(32, 1)
```

In `src/models.py` lines 197-204:
```python
def heteroscedastic_nll_loss(y_true, mean, logvar):
    """
    Negative Log-Likelihood for heteroscedastic Gaussian regression:
    Loss = 0.5 * exp(-logvar) * (y - mean)^2 + 0.5 * logvar
    """
    precision = torch.exp(-logvar)
    loss = 0.5 * precision * (y_true - mean) ** 2 + 0.5 * logvar
    return torch.mean(loss)
```

In `scripts/run_all_experiments.py` lines 205-215:
```python
hybrid_model.train()
for epoch in range(40):
    total_loss = 0.0
    for bx_tab, bx_comm, b_loc, by in train_loader3:
        optimizer_hybrid.zero_grad()
        mu, _ = hybrid_model(bx_tab, bx_comm, b_loc, node_feat_tensor, norm_dam_tensor)
        loss = crit_mse(mu, by)
        loss.backward()
        optimizer_hybrid.step()
        total_loss += loss.item() * len(by)
```

### Analysis:
1. `_` discards `logvar` completely during training.
2. The loss function used is `crit_mse = nn.MSELoss()`, which evaluates only `mu`.
3. `heteroscedastic_nll_loss` was written and imported, but never called in `run_all_experiments.py`.
4. As a result, `self.head_logvar.weight` and `self.head_logvar.bias` received zero gradient updates throughout all 40 epochs.
5. In inference, `logvar` outputs values derived purely from PyTorch's default linear layer initialization (`U(-sqrt(k), sqrt(k))`), representing meaningless aleatoric variance.

---

## 4. Checkpoint Serialization & Integrity Audit

Inspecting `scripts/run_all_experiments.py` lines 339-346:
```python
model_save_path = "models/gdag_hybrid_housing_model.pt"
torch.save({
    "model_state_dict": hybrid_model.state_dict(),
    "tabular_features": tabular_features,
    "commute_features": commute_features,
    "gnn_node_features": gnn_node_cols,
    "q_hat_conformal": q_hat
}, model_save_path)
```

### What is Present:
- `model_state_dict`: Contains all tensor weights for `gnn_encoder`, `tab_proj`, `commute_proj`, `trunk`, `head_mean`, and `head_logvar`.
- Feature column name lists: 8 tabular columns, 15 commute columns, 11 node feature columns.
- `q_hat_conformal`: Scalar float ($0.4021$).

### What is Missing (Audit Finding):
1. **Continuous Tabular Means & Standard Deviations:** (`tab_mean`, `tab_std`).
2. **Continuous Commute Means & Standard Deviations:** (`comm_mean`, `comm_std`).
3. **Graph Node Feature Means & Standard Deviations:** (`node_mean`, `node_std`).
4. **Locality Name to ID Mapping Dictionary.**

Without these four components serialized directly into `gdag_hybrid_housing_model.pt`, an external deployment container or inference script cannot normalize incoming property features without reloading `bangalore_housing_spatial_commute_dataset.csv`.

