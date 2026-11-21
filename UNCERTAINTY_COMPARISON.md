# Uncertainty Quantification Comparison & Theoretical Validation
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Date:** November 2026  

---

## 1. Mathematical Framework of the Corrected Uncertainty Subsystem

Uncertainty in real estate valuation originates from two fundamentally distinct sources:
1. **Epistemic Uncertainty ($\sigma^2_{\text{epistemic}}$):** Uncertainty in the model parameters due to finite training observations in a specific neighborhood or BHK class.
2. **Aleatoric Uncertainty ($\sigma^2_{\text{aleatoric}}$):** Inherent observation noise in housing transactions arising from unobserved variables (e.g., apartment floor number, view quality, interior finishing, seller urgency).

---

## 2. Derivation & Implementation Comparison

### 2.1 The Historical Flaw (Phase 1 Baseline)
In the original implementation:
- Model was trained using $\mathcal{L} = \text{MSE}(y, \mu)$.
- `head_logvar` was ignored.
- MC Dropout evaluated:
  $$\sigma_{\text{pred}} \approx \sigma_{\text{epistemic}} = \sqrt{\frac{1}{S}\sum_{s=1}^S (\mu^{(s)} - \bar{\mu})^2}$$
- Because $N_{\text{train}} > 6,700$, model parameter variance was small ($\bar{\sigma}_{\text{epistemic}} \approx 0.062$).
- Prediction intervals were set to $[\bar{\mu} - 1.645 \times 0.062,\; \bar{\mu} + 1.645 \times 0.062] \approx \pm 0.10$.
- Actual market residuals had standard error $\approx 0.24$.
- **Result:** **30.56% coverage** (Undercovered by ~60%).

---

### 2.2 The Corrected Heteroscedastic MC Dropout Framework (Phase 2)
In the corrected architecture:
- Model is trained using Gaussian Negative Log-Likelihood with clamped log-variance $s \in [-7.0, 7.0]$:
  $$\mathcal{L}(y, \mu, s) = \frac{1}{2}\exp(-s)(y - \mu)^2 + \frac{1}{2}s$$
- Both `head_mean` and `head_logvar` are actively optimized.
- During inference ($S = 30$ stochastic forward passes with dropout active):
  $$\bar{\mu} = \frac{1}{S}\sum_{s=1}^S \mu^{(s)}$$
  $$\sigma^2_{\text{epistemic}} = \frac{1}{S}\sum_{s=1}^S (\mu^{(s)} - \bar{\mu})^2$$
  $$\sigma^2_{\text{aleatoric}} = \frac{1}{S}\sum_{s=1}^S \exp(s^{(s)})$$
  $$\sigma^2_{\text{total}} = \sigma^2_{\text{epistemic}} + \sigma^2_{\text{aleatoric}}$$
  $$\sigma_{\text{total}} = \sqrt{\sigma^2_{\text{total}}}$$

---

## 3. Empirical Results & Breakdown

| Uncertainty Metric | Historical Implementation | Corrected Implementation | Change / Improvement |
|---|---|---|---|
| Objective Function | `nn.MSELoss()` | `heteroscedastic_nll_loss` | Active gradient backpropagation to `head_logvar` |
| `head_logvar` Gradient Norm | $0.0$ (Untrained) | **$1.237038$ (Actively Trained)** | Fixed critical defect |
| Mean Epistemic Std ($\bar{\sigma}_{\text{epistemic}}$) | $0.0632$ | **$0.0622$** | Stable model weight spread |
| Mean Aleatoric Std ($\bar{\sigma}_{\text{aleatoric}}$) | Not measured | **$0.2386$** | Captures true market observation noise |
| Mean Total Predictive Std ($\bar{\sigma}_{\text{total}}$) | $0.0632$ (Defective) | **$0.2475$** | Reflects complete predictive variance |
| **90% PICP Empirical Coverage** | **30.56%** | **91.44%** | **+60.88% (Exceeds 90% Nominal Target)** |
| Mean Interval Width (MPIW) | $0.1965$ | **$0.8144$** | Correctly widened to cover true spread |
| Gaussian NLL | $8.3196$ | **$-0.0422$** | Drastic reduction in negative log-likelihood |
| CRPS (Continuous Ranked Probability Score) | $0.1567$ | **$0.1321$** | Improved probabilistic sharpness |

---

## 4. Split Conformal Prediction vs. Heteroscedastic MC Dropout

| Metric | Heteroscedastic MC Dropout | Split Conformal Prediction |
|---|---|---|
| Mathematical Basis | Bayesian / Heteroscedastic Gaussian | Non-parametric / Distribution-Free |
| Assumption Required | Gaussian residual distribution | Exchangeability of data |
| Calibration Split Required | No (in-sample loss optimization) | Yes (fitted on $n = 847$ validation samples) |
| Calibration Parameter | Neural network weights | Quantile threshold $q_{\text{hat}} = 0.4113$ |
| Interval Shape | Constant $z=1.645 \times \sigma_{\text{total}}$ | Constant half-width $\pm q_{\text{hat}}$ |
| Empirical Coverage (Random Test) | **91.44%** | **90.37%** |
| Empirical Coverage (5-Fold LLO) | **87.80%** | **88.25%** |
| Average Interval Width (MPIW) | $0.8144$ | $0.8226$ |
| CRPS Score | **0.1321** | $0.1340$ |

### Recommendation for Defense:
- Present **both** frameworks:
  - Heteroscedastic MC Dropout decomposes uncertainty into meaningful economic components (explaining that market price variability is driven predominantly by unobserved unit-level features $\sigma_{\text{aleatoric}} = 0.2386$, while the model itself has high epistemic confidence $\sigma_{\text{epistemic}} = 0.0622$).
  - Split Conformal Prediction provides the legally robust, distribution-free statistical guarantee ($90.37\%$ empirical test coverage).

