# Uncertainty Quantification & Calibration Audit
**Project:** *Does Bangalore Traffic Explain House Prices? Uncertainty-Aware Price Prediction with Road-Network GNNs and Bayesian Heads*  
**Audited Modules:** [`src/models.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/src/models.py#L152-L193), [`src/evaluation.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/src/evaluation.py#L39-L73), [`scripts/run_all_experiments.py`](file:///c:/Users/lalan/Desktop/Deep%20Learning/scripts/run_all_experiments.py#L232-L260)  
**Date:** November 2026  

---

## 1. Executive Summary: Uncertainty Subsystem

The project implements two primary uncertainty quantification frameworks:
1. **Monte Carlo Dropout (Epistemic Parameter Uncertainty)**
2. **Split Conformal Prediction (Distribution-Free Predictive Intervals)**

The empirical audit reveals a critical dichotomy:
- **Monte Carlo Dropout severely fails to provide reliable coverage (30.56% empirical coverage for a 90% nominal interval).**
- **Split Conformal Prediction achieves valid statistical calibration (92.27% coverage on random test data, and 86.50% on out-of-locality test data).**

---

## 2. Deep Audit: Monte Carlo Dropout

### 2.1 Code Implementation
Implemented in `src/models.py` lines 152-166:
```python
def predict_mc_dropout(self, x_tab, x_commute, locality_ids, node_features, norm_dam, n_samples=30):
    self.train() # Enable dropout during evaluation
    means = []
    with torch.no_grad():
        for _ in range(n_samples):
            mu, _ = self.forward(x_tab, x_commute, locality_ids, node_features, norm_dam)
            means.append(mu.cpu().numpy())
    means = np.stack(means, axis=0)
    mc_mean = np.mean(means, axis=0)
    mc_std = np.std(means, axis=0)
    return mc_mean, mc_std
```

### 2.2 Mathematical Soundness Check:
1. **Dropout Activation:** `self.train()` successfully activates dropout layers during evaluation. Because `HybridGDAGHousingModel` uses `LayerNorm` rather than `BatchNorm1d`, running inference in training mode does not corrupt batch running statistics.
2. **Independence:** Each of the 30 stochastic forward passes generates an independent random Bernoulli mask across `tab_proj` (dropout rate 0.20), `gnn_encoder` (dropout rate 0.20), and `trunk` (dropout rate 0.20).
3. **What `mc_std` Actually Measures:**
   `mc_std` represents the sample standard deviation across 30 stochastic forward passes:
   $$\sigma_{\text{epistemic}} = \sqrt{\frac{1}{S}\sum_{s=1}^S \left(\mu^{(s)} - \bar{\mu}\right)^2}$$
   This quantifies **epistemic uncertainty** (uncertainty in model weights due to data sparsity).

### 2.3 Why MC Dropout Failed (30.56% PICP Coverage):
In Bayesian deep learning (*Kendall & Gal, NeurIPS 2017*), total predictive uncertainty is the sum of epistemic uncertainty and observation noise (aleatoric uncertainty):
$$\sigma^2_{\text{predictive}} = \sigma^2_{\text{epistemic}} + \sigma^2_{\text{aleatoric}}$$

In this codebase:
- `self.head_logvar` was disconnected during training (trained with `MSELoss`), leaving $\sigma^2_{\text{aleatoric}}$ completely unlearned.
- In `scripts/run_all_experiments.py` line 239:
  `m_mc = compute_uncertainty_metrics(y_logprice[test_mask], mc_mean, mc_std)`
  And in `src/evaluation.py` lines 52-54:
  `lower = mu - 1.645 * sigma`
  `upper = mu + 1.645 * sigma`
  The evaluation treated `mc_std` as the **total predictive standard deviation**.
- Because the training set contains over 8,000 listings, the neural network weights are well-constrained, making $\sigma_{\text{epistemic}} \in [0.05, 0.12]$ very small.
- However, residential real estate prices have intrinsic variance ($\text{RMSE} \approx 0.2335$).
- Setting the interval width to $\pm 1.645 \times 0.08 \approx \pm 0.13$ when the true standard error is $0.23$ caused 69.44% of real test properties to fall outside the interval.

---

## 3. Deep Audit: Conformal Prediction

### 3.1 Algorithm Classification: Split Conformal Prediction vs. CQR
In the project documentation and README, this component is informally referenced as "Conformal Prediction / CQR".

**Code-Level Audit of `src/models.py` lines 170-193:**
```python
class ConformalPredictionCalibrator:
    def __init__(self, alpha=0.10):
        self.alpha = alpha
        self.q_hat = 0.0

    def calibrate(self, y_true, y_pred):
        residuals = np.abs(y_true - y_pred)
        n = len(residuals)
        quantile_level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(residuals, quantile_level))
        return self.q_hat

    def predict_interval(self, y_pred):
        lower = y_pred - self.q_hat
        upper = y_pred + self.q_hat
        return lower, upper
```

### Critical Finding:
This is **Standard Inductive Split Conformal Prediction** using absolute residuals $R_i = |y_i - \hat{y}_i|$.
It is **NOT** Conformalized Quantile Regression (CQR).
- **CQR Definition (*Romano et al., 2019*):** Fits two separate quantile models $\hat{q}_{\alpha/2}(x)$ and $\hat{q}_{1 - \alpha/2}(x)$ using pinball loss, yielding adaptive input-dependent interval widths.
- **Current Implementation:** Adds a constant scalar non-conformity threshold $q_{\text{hat}} = 0.4021$ across all predictions, creating fixed-width bands in log-price space.

### 3.2 Finite-Sample Quantile Exactness
The quantile calculation formula used:
$$\text{quantile\_level} = \min\left(1.0,\; \frac{\lceil(n + 1)(1 - \alpha)\rceil}{n}\right)$$
- Calibration sample size: $n = 847$ (validation set).
- Target significance level: $\alpha = 0.10$ ($1 - \alpha = 0.90$).
- Evaluation: $\lceil 848 \times 0.90 \rceil / 847 = \lceil 763.2 \rceil / 847 = 764 / 847 \approx 0.90199$.
- **Verdict:** **Mathematically Exact.** Conforms precisely to Vovk's finite-sample conformal guarantee.

### 3.3 Log-Price to Indian Rupees (INR) Transformation
All conformal calibration in `run_all_experiments.py` is evaluated in log-price space:
$$y = \ln(\text{Price in Lakhs})$$
$$[\text{Lower}_{\text{log}}, \text{Upper}_{\text{log}}] = [\hat{y} - q_{\text{hat}},\; \hat{y} + q_{\text{hat}}]$$

Because the exponential function $f(z) = \exp(z)$ is strictly monotonic, exponentiating the interval boundaries preserves exact coverage:
$$\text{Price}_{\text{INR}} = \exp(\hat{y}) \times 100,000$$
$$\text{Lower}_{\text{INR}} = \exp(\hat{y} - q_{\text{hat}}) \times 100,000$$
$$\text{Upper}_{\text{INR}} = \exp(\hat{y} + q_{\text{hat}}) \times 100,000$$

When transformed back to INR, the constant log-space width $[ -q_{\text{hat}}, +q_{\text{hat}} ]$ naturally expands into a proportional percentage multiplicative interval:
$$\left[ \text{Price} \times e^{-0.4021},\; \text{Price} \times e^{+0.4021} \right] = \left[ 0.6689 \times \text{Price},\; 1.4950 \times \text{Price} \right]$$

### 3.4 Coverage Empirical Audit: Random Split vs. Leave-Locality-Out (LLO)
- **Random Test Split:** Empirical Coverage = **92.27%** (Exceeds nominal 90.0% guarantee).
  - *Why:* Validation and test listings are identically distributed ($i.i.d.$ exchangeability holds).
- **5-Fold Leave-Locality-Out Split:** Empirical Coverage = **86.50%**.
  - *Why:* Test localities represent unseen geographic sub-markets. Spatial covariate shift violates strict exchangeability, causing a modest 3.5% coverage shortfall.

---

## 4. Uncertainty Validation Summary Table

| Methodology | Claimed Purpose | Mathematical Metric | Actual Coverage Achieved | Statistical Assessment |
|---|---|---|---|---|
| **MC Dropout** | Predictive Uncertainty | Epistemic variance over 30 stochastic passes | **30.56%** | **FAILED.** Omitted aleatoric noise variance due to disconnected `head_logvar`. |
| **Split Conformal (Random)** | 90% Confidence Interval | Finite-sample quantile on validation residuals | **92.27%** | **PASSED.** Statistically valid under exchangeability. |
| **Split Conformal (LLO)** | Out-of-Distribution 90% Interval | Fixed-threshold transfer to unseen localities | **86.50%** | **ACCEPTABLE.** Robust under spatial covariate shift. |

