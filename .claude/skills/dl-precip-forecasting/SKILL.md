---
name: dl-precip-forecasting
description: >-
  General physics-guided, anti-overfitting methodology for deep learning
  precipitation forecasting (monthly, seasonal, and subseasonal dynamical
  post-processing under small sample sizes). Use when designing, diagnosing,
  compressing, training, or auditing neural precipitation prediction models,
  target transformations, causal validation pipelines, or interpretability controls.
---

# Deep Learning Precipitation Forecasting Playbook

A generalizable, leak-free methodology for spatiotemporal precipitation prediction
and dynamical forecast post-processing—especially under small-sample regimes
($N \approx 100\text{–}400$ monthly/seasonal fields) where standard high-capacity
pixel U-Nets severely overfit or fail on skewed rainfall distributions.

## 1. Strict Causal & Zero-Leakage Protocol

1. **Freeze Forecast Issue-Time Inputs**:
   - Use only dynamical model outputs initialized at or before issue time (e.g.,
     when issuing a forecast for target month $M$ at the start of $M-1$, use
     `init(M-1)` forecasts only).
   - Lagged observations (SST, antecedent rainfall/land memory) must stop strictly
     before the incomplete issue month (e.g., $\le M-2$ when issued in $M-1$).
2. **Expanding OOS + Locked Blind Confirmatory Split**:
   - Develop features, architectures, and hyperparameters strictly on expanding
     out-of-sample (OOS) cross-validation folds.
   - Keep a final blind test window untouched until all design choices are frozen.
3. **In-Fold Statistical Isolation**:
   - Fit all climatologies, standard deviations, empirical quantiles/SPI tables,
     linear detrending slopes, PCA/EOF bases, and feature scalers strictly inside
     each fold's training split. Never compute global dataset statistics across
     train and test periods.

## 2. Precipitation Target Transformations & Bias-Free Inversion

1. **Avoid Raw Fractional Anomalies** $(P - C) / (C + \epsilon)$:
   - Over arid/semi-arid regions or dry seasons where climatology $C \to 0$,
     near-zero denominators produce extreme outlier ratios that hijack MSE
     gradients and collapse skill.
2. **Use Variance-Stabilized Targets**:
   - Prefer **standardized square-root anomaly**
     `sqrt_std`: $(\sqrt{P} - C_{\sqrt{P}}) / \max(\sigma_{\sqrt{P}}, \sigma_{\min})$
     (with a positive SD floor such as `0.25`) and **unstandardized square-root
     anomaly** `sqrt_anom`: $\sqrt{P} - C_{\sqrt{P}}$ (or quantile-normal `SPI` /
     `log1p_std` as secondary checks).
3. **Apply Climatological-Variance Jensen Correction on Inverse Transform**:
   - Because $f(x) = x^2$ is convex, $(\mathbb{E}[\sqrt{P} \mid X])^2 < \mathbb{E}[P \mid X]$;
     direct squaring systematically underpredicts mean precipitation.
   - Recover physical precipitation (mm) via climatological-variance Jensen
     correction:
     $$\hat{P} = \max\!\Big(0,\ \hat{s}^2 + \max(C_{\text{mm}} - C_{\sqrt{P}}^2,\, 0)\Big)$$
     ensuring zero-anomaly predictions map cleanly to the unbiased climatological mean.

## 3. Physics-Guided Feature Engineering (Probe Before Scaling Up)

Always probe signal-to-noise ratio first with closed-form regularized linear
baselines (spatially smoothed Ridge MOS + wide-domain PCA-Ridge) before
training deep networks:

1. **Expand to a Wide Teleconnection Domain**:
   - Do not restrict atmospheric inputs to the target precipitation box; include
     upstream/adjacent oceanic and continental circulation basins to capture
     Rossby wave trains, subtropical highs, and moisture transport corridors.
2. **Causal Multi-Lead Temporal Low-Pass Filtering**:
   - When a dynamical ensemble issues adjacent lead months simultaneously at
     issue time (e.g., `L0`, `L1`, `L2`), blend them into a low-pass field
     (e.g., `0.20*L0 + 0.55*L1 + 0.25*L2`) to suppress single-month synoptic
     jitter without leaking future initializations.
3. **Spatial Smoothing & Displacement Gradients**:
   - Include Gaussian-smoothed dynamical precipitation at multiple scales plus
     spatial gradients $(\partial_x, \partial_y)$ so local post-processing layers
     can correct systematic rainband displacement errors.
4. **Regime-Aware Ocean & Seasonal Conditioning**:
   - Represent slow ocean forcing via compact physical basin indices, thermal
     contrasts, and multi-month tendencies ($\Delta\text{SST}$) alongside cyclic
     seasonal harmonics $[\sin\theta, \cos\theta, \sin 2\theta, \cos 2\theta]$.
   - When circulation–precipitation correlations reverse sign across seasons
     (e.g., summer vs. winter monsoon), train separate Warm/Cold regime models.

## 4. Anti-Overfitting Deep Architecture Principles

For small-N climate datasets, replace `1M+` parameter pixel-to-pixel decoders
with compact (`~5k–20k` parameter) physics-structured networks:

1. **Smooth Coarse-Grid MOS Anchor**:
   - Learn local linear weights on a coarse spatial grid (e.g., `8×10`),
     bilinearly upsample to target resolution, and apply spatial Laplacian + L2
     smoothness penalties initialized near mild positive shrinkage on dynamical
     precipitation.
2. **Synoptic Wide Encoder + Orthogonal EOF Pathway**:
   - Pool wide atmospheric fields to coarse synoptic resolution (`~4°`) and
     encode via a compact `GroupNorm + GELU + Dropout2d` CNN, paired in parallel
     with a linear projection of train-fitted wide circulation EOFs.
3. **Zero-Initialized Bounded FiLM Conditioning + Conditioning Dropout**:
   - Modulate atmospheric latent features with ocean/season embeddings using
     zero-initialized, bounded affine gates:
     $$h' = h \odot (1 + \alpha\tanh\gamma) + \alpha\tanh\beta \quad (\alpha \approx 0.4)$$
   - Apply conditioning dropout (e.g., `cond_drop = 0.25`) during training so the
     atmospheric backbone cannot over-rely on spurious conditioning correlations,
     plus a zero-initialized direct ocean-to-output residual shortcut.
4. **Low-Rank Spatial-EOF Output Head**:
   - Predict amplitudes of the leading $K$ train-fitted target precipitation EOFs
     ($\sum_{k=1}^K c_k\,\text{EOF}_k(y,x)$) instead of pixel-level deconvolutions,
     eliminating spatial overfitting while preserving coherent precipitation modes.

## 5. Zero-Peek Training & Amplitude-Preserving Hybridization

1. **Zero-Peek Optimization**:
   - Train with a fixed-horizon `CosineAnnealingLR` schedule and Exponential
     Moving Average (`EMA`) weights; **never** select epochs via early stopping on
     validation/test sets.
   - Use area-weighted ($\cos\text{lat}$) MSE loss, Gaussian input noise, `Beta`
     Mixup, module-differentiated `AdamW` weight decay (stronger regularization on
     wide/ocean branches in locally anchored regimes), and multi-seed averaging.
2. **Dual-Target & Amplitude-Matched Hybrid Ensemble**:
   - Average models trained on both `sqrt_std` and normalized `sqrt_anom` targets
     to balance spatial variance equalization against physical rainfall amplitude.
   - When combining neural predictions with an analytical Ridge MOS branch,
     rescale the Ridge branch's standard deviation to match the neural branch's
     standard deviation before blending so ensembling preserves forecast amplitude.

## 6. Verification, Fair Baselines & Mechanistic Stress-Testing

1. **Non-Strawman Baselines & Multi-Space Metrics**:
   - Compare against Raw dynamical forecasts, Mean-Bias-Corrected (`BC`), and
     Quantile-Mapped (`QM`) baselines.
   - Report physical (`RMSE`, `MAE`, `MSESS`), variance-stabilized (`dACC`,
     `dTCC`, `dMSESS`), quantile (`SPI`), and amplitude-controlled categorical /
     extreme metrics (`HSS3`, equal-amplitude `CSI`).
2. **Reproducibility & Significance Audits**:
   - Evaluate multiple **disjoint** seed-ensemble replicates to quantify
     Gain/Spread SNR.
   - Test gains with paired `Wilcoxon`, exact `Sign` tests, and `Year-block
     Bootstrap` 95% confidence intervals. Disclose negative/neutral blind-period
     or ablation outcomes transparently.
3. **Four Mandatory Mechanistic Controls**:
   - **Capacity-Matched Concatenation**: Compare FiLM modulation against direct
     bottleneck feature concatenation at identical parameter count.
   - **Climate-Drift / Warming-Invariance Check**: Test eddy geopotential heights
     and relative SST (`rSSTA`) to separate decadal warming signals from
     interannual dynamical skill.
   - **Leave-One-Variable-Out (LOVO)**: Quantify each predictor's marginal
     contribution by season and region.
   - **Symmetric & Shuffled-Condition Controls**: Run Zero-Condition vs.
     Zero-Primary forward passes, input-gradient attribution, models trained with
     randomly permuted conditioning inputs (`ShuffledTrain`), and permutation
     nulls for FiLM modulation amplitudes.
