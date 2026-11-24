# Lead-1 Monthly Precipitation Prediction over China: Experimental Findings & Architecture Report

Worktree branch: `lead1-forecast` (`D:/HydroSynth.worktrees/lead1-forecast`)
Primary results: `D:/Hydro_Workspace/results/Lead1_Forecast/final_confirmatory_4fold/`
Synced publication figures: `C:/Users/fired/OneDrive/Desktop/文献与汇报/02_自研课题与论文/FiLM调制UNet降水预测/Lead1实验图件/`

## 1. Strict Causal Lead-1 Experimental Protocol

- **Target chronology**: 366 valid monthly fields (`1994-01` to `2024-09`, excluding `2011-10`, `2011-11`, and `2017-02` whose preceding SEAS5 init files `201109`, `201110`, and `201701` are corrupt or missing upper-level variables).
- **Strict causality**: To forecast target month $M$, inputs use ONLY SEAS5 initialized at the start of month $M-1$ (`time=0` is $M-1$, `time=1` is target month $M$, `time=2` is $M+1$, all produced simultaneously at init $M-1$) and observed NOAA ERSST v5 up to month $M-2$ (lags $M-7\dots M-2$).
- **4-Fold Expanding OOS Hindcast (128 months, 11 years)**:
  - Fold 1: Train `1994–2013` → Eval `2014–2016` (36m, includes 2015–16 Super El Niño)
  - Fold 2: Train `1994–2016` → Eval `2017–2019` (35m, neutral/weak ENSO)
  - Fold 3: Train `1994–2019` → Eval `2020–2022` (36m, triple-dip La Niña)
  - Fold 4 (Blind Confirmatory Test): Train `1994–2022` → Eval `2023-01..2024-09` (21m, never used for architecture/hyperparameter selection)
- **Zero-peek training**: All neural models use fixed-schedule Cosine Annealing + EMA without early-stopping peeks at validation/test epochs. Every climatology, EOF basis, and scaler is refitted strictly on each fold's past training period.

## 2. Core Innovations Validated Step-by-Step

1. **Target Transformation (`sqrt_std` & `sqrt_anom` with Exact Jensen Bias Correction)**: Replaces raw fractional anomaly $(P-C)/(C+\epsilon)$ (which reaches 388.4 in arid Northwest China and breaks Legacy UNet32 on Lead-1: `dACC = 0.0249`, `MSESS = -6.5%`). Exact unbiased inverse $\hat{P} = \max(0, \hat{s}^2 + \text{Var}(\sqrt{P}))$ eliminates Jensen's inequality spatial-ACC inflation.
2. **Wide Indo-Pacific–Eurasian Domain (`20°S–70°N, 30°E–180°E`, inspired by TU-Net, Yang et al., 2023)**: Expanding beyond narrow China (`0–60°N, 70–140°E`) consistently improved Lead-1 ACC, JJA summer skill, and RMSE across matched ablations (`WideTUNet` vs `NarrowTUNet`, `PhysMOS Local+Wide` vs `LocalOnly`: `dACC 0.0898 → 0.1046`, `JJA 0.1039 → 0.1219`).
3. **Causal Multi-Lead Temporal Filtering (`0.20*L0 + 0.55*L1 + 0.25*L2` from init `M-1`) + Spatial-Shift Gradients ($\partial_x, \partial_y$)**: Strips chaotic single-month synoptic jitter and corrects systematic monsoon-front displacement errors.
4. **Evolving Basin-Resolved Ocean & $\Delta\text{SST}$ Predictors**: Replaces the 6-month-mean 5-PC scalar vector with 10 canonical physical indices & tendencies (Indo-Pacific thermal contrast `IOBW - Niño3.4`, Niño3.4/Niño1+2 state & 5-month $\Delta\text{SST}$, WNP-SCS tendency, $\Delta\text{DMI}$, PDO, Kuroshio, EMI tendency). Standalone Ocean-only Warm Monsoon (`MJJAS`) ACC reached `0.0648` (2.6× raw SEAS5 `0.0252`), and matched Ocean-FiLM ablation (`PhysFiLM_Full` vs `PhysFiLM_NoOcean`) lifted 128m `MJJAS` from `0.0802` to `0.0881` (+0.0079) and `dTCC` from `0.0771` to `0.0795`.
5. **Warm (`AMJJAS`) vs Cold (`ONDJFM`) Seasonal Specialization**: Resolves sign-reversing summer vs winter circulation/teleconnection regimes (`h200`/`h500` flip correlation sign between warm and cold seasons).
6. **Extreme Anti-Overfitting Compression (6.8k vs 3.45M parameters — 500× reduction)**: Replaces the 3.45M pixel U-Net with `PhysFiLMNetFinal` (6.8k params: coarse `8×10` Laplacian-smoothed spatial-shift MOS + 4° synoptic Wide CNN + orthogonal wide-domain EOF projection + Rank-10 Ocean/$\Delta\text{SST}$ FiLM + low-rank `K=16` China Spatial-EOF decoder), trained with pure area-weighted MSE, strong decoupled L2 weight decay (`0.8–5.0`), Gaussian noise, Mixup, and 5-seed EMA ensembles.

## 3. Confirmatory 4-Fold (128-Month, 2014–2024.09) Headline Results

| Model | Params | RMSE (mm) | MSESS vs Clim | ACC (Abs mm) | dACC ($\sqrt{P}$) | Wilcoxon $p$ | dTCC ($\sqrt{P}$) | dMSESS ($\sqrt{P}$) | MJJAS ACC | JJA ACC | NDJFM ACC | HSS3 (Cal) | CSI (Eq-Amp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw SEAS5 Lead-1 | — | 63.54 | -108.14% | 0.1354 | 0.0515 | — | 0.0698 | -54.63% | 0.0291 | 0.0480 | 0.0691 | 0.0276 | 0.0884 |
| BC-SEAS5 Lead-1 | — | 44.42 | -1.70% | 0.1361 | 0.0486 | 0.5458 | 0.0794 | -12.01% | 0.0377 | 0.0477 | 0.0573 | 0.0292 | 0.0816 |
| QM-SEAS5 Lead-1 | — | 55.22 | -57.19% | 0.1324 | 0.0502 | 0.9450 | 0.0711 | -56.53% | 0.0270 | 0.0454 | 0.0707 | 0.0322 | 0.0891 |
| Legacy UNet32 (Frac) | 3.35M | 45.46 | -6.51% | 0.0756 | 0.0249 | 0.2344 | 0.0427 | -7.23% | 0.0259 | 0.0287 | 0.0274 | 0.0085 | 0.0771 |
| Pure DL (No MOS) | 6.0k | 43.59 | +2.07% | 0.1580 | 0.0741 | 0.0372 | 0.0776 | +1.22% | 0.0805 | 0.0905 | 0.0708 | 0.0385 | 0.0895 |
| PhysFiLM NoOcean | 5.8k | 43.54 | +2.27% | 0.1698 | 0.0803 | 0.0048 | 0.0771 | +1.23% | 0.0802 | 0.1010 | 0.0725 | 0.0436 | 0.0902 |
| PhysFiLM Deep (DualTarget) | 6.8k | 43.56 | +2.17% | 0.1623 | 0.0773 | 0.0187 | 0.0826 | +1.21% | 0.0851 | 0.1028 | 0.0679 | 0.0475 | 0.0947 |
| Analytical PhysMOS | — | 43.86 | +0.84% | 0.1597 | 0.0846 | 0.0076 | 0.0870 | +0.55% | 0.0842 | 0.0978 | 0.0865 | 0.0429 | 0.0872 |
| **Flagship Deep-Phys Hybrid** | **6.8k** | **43.50** | **+2.45%** | **0.1642** | **0.0837** | **0.0066** | **0.0864** | **+1.33%** | **0.0877** | **0.1041** | **0.0798** | **0.0467** | **0.0919** |

- **5-Replicate Disjoint-Seed Reproducibility**: Across 5 completely disjoint 5-seed ensembles, Flagship Hybrid 128m `dACC` ranges only `0.0823–0.0839` (**spread = 0.0016**) against a mean gain of **+0.0315** (**Gain/Spread SNR = 19.7×**).
- **Regional Gains**: Improves 57.9% of China's land area in TCC; turns **North China** from negative (`-0.0362`) to positive (`+0.0498`), boosts **East Monsoon China** nearly 4× (`0.0226 → 0.0886`), and reduces **Southwest China** RMSE from `87.3` to `31.0 mm`.
- **ENSO-Phase Robustness**: Beats SEAS5 in all three OOS phases (`El Niño: 0.0341 → 0.0861`, `La Niña: 0.0893 → 0.1255`, `Neutral: 0.0358 → 0.0442`).
- **Honest Assessment of Blind Fold 4 (`2023–2024.09`, 21m) & Eddy-Height Ablation**: On the short 21-month 2023–2024 window (record tropospheric warming `h500 PC0 = +2.47σ` + unpredictable synoptic TC rainfall like July 2023 Typhoon Doksuri), physical RMSE still fell by -30.7% (`67.24 → 46.63 mm`) and `dMSESS` remained positive (`+0.51%` to `+1.42%` vs SEAS5 `-48.36%`), but spatial ACC dipped below SEAS5. Testing Eddy Geopotential Height + Relative SST (`exp09`) eliminated the 2023–24 height shift (`+1.73σ → +0.05σ`) yet lowered 128m skill (`0.0837 → 0.0728`) because real decadal warming-linked monsoon shifts carry predictive signal on multi-year scales.
