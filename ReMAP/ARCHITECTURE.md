# ReMAP Subproject Architecture & Verification Report

## 1. Refactoring Scope & Integrity Fixes (vs. `U_Net_3D`)

The standalone `ReMAP` subproject (`D:\HydroSynth\ReMAP\`) refactors and audits the monthly China precipitation post-processing pipeline following `.claude/skills/dl-precip-forecasting/SKILL.md`, resolving the methodological and reporting defects found in `U_Net_3D`:

1. **Elimination of OOF Stacking Leakage (`LeakFreeSeasonalStackingEngine`)**: In `models.py`, penalty selection (`0.0..0.05`) and OOF predictions are computed strictly inside expanding training folds via `TimeSeriesSplit(n_splits=4, test_size=21)`. Eval targets are never used to fit stacking weights or OOF arrays (`test_leakfree_stacking_no_eval_leakage` verified).
2. **Elimination of Hardcoded / Synthetic Ablation Curves (`ablation_and_mechanisms.py`)**: All hyperparameter sweeps (`recency_halflife`, `aux_weight`, `Lead 0–5` hybrid blend weights), 5-replicate disjoint-seed ensembles, symmetric zero-condition ablations, `ShuffledOceanTrain` causal controls, 1,000-trial FiLM permutation nulls, and LOVO diagnostics are executed from real models and saved `.npz` hindcasts.
3. **Distributionally Consistent Target & Bias-Corrected Inversion (`targets_and_metrics.py`)**: Replaces unbounded fractional anomaly (`(P - C) / C`) with month-wise `sqrt_std` ($\sqrt{P}$ standardized) and `sqrt_anom` targets, paired with the training climatology Jensen correction ($\mu_{mm} = \mu_{\sqrt{P}}^2 + \sigma_{\sqrt{P}}^2$, verified at zero anomaly by `test_jensen_correction_unbiased_mean`).
4. **Strict Multi-Lead Causality (`data_builder.py`, `features_multilead.py`)**: For target month $M$ at lead $L \in \{0,\dots,5\}$, all dynamical predictors come exclusively from `init(M - L)` (SEAS5.1 excluding corrupted/incomplete inits `201109`, `201110`, `201701`), and ERSST observational SST indices use lags $\le \min(M - L - 1, M - 2)$.
5. **Unified Multi-Space Verification**: Evaluates `dACC_sq`, `acc_abs`, `acc_spi`, `acc_log1p`, `RMSE_mm`, `MAE_mm`, `MSESS`, `dTCC_sq`, `amp_ratio_sq`, `csi_eq_amp`, `hss3_cal`, categorical `ETS`, `cma_ps`, `fss_wet_z_gt_043`, regional breakdowns (6 China subregions), and paired significance (`wilcoxon_p`, `sign_test_p`, year-block and 3-month circular moving-block bootstraps).

---

## 2. Workspace & Module Layout

All data, caches, checkpoints, and reports are isolated under `D:\Hydro_Workspace\` via `utils.paths.SubprojectPaths("ReMAP")`:
- `D:\HydroSynth\ReMAP\paths_config.py`: Resolves `HYDRO_WORKSPACE`, raw CMA/SEAS5/ERSST paths via `utils.paths` / `.env`.
- `D:\HydroSynth\ReMAP\data_builder.py`: Builds leak-free raw cache in `D:\Hydro_Workspace\cache\ReMAP\remap_raw_v1\` (`obs_mm` `(369, 120, 140)`, `valid=5172`, `371` SEAS5/NCEP inits, `335` JMA inits, `381` ERSST months).
- `D:\HydroSynth\ReMAP\features_multilead.py`: In-fold `PrecipitationTransforms`, 4-deg wide atmospheric CNN inputs (`8` raw + `8` causal multi-lead low-pass channels), `30`-dim wide EOF PCs (`5 vars x 6`), `17`-ch `120x140` local shift-aware China tensor (`WARM_LOC_IDS` / `COLD_LOC_IDS`), and `CANONICAL_OCEAN_10`.
- `D:\HydroSynth\ReMAP\models.py`: `ReMAPPhysFiLMNet` (~6.8k–7.0k params: smooth coarse MOS + 4-deg CNN + wide EOF + zero-init bounded Ocean-FiLM with `cond_drop=0.25` + `K=16` Spatial-EOF head), `ReMAPConcatNet`, `LeakFreeRecencyTransferEngine` (thread-parallel in-fold CV), `LeakFreeSeasonalStackingEngine`, `fit_locmos_regime`, and `fit_global_tele_regime`.
- `D:\HydroSynth\ReMAP\train_and_eval.py`: Multi-process (`--workers`, default `3`) 4-fold expanding OOS (`128m`, `2014-01..2024-09`; Fold 4 `21m` blind `2023-01..2024-09`) runner across `Lead 0–5` comparing `11` models.
- `D:\HydroSynth\ReMAP\ablation_and_mechanisms.py`: Concurrent multi-process/multi-thread diagnostic suite on Lead 1 and `Lead 0–5` saved predictions.
- `D:\HydroSynth\ReMAP\test_remap.py`: Unit tests for Jensen inversion, leak-free stacking causality, model parameter budgets/zero-init, and area-weighted ACC bounds.

---

## 3. Verified Quantitative Results (`128m` 4-Fold OOS, `2014-01..2024-09`)

Source: `D:\Hydro_Workspace\results\ReMAP\remap_v2_multilead_4fold\remap_v2_report.json`

### 3.1 Macro Summary (`Lead 0–5` and `Lead 1–5`)

| Model | L0–5 dACC | L1–5 dACC | L0–5 RMSE (mm) | L1–5 JJA dACC | L1–5 DJF dACC | Blind 21m L0–5 / L1–5 dACC |
|---|---:|---:|---:|---:|---:|---:|
| `Raw_SEAS5` | +0.0899 | +0.0363 | 62.06 | +0.0562 | +0.0290 | +0.1089 / +0.0506 |
| `BC_SEAS5` | +0.0820 | +0.0360 | 43.64 | +0.0527 | +0.0263 | +0.0979 / +0.0501 |
| `QM_SEAS5` | +0.0884 | +0.0375 | 53.36 | +0.0528 | +0.0322 | +0.1086 / +0.0525 |
| `ReMAP_MAS_Transfer` | +0.0989 | +0.0447 | 43.37 | +0.0710 | +0.0243 | +0.1183 / +0.0579 |
| `ReMAP_Stacking_Fixed` | +0.0907 | +0.0359 | 43.36 | +0.0517 | +0.0246 | +0.1170 / +0.0603 |
| `ReMAP_Legacy_Fixed` | +0.0943 | +0.0396 | 43.35 | +0.0589 | +0.0211 | +0.1199 / +0.0604 |
| `PhysFiLM_NoOcean` | +0.1006 | +0.0476 | 43.07 | +0.0696 | +0.0383 | +0.0656 / -0.0018 |
| `PhysFiLM_Concat` | +0.0996 | +0.0466 | 43.09 | +0.0719 | +0.0369 | +0.0623 / -0.0056 |
| `PhysFiLM_DualTarget` | +0.0987 | +0.0470 | 43.15 | +0.0723 | +0.0338 | +0.0595 / -0.0083 |
| `Analytical_PhysMOS` | +0.1015 | +0.0498 | 43.69 | +0.0690 | +0.0554 | +0.0468 / -0.0205 |
| `ReMAP_v2_Hybrid` | **+0.1063** | **+0.0537** | **43.10** | **+0.0841** | **+0.0415** | +0.0701 / +0.0022 |

### 3.2 Per-Lead `dACC_sq` (`128m` OOS, Wilcoxon $p$ vs `Raw_SEAS5`)

| Lead | `Raw_SEAS5` | `ReMAP_MAS_Transfer` | `ReMAP_Stacking_Fixed` | `PhysFiLM_DualTarget` | `Analytical_PhysMOS` | `ReMAP_v2_Hybrid` |
|---:|---:|---:|---:|---:|---:|---:|
| L0 | +0.3578 | **+0.3696** ($p=0.0000$) | +0.3646 ($p=0.0105$) | +0.3571 ($p=0.9223$) | +0.3602 ($p=0.4904$) | +0.3690 ($p=0.0062$) |
| L1 | +0.0515 | +0.0426 ($p=0.8659$) | +0.0586 ($p=0.1941$) | +0.0773 ($p=0.0187$) | **+0.0846** ($p=0.0076$) | +0.0831 ($p=0.0032$) |
| L2 | +0.0376 | +0.0397 ($p=0.7410$) | +0.0343 ($p=0.9659$) | +0.0609 ($p=0.0629$) | +0.0591 ($p=0.0619$) | **+0.0627** ($p=0.0211$) |
| L3 | +0.0298 | +0.0368 ($p=0.1730$) | +0.0288 ($p=0.0296$) | +0.0385 ($p=0.3451$) | +0.0348 ($p=0.4012$) | **+0.0416** ($p=0.1663$) |
| L4 | +0.0281 | **+0.0585** ($p=0.0025$) | +0.0255 ($p=0.7392$) | +0.0324 ($p=0.7464$) | +0.0413 ($p=0.4396$) | +0.0463 ($p=0.1642$) |
| L5 | +0.0347 | **+0.0461** ($p=0.3043$) | +0.0322 ($p=0.8903$) | +0.0259 ($p=0.8324$) | +0.0293 ($p=0.8231$) | +0.0348 ($p=0.8566$) |

---

## 4. Verified Ablations, Causal Controls & Limitations (`remap_v2_ablations.json`)

1. **Disjoint-Seed Reproducibility (Lead 1 `PhysFiLM_DualTarget`, 5 replicates $\times$ 5 seeds)**:
   - Replicates `42..46` (`+0.0773`, $p=0.0187$), `101..105` (`+0.0757`, $p=0.0323$), `201..205` (`+0.0768`, $p=0.0154$), `301..305` (`+0.0760`, $p=0.0355$), `401..405` (`+0.0759`, $p=0.0287$).
   - **Mean `128m dACC = +0.0763 +/- 0.0006`**; `21m` blind mean `= +0.0014 +/- 0.0014`.
2. **Symmetric Zero-Condition & `ShuffledOceanTrain` Controls (Lead 1 `PhysFiLM_sqstd`)**:
   - `Normal`: `dACC = +0.0800` ($p=0.0115$ vs `Raw_SEAS5`), `RMSE = 43.55 mm`, `21m = +0.0111`.
   - `ZeroAtm`: `dACC = +0.0154`, `dTCC = +0.0249`, `21m = -0.0250`.
   - `ZeroLocal`: `dACC = +0.0435` ($p=0.684$ vs `Raw_SEAS5`); LOVO confirms `Local_tp_multiscale` (`delta_dACC = -0.0314`) is the dominant skill driver.
   - `ZeroWide`: `dACC = +0.0754`, `21m = +0.0037`.
   - `ZeroOcean`: `dACC = +0.0816`, `21m = +0.0143` (`Normal - ZeroOcean = -0.0017`, Wilcoxon $p=0.533$).
   - `ShuffledOceanTrain`: `dACC = +0.0810`, `21m = +0.0141` (`Normal - Shuffled = -0.0010`, Wilcoxon $p=0.658$).
   - **Transparent Interpretation**: Although FiLM $\gamma/\beta$ norms correlate significantly with `iobw_fcstL` (Warm $r_\beta=+0.514$, perm $p=0.001$), `kuroshio_obs` (Warm $r_\beta=+0.383$, $p=0.003$), `dmi_d5m` (Cold $r_\gamma=+0.635$, $p=0.001$), and `nino34_fcstL` (Cold $r_\beta=+0.656$, $p=0.001$), the **net marginal 128m ACC gain from ocean conditioning on Lead 1 China precipitation is statistically indistinguishable from zero** ($p=0.53\text{–}0.66$), aiding JJA marginally while adding slight variance in DJF and the 2023–2024 blind test.
3. **Important Empirical Caveats**:
   - **Leakage Impact Confirmed**: Removing `U_Net_3D`'s OOF leakage causes `ReMAP_Stacking_Fixed` L1–5 `dACC` to fall to `+0.0359` (indistinguishable from `Raw_SEAS5` `+0.0363`).
   - **Blind Fold 4 (`2023-01..2024-09`)**: Neural and `PhysMOS` post-processors drop near zero or negative (`-0.0205` to `+0.0022` L1–5 macro), while `ReMAP_MAS_Transfer` (`+0.0579`) and `ReMAP_Stacking_Fixed` (`+0.0603`) stay positive.
   - **Long-Lead Crossover (L4–L5)**: Multi-model transfer (`ReMAP_MAS_Transfer`) outperforms single-model `SEAS5.1` neural post-processing at Leads 4–5 (`+0.0585` vs `+0.0324` at L4).
   - **Variance Compression vs. Uncalibrated Thresholds**: MSE regression dampens anomaly SD (`amp_ratio_sq` `0.11` at L1 vs `0.76` for `Raw_SEAS5`), reducing uncalibrated threshold `ETS`/`cma_ps`/`FSS5`, whereas amplitude-invariant (`csi_eq_amp`, `hss3_cal`, `dACC_sq`, `dTCC_sq`) and squared-error (`RMSE_mm`, `MSESS`) metrics improve significantly on Leads 0–2.
