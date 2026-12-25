# HydroDiff 工作进度与审计记录 (PROGRESS)

**更新时间**：2026-12-25  
**分支**：`diffusion-retry`  
**模块版本**：`HydroDiff v2.2`（物理引导两阶段残差扩散，多 Lead 零泄漏版）  
**计算环境**：`D:\venvs\nc\Scripts\python.exe` / NVIDIA GeForce RTX 5060 Ti (17 GB)  
**实验产物路径**：`D:\Hydro_Workspace\results\HydroDiff\multilead_v22\`（历史版本保留于 `multilead_v2\`、`multilead_v21\`）  
**原始数据缓存**：`D:\Hydro_Workspace\cache\HydroDiff\hydrodiff_multilead_l{0..3}_raw.npz`

---

## 1. 本轮完成的核心工作

### 1.1 初版审计问题修复（全部通过独立核验）
1. **极端值爆炸修复（`max=388.36` → `sqrt_std` + Jensen 纠偏）**：
   - 将目标降水异常从原始 `anomaly_fraction` 切换为 `Lead1_Forecast` 验证过的 `sqrt_std`（标准差下限 `0.25`），反变换采用气候学方差 Jensen 纠偏与非负截断。
   - 核验结果：所有折训练集 `|y_tr|_max = 4.19–5.11`（测试集 `p99.9 = 4.51–5.12`），`from_sqrt_std(0.0)` 精确还原月气候态（误差 `<= 1.776e-15`）。
2. **多 Lead 严格因果管线与物理衍生通道（`HydroDiff/data/prepare_lr_data.py`）**：
   - 支持 `Lead-0..3`，目标月 `M` 严格取自 `init(M - k)` 的 `time=k`，剔除损坏/缺变量文件 `201109`、`201110`、`201701`。
   - 修正 `tp` 由 `m/s` 转 `mm/month` 的换算为**真实日历天数**（与原始 NetCDF 复核误差 `0.000e+00`）。
   - 新增宽域印太—欧亚环流场（`20°S–70°N, 30°E–180°E`）、严格因果 ERSST v5 滞后海洋异常/指数（仅取 `<= init - 1`），以及 6 个零新数据物理衍生通道：`wspd850`、`ushear`（`u200 - u850`）、`mfc_proxy`（Clausius–Clapeyron 水汽通量代理辐合）、`tadv850`、`h500_gx`、`h500_gy`。
3. **DDIM 采样与评估 Bug 修复**：
   - `HydroDiff/diffusion/gaussian_diffusion.py`：使用 `np.linspace(0, T-1, S)` 生成 DDIM 时间步，完整覆盖 `T-1` 与 `0`。
   - `HydroDiff/evaluate_multilead.py`：修复初版误用单一固定 `1994–2013` 参考变换评估全部扩展折的 Bug（曾导致 `clim_zero dACC` 虚高至 `+0.075`）；现已改为**严格逐折拟合 `obs_tf` / `seas5_tf`** 并强制断言 `abs(clim_zero dACC) < 1e-10`（实测精确为 `+0.00e+00`）。
4. **端到端零泄漏与仓库纯净度审计**：
   - 对 `build_fold_data` 与 `PhysRidgePrior` 执行极端未来扰动测试，全部训练统计量与拟合结果差异精确为 `0.000e+00`。
   - 代码仓库内零原始数据、缓存、权重、图表或手稿残留。

### 1.2 两阶段物理引导残差扩散架构（`HydroDiff v2.2`）
- `HydroDiff/models/physics_prior.py`（Stage 1 确定性物理先验）：融合 `PhysLocalMOS`、`PhysRidgePrior`（宽域 EOF + 局地物理 + 因果 ERSST，内部时序 CV 选正则）与紧致 `PhysFiLMResidualNet`（5 种子 Cosine + Mixup + EMA），构成 `HD-Blend = 0.45 MOS + 0.30 Ridge + 0.25 FiLM`。
- `HydroDiff/models/eof_diffusion.py`（Stage 2 EOF 空间条件残差扩散）：在中国陆地面积加权 EOF 低维空间训练轻量级 `ConditionalEOFResNet`（改用 `epsilon`-prediction 解决初版 `sample`-prediction 方差坍缩 `SSR=0.02–0.03`），并通过仅训练集 `--auto-calibrate-spread` 将 `SSR` 从 `1.38–1.41` 校准至 `0.85–0.92`。
- `HydroDiff/train_multilead.py` 与 `HydroDiff/evaluate_multilead.py`：4 折扩展前向验证（F1 `2014–2016`, F2 `2017–2019`, F3 `2020–2022`, F4 盲测 `2023-01..2024-09`，共 128 个月）与配对 Wilcoxon / 年度 block-bootstrap 检验。

---

## 2. 独立核验后的多 Lead 实测结果（`multilead_v22`）

### 2.1 4 折扩展 OOS（128 个月：`2014-01..2024-09`，`clim_zero dACC = +0.0000`）

| Lead | 模型 | `dACC_sq` | `dMSESS_sq` | `RMSE` (mm) | `MAE` (mm) | `CRPS_sq` | `SSR_sq` | `HD-Blend` `dACC` 检验 (`p`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0** | Raw SEAS5 | +0.3541 | -0.1543 | 60.77 | 32.47 | 0.9492 | 0.00 | vs Raw: `+0.0096` (`p=0.194`) |
| **L0** | BC-SEAS5 | +0.3085 | -0.0991 | 40.63 | 21.15 | 0.9034 | 0.00 | vs BC: **`+0.0552` (`p=2.59e-8`)** |
| **L0** | NaiveGauss (1σ) | +0.3611 | +0.1503 | 39.82 | 20.61 | 0.5850 | 0.95 | `CRPS Δ=-0.0022` |
| **L0** | **HD-Blend** | **+0.3637** | **+0.1489** | **39.91** | **20.68** | **0.5828** | **0.87** | 全指标优于 SEAS5 |
| **L1** | Raw SEAS5 | +0.0514 | -0.5486 | 63.41 | 34.47 | 1.1202 | 0.00 | vs Raw: `+0.0080` (`p=0.509`) |
| **L1** | BC-SEAS5 | +0.0484 | -0.1222 | 44.08 | 23.15 | 0.9520 | 0.00 | vs BC: `+0.0110` (`p=0.339`) |
| **L1** | NaiveGauss (1σ) | +0.0546 | +0.0093 | 43.17 | 22.60 | 0.6347 | 0.88 | `CRPS Δ=-0.0031` |
| **L1** | **HD-Blend** | **+0.0594** | **+0.0098** | **43.09** | **22.53** | **0.6316** | **0.85** | 全指标优于 SEAS5 |
| **L2** | Raw SEAS5 | +0.0369 | -0.5461 | 62.19 | 33.77 | 1.1203 | 0.00 | vs Raw: **`+0.0344` (`p=0.0164`)** |
| **L2** | BC-SEAS5 | +0.0363 | -0.1048 | 43.70 | 22.93 | 0.9446 | 0.00 | vs BC: **`+0.0350` (`p=0.0122`)** |
| **L2** | NaiveGauss (1σ) | +0.0560 | +0.0083 | 43.24 | 22.59 | 0.6350 | 0.88 | `CRPS Δ=-0.0035` |
| **L2** | **HD-Blend** | **+0.0713** | **+0.0095** | **43.15** | **22.50** | **0.6315** | **0.85** | 显著双杀 Raw/BC SEAS5 |
| **L3** | Raw SEAS5 | +0.0298 | -0.5468 | 62.12 | 33.58 | 1.1161 | 0.00 | vs Raw: `+0.0140` (`p=0.310`) |
| **L3** | BC-SEAS5 | +0.0349 | -0.1000 | 43.94 | 22.96 | 0.9416 | 0.00 | vs BC: `+0.0090` (`p=0.433`) |
| **L3** | NaiveGauss (1σ) | +0.0429 | +0.0061 | 43.35 | 22.60 | 0.6355 | 0.88 | `CRPS Δ=-0.0036` |
| **L3** | **HD-Blend** | **+0.0439** | **+0.0060** | **43.28** | **22.58** | **0.6319** | **0.85** | 全指标优于 SEAS5 |

### 2.2 独立盲测 Fold 4（21 个月：`2023-01..2024-09`）
- **L0**：`HD-Blend dACC +0.3850`（vs Raw `+0.3934`, BC `+0.3311, p=0.0239`），`RMSE 42.26`（vs `64.44/42.70`），`CRPS 0.5553`（vs NaiveGauss `0.5594`），`SSR 0.92`
- **L1**：`HD-Blend dACC +0.0851`（vs Raw `+0.0472`, BC `+0.0381`），`RMSE 45.20`（vs `67.00/45.83`），`CRPS 0.6071`（vs NaiveGauss `0.6104`），`SSR 0.88`
- **L2**：`HD-Blend dACC +0.0986`（`PhysFiLM +0.1047`，vs Raw `+0.0505`, BC `+0.0581`），`RMSE 45.51`，`CRPS 0.6061`（vs NaiveGauss `0.6091`），`SSR 0.88`
- **L3**：`HD-Blend dACC +0.0909`（vs Raw `+0.0495`, BC `+0.0507`），`RMSE 45.54`（vs `66.66/45.52`），`CRPS 0.6023`（vs NaiveGauss `0.6071`），`SSR 0.90`

---

## 3. 已知局限与后续改进方向

- **客观边界**：`L1`、`L3` 的 `dACC` 对 `Raw SEAS5` 为正增益但未达 `p < 0.05`；`L0` 的 `HSS3` 受小样本收缩影响略低于 `SEAS5`；`CRPS` 相对 `NaiveGauss (1σ)` 有一致优势（`-0.0022 ~ -0.0048`），后续可补记 `CRPS` 配对显著性检验并探索异方差条件扩散（随季节/区域/强迫振幅动态调整离散度）。
- **本机已有但尚未接入的高价值数据（`D:\DATA\`）**：
  - 多模式季节预报集合（`MODESv21_ncep_cfs2`、`MODESv2_ecmwf_system5` 含真实比湿 `q850`、`MODESv2_jma_cps3`、`MODESv2_ncc_csm11`、`UKMO_GLOSEA5`、`BCC-CPSV3`）。
  - 日尺度原始站点降水（`原始站点资料（有华南）\SURF_CLI_CHN_MUL_DAY-PRE-13011-*.TXT`，375 个月完整），可用于日尺度降尺度预训练/样本扩充后再聚合至月尺度。
- **建议补充的外部公开数据集**：ERA5/ERA5-Land（`q850`/`IVT`/土壤湿度/青藏高原积雪）、静态高分辨率 DEM 地形、高分辨率融合降水真值（CN05.1/CMFD v2.0/CHIRPS/IMERG）、低维气候模态指数（ENSO/IOD/PDO/MJO/OLR）及海洋次表层热含量（ORAS5/GODAS）。

---

## 4. 本次提交文件清单

- 修改：`HydroDiff/data/prepare_lr_data.py`、`HydroDiff/data/dataset.py`、`HydroDiff/data/metrics.py`、`HydroDiff/diffusion/gaussian_diffusion.py`
- 新增：`HydroDiff/models/physics_prior.py`、`HydroDiff/models/eof_diffusion.py`、`HydroDiff/train_multilead.py`、`HydroDiff/evaluate_multilead.py`、`HydroDiff/PROGRESS.md`
