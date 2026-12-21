# HydroDiff 条件扩散降尺度模型：第二步无泄漏时空管道与审计报告

**项目名称**：HydroDiff (Hydrological & Meteorological Conditional Diffusion Downscaling Model)  
**模块版本**：v0.3.0 (Step 2 Leak-Free Spatiotemporal Partitioning, Perturbation Audit & Residual Pipeline)  
**实验管理空间**：`E:\Hydro_Workspace\results\HydroDiff\pipeline_verification\`  
**代码工作目录**：`d:\HydroSynth\HydroDiff\`  

---

## 摘要 (Abstract)

针对前期审计发现的致命性预处理泄漏问题（旧版共享缓存 `lr_data_reconstructed2.npy` 在全 366 个月上计算月度气候态、Z-score 与全局 Min-Max 极值，导致验证集与测试集统计信息反向穿越至训练集），第二步（Step 2）对全数据流进行了彻底重构，建立了端到端**真正零泄漏（Zero-Leakage）**的全流域时空管道：

1. **原始无状态缓存重构（[`prepare_lr_data.py`](file:///d:/HydroSynth/HydroDiff/data/prepare_lr_data.py)）**：直接从原始 `MODESv21_ecmwf_seas51` NetCDF 提取 **Lead-0（`time=0`，当月同步集合平均，明确界定为空间降尺度而非跨月 Lead-1 预报）** 10 通道场，按逐样本独立方式双线性插值至与高分辨率站点观测完全一致的 $(120, 140)$ 经纬度网格（`60.0°N–0.5°N`, `70.0°E–139.5°E`），输出未归一化的纯净缓存 `E:\Hydro_Workspace\cache\HydroDiff\lr_ecmwf_lead0_raw.npz`，严禁任何跨时间步聚合统计。
2. **严格因果切分与单向统计（[`dataset.py`](file:///d:/HydroSynth/HydroDiff/data/dataset.py)）**：对 366 个对齐月份（1994-01 至 2024-09，剔除缺失月 `2011-09`、`2011-10`、`2017-01`）按 80%:10%:10% 严格时序切分为：
   - **训练集（292 月）**：`1994-01` 至 `2018-07`（索引 `0..291`）
   - **验证集（36 月）**：`2018-08` 至 `2021-07`（索引 `292..327`）
   - **独立测试集（38 月）**：`2021-08` 至 `2024-09`（索引 `328..365`）
   所有 10 通道 LR 月气候态（Ch 0 降水距平百分率底噪阈值 `0.1 mm/month`，与观测重构管线对齐）、逐通道 Z-score 均值/标准差、残差学习 2 参数 OLS 线性先验（$\text{slope}=0.9857, \text{intercept}=0.0401$）以及目标残差场标准化参数（$\mu = -0.0000, \sigma = 1.0286$；原始观测训练集 $\mu_{\text{hr}} = 0.0401, \sigma_{\text{hr}} = 1.0828$）**全部且仅在训练集内部提取**。
3. **主动未来扰动不变性审计（[`verify_step2.py`](file:///d:/HydroSynth/HydroDiff/verify_step2.py)）**：对验证集与测试集注入极端放大/平移扰动（`10x + 9999`）后重新运行预处理，验证训练集所有气候态、Z-score、OLS 先验与目标标准化参数误差精确等于 `0.0`，从工程与数学上证实彻底根除了未来数据穿越。

---

## 1. 历史数据泄漏溯源与修复对比 (Leakage Root-Cause & Remediation)

在先前的 `v0.2.0` 管道中，`HydroDiff` 直接读取了旧子项目生成的 `lr_data_reconstructed2.npy`，虽在 `dataset.py` 中对目标观测 `hr_data` 执行了训练集单向标准化，却遗漏了条件输入 `lr_data` 早已发生的全局泄漏：

| 审计维度 | 旧版实现 (`v0.2.0`, 已废弃) | 修复后实现 (`v0.3.0`, 当前代码) | 学术合规性 |
| :--- | :--- | :--- | :--- |
| **LR 数据来源** | `lr_data_reconstructed2.npy` | `prepare_lr_data.py` 从原始 NetCDF 生成 `lr_ecmwf_lead0_raw.npz` | **无跨集预统计** |
| **LR Ch 0 月气候态** | 全 366 个月（含 Val/Test）均值 | **仅训练集 `0..291`（1994–2018）** 逐月均值，底噪阈值 `0.1` | **无未来气候态泄漏** |
| **LR 通道缩放方式** | 全 366 个月 Z-score + 全局 Min-Max `[-1, 1]`（实测极值来自 Val/Test） | **仅训练集 `0..291`** 计算逐通道 Z-score 均值与标准差 | **无未来极值/方差泄漏** |
| **空间网格对齐** | `F.interpolate(..., scale_factor=2.0)` 存在半格（0.25°）坐标偏移 | `xarray.interp(..., method="linear")` 精确对齐 `hr_npz` 经纬度坐标 | **坐标严格对齐** |
| **提前期定义** | 未显式注明 Lead-0，且报告误写测试集起止月份 | 显式记录 `lead_time=0` 与精确日期 `2021-08` 至 `2024-09` | **口径完全透明** |

---

## 2. 核心架构与数学形式化 (System Architecture & Formulation)

```text
                       [ HydroDiff 无泄漏全域时空数据管道架构 ]

原始对齐气象场 (N=366, H=120, W=140, 1994-01 ~ 2024-09)
  ├── 观测降水距平: hr_observations_ref1994_2010.npz (参考期 1994–2010 ⊆ 训练集)
  └── 10通道原始场: lr_ecmwf_lead0_raw.npz (Lead-0, 逐样本独立插值，零跨期计算)
                    │
                    ▼
      [ 1. 严格时序因果切分与训练集单向拟合 ]
  ├── 训练集 [0 : 292]  (1994-01 ~ 2018-07) ──► 拟合 LR 月气候态、LR Z-score、OLS 先验、残差 (μ, σ)
  ├── 验证集 [292 : 328] (2018-08 ~ 2021-07) ◄── 仅应用训练集固定参数 (只读前向变换)
  └── 测试集 [328 : 366] (2021-08 ~ 2024-09) ◄── 仅应用训练集固定参数 (只读前向变换)
                    │
                    ▼
      [ 2. 全流域网格对称填充 (FullDomainSpatialTransform) ]
        原始尺寸 (120, 140) ──► 填充至 (128, 144) (Top/Bottom +4, Left/Right +2)
        * 外围填充区域掩码 M 严格置 0，损失函数与评估指标完全隔离填充区
                    │
                    ▼
      [ 3. 批处理与逆向物理还原 (Unpadding & De-normalization) ]
        输出采样 (128, 144) ──► 裁剪回 (120, 140) ──► r_phys = r_norm * σ + μ ──► x_phys = prior + r_phys
```

### 2.1 严格单向预处理与残差分解数学形式化
设时间切分集合为 $\mathcal{T}_{\text{train}} = \{0,\dots,291\}$、$\mathcal{T}_{\text{val}} = \{292,\dots,327\}$、$\mathcal{T}_{\text{test}} = \{328,\dots,365\}$：

1. **训练集 LR 气候态与 Z-score**：对任意月份 $m \in \{1,\dots,12\}$ 与通道 $c \in \{0,\dots,9\}$，仅在 $t \in \mathcal{T}_{\text{train}}$ 且 $\text{month}(t) = m$ 上计算气候态均值 $\bar{y}_{m,c}^{\text{train}}$：
   $$a_{t, 0} = \frac{y_{t, 0} - \bar{y}_{m(t), 0}^{\text{train}}}{\max(\bar{y}_{m(t), 0}^{\text{train}}, 0.1)}, \qquad a_{t, c} = y_{t, c} - \bar{y}_{m(t), c}^{\text{train}} \ (c \ge 1)$$
   再仅用 $t \in \mathcal{T}_{\text{train}}$ 计算逐通道空间-时间均值 $\mu_c^{\text{LR}}$ 与标准差 $\sigma_c^{\text{LR}}$，映射为条件输入 $\tilde{y}_{t,c} = (a_{t,c} - \mu_c^{\text{LR}}) / \sigma_c^{\text{LR}}$。
2. **训练集 2 参数粗先验（Coarse OLS Prior）**：在残差模式下，仅在训练集有效格点 $M_{t,i,j}=1$ 上拟合线性标定关系：
   $$\hat{x}_{t}^{\text{prior}} = \alpha \cdot a_{t,0} + \beta \qquad (\alpha = 0.9857,\ \beta = 0.0401)$$
3. **目标残差标准化**：构造物理残差 $r_t = x_t^{\text{HR}} - \hat{x}_t^{\text{prior}}$，仅在训练集有效像素上提取 $\mu_r = -0.0000$、$\sigma_r = 1.0286$：
   $$r_{t,\text{norm}}^{(i,j)} = \begin{cases} \dfrac{r_t^{(i,j)} - \mu_r}{\sigma_r}, & M_t^{(i,j)} = 1 \\ 0.0, & M_t^{(i,j)} = 0 \end{cases}$$
4. **无损反演还原**：模型生成 $\hat{r}_{t,\text{norm}}$ 并经 $\mathcal{P}^{-1}$ 裁剪至 $(120, 140)$ 后，还原公式为：
   $$\hat{x}_{t,\text{phys}} = \mathcal{P}^{-1}(\hat{r}_{t,\text{norm}}) \cdot \sigma_r + \mu_r + \hat{x}_t^{\text{prior}}$$

---

## 3. 第二步审计实验与实测验证记录

### 3.1 审计执行命令
```powershell
& "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\data\prepare_lr_data.py"
& "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\verify_step2.py"
```

### 3.2 六项核心管道审计实测输出
依据 `E:\Hydro_Workspace\results\HydroDiff\pipeline_verification\logs\step2_pipeline_verification.json`，全部六项审计均已通过：

```text
============================================================
 HydroDiff Step 2: Leak-Free Spatiotemporal Pipeline Audit 
 Device: cuda:0
============================================================

[1/6] Creating temporal splits with full-domain padding (120, 140) -> (128, 144)...
Total samples: 366
  Train samples: 292 (indices 0..291, 1994-01..2018-07)
  Val samples:   36 (indices 292..327, 2018-08..2021-07)
  Test samples:  38 (indices 328..365, 2021-08..2024-09)
Residual Target Normalizer (Train-Only): Mean=-0.0000, Std=1.0286
Coarse OLS Prior (Train-Only): slope=0.9857, intercept=0.0401

[2/6] Running active future-perturbation invariance audit...
Leakage perturbation audit PASSED: 0.0 difference under extreme Val/Test perturbation.

[3/6] Auditing spatial padding, mask isolation, and denormalize round-trip...
Spatial & round-trip audit PASSED: padded borders=0, test HR round-trip max error=2.38e-07.

[4/6] Testing PyTorch DataLoaders (batch_size=8)...
  b_x0: torch.Size([8, 1, 128, 144]), b_cond: torch.Size([8, 10, 128, 144]), b_mask: torch.Size([8, 1, 128, 144]), b_prior: torch.Size([8, 1, 128, 144])

[5/6] Testing UNet & Diffusion forward loss on full padded grid...
Forward pass successful! Computed masked Loss: 0.713097

[6/6] Testing DDIM reverse sampling & residual reconstruction on Full Grid...
Evaluation metrics computed successfully on (120, 140) original grid:
  acc             : 0.4278
  rmse            : 0.6091
  mae             : 0.5178
  gt_mean         : -0.2952
  gt_std          : 0.5723
  pred_mean       : 0.0239
  pred_std        : 0.2051
  bias            : 0.3191
  amplitude_ratio : 0.3585
```
*注：第 6 步输出的是未训练随机权重 `ConditionalUNet`（末层零初始化，仅输出 OLS 先验加少量采样噪声）在单个训练样本上的端到端形状与还原连通性冒烟测试指标，不代表最终泛化能力。*

### 3.3 审计关键核验汇总表

| 审计测试项目 | 理论与合规要求 | 实测数据与状态 | 评估结论 |
| :--- | :--- | :--- | :--- |
| **时序因果不交叉性** | $\max(\mathcal{T}_{\text{train}}) < \min(\mathcal{T}_{\text{val}}) < \min(\mathcal{T}_{\text{test}})$ | 训练 `1994-01..2018-07`；验证 `2018-08..2021-07`；测试 `2021-08..2024-09` | **通过** |
| **未来扰动不变性** | 扰动 Val/Test 原始数据对所有训练集统计量影响 $= 0$ | 极端扰动 `10x+9999` 下，LR 气候态/Z-score 与 OLS 参数差异 $= 0.0$ | **通过（零泄漏实证）** |
| **LR 训练集 Z-score 验证** | 训练集 10 通道标准化后均值 $\approx 0$、标准差 $\approx 1$ | 全部 10 通道均通过 `abs(mean) < 1e-4`、`abs(std - 1) < 1e-3` 断言 | **通过** |
| **空间填充边界隔离** | 人工填充区掩码恒为 0 | 上下各 4 行、左右各 2 列掩码和严格等于 0 | **通过** |
| **物理量纲还原可逆性** | $\max |\text{denormalize}(x_{\text{norm}}, \text{prior}) - x_{\text{HR}}| < 10^{-5}$ | 测试集样本实测最大误差 `2.38e-07` | **通过** |

---

## 4. 专业技术词汇详释清单 (Step 2 Technical Glossary)

| 序号 | 技术术语 (中/英) | 学术定义与工程含义 |
|---|---|---|
| 1 | **主动未来扰动不变性审计<br>(Future-Perturbation Invariance Audit)** | 通过在验证集与测试集样本中人为注入极端异常值，检验预处理管道输出的所有训练期统计参数（气候态、均值、方差、回归先验）是否保持严格不变（数值差为 0），从而从程序逻辑层面证明不存在隐蔽的数据穿越。 |
| 2 | **Lead-0 同步降尺度口径<br>(Lead-0 Spatial Downscaling)** | 指模型输入采用目标月当月起报的粗分辨率模式集合平均场（如 2021 年 8 月降尺度使用 2021-08-01 起报场的 `time=0`），用于评估空间分辨率重建能力，而非跨月超前（Lead-1）气候预测。 |
| 3 | **气候态底噪阈值截断<br>(Climatology Floor Clamping)** | 计算降水距平百分率 $(P - \bar{P}) / \max(\bar{P}, \tau)$ 时设置的最小分母阈值（本系统取 $\tau = 0.1\text{ mm/month}$，与地面站点重构管线一致），避免干旱沙漠地区或少雨季 $\bar{P} \to 0$ 时引发除法奇异放大。 |
| 4 | **残差学习先验分解<br>(Residual Prior Decomposition)** | 将高分辨率目标场分解为训练集拟合的确定性低频先验 $\hat{x}^{\text{prior}}$ 与高频空间残差 $r = x - \hat{x}^{\text{prior}}$，由扩散模型专门刻画残差的后验分布。 |
| 5 | **全域对称空间填充<br>(Symmetric Spatial Padding)** | 将 $(120, 140)$ 流域网格扩展至可被多级下采样因子（$2^4=16$）整除的 $(128, 144)$ 网格，并在推理完成后通过切片无损还原至原始地理坐标。 |
