# HydroDiff 条件扩散降尺度模型：第三步无泄漏训练、基线对照与集合审计技术报告

**项目名称**：HydroDiff (Hydrological & Meteorological Conditional Diffusion Downscaling Model)  
**模块版本**：v0.4.0 (Step 3 Leak-Free Residual Training, Honest Baseline Benchmarking & Ensemble Evaluation)  
**实验管理空间**：`E:\Hydro_Workspace\results\HydroDiff\full_run\`  
**代码工作目录**：`d:\HydroSynth\HydroDiff\`  
**执行设备**：NVIDIA Tesla V100-SXM2-32GB (`cuda:0`)

---

## 摘要 (Abstract)

本报告记录了 `HydroDiff` 在**彻底修复数据泄漏、对齐真实时间戳、引入残差先验分解与完善强基线对比**后的完整 Step 3 训练、验证监控与独立测试集多成员集合评估审计结果。

### 本版核心修正声明（针对旧版 `v0.3.0` 审计发现的致命错误）
1. **根除输入条件全序列泄漏**：旧版 `v0.3.0` 读取的 `lr_data_reconstructed2.npy` 在全 366 个月（含验证/测试期）上计算了降水气候态、Z-score 及全部 10 通道的 Min-Max 极值，违背了“防数据穿越”原则。本版已切换至由 [`prepare_lr_data.py`](file:///d:/HydroSynth/HydroDiff/data/prepare_lr_data.py) 与 [`dataset.py`](file:///d:/HydroSynth/HydroDiff/data/dataset.py) 构建的无泄漏管线：所有 10 通道的月度气候态、Z-score 统计量及 2 参数 OLS 粗先验**严格且仅在训练集（1994-01 至 2018-07，292 个月）上拟合**。
2. **修正 Lead-0 任务界定与真实日期区间**：显式标明输入条件取自 ECMWF SEAS5 `time=0`（**Lead-0 同步降尺度**，而非 Lead-1 跨月预报）；核实剔除 `2011-09`、`2011-10`、`2017-01` 三个异常月后，38 个独立测试样本的真实时段为 **2021-08 至 2024-09**（旧报告误写为 2021-05 至 2024-06）。
3. **补全强基线对等比较与诚实负增益披露**：旧报告仅对比存在 bug 的历史代码 `diffusion1`（`ACC = -0.56`），未列出输入粗分辨率场自身表现。本版在同一无泄漏切分、同一地面观测与掩码上增设 **零异常基线（Zero Anomaly）**、**原始粗网格降水通道（Raw LR Ch0）** 与 **训练集线性校准先验（Train OLS Prior）** 三项同步对照基线。
4. **修复评估脚本缺陷**：将测试集采样随机种子生成器移至 batch 循环外以消除不同批次间的噪声复用，并将单成员 RMSE/MAE、正相关占比、高技能/中位数典型案例编号与分数全部纳入代码计算与 `test_ensemble_metrics.json` 落盘，彻底消除报告与代码脱节现象。

### 实测关键结论（如实披露）
- 在严格无泄漏条件下，残差扩散模式（`residual_mode=True`）在验证集上早停选出 **Epoch 4**（`Val ACC = 0.2069`, `Val RMSE = 1.5216`），在独立测试集（2021-08 至 2024-09，38 个月）上取得 10 成员集合平均 **`ACC = 0.2628`**（正相关月占比 **`97.4%`**，`RMSE = 1.2375`，`MAE = 0.7089`），相对单成员平均 **`ACC = 0.2331`** 实现了 **`+0.0297 ACC`** 的集合增益。
- **客观基线对比结论（核心局限性）**：在同一无泄漏测试集上，直接取用双线性对齐后的粗分辨率模式降水输入 **Raw LR Ch0** 即已达到 **`ACC = 0.3600`**（正相关 **`100.0%`**）、**`RMSE = 1.1700`**，训练集 OLS 标定先验达到 **`ACC = 0.3600`**、**`RMSE = 1.1674`**。即在仅 **292 个月度全域样本** 条件下，当前 314 万参数的 2D 条件扩散 UNet 存在严重的小样本过拟合与残差噪声注入问题，**集合平均技能仍低于其自身输入的粗网格模式降水场（`-0.0972 ACC`, `+0.0675 RMSE`）**，尚不具备超越动力学粗场基线的业务降尺度净增益。

---

## 1. 任务设定与完整模型架构 (Task Formulation & Architecture)

### 1.1 数据输入与时空切分规范
- **观测真值（Target HR）**：`hr_observations_ref1994_2010.npz` 中的地面站点网格化月降水距平百分率（网格 $120 \times 140$，空间分辨率 $0.5^\circ$，有效陆地测站网格约 5,243 个；气候态参考期为 `1994–2010`，完全位于训练集内）。
- **低分辨率驱动条件（Condition LR）**：`lr_ecmwf_lead0_raw.npz`，提取自 `MODESv21_ecmwf_seas51` 的 Lead-0（`time=0`）10 通道集合平均要素：`['tp', 'h200', 'h500', 'slp', 't2m', 't850', 'u200', 'u850', 'v200', 'v850']`，逐样本双线性插值至 $(120, 140)$ 观测网格，其中 `tp` 换算为 `mm/month`。
- **严格因果切分**：
  - **训练集（292 月）**：`1994-01` 至 `2018-07`（索引 `0..291`）
  - **验证集（36 月）**：`2018-08` 至 `2021-07`（索引 `292..327`）
  - **测试集（38 月）**：`2021-08` 至 `2024-09`（索引 `328..365`）

### 1.2 残差条件扩散数学框架 (Residual Conditional Diffusion)
针对直接预测全降水场 $x_0$（`--no_residual`，验证集最佳 `ACC = 0.1799`、测试集 `ACC = 0.2488`）容易丢失大尺度背景场的问题，默认管线采用残差分解：
1. **训练集线性先验**：仅在训练集有效像素上拟合 $\hat{x}_t^{\text{prior}} = 0.9857 \cdot a_{t,0} + 0.0401$（其中 $a_{t,0}$ 为基于训练集气候态计算的无泄漏 LR 降水距平百分率）。
2. **残差目标场**：构造残差 $r_t = x_t^{\text{HR}} - \hat{x}_t^{\text{prior}}$，仅在训练集有效格点上标准化（$\mu_r = -0.0000, \sigma_r = 1.0286$），经 `FullDomainSpatialTransform` 对称填充为 $(128, 144)$。
3. **前向扩散与掩码损失**：设条件输入为经训练集气候态与逐通道 Z-score 标准化后的 10 通道场 $\tilde{y}_t$。`ConditionalUNet`（基础通道 32，倍率 `(1, 2, 4)`，每层 2 个 AdaGN ResBlock，Dropout `0.1`，可训练参数 **3,141,121**）以通道拼接 $[r_{\tau}, \tilde{y}_t] \in \mathbb{R}^{B \times 11 \times 128 \times 144}$ 为输入，采用样本直接预测（`prediction_type="sample"`）与余弦调度（$T=100$），在有效陆地掩码 $M$ 内最小化加权 MSE：
   $$\mathcal{L}(\theta) = \mathbb{E}_{\tau, r_0, \epsilon} \left[ \frac{\sum M \odot \left( f_\theta([r_\tau, \tilde{y}], \tau) - r_0 \right)^2}{\sum M + 10^{-8}} \right]$$
4. **DDIM 逆向重构与物理还原**：验证期使用 20 步确定性 DDIM（$\eta=0.0$，固定种子 `1234`），测试期使用 25 步随机 DDIM（$\eta=0.5$，$K=10$ 成员，每成员独立随机生成器 `42 + k * 1000` 贯穿全部测试批次）。预测输出 $\hat{r}_{\text{norm}}$ 经裁剪回 $(120, 140)$ 后，通过 $\hat{x}_{\text{phys}} = \hat{r}_{\text{norm}} \cdot \sigma_r + \mu_r + \hat{x}^{\text{prior}}$ 还原为最终预测降水距平。

---

## 2. 实验设置与复现命令 (Experimental Setup & Commands)

- **优化器与调度**：AdamW，初始学习率 `3e-4`，权重衰减 `1e-4`，梯度裁剪 `1.0`，余弦退火至 `1e-6`，Batch Size = 16，Dropout = `0.1`。
- **早停监控**：每 2 个 Epoch 在验证集上执行一次完整 DDIM 采样评估，耐心值设为 15 次验证检查（30 个 Epoch）。
- **完整可复现执行命令**：
  ```powershell
  & "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\data\prepare_lr_data.py"
  & "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\verify_step2.py"
  & "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\train_full.py"
  & "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\evaluate_ensemble.py"
  ```

---

## 3. 实验结果与基线对等审计 (Empirical Results & Baseline Audit)

### 3.1 训练收敛动态与早停监控
依据 `E:\Hydro_Workspace\results\HydroDiff\full_run\logs\training_summary.json`，训练在 **86.2 秒** 内执行了 34 个 Epoch（验证集共监控 18 次）：
- **训练损失（Masked MSE）**：从 Epoch 1 的 `0.72594` 快速下降至 Epoch 4 的 `0.28464`，随后持续过拟合下降至 Epoch 34 的 `0.14819`。
- **验证集表现（36 个月，2018-08 至 2021-07）**：
  - 验证集同步基线：零异常基线 `RMSE = 1.5174`、`MAE = 0.7830`；Raw LR Ch0 `ACC = 0.2926`、`RMSE = 1.4522`、`MAE = 0.7113`；Train OLS Prior `ACC = 0.2926`、`RMSE = 1.4492`。
  - **HydroDiff 最优泛化点（Epoch 4）**：`Val ACC = 0.2069`（标准差 `±0.194`）、`Val RMSE = 1.5216`、振幅比 `0.443`。
  - Epoch 6 起由于 314 万参数模型对 292 个训练样本快速过拟合，验证集 ACC 在 `0.0952 ~ 0.1776` 之间波动下降，早停机制于 Epoch 34 触发并保留 Epoch 4 权重。

（作为对照，若关闭残差模式 `--no_residual` 直接预测 $x_0$，同一无泄漏管线下仅在 Epoch 2 达到 `Val ACC = 0.1799`、`Val RMSE = 1.6366`，测试集 `ACC = 0.2488`、`RMSE = 1.3313`，均弱于默认残差模式。）

### 3.2 独立测试集完整量化对比（38 个未来月：2021-08 至 2024-09）
依据 `E:\Hydro_Workspace\results\HydroDiff\full_run\logs\test_ensemble_metrics.json`，测试集所有指标与三项同源基线严格汇总如下：

| 模型 / 基线方案 | 空间 ACC (Mean ± Std) | 正相关样本占比 | RMSE | MAE | 振幅比 (Pred/GT) | 集合离散度 / SSR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero Anomaly (零距平气候态)** | 0.0000 | 0.0% | 1.2519 | 0.7431 | 0.0000 | — |
| **Raw LR Ch0 (无泄漏粗场输入)** | **0.3600** | **100.0%** (38/38) | 1.1700 | **0.6711** | — | — |
| **Train OLS Prior (训练集线性先验)** | **0.3600** | **100.0%** (38/38) | **1.1674** | 0.6763 | — | — |
| **HydroDiff 集合平均 ($K=10, \eta=0.5$)** | 0.2628 ± 0.1710 | 97.4% (37/38) | 1.2375 | 0.7089 | 0.4242 | Spread = 0.1809 / SSR = 0.1462 |
| **HydroDiff 单成员平均 ($K=10$)** | 0.2331 (0.2128~0.2543) | 93.7% | 1.2633 | 0.7315 | — | — |

关键对比差值：
- **集合内滤波增益**：集合平均相对单成员平均提升了 **`+0.0297 ACC`**（`0.2331 -> 0.2628`），RMSE 降低 **`0.0258`**（`1.2633 -> 1.2375`）。
- **相对粗分辨率输入场的降尺度净技能（Skill Delta）**：集合平均相对 `Raw LR Ch0` 表现为 **`-0.0972 ACC`**、**`+0.0675 RMSE`**；相对 `Train OLS Prior` 表现为 **`-0.0972 ACC`**、**`+0.0702 RMSE`**。

### 3.3 测试集个例解剖
- **最高技能个例（Sample 4）**：集合平均 `ACC = 0.7815`、`RMSE = 2.7044`，前 5 个单成员 ACC 分别为 `0.8157`、`0.7117`、`0.6845`、`0.6531`、`0.7678`。
- **中位数典型个例（Sample 15）**：集合平均 `ACC = 0.2688`、`RMSE = 1.5895`，前 5 个单成员 ACC 分别为 `0.2539`、`0.3313`、`0.2447`、`0.2665`、`0.2376`。
- 可视化图谱已保存于 `E:\Hydro_Workspace\results\HydroDiff\full_run\figures\ensemble_evaluation.png` 与 `ensemble_evaluation_typical.png`。

---

## 4. 负增益机理分析与学术讨论 (Failure Analysis & Limitations)

尽管新管线彻底清除了旧版的未来数据泄漏并确保了代码与报告 100% 数值可复现，实测结果客观揭示了当前 `HydroDiff` 存在**相对于粗网格动力学输入场（Raw LR Ch0）的负技能问题**，其根本物理与统计机理如下：

1. **极度受限的样本量与高参数容量比（292 样本 vs 314 万参数）**：
   月尺度全流域降尺度仅提供 292 个独立月份，相当于 292 张 $128 \times 144$ 图像。由于中国区域海陆掩码和地形边界在所有样本中固定不变，拥有 314 万参数的 2D UNet 在数个 Epoch 内即开始记忆训练集特有的天气模态（训练损失降至 `0.148`，而验证损失与 ACC 在 Epoch 4 后持续恶化）。
2. **月尺度次网格残差的极低可预报信噪比**：
   训练集残差标准差为 `1.0286`，而 `OLS Prior` 标准差仅为 `0.3384`，说明月降水距平的大部分局地方差在仅给定 10 通道 $1^\circ$ 粗网格月平均场时属于不可预报的随机对流噪声。扩散模型从纯白噪声采样生成高频残差时，难以学到稳健的物理精细化映射，反而在反演中引入了额外的空间相位偏差（`ensemble_mean_bias = -0.3141`）和方差扰动，削弱了原始 ECMWF SEAS5 集合平均中本已包含的大尺度环流相关信号（`ACC: 0.3600 -> 0.2628`）。
3. **验证集早停采用单次采样而非集合平均**：
   训练期验证阶段采用 $K=1, \eta=0.0$ 单次采样监控，单次随机实现的高方差使模型早停在尚未充分平衡全局均值与残差分布的 Epoch 4，同时 `SSR = 0.1462` 表明当前集合离散度远低于真实预报误差（理想校准系统 $\text{SSR} \approx 1.0$），集合存在明显欠离散（Under-dispersive）。

---

## 5. 专业技术词汇详释清单 (Step 3 Technical Glossary)

1. **残差条件扩散 (Residual Conditional Diffusion)**：不直接从纯噪声生成完整气象场，而是先由训练集标定确定性先验场，再由扩散模型生成空间高频残差分布 $p(r_0 \mid y)$，理论优势在于保留大尺度强迫基线并聚焦局地细节重构。
2. **空间距平相关系数 (ACC)**：扣除各自有效格点空间均值后计算的预测场与观测场皮尔逊相关系数，用于衡量空间降水模态（雨带位置、正负距平格局）的一致性。
3. **离散度-技巧比 (Spread-Skill Ratio, SSR)**：集合成员标准差的流域均值与集合平均 RMSE 的比值。$\text{SSR} < 1$ 表示集合欠离散（对预报误差估计过于乐观）。
4. **负技能 / 降尺度负增益 (Negative Skill vs Baseline)**：统计/深度学习后处理或降尺度模型的预测技巧低于直接使用的原始数值模式输出或简单线性标定基线。学术研究中必须如实报告强基线对照，严禁仅对比失效旧模型来掩盖负增益。
5. **非马尔可夫去噪扩散隐式模型 (DDIM)**：允许在逆向生成阶段通过时间步子序列跨步采样；当 $\eta=0$ 时为确定性 ODE 求解，当 $\eta > 0$ 时引入随机噪声以构建多成员概率集合。

---

## 6. 后续改进建议 (Actionable Next Steps)

若需使扩散降尺度模型真正超越 `Raw LR Ch0`（`ACC = 0.3600`, `RMSE = 1.1700`）的强基线，建议从以下方向迭代，而非继续在 292 个全图样本上微调超参：
1. **扩充时间尺度样本量（日尺度降尺度后聚合至月尺度）**：将训练目标由 292 个月样本扩展至近万个日尺度气象样本，从根本上解决 2D UNet 在百级样本上的严重过拟合问题。
2. **局部平移不变 Patch 训练与地形静态特征注入**：引入高分辨率数字高程（DEM）与坡度/坡向作为静态条件通道，采用随机裁剪局部 Patch 替代固定海陆边界整图训练，强迫卷积核学习“环流-地形-降水”局地物理响应而非死记固定中国地图模板。
3. **两阶段确定性回归 + 轻量扩散纹理（CorrDiff 完整范式）**：先用强正则化回归模型（如浅层 CNN 或 Ridge/U-Net）在验证集上确保超越 `Train OLS Prior`，再对残差执行受限方差扩散生成，同时采用验证集多成员集合平均 ACC 作为早停判据。
