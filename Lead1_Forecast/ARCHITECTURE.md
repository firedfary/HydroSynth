# Lead1_Forecast 子项目技术架构说明书

> **适用分支**：`lead1-forecast`（工作树路径：`D:/HydroSynth.worktrees/lead1-forecast`）  
> **核心结果目录**：`<HYDRO_WORKSPACE>/results/Lead1_Forecast/final_confirmatory_4fold/`  
> **主要结论摘要**：参见同目录下 [LEAD1_FINDINGS.md](./LEAD1_FINDINGS.md)

---

## 1. 项目定位与核心科学难题

### 1.1 任务定义：什么是 Lead-1 月尺度降水预测？

在气候业务预报中，**Lead-1（超前 1 个月）月尺度降水预测**是指：在目标月份 $M$ 到来之前（本子项目严格限定在 $M-1$ 月初起报），利用此时刻**已经客观存在且可合法获取**的动力模式预报产品和历史海洋观测数据，去预测中国陆地网格在目标月 $M$ 的月总降水量 $P_M$（单位：`mm month⁻¹`）及其空间异常分布。

- **预测目标空间**：中国区域 $0.5^\circ \times 0.5^\circ$ 规则网格（`120 × 140`，纬度 `59.75°N`–`0.25°N`，经度 `70.25°E`–`139.75°E`），经台站覆盖凸包与参考掩膜筛选后有效中国陆地格点共计 **`5,172`** 个（`valid_mask`）。
- **时间覆盖范围**：`1994-01` 至 `2024-09` 共 **`366`** 个有效目标月（剔除 `2011-10`、`2011-11` 与 `2017-02`，详见第 3 节）。

### 1.2 为什么传统深度学习在 Lead-1 降水预测上极易失效？

相比同期降尺度（Lead-0），Lead-1 月预测面临三个本质性的物理与统计陷阱，这也是本架构从零重构的核心出发点：

1. **干旱区比值爆炸（Fractional Anomaly Trap）**：
   过去部分工作使用相对距平 $(P - C) / (C + \epsilon)$ 作为预测目标（其中 $C$ 为某格点该月气候态平均降水量）。在西北干旱区冬季，$C$ 接近于 $0$，一次偶发弱降水就会让 $(P - C) / (C + \epsilon)$ 飙升至 **`388.4`**（见 `LEAD1_FINDINGS.md`）。在均方误差（MSE）损失主导下，3.35M 参数的像素级 `UNetLite`（`Legacy_UNet32_frac`）被迫集中全部容量去拟合西北干旱区的极端离群点，导致其在 128 个月 4 折外推测试上的标准化平方根空间相关系数跌至 `dACC = 0.0249`、物理量均方误差技巧评分 `MSESS = -6.51%`，甚至显著劣于原始动力模式 SEAS5（`dACC = 0.0515`）。
2. **极小样本下的过拟合危机（Small-N Overfitting）**：
   月尺度气候记录在单个季节分支上通常只有 **`~118–174` 个训练月**（以 1994–2013 年 Fold 1 单季半年计仅约一百余样本，全部训练期最多 345 个月）。传统编码器-解码器 U-Net（约 `3.35M–3.45M` 参数）拥有数百万个独立卷积核和逐像素反卷积权重，极易“背诵”训练集中的天气尺度偶然波动，在独立样本外（Out-of-Sample, OOS）检验中迅速崩溃。
3. **季节环流符号反转与空间位移偏差**：
   - **冬夏模态反转**：东亚夏季风（暖季 `AMJJAS`）与冬季风（冷季 `ONDJFM`）对应完全不同的环流动力机制，高层位势高度（`h200`、`h500`）与降水之间的遥相关符号在暖冷季经常发生反转，将全年 12 个月混在一起训练会相互抵消物理信号。
   - **位置偏移与时间抖动**：ECMWF SEAS5 在超前 1 个月时往往能抓住大尺度环流趋势，但雨带落区常出现 1–2 个纬距/经距的系统性位移，或混杂单月尺度混沌高频抖动。常规逐点 MOS（Model Output Statistics，模式输出统计订正）只看单格点自身值，无法纠正“雨带整体偏南/偏北”的空间位移错误。

### 1.3 架构设计总思路

针对上述痛点，`Lead1_Forecast` 确立了四位一体的物理引导防过拟合架构：
- **目标方差稳定化 + 精确 Jensen 纠偏**：以 `sqrt_std`（标准化平方根距平）与 `sqrt_anom`（平方根距平）双目标替代相对距平，消除干旱区奇异值并保证物理量期望无偏恢复。
- **宽域因果过滤 + 空间位移感知**：吸收 TU-Net（Yang et al., 2023）思想将大气感受野从窄域中国（`0°–60°N, 70°–140°E`）拓展至**印太-欧亚大域（`20°S–70°N, 30°E–180°E`）**，并用同一套起报文件内的 `L0/L1/L2` 低通滤波剥离天气高频噪声，配合局地空间梯度 $(\partial_y, \partial_x)$ 纠正雨带位移。
- **极简参数压缩（500× 缩减）+ 海洋-季节 FiLM 调制**：将旗舰神经网络 **`PhysFiLMNetFinal`** 压缩至仅 **`6,814` 参数**（Cold 分支；Warm 分支为 `6,974` 参数），用“粗网格平滑 MOS + 4° 大域 CNN/EOF + 10 维海温/海温倾向 FiLM 调制 + 低秩 $K=16$ 空间 EOF 重建头”取代百万级像素解码器。
- **混合动力-统计-深度集成**：在暖/冷分季与零窥视（Zero-Peek）Cosine+EMA 训练协议下，将双目标深层物理网络 `PhysFiLM_DualTarget` 与解析统计订正 `Analytical_PhysMOS` 按幅度对齐后融合为 **`Flagship_DeepPhys_Hybrid`**。

---

## 2. 目录结构与模块职责全景图

本子项目严格遵守主仓库 `utils.paths.SubprojectPaths` 路径隔离规范：**代码仓库内只保存源码与文档，所有原始数据从环境变量路径只读加载，所有缓存、检查点、日志和图件全部自动落盘至 `<HYDRO_WORKSPACE>/cache/Lead1_Forecast/` 与 `<HYDRO_WORKSPACE>/results/Lead1_Forecast/`**。

### 2.1 模块清单

| 文件名 | 类别 | 核心职责 |
| :--- | :--- | :--- |
| [build_lead1_dataset.py](./build_lead1_dataset.py) | 数据工程 | 从 CMA 日降水站点、SEAS5.1 月集合平均、ERSST v5 构建严格因果原始缓存 `lead1_raw_v1/` |
| [features_and_ocean.py](./features_and_ocean.py) | 特征工程 | 严格折内拟合去季节化/线性去趋势、大域大气衍生物理量（风切变/散度/涡度/厚度）、13 海区 $\times$ 5 算子海洋指数与 $4^\circ$ 印太海温图及 EOF、周期季节编码 |
| [metrics_and_targets.py](./metrics_and_targets.py) | 评估与变换 | `PrecipitationTransforms`（7 种目标正反变换与 Jensen 纠偏）、物理/异常/SPI 空间全套指标、`paired_significance`（Wilcoxon + 年块 bootstrap）、Fair SEAS5 基准评估 |
| [lead1_models.py](./lead1_models.py) | 早期深度族谱 | 原型与对照网络：`LocalPatchMOS`、`OceanDualEncoder`、`SpatialFiLMModulator`、`WideTUNet`、`EOFHead_OceanAtmNet`、`WideFNO_OceanFiLM` |
| [lead1_flagship_models.py](./lead1_flagship_models.py) | 中期物理-U-Net | `SmoothSpatialBasisMOS`（12×14 粗网格）、`CompactOceanEncoder`、`SpatialFiLMGate`、`PhysFiLM_TUNet` |
| [lead1_nano_models.py](./lead1_nano_models.py) | 极简压缩原型 | `NanoPhysFiLMNet`（~10k–18k 参数，4° 大域 CNN + Ocean-FiLM + 低秩空间 EOF 头） |
| [audit_lead1_baseline.py](./audit_lead1_baseline.py) | 基线审计 | 分时期、分季节、分区域（`define_regions` 7 个分区）审计 Raw/BC/QM-SEAS5 与 Climatology 基准 |
| [exp01_signal_discovery.py](./exp01_signal_discovery.py) | Round 1 探测 | 确定性 Ridge 快速验证：目标变换、窄域 vs 宽域、海温滞后/去趋势、暖冷分季信号挖掘 |
| [exp02_deep_benchmark.py](./exp02_deep_benchmark.py) | Round 2 基准 | Val (2018–2022) 上对比 `Legacy_UNet32` / `Legacy_FiLM32` 与 `WideTUNet` / `EOFHead` / `WideFNO` 等 |
| [exp03_physics_signal_probe.py](./exp03_physics_signal_probe.py) | Round 3 诊断 | 逐变量 Lead-1 信号审计、空间平滑局地 MOS 与季节核遥相关探索 |
| [exp04_ocean_and_shift_probe.py](./exp04_ocean_and_shift_probe.py) | Round 3b 探测 | 分季精简海洋/$\Delta\text{SST}$ 指数、空间位移梯度（`sm3/sm7/dy/dx`）及 3 折 107m OOS 雏形 |
| [exp05a_seasonal_and_temporal_filter.py](./exp05a_seasonal_and_temporal_filter.py) | Round 4a 核心算子 | 按需缓存同起报 `atm_l2.npy`（$M+1$）、实现 `fit_locmos_regime` / `fit_global_tele_regime` 解析 Ridge 引擎 |
| [exp05b_flagship_deep_cv.py](./exp05b_flagship_deep_cv.py) | Round 4b 流水线 | `build_fold_tensors`、`build_eof_grid`、`train_zero_peek_ema` 与 `PhysFiLM_TUNet` 3 折消融 |
| [exp06_nano_physfilm_cv.py](./exp06_nano_physfilm_cv.py) | Round 5 极简测试 | 在 `sqrt_std` 与 `sqrt_anom` 上验证 `NanoPhysFiLMNet` 3 折 OOS 表现 |
| [exp07a_ablate_physmos_and_ocean.py](./exp07a_ablate_physmos_and_ocean.py) | Round 6 消融 | 解析 Warm/Cold PhysMOS 组件消融及 `UltraRegPhysFiLM` 验证 |
| [exp07b_final_arch_verify_3fold.py](./exp07b_final_arch_verify_3fold.py) | Round 7 锁版 | **最终旗舰网络 `PhysFiLMNetFinal` 与 `train_final_gpu` 定义所在**；在 3 折 107m (2014–2022) 锁定全部超参 |
| [exp08_final_confirmatory_4fold.py](./exp08_final_confirmatory_4fold.py) | Round 8 确证 | 锁定配置下的 4 折 128m (2014–2024.09) 扩展外推 + 21m 盲测 + 5 组独立种子复现审计 + 区域/ENSO 分层 |
| [exp09_eddy_rsst_confirmatory.py](./exp09_eddy_rsst_confirmatory.py) | Round 9 暖化消融 | 瞬时涡旋位势高度（Eddy `h200*/h500*`）与热带相对海温（`rSSTA`）气候变化不变性消融实验 |
| [exp10_concat_and_significance.py](./exp10_concat_and_significance.py) | Round 10 公平对照 | 构建容量匹配的 `PhysConcatNet` 与 `Legacy_EOFcat32`，执行全矩阵 Wilcoxon/Sign/Bootstrap 检验 |
| [exp11_variable_importance.py](./exp11_variable_importance.py) | Round 11 变量归因 | 10 个大气变量与海洋模块的 4 折留一法（LOVO）与单变量重要性审计 |
| [exp12_interpretability_suite.py](./exp12_interpretability_suite.py) | Round 12 可解释性 | 对称置零消融（Zero Ocean vs Zero Atm）、空间梯度归因、1000 次置换与训练期打乱海洋控制组对比、FiLM $\gamma/\beta$ 流形与全球遥相关灵敏度图 |
| [plot_lead1_figures.py](./plot_lead1_figures.py) | 初步制图 | 生成早期实验评估图表（`>=300 DPI PNG + SVG`） |
| [plot_revised_manuscript_figures.py](./plot_revised_manuscript_figures.py) | 出版级制图 | 生成修订稿 Figs 1–6 + Fig S1 并计算 ENSO 分层统计摘要（含 Cartopy 中国国界/南海小图/掩膜） |
| [build_revised_manuscript.py](./build_revised_manuscript.py) | 手稿组装 | 读取 `exp07–exp12` JSON 实测结果自动组装修订稿 `.docx` |
| [verify_manuscript.py](./verify_manuscript.py) | 手稿质检 | 自动核查摘要结构、Highlights 字符上限（$\le 85$）与 Word XML 排版规范 |

### 2.2 数据流与模块调用拓扑

```mermaid
flowchart TD
    subgraph Raw["原始外部数据源 (只读)"]
        CMA["CMA 日值站点降水"]
        SEAS5["ECMWF SEAS5.1 月预报 init(M-1)"]
        ERSST["NOAA ERSST v5 月观测海温"]
    end

    subgraph Cache["无泄漏原始缓存 (build_lead1_dataset.py + exp05a)"]
        RAW_CACHE["lead1_raw_v1/: obs_mm, valid_mask, atm_l0, atm_l1, atm_l2, fcst_sst_l0/l1, ersst_lags"]
    end

    subgraph FoldPrep["折内严格防泄漏张量构建 (exp05b: build_fold_tensors)"]
        TF["PrecipitationTransforms (obs/seas5 气候态, std, 分位数, Jensen 纠偏)"]
        ATM["build_atm_features + L0/L1/L2 低通滤波 -> x_wide (4°), x_local_120, X_wide_lp (30 EOF)"]
        OC["build_ocean_features -> CANONICAL_OCEAN_10 (10 维演进海洋/ΔSST 指数)"]
        EOF["build_eof_grid -> 暖/冷季前 K=16 中国降水空间 EOF 模态"]
    end

    subgraph Models["双路径预测引擎 (exp07b & exp08)"]
        DL["PhysFiLMNetFinal (Warm/Cold × sqstd/sqanom × 5-Seed EMA) -> PhysFiLM_DualTarget"]
        AN["Analytical_PhysMOS (fit_locmos_regime + fit_global_tele_regime)"]
        HYB["幅度对齐混合集成 Flagship_DeepPhys_Hybrid (0.55 DL + 0.45 幅度对齐 PhysMOS)"]
    end

    subgraph Eval["确证评估与可解释性 (exp08 - exp12)"]
        M8["exp08: 4折128m/盲测21m/5组复现/区域&ENSO分层"]
        M9["exp09: Eddy Height + rSST 气候漂移对照"]
        M10["exp10: PhysConcatNet 容量匹配对照与全显著性矩阵"]
        M11["exp11: 10 变量 LOVO 重要性"]
        M12["exp12: 对称消融 / 打乱海洋控制 / FiLM 流形 / 遥相关灵敏度"]
    end

    CMA --> RAW_CACHE
    SEAS5 --> RAW_CACHE
    ERSST --> RAW_CACHE
    RAW_CACHE --> TF & ATM & OC
    TF --> EOF
    ATM & OC & EOF --> DL
    ATM & OC & TF --> AN
    DL & AN --> HYB
    HYB --> M8 & M9 & M10 & M11 & M12
```

---

## 3. 数据规范、严格因果协议与折分边界

### 3.1 三源输入数据与因果时间线（零未来泄漏）

要预测目标月 $M$ 的降水，**所有预测因子严格冻结在 $M-1$ 月初**。在 `build_lead1_dataset.py` 中构造的 `lead1_raw_v1` 缓存包含如下张量：

| 缓存文件 | 形状与精度 | 物理含义与构建规则 |
| :--- | :--- | :--- |
| `obs_mm.npy` | `(366, 120, 140)` `float32` | CMA `SURF_CLI_CHN_MUL_DAY-PRE-13011-*.TXT` 日值清洗（剔除 `32700/32766/32001/30001/9999900` 异常码，$0.1\text{ mm} \to \text{mm}$ 累加月降水量），度分坐标转十进制后用 `scipy.interpolate.griddata`（先线性插值，边缘缺失用最近邻补齐）插值至 $0.5^\circ$ 中国网格。 |
| `valid_mask.npy` | `(120, 140)` `bool` | 至少有 100 个月记录的稳定站点的线性插值凸包与参考 `hr_data.npy` 有效掩膜交集，共计 **`5,172`** 个有效中国陆地格点。 |
| `seas5_tp_mm.npy` | `(366, 120, 140)` `float32` | 取自起报月 $M-1$ 文件 `MODESv21_ecmwf_seas51_YYYYMM_monthly_em.nc` 的 `time=1`（即 $M$ 月预报），按 `M` 月实际日历天数将 `m/s` 换算为 `mm/month`，从中国内区 `(60, 70)` 双线性上采样 2 倍至 `(120, 140)` 并截断非负。 |
| `atm_l0.npy` / `atm_l1.npy` / `atm_l2.npy` | `(366, 10, 90, 150)` `float32` | 同一个起报月 $M-1$ 文件中同步输出的三个预报超前步：`time=0`（对应 $M-1$ 月，Lead-0）、`time=1`（对应 $M$ 月，Lead-1）、`time=2`（对应 $M+1$ 月，Lead-2，由 `exp05a.ensure_atm_l2_cache` 按需缓存）。区域裁剪为印太-欧亚大域 `WIDE_LAT_SLICE = slice(70.0, -20.0)`（`69.5°N` 至 `-19.5°S`，90 点）、`WIDE_LON_SLICE = slice(30.0, 180.0)`（`30.5°E` 至 `179.5°E`，150 点）。10 个变量按固定通道顺序：`("tp", "h200", "h500", "slp", "t2m", "t850", "u200", "u850", "v200", "v850")`。 |
| `fcst_sst_l0.npy` / `fcst_sst_l1.npy` | `(366, 90, 180)` `float32` | SEAS5 起报月 $M-1$ 文件同步输出的 $M-1$ 与 $M$ 月全球预报海温，掩膜陆地（`200 K < sst < 330 K`）并转为摄氏度后，$2 \times 2$ 区块平均降采样为 $2^\circ$（`90 × 180`）。 |
| `ersst_lags.npy` | `(366, 6, 89, 180)` `float32` | 严格因果的 NOAA ERSST v5 历史观测海温 `ersst.v5.YYYYMM.nc`，第 1 维按从远到近排列 **`[M-7, M-6, M-5, M-4, M-3, M-2]`** 共 6 个滞后月。**绝不使用 $M-1$ 或 $M$ 月的观测海温**，因为在 $M-1$ 月初起报时尚未结束该月。 |

- **缺失与损坏月份处理**：`build_lead1_dates()` 生成 `1994-01-01` 至 `2024-09-01` 月序后，剔除 **`2011-10-01`、`2011-11-01`、`2017-02-01`** 共 3 个目标月（对应 $M-1$ 起报文件 `201109`、`201110` HDF 文件损坏，以及 `201701` 缺失 `h200/u200/v200` 高层变量），最终保留 `366` 个有效样本。

### 3.2 4 折扩展外推与零窥视验证边界

为模拟真实业务预报中“只能用过去资料预测未来”的场景，并严防超参数在盲测期过拟合，项目采用 **4 折扩展时间窗（Expanding OOS Hindcast）**：

| 折次标识 | 训练期 (`tr_m`) | 评估期 (`ev_m`) | 评估月数 | 典型气候态背景与阶段用途 |
| :--- | :--- | :--- | :---: | :--- |
| `F1_2014_2016` | `1994-01`–`2013-12` | `2014-01`–`2016-12` | `36` | 含 2015–16 超强厄尔尼诺（El Niño）；架构开发期可见 |
| `F2_2017_2019` | `1994-01`–`2016-12` | `2017-01`–`2019-12` | `35` | 中性/弱 ENSO（缺 `2017-02`）；架构开发期可见 |
| `F3_2020_2022` | `1994-01`–`2019-12` | `2020-01`–`2022-12` | `36` | 三重拉尼娜（Triple-dip La Niña）；架构开发期可见 |
| `F4_2023_2024_BLIND` | `1994-01`–`2022-12` | `2023-01`–`2024-09` | `21` | **严格盲测集（2023–24 破纪录暖化与强厄尔尼诺转折）**：在 `exp07b` 锁定架构与全部超参之前绝对不开放 |

- **折内全量重拟合**：在每一折中，观测气候态 `clim_mm`/`clim_sqrt`、标准差 `std_sqrt`、分位数 `q33/q67/q90`、SPI 节点表、SEAS5 气候态、线性去趋势斜率、大域循环 EOF 基底以及中国降水目标 EOF 基底，**全部仅使用该折 `tr_m`（历史训练期）拟合**，严禁跨折统计泄漏。

---

## 4. 目标变换与物理特征工程

### 4.1 降水目标变换与气候学方差 Jensen 纠偏 (`metrics_and_targets.py`)

月降水分布具有极强的**正偏态**与**异方差性**（夏季湿润区方差远大于冬季干旱区，且不能为负）。`PrecipitationTransforms` 封装了 7 种变换：

1. `abs_anom`：$y = P - C_{\text{mm}}$（保留量纲但受夏季暴雨极值主导）
2. `sqrt_anom`：$y = \sqrt{P} - C_{\sqrt{P}}$（方差稳定性强，保留气候标准差信息）
3. **`sqrt_std`（主训练与主评估空间）**：
   $$y = \frac{\sqrt{P} - C_{\sqrt{P}}}{\sigma_{\sqrt{P}}}, \quad \sigma_{\sqrt{P}} = \max(\text{std}_{\text{train}}(\sqrt{P}),\ 0.25)$$
   其中平滑下限 `0.25` 物理上彻底封堵了干燥区域分母趋近于零导致的梯度爆炸。
4. `log1p_std`、经验分位数正态 `spi`（25 个概率节点 `0.02..0.98`）、`signed_log1p` 以及对照用的 `frac_anom`。

**为什么必须做 Jensen 纠偏？——场景案例解析：**
> **场景**：模型在 `sqrt_std` 空间预测出某格点条件期望 $\hat{s} = \mathbb{E}[\sqrt{P} \mid X]$。如果直接令 $\hat{P} = \hat{s}^2$ 还原降水量，根据凸函数（$f(x)=x^2$）的 **Jensen 不等式**：
> $$\mathbb{E}[P \mid X] = \mathbb{E}[(\sqrt{P})^2 \mid X] = (\mathbb{E}[\sqrt{P} \mid X])^2 + \text{Var}(\sqrt{P} \mid X) > (\mathbb{E}[\sqrt{P} \mid X])^2$$
> 直接平方会系统性低估所有格点的月平均降水（气候态负偏差，导致物理空间 RMSE 与 MSESS 虚差）。
>
> **解决方案**（`from_sqrt_std` / `from_sqrt_anom`）：代码使用训练期该月气候学方差 $\text{Var}_{\text{clim}}(\sqrt{P}) = \max(C_{\text{mm}} - C_{\sqrt{P}}^2,\ 0)$ 作为条件方差的稳健气候学近似（climatological-variance Jensen correction）：
> $$\hat{P} = \max\Big(0,\ \big(\max(\hat{y}\cdot \sigma_{\sqrt{P}} + C_{\sqrt{P}},\ 0)\big)^2 + \text{Var}_{\text{clim}}(\sqrt{P})\Big)$$
> 这样即使预测回归到气候态均值（$\hat{y}=0$），还原出的物理降水量也恰好等于无偏气候态期望 $C_{\text{mm}}$。

### 4.2 四路多尺度物理特征张量 (`features_and_ocean.py` & `exp05b`)

`build_fold_tensors()` 为每一折生成如下 4 组特征（以 366 个月为例）：

1. **大域 4° 天气尺度大气场 `x_wide_4deg`：`(T, 16, 22, 37)`**
   - 从 10 个大气变量中剔除近地面易受地形局地噪声影响的 `t2m` 与非主体经向急流 `v200`，保留 **`CLEAN_WIDE_IDS = [0, 1, 2, 3, 5, 6, 7, 9]`**（`tp, h200, h500, slp, t850, u200, u850, v850`）共 8 个高信噪比变量（`tp` 先取 $\sqrt{\cdot}$ 再按月标准化并截断至 `[-4, 4]`）。
   - 同时拼接两组时间表征（共 16 通道）：
     - 原始 Lead-1 标准化异常 `anom_l1`（8 通道）
     - **因果多超前低通滤波场 `anom_lp`**（8 通道）：`0.20 * anom_l0 + 0.55 * anom_l1 + 0.25 * anom_l2`
   - 在 `(90, 150)` 上执行 `4×4` 平均池化（`F.avg_pool2d(..., kernel_size=4, stride=4)`），得到分辨率约 $4^\circ$ 的 **`(22, 37)`** 天气尺度网格，既覆盖西风带 Rossby 波、西太副高（WPSH）与印度洋水汽通道，又把空间自由度压缩了 16 倍。
   - **场景作用**：在夏季预报中，SEAS5 单月降水 `L1` 常混杂强对流脉冲，融合同一运行输出的 `L0`（初值稳定场）与 `L2`（下月演变趋势）能显著增强副高脊线与跨赤道气流信号的时间平滑度。

2. **大域正交环流 EOF 模态 `X_wide_lp`：`(T, 30)`**
   - 针对低通滤波场 `anom_lp` 中的 5 个核心动力学变量 **`(tp[0], h500[2], slp[3], u850[7], v850[9])`**，按 `2°` 隔点降采样（`::2, ::2`），在 `tr_m` 上分别拟合 6 个 PCA 主成分并标准化，拼接成 **30 维大域环流模态向量**。它为极简网络提供了一条无卷积核过拟合风险的高信噪比线性遥相关近路。

3. **中国区局地位移与平滑环流场 `x_local_120`：`(T, 17, 120, 140)`**
   - 全部 17 通道定义如下：
     - `ch 0`：`s_sqstd`（SEAS5 Lead-1 中国区 $\sqrt{\text{tp}}$ 标准化异常）
     - `ch 1`：`lp_tp_g`（低通滤波降水 `anom_lp[:, 0]` 双线性上采样至 `120×140`）
     - `ch 2–3`：`tp_sm3`、`tp_sm7`（经掩膜归一化后的 $\sigma=3$ 与 $\sigma=7$ 像素高斯平滑降水异常，对应约 $1.5^\circ$ 和 $3.5^\circ$ 空间尺度）
     - `ch 4–5`：`tp_dy`、`tp_dx`（对 `tp_sm3` 求经向与纬向空间梯度 `np.gradient`）
     - `ch 6`：`lp_sm3`（`lp_tp_g` 的 $\sigma=3$ 高斯平滑）
     - `ch 7–11`：`h500, slp, u200, u850, v850` 的 Lead-1 局地 $\sigma=3.5$ 平滑场
     - `ch 12–16`：`h500, slp, u200, u850, v850` 的低通滤波 `anom_lp` 局地 $\sigma=3.5$ 平滑场
   - **分季精选通道**：Warm 分支选用 `warm_loc_ids = [0,1,2,3,4,5,6, 12,13,14,15,16]`（12 通道，含全部 5 个 LP 环流变量）；Cold 分支选用 `cold_loc_ids = [0,1,2,3,4,5,6, 13,15,16]`（10 通道，聚焦 `slp, u850, v850` 冬季风低层锋面配置）。
   - **场景作用**：如果 SEAS5 预报出一场华南雨带，但受模式系统误差影响位置偏南了 2 个格点，传统单点线性 MOS 无法“平移”雨带；加入 $(\partial_y, \partial_x)$ 空间梯度后，一阶泰勒展开 $f(x+\Delta x, y+\Delta y) \approx f + \Delta x \partial_x f + \Delta y \partial_y f$ 使平滑 MOS 能直接学出空间位移订正向量！

4. **10 维演进海洋热力指数 `ocean_idx` `(T, 10)` 与周期季节 `season` `(T, 4)`**
   - `build_ocean_features(..., detrend=True)` 首先对历史 ERSST 滞后场 `ersst_lags` 与预报海温 `fcst_sst_l0/l1` 逐月去气候态并在 `tr_m` 上线性去趋势（避免热带背景持续增暖漂移在主成分中掩盖年际变率信号），然后在 13 个关键海区盒子上计算 5 种时间态（`M-2` 观测状态、3 个月倾向 `M-2 - M-5`、5 个月倾向 `M-2 - M-7`、SEAS5 `L1` 预报状态、预报-观测跨度倾向 `fcstL1 - obs`），组成 55 维海温指标池。
   - 最终模型仅采用物理意义明确、经先验筛选的 **`CANONICAL_OCEAN_10`** 10 维核心向量：
     1. `ip_grad_fcstL1`：印太热力梯度（`iobw - nino34`）预报值
     2. `nino34_fcstL1`：Niño3.4 预报海温异常
     3. `nino34_d5m`：Niño3.4 过去 5 个月演变倾向（$M-2$ 减 $M-7$，区分 ENSO 发展年与衰减年）
     4. `nino12_fcstL1`：Niño1+2 东太平洋沿岸海温预报
     5. `iobw_fcstL1`：热带印度洋全区一致模态（IOBW）预报
     6. `wnp_scs_fcst_tend`：西北太平洋-南海海温演变倾向
     7. `dmi_d5m`：印度洋偶极子（DMI）5 个月倾向
     8. `pdo_proxy_obs`：太平洋年代际涛动（PDO）代理指数观测值
     9. `kuroshio_obs`：黑潮延伸体海区海温观测值
     10. `emi_fcst_tend`：中太平洋型 ENSO（Modoki/EMI）演变倾向
   - 配合 4 维周期季节编码 `season = [sin(θ), cos(θ), sin(2θ), cos(2θ)]`（$\theta = 2\pi(m-1)/12$），允许海洋调制效应随季节连续平滑反转。

---

## 5. 核心模型架构深度剖析

### 5.1 旗舰神经网络：`PhysFiLMNetFinal`（`exp07b_final_arch_verify_3fold.py`）

`PhysFiLMNetFinal` 是经过 7 轮严格消融后锁定的最终端到端物理引导网络。其参数规模在 Cold 分支为 **`6,814`** 个参数、Warm 分支为 **`6,974`** 个参数（相比 3,352,289 参数的 `Legacy_UNet32` 缩减了约 **500 倍**）。

#### 数据输入与四分支前向传播结构

```
输入张量 (Batch = B):
  ├─ xl_120  : (B, C_loc, 120, 140)   [C_loc = 12 (Warm) / 10 (Cold)]
  ├─ xw_4deg : (B, 16, 22, 37)        [4° 印太-欧亚大域大气 (8 L1 + 8 LP)]
  ├─ xw_eof  : (B, 30)                [大域正交环流 EOF 主成分]
  ├─ oc      : (B, 10)                [CANONICAL_OCEAN_10]
  └─ season  : (B, 4)                 [月相正余弦谐波]
```

**分支 1：平滑粗网格空间 MOS 基线（`w_mos`, `b_mos`）**
- **结构**：可学习参数仅定义在 **`8 × 10`** 粗空间网格上（`w_mos: (1, C_loc, 8, 10)`，`b_mos: (1, 1, 8, 10)`；通道 0 即 SEAS5 降水初始化为 `0.05` 温和收缩锚点）。前向传播时双线性插值上采样至 `(120, 140)`，逐通道加权求和得到基础订正场 `base`。
- **正则机制**：`mos_reg()` 施加空间二阶离散差分（Laplacian）平滑惩罚与权重 L2 惩罚：`3.0 * lap + 2.0 * ||w_mos||^2 + 1.0 * ||b_mos||^2`，确保局地订正系数随经纬度平缓过渡，不产生像素级锯齿过拟合。

**分支 2：大域天气尺度双路编码器（`atm_cnn` + `wide_eof_proj`）**
- **`atm_cnn`**：`Conv2d(16→10, k=3)` → `GN(2)` → `GELU` → `Dropout2d(0.45)` → `AvgPool2d(2)` → `Conv2d(10→12, k=3)` → `GN(2)` → `GELU` → `Dropout2d(0.45)` → `AdaptiveAvgPool2d(2, 3)` → `Flatten(72)` → `Linear(72→16)` → `LayerNorm` → `GELU`。输出 16 维非线性大域环流表征 `h_cnn`。
- **`wide_eof_proj`**：`Dropout(0.45)` → `Linear(30→16)` → `LayerNorm` → `GELU`。输出 16 维线性正交大域环流表征。
- 两者拼接为 32 维天气背景潜向量 $h \in \mathbb{R}^{B \times 32}$。

**分支 3：海洋 / $\Delta\text{SST}$ 非线性 FiLM 调制器（`oc_enc` + `oc_film` + `oc_eof`）**
- **通俗理解 FiLM**：传统做法是把海温指数直接拼接在输入层或隐藏层之后（加法交互）；**FiLM（Feature-wise Linear Modulation）** 则是让海温充当“物理背景开关（调节旋钮）”，动态去**缩放（$\gamma$）和偏移（$\beta$）** 大气环流特征的各个通道（乘法+加法交互）。
- **实现细节**：
  1. 训练期以 `cond_drop = 0.25` 的概率随机将整条海洋输入 `oc` 置零（迫使主干在无海洋强迫时也能独立工作，防止虚高依赖）；
  2. `oc_enc` 将 `[oi, season]`（14 维）映射为 10 维紧凑海洋状态向量 $o_h$；
  3. `oc_film`（零初始化线性层 `10 → 64`）切分为 $\gamma, \beta \in \mathbb{R}^{B \times 32}$，通过有界双曲正切实施防发散调制：
     $$h_{\text{mod}} = h \odot \big(1 + 0.4 \tanh(\gamma)\big) + 0.4 \tanh(\beta)$$
  4. **直连遥相关捷径 `oc_eof`**（零初始化 `Linear(10→16)`）：当大气模式本身在超前 1 个月存在预报盲区时，允许慢变海洋直接线性/非线性投影至降水空间模态。
- **场景案例**：当厄尔尼诺进入衰减期夏季（`nino34_fcstL1` 仍为正但 `nino34_d5m` 转负且印度洋 `iobw_fcstL1` 滞后增暖），即使大气模式给出的副高环流异常相似，FiLM 通过负/正通道缩放 $\gamma$ 改变该环流对长江流域和华南雨带响应的增益系数。

**分支 4：低秩空间 EOF 重建头（`eof_head` + `eof_basis`）**
- 网络**不直接预测 $120 \times 140$ 个像素**，而是由 `eof_head`（零初始化 `Linear(36→16)`，输入 `[h_mod, season]`）加上 `oc_eof`，共同输出前 $K=16$ 个由训练期降水场提取的空间正交基 `eof_basis`（形状 `(16, 120, 140)`，方差缩放 $\sqrt{\lambda_k}$）的权重系数 `coeffs`：
  $$\text{synoptic}_{120} = \sum_{k=1}^{16} (\text{coeffs}_k) \cdot \text{EOF}_k(y, x)$$
- 最终输出为：`pred = base + synoptic_120`。零初始化保证训练起始点紧贴平滑 MOS 基线，逐步生长出物理大尺度增量。

### 5.2 季节分治（Warm / Cold）与混合集成链路

1. **Warm (`AMJJAS`: 4–9 月) vs Cold (`ONDJFM`: 10–3 月) 独立建模**：
   两季分别拟合独立的 `eof_basis` 并采用物理定制化正则（`exp07b`/`exp08`）：
   - **Warm（暖季季风期）**：`wd_base=0.8, wd_wide=1.5, wd_ocean=2.0, reg_weight=1.2`（适度释放大域环流与海洋 FiLM 自由度以捕捉夏季风多尺度变率）；
   - **Cold（冷季枯水/锋面期）**：`wd_base=1.5, wd_wide=4.5, wd_ocean=5.0, reg_weight=2.0`（施加强 L2 衰减保护空间位移清晰的冬季降水先验）。
2. **双目标融合 `PhysFiLM_DualTarget`**：
   分别在 `sqrt_std` 目标和归一化 `sqrt_anom` 目标（除以训练期标准差 `sqanom_scale`）上各自训练 5 种子集成，将两者的预测结果转回统一的 `sqrt_std` 与物理 `mm` 空间并等权平均（`0.50 * F3 + 0.50 * F4`）。
3. **解析统计分支 `Analytical_PhysMOS`**：
   基于 `exp05a` 的闭合解空间平滑 Ridge 回归：
   - 暖季：`0.45 * LocMOS(tp_both+circ_lp, α=12, σ=3.5) + 0.35 * WideTele(X_wide_lp, α=18, σ=3.5) + 0.20 * OceanTele(CANONICAL_OCEAN_10, α=15, σ=4.0)`
   - 冷季：`0.45 * LocMOS(tp_both, α=6, σ=3.0) + 0.40 * LocMOS(tp_both+slp/u850/v850, α=12, σ=3.0) + 0.15 * OceanTele(CANONICAL_OCEAN_10, α=20, σ=4.0)`
4. **最终旗舰集成 `Flagship_DeepPhys_Hybrid`**：
   先对统计解析分支做与深度分支匹配的标准差幅度对齐，再加权混合：
   $$z_{\text{hybrid}} = 0.55 \cdot z_{\text{dual}} + 0.45 \cdot \left(z_{\text{ana}} \cdot \frac{\text{std}(z_{\text{dual}})}{\text{std}(z_{\text{ana}})}\right)$$
   最后通过 `PrecipitationTransforms.from_sqrt_std` 经 Jensen 纠偏还原至物理 `mm/month`。

### 5.3 子项目内演进与对照模型族谱

为了从机制上证明每一步改进的必要性，子项目保留并对比了完整的模型谱系：

| 模型类名 / 实验标识 | 参数量 | 核心结构差异 | 定位与作用 |
| :--- | :---: | :--- | :--- |
| `UNetLite` (`Legacy_UNet32_frac`) | `3.35M` | 窄域 10 通道 + 全分辨率像素 U-Net + `frac_anom` | 复现旧论文配方在 Lead-1 上的失败反例 |
| `WideTUNet` / `WideFNO_OceanFiLM` (`lead1_models.py`) | ~`140k` | 印太宽域 TU-Net / 低频谱傅里叶层 + `OceanDualEncoder` | Round 2 验证“宽域优于窄域”的中间主力 |
| `PhysFiLM_TUNet` (`lead1_flagship_models.py`) | ~`30k+` | `SmoothSpatialBasisMOS(12×14)` + 宽域 TU-Net + 空间 EOF 头 | Round 4b 验证 MOS + EOF + Ocean-FiLM 协同 |
| `NanoPhysFiLMNet` (`lead1_nano_models.py`) | ~`10k–18k` | `SmoothSpatialBasisMOS(10×12)` + 4° CNN + EOF 头 | Round 5 证明极简压缩比大网络显著抗过拟合 |
| `PhysFiLMNetFinal` (`exp07b` / `exp08`) | `6,814` (Cold) | 8×10 MOS + 4° CNN + 30-EOF 投影 + Rank-10 FiLM + $K=16$ EOF | **最终定型旗舰神经网络** |
| `PhysConcatNet` (`exp10`) | 容量匹配 | 去掉 FiLM 乘法调制与 `oc_eof`，改将 `oh` 拼接至 `eof_head` | Round 10 严格隔离“FiLM 调制 vs 特征拼接”机制差异 |

---

## 6. 防过拟合训练机制、评估体系与实验结果索引

### 6.1 零窥视训练协议 (`train_final_gpu` in `exp07b`)

- **优化器与调度**：`AdamW`（`lr = 1.0e-3`）配合 `CosineAnnealingLR`（`T_max = 40`, `eta_min = 1e-5`），**固定训练 40 epochs，绝不根据验证集/测试集表现做 Early Stopping 挑 epoch**。
- **指数移动平均（EMA）**：每步以 `ema_decay = 0.94` 更新模型副本权重，最终推理严格使用 `ema` 权重。
- **随机正则与数据增强**：
  - 高斯特征噪声注入：`xw`/`xe`/`oc` 注入 `noise_std = 0.22`，`xl` 注入 `0.11`；
  - `Beta(0.4, 0.4)` Mixup（触发概率 `mixup_prob = 0.35`）；
  - 梯度裁剪 `clip_grad_norm_(1.0)`；
  - **5 种子集成**：默认使用 `(42, 43, 44, 45, 46)`，并在 `exp08` 中额外执行 5 组完全不相交的 5 种子集合（`42..46`, `101..105`, `201..205`, `301..305`, `401..405`）验证复现下限。
- **损失函数**：中国有效陆地格点面积加权（$\cos(\text{lat})$ 归一化权重 `w`）均方误差 + 平滑正则 `reg_weight * model.mos_reg()`。

### 6.2 多维度验证指标体系 (`metrics_and_targets.py` & `exp08`)

1. **物理量空间（Physical `mm`）**：面积加权 `RMSE (mm)`、`MAE (mm)`、`MSESS vs Clim`、`MSESS vs SEAS5`。
2. **主评估方差稳定空间（$\sqrt{P}$ 标准化异常 `sqrt_std`）**：
   - `dACC`（逐月中心化面积加权空间相关系数均值）、`dTCC`（格点时间相关系数均值）、`dMSESS`（技巧评分）。
3. **跨变换与业务空间**：`ACC_abs`（绝对距平）、`ACC_SPI`（分位数正态 SPI-1）、`ACC_log1p`、`ACC_frac`、`CMA PS`（`utils.eval_precip.metrics_categorical.cma_ps_score`）。
4. **分类与幅度控制极端指标**：三分位校准海德克技巧评分 `HSS3 (Cal)`（基于预测自身与观测各自 $\pm 0.4307\sigma$ 分位）、`amp_ratio`（空间标准差比值）、等幅度极端强降水威胁评分 `CSI (Eq-Amp)`（将预测异常缩放到与观测同空间标准差后评估 p90 极端事件命中，防止“缩小振幅混高分”）。
5. **统计显著性检验 (`exp08`, `exp10`)**：双侧配对 `Wilcoxon` 符号秩检验、精确二项符号检验（`binomtest`）及年块自助法（`Year-block Bootstrap`, 2,000 次采样）95% 置信区间。

### 6.3 确证性实验结果与消融索引（4 折 128 个月，2014–2024.09）

以下核心指标来自 `exp08` 运行并记录于 [LEAD1_FINDINGS.md](./LEAD1_FINDINGS.md) 及 `confirmatory_4fold_report.json`：

- **整体对比（128m OOS）**：
  - `Raw SEAS5 Lead-1`：`RMSE = 63.54 mm`, `MSESS = -108.14%`, `dACC = 0.0515`, `MJJAS ACC = 0.0291`
  - `BC-SEAS5 Lead-1`（均值偏差订正）：`RMSE = 44.42 mm`, `MSESS = -1.70%`, `dACC = 0.0486`
  - `Legacy UNet32 (Frac)`（`3.35M` 参数）：`RMSE = 45.46 mm`, `MSESS = -6.51%`, `dACC = 0.0249`
  - `Pure DL (No MOS)`（`6.0k` 参数）：`RMSE = 43.59 mm`, `MSESS = +2.07%`, `dACC = 0.0741`
  - `PhysFiLM NoOcean`（`5.8k` 参数）：`RMSE = 43.54 mm`, `MSESS = +2.27%`, `dACC = 0.0803`, `MJJAS = 0.0802`
  - `PhysFiLM Deep (DualTarget)`（`6.8k` 参数）：`RMSE = 43.56 mm`, `MSESS = +2.17%`, `dACC = 0.0773`, `MJJAS = 0.0851`
  - **`Flagship Deep-Phys Hybrid`**（`6.8k` 参数）：`RMSE = 43.50 mm`, `MSESS = +2.45%`, **`dACC = 0.0837`**（`Wilcoxon p = 0.0066`）, `dTCC = 0.0864`, `dMSESS = +1.33%`, `MJJAS = 0.0877`, `JJA = 0.1041`, `HSS3 = 0.0467`, `CSI = 0.0919`。
- **5 组独立种子复现审计**：`Flagship Hybrid` 在 5 组完全不重叠种子集上的 128m `dACC` 仅在 `0.0823–0.0839` 波动（极差 `0.0016`，平均增益 `+0.0315`，增益/波动信噪比 `19.7×`）。
- **气候变化不变性消融（`exp09`）**：使用瞬时涡旋高度（Eddy `h200*/h500*`）和热带相对海温（`rSSTA`）能将 2023–24 窗的 `h500` 协变量偏移从 `+1.73σ` 降至 `+0.05σ`，但 128m 整体 `dACC` 从 `0.0837` 降至 `0.0728`，表明多年代际变暖驱动的季风偏移本身携带有效预报信息。
- **机制与可解释性审计（`exp10`–`exp12`）**：`exp10` 对比了容量匹配的 `PhysConcatNet` 与 `PhysFiLMNetFinal`；`exp11` 对 10 个大气变量逐一做 4 折留一法评估；`exp12` 通过对称置零消融、训练期打乱海洋索引控制组（`Phys_FiLM_ShuffledTrain`）以及 1,000 次跨月置换空分布检验，验证非塌缩调制振幅仅在真实海-气耦合下出现。

---

## 7. 实操运行指南与故障排查思路

### 7.1 环境前提

所有脚本**必须**使用项目指定的 `nc` Python 虚拟环境运行：
- 解释器：`D:\venvs\nc\Scripts\python.exe`
- 环境变量文件：仓库根目录 `.env`（可参考 `.env.example`），须配置：
  - `HYDRO_WORKSPACE`：外部缓存与实验产物根目录（如 `D:/Hydro_Workspace`）
  - `HYDRO_DATA_DIR`：共享原始数据根目录
  - `STATION_DATA_PATH`：CMA 日值降水台站文本目录
  - `MODESV21_DATA_PATH`：ECMWF SEAS5.1 月尺度集合平均 `.nc` 文件目录
  - `ERSST_DATA_PATH`：NOAA ERSST v5 `.nc` 文件目录

### 7.2 分步执行流程（PowerShell）

在 `lead1-forecast` 工作树根目录执行以下命令：

```powershell
# 1. 构建严格因果原始缓存 (若 <HYDRO_WORKSPACE>/cache/Lead1_Forecast/lead1_raw_v1/manifest.json 已存在会自动跳过)
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\build_lead1_dataset.py'

# 2. 审计 Raw / BC / QM-SEAS5 与 Climatology 基准
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\audit_lead1_baseline.py'

# 3. 3折107m定型验证 (预生成 atm_l2.npy 并核验 PhysFiLMNetFinal)
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\exp07b_final_arch_verify_3fold.py'

# 4. 4折128m终局确证验证 (输出 confirmatory_4fold_report.json 与 predictions.npz)
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\exp08_final_confirmatory_4fold.py'

# 5. 补充分析：气候漂移消融 / 拼接对照显著性 / 变量重要性 / 可解释性套件
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\exp09_eddy_rsst_confirmatory.py'
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\exp10_concat_and_significance.py'
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\exp11_variable_importance.py'
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\exp12_interpretability_suite.py'

# 6. 生成出版级图表并校验修订手稿
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\plot_revised_manuscript_figures.py'
& 'D:\venvs\nc\Scripts\python.exe' 'D:\HydroSynth.worktrees\lead1-forecast\Lead1_Forecast\verify_manuscript.py'
```

### 7.3 常见问题分析与排查思路

1. **报错 `RuntimeError: HYDRO_WORKSPACE is not configured` 或 `KeyError: 'STATION_DATA_PATH'`**
   - **原因分析**：`utils/paths.py` 自动加载仓库根目录 `.env`，若从其他分支或新机器克隆后未创建 `.env`，或缺失特定原始数据路径变量，将直接中断以防静默写入错误目录。
   - **排查步骤**：检查 `D:\HydroSynth.worktrees\lead1-forecast\.env` 是否包含上述 5 个环境变量，并确认路径存在可读。
2. **报错 `FileNotFoundError` 或 `time[1] mismatch`（`build_lead1_dataset.py`）**
   - **原因分析**：上游 NetCDF 文件缺失、日期索引错位或存在损坏变量；`load_seas5_lead1` 内置了严格时间一致性校验与 `np.isfinite` 断言，阻止坏数据混入。
   - **排查步骤**：核查 `MODESV21_DATA_PATH` 下对应 `YYYYMM` 文件；注意 `201109`、`201110`、`201701` 已被 `build_lead1_dates()` 显式排除。
3. **修改了 `build_lead1_dataset.py` 后缓存未更新**
   - **原因分析**：`main()` 检测到 `lead1_raw_v1/manifest.json` 存在时会跳过重建，以避免耗时重复 IO。
   - **排查步骤**：如需全量重算原始缓存，请人工在文件管理器中清理或重命名旧的 `<HYDRO_WORKSPACE>/cache/Lead1_Forecast/lead1_raw_v1/` 目录后再运行脚本。
4. **评估结果中 `exp08` 报缺失 `U_Net_model/unetlite.py` 或 `utils/eval_precip`**
   - **原因分析**：`exp08` 为复现旧模型 `Legacy_UNet32_frac` 与计算 `cma_ps_score`，将 `REPO_ROOT` 与 `REPO_ROOT/U_Net_model` 加入 `sys.path`。
   - **排查步骤**：确认在完整的 `lead1-forecast` 工作树中执行，切勿将 `Lead1_Forecast` 单独拷贝出仓库外运行。
