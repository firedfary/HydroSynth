# HydroDiff 条件扩散降尺度模型：第一步技术研发与闭环验证报告

**项目名称**：HydroDiff (Hydrological & Meteorological Conditional Diffusion Downscaling Model)  
**模块版本**：v0.2.0 (Step 1 Leak-Free Sanity Check & Overfitting Verification)  
**实验管理空间**：`E:\Hydro_Workspace\results\HydroDiff\sanity_check\`  
**代码工作目录**：`d:\HydroSynth\HydroDiff\`  
**执行设备**：NVIDIA Tesla V100-SXM2-32GB (`cuda:0`)

---

## 摘要 (Abstract)

在水文气象与气候降尺度预测任务中，传统深度回归模型（如标准卷积网络或 U-Net）在均方误差（MSE）驱动下常出现向均值回归的“过平滑”（Over-smoothing）现象，难以准确再现降水场的高阶统计特征和局地极端事件分布。生成式扩散概率模型（Diffusion Probabilistic Models）凭借其严谨的非平衡热力学数学基础与强大的分布拟合能力，被视为突破气象空间下尺度表征瓶颈的重要方向。

本报告系统记录了重构后的 **HydroDiff** 第一步（Step 1: 极简过拟合与扩散逆向去噪全流程闭环验证）的技术实现、数学推导与实验审计。为彻底消除旧预计算缓存 `lr_data_reconstructed2.npy` 带来的跨时段统计量泄漏，Step 1 已切换至由 [`prepare_lr_data.py`](file:///d:/HydroSynth/HydroDiff/data/prepare_lr_data.py) 直接从原始 ECMWF SEAS5 NetCDF 文件构建的无归一化 Lead-0 条件缓存 `lr_ecmwf_lead0_raw.npz`，并在仅包含 2 个样本的过拟合子集内独立执行逐通道 Z-score 标准化。实验表明：采用**通道拼接（Channel Concatenation）输入结构**、**自适应组归一化（AdaGN）时间步调制**、**严格的 Z-score 掩码标准化闭环**以及**样本预测型（Sample-prediction）目标函数**，在 50 步确定性 DDIM 逆向去噪采样下，空间异常相关系数（ACC）达到 **1.0000**（`0.999966`），均方根误差（RMSE）降至 **0.0066**，重构降水场物理振幅比为 **0.9992**，证明了核心扩散去噪链路在无泄漏数据管道上的数学自洽性与尺度闭环能力。

---

## 1. 任务背景与问题形式化 (Task Formulation)

### 1.1 气象水文空间降尺度任务定义
空间降尺度（Spatial Downscaling）是将大尺度、低分辨率的气象数值预报系统（如 ECMWF SEAS5 模式预报）或大气环流分析场，映射到精细化、高分辨率的地表观测要素场（如地面站点插值降水场）的物理-统计反演过程。

在数学形式上，设目标高分辨率气象观测场为：
$$x_0 \in \mathbb{R}^{B \times 1 \times H \times W}$$
其中 $B$ 为批处理样本数，通道数为 1（降水异常值），$H$ 与 $W$ 分别为高分辨率网格的高度和宽度。

输入驱动条件场由多源低分辨率变量经重采样及特征对齐后构成：
$$y \in \mathbb{R}^{B \times C_{\text{cond}} \times H \times W}$$
本实验中条件通道数 $C_{\text{cond}} = 10$，涵盖多模式降水集合基准场、高空气压层位势高度、风场分量及海表温度异常（SST Anomaly）等关键动力与热力驱动因子。

由于复杂的地理边界、海洋或站点分布稀疏性，降水观测场通常附带空间二值有效掩码：
$$M \in \{0, 1\}^{B \times 1 \times H \times W}$$
其中 $M^{(i,j)} = 1$ 表示存在有效地面气象观测插值站点，$M^{(i,j)} = 0$ 表示无效网格或非研究区域（如海洋、国界外区域）。

### 1.2 条件扩散模型的适用性
条件扩散模型的目标是学习在给定大尺度驱动条件 $y$ 的约束下，高分辨率降水场 $x_0$ 的后验概率分布 $p(x_0 | y)$。相比于仅拟合条件期望 $\mathbb{E}[x_0 | y]$ 的确定性神经网络，扩散模型通过由浅入深的马尔可夫链加噪与反向去噪过程，能够显式对降水空间残差分布的不确定性进行采样，实现保真度极高的高频细节重构与多成员集合预报。

---

## 2. 旧模型 (`diffusion1`) 失败机理深度剖析

为确保新项目技术架构的科学性与完备性，首先对旧版 `diffusion1` 的代码设计和调试日志（`inf_debug2.ipynb`、`ensem_inf.ipynb`、`result_process.ipynb`）进行了系统的错误溯源，主要总结为以下五大结构性缺陷：

### 2.1 训练与推理调度器方差失配 (Scheduler Mismatch)
- **现象**：推理阶段去噪轨迹完全漂移，模型无法逐步消除白噪声，输出严重模糊或失真。
- **机理**：训练脚本（`diff_trainer.py`）使用了 Diffusers 库的余弦方差调度器（`squaredcos_cap_v2`），其累乘方差 $\bar{\alpha}_t$ 随时间步平滑衰减；然而推理脚本（`infTest.py`）却硬编码了基于线性插值的离散方差计算（$\beta_t \in [0.0001, 0.02]$）。两者的加噪和去噪数学概率转移核 $\mathcal{N}(x_{t-1}; \tilde{\mu}_t, \tilde{\beta}_t \mathbf{I})$ 参数完全不一致，使逆向推导在数学上不自洽。

### 2.2 未经无条件训练的伪分类器自由引导 (Untrained Classifier-Free Guidance)
- **现象**：同一条件下采样生成的样本在异常相关系数（ACC）上呈现双峰分裂，部分样本 ACC 为正（如 +0.65），部分样本 ACC 严重负相关（如 -0.56），产生极性翻转。
- **机理**：推理脚本（`inference_2.py`）中应用了分类器自由引导（CFG）公式：
  $$\hat{\epsilon} = \epsilon_\theta(x_t, t, \emptyset) + g \cdot (\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \emptyset))$$
  设定引导系数 $g=12$。然而，训练阶段**从未设置条件丢弃概率（$p_{\text{uncond}} = 0$）**，网络从没见过空条件 $\emptyset$。在推理时，代码随意采用全 1 矩阵（`torch.ones_like`）充当空条件，该输入属于极度的**分布外样本（Out-of-Distribution, OOD）**。无条件预测项输出剧烈病态值，经 12 倍线性外推放大后，导致预测噪声梯度方向彻底极化，造成降水空间场反转。

### 2.3 跨注意力机制破坏空间局部几何拓扑 (Spatial Topology Disruption via Cross-Attention)
- **现象**：生成的降水场斑块零散，缺乏连续的锋面雨带形态。
- **机理**：旧模型借用自然图像文本生成（Text-to-Image）框架，将 2D 条件网格 $(B, 10, 32, 32)$ 强行展平成一维序列 $(B, 1024, 10)$ 传入跨注意力（Cross-Attention）层。文本词向量之间无刚性空间局部欧几里得距离，而气象场各网格点存在强烈的空间连续性和空间平移等变性。生硬采用全局 1D 注意力完全瓦解了输入驱动与输出降水之间的坐标对齐关系。

### 2.4 数据标准化缺失与 50 倍量纲漂移 (Scale Drift & Normalization Failure)
- **现象**：在 `result_process.ipynb` 中，必须遍历计算一个缩放常数 $k \in [-2, 2]$，最终搜索出最优系数 $k \approx 0.0202$ 才能使生成图与真实图在量纲上匹配，意味着模型输出比真实观测放大了整整 50 倍。
- **机理**：高斯扩散模型的前向扩散终点严格假定为标准正态分布 $\mathcal{N}(0, \mathbf{I})$，这要求输入目标场 $x_0$ 具有近似 0 均值和单位方差。旧代码注释了归一化模块，直接传入未经标定的原始数据（标准差仅约 0.14）。物理微弱信号被当作背景白噪声淹没，导致反向采样时方差与尺度无法收敛到真实物理区间。

### 2.5 未掩码边界导致非物理畸变 (Unmasked Boundary Loss)
- **现象**：有效测站边缘产生剧烈振荡，非研究区域的伪影污染内部气象场。
- **机理**：气象空间场中有效观测区域外常带有 NaN。旧代码仅简单调用 `nan_to_num(nan=0.0)`，并在计算损失函数时将掩码加权除法注释掉，直接采用全局均方误差。网络被迫分配过量权重去拟合外部大片全 0 网格与边缘剧烈台阶跳变。

---

## 3. HydroDiff 核心数学理论与架构重构

针对上述缺陷，`HydroDiff` 依照图像超分辨率（SR3/Palette）的严密范式重新设计了完整管线。

```
                         [ HydroDiff 系统架构与信息流图 ]

驱动条件 y (10 通道) ──┐
                         ├──► 通道直接拼接 (11 通道) ──► Conditional UNet ──► 预测原图 x_0
加噪目标场 x_t (1 通道)  ──┘                                      ▲
                                                                  │
时间步长 t ──► 正余弦位置编码 ──► 2层 MLP ──► AdaGN 调制参数 (γ, β) ─┘

损失函数：基于测站有效掩码的加权 MSE 损失 (Masked MSE Loss)
反向采样：确定性 DDIM (Denoising Diffusion Implicit Model, η=0.0) 逆向去噪求解
物理闭环：推理完成后严格执行 Z-score 逆向反标准化变换，100% 还原物理量纲
```

### 3.1 前向加噪扩散过程 (Forward Diffusion Process)
扩散过程定义为一个离散时间马尔可夫链。给定初始纯净降水异常场 $x_0 \sim q(x_0)$，向数据中逐步添加微小高斯噪声：
$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t \mathbf{I})$$
其中 $\beta_1, \beta_2, \dots, \beta_T$ 为预设的方差调度序列。定义 $\alpha_t = 1 - \beta_t$ 和累乘项 $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$。

利用高斯分布的加和性，任意时刻 $t$ 的边缘概率分布可写为封闭形式：
$$q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) \mathbf{I})$$
据此，加噪样本 $x_t$ 可直接由重参数化采样得到：
$$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

本模型采用 Nichol & Dhariwal (2021) 提出的余弦方差调度（Cosine Beta Schedule），有效避免了线性调度在初始时刻和终止时刻信噪比突变的问题：
$$\bar{\alpha}_t = f(t) / f(0), \quad f(t) = \cos^2\left(\frac{t/T + s}{1 + s} \cdot \frac{\pi}{2}\right)$$
式中引入微小偏移量 $s=0.008$ 防止 $t=0$ 处 $\beta_t$ 趋于 0。

### 3.2 预测目标优化：样本预测 (Sample-prediction, $x_0$-prediction)
标准图像生成常用网络预测噪声 $\epsilon_\theta(x_t, t, y)$。但在强条件约束的气象降尺度任务中，驱动条件 $y$ 提供了极高比例的低频宏观动力学先验，信噪比变化剧烈。

当 $t \to T$ 时，$\bar{\alpha}_t \to 0$。若使用噪声预测，逆向反算重构原图需通过：
$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon_\theta}{\sqrt{\bar{\alpha}_t}}$$
分母 $\sqrt{\bar{\alpha}_t}$ 极小，噪声预测的一点点残差都会被放大数十倍，引发数值发散。

因此，`HydroDiff` 将预测目标配置为直接预测真实场（`prediction_type="sample"`）：
$$\hat{x}_0 = \mathcal{M}_\theta(x_t, t, y)$$
损失函数直接度量预测降水与真实降水的物理偏差。预测得到的 $\hat{x}_0$ 随时处于受约束的物理边界内，训练稳定性与拟合速度大幅提升。

### 3.3 掩码损失函数 (Masked Loss Function)
为排除非研究区无效网格的干扰，模型采用空间掩码加权的均方误差损失：
$$\mathcal{L}(\theta) = \mathbb{E}_{t, x_0, \epsilon} \left[ \frac{\sum_{i=1}^H \sum_{j=1}^W \left(\mathcal{M}_\theta(x_t, t, y)_{i,j} - x_{0, i,j}\right)^2 \cdot M_{i,j}}{\sum_{i=1}^H \sum_{j=1}^W M_{i,j} + \epsilon_{\text{eps}}} \right]$$
其中 $\epsilon_{\text{eps}} = 10^{-8}$ 防止除零，损失梯度完全集中在拥有真实气象测站的陆地区域。

### 3.4 逆向去噪采样：确定性 DDIM (Denoising Diffusion Implicit Models)
推理阶段采用 Song et al. (2020) 提出的非马尔可夫扩散隐式采样模型（DDIM）。该模型与训练时的马尔可夫前向边缘分布 $q(x_t | x_0)$ 完全一致，但允许在逆向过程中跳步采样。

对于加速采样的离散时间子序列 $\tau_1, \tau_2, \dots, \tau_S$（例如从 1000 步中均匀抽取 $S=50$ 步），令随机扰动系数 $\eta = 0.0$ 实现确定性微分方程（Probability Flow ODE）采样：
$$x_{\tau_{i-1}} = \sqrt{\bar{\alpha}_{\tau_{i-1}}} \hat{x}_0 + \sqrt{1 - \bar{\alpha}_{\tau_{i-1}}} \hat{\epsilon}_{\tau_i}$$
其中导出的等效预测噪声为：
$$\hat{\epsilon}_{\tau_i} = \frac{x_{\tau_i} - \sqrt{\bar{\alpha}_{\tau_i}} \hat{x}_0}{\sqrt{1 - \bar{\alpha}_{\tau_i}}}$$
该采样方式确保了从同一确定性噪声初始值出发时，输出结果严格唯一可复现，且完全摆脱随机相消导致的集合过平滑。

### 3.5 条件 UNet 网络结构设计
`ConditionalUNet` 采用现代化的对称式编码器-解码器架构：
1. **通道直接拼接**：
   $$h_{\text{in}} = \text{Concat}([x_t, y], \text{dim}=1) \in \mathbb{R}^{B \times (1 + 10) \times H \times W}$$
   低分辨率驱动条件 $y$ 与扩散潜变量 $x_t$ 在每个网格坐标上一对一严格对齐，天然保证空间局部平移等变性。
2. **正余弦时间嵌入与 MLP 投射**：
   标量时间步 $t$ 先经过频率尺度缩放的正弦/余弦函数编码为基向量，再输入由 `Linear -> SiLU -> Linear` 构成的 MLP，映射到 $D_{\text{time}} = 256$ 维的时间嵌入特征向量 $e_t$。
3. **自适应组归一化残差块 (AdaGN ResBlock)**：
   每个残差块内部包含两层 $3 \times 3$ 卷积与自适应组归一化层（GroupNorm, 8组）。时间嵌入向量 $e_t$ 经线性投影分解为无偏尺度参数 $\gamma \in \mathbb{R}^{C}$ 与平移参数 $\beta \in \mathbb{R}^{C}$，在特征空间注入时间步语义：
   $$h' = \text{GroupNorm}(h) \odot (1 + \gamma) + \beta$$
4. **对称跳跃连接与最近邻采样**：
   编码阶段通过步长为 2 的卷积进行下采样；解码阶段采用最近邻插值（Nearest Interpolation）配合 $3 \times 3$ 卷积进行空间尺度恢复，彻底避免转置卷积常见的棋盘伪影（Checkerboard Artifacts）。

### 3.6 严密的数据标准化闭环管道
为保证物理量纲的完全闭环，数据预处理与后处理采用严格的掩码统计规则：
1. **统计阶段**：仅提取有效区域内数值计算全局均值 $\mu$ 与标准差 $\sigma$：
   $$\mu = \frac{1}{\sum M} \sum_{M_{i,j}=1} x_0^{(i,j)}, \quad \sigma = \sqrt{\frac{1}{\sum M} \sum_{M_{i,j}=1} (x_0^{(i,j)} - \mu)^2}$$
2. **标准化阶段**：
   $$x_{0, \text{norm}}^{(i,j)} = \begin{cases} \dfrac{x_0^{(i,j)} - \mu}{\sigma}, & M_{i,j} = 1 \\ 0.0, & M_{i,j} = 0 \end{cases}$$
3. **后处理反标准化阶段**：DDIM 逆向去噪输出 $\hat{x}_{0, \text{norm}}$ 后，执行精准逆变换还原物理降水单位：
   $$\hat{x}_{0, \text{physical}}^{(i,j)} = \begin{cases} \hat{x}_{0, \text{norm}}^{(i,j)} \cdot \sigma + \mu, & M_{i,j} = 1 \\ \text{NaN}, & M_{i,j} = 0 \end{cases}$$

---

## 4. 专业技术词汇详释清单 (Comprehensive Technical Glossary)

为了确保工程与研究人员对本报告中涉及的专业术语有清晰透彻的理解，现对本架构中所有关键核心概念进行详细梳理与学术诠释：

| 序号 | 技术术语 (中/英) | 学术定义与深入技术解析 |
|---|---|---|
| 1 | **空间降尺度<br>(Spatial Downscaling)** | 气象与气候学中的经典反问题。通过动力学方法（区域气候模式）或统计/机器学习模型，将网格粗糙、空间分辨率低的气象要素场（如 $1^\circ \times 1^\circ$）重建转换为包含局部地形与陆表非均质性影响的高分辨率网格场（如 $0.1^\circ \times 0.1^\circ$）。 |
| 2 | **生成式扩散概率模型<br>(Diffusion Probabilistic Models, DPM)** | 一类基于非平衡热力学理论的深度生成模型。其前向过程通过参数固定的马尔可夫链向真实数据分布中逐步添加微弱高斯扰动，直至其演变为纯白噪声；其逆向过程训练一个深度神经网络学习每一步的条件转移概率，从而实现从随机高斯噪声中可逆合成高质量样本。 |
| 3 | **通道拼接<br>(Channel Concatenation)** | 在多维张量操作中，沿特征通道维度（Channel Dimension）对两个或多个空间分辨率相同的特征图进行对齐堆叠（如将 1 通道加噪图与 10 通道条件场堆叠为 11 通道张量）。此方法能够严格保留各输入变量在空间网格上的局部对应关系，具有平移等变性。 |
| 4 | **跨注意力机制<br>(Cross-Attention Mechanism)** | 变换器（Transformer）模型中用于融合两个异构序列信息的注意力计算结构。查询向量（Query）来自主任务特征，键（Key）和值（Value）来自辅助条件序列。该机制适用于非对齐、全局语义引导任务（如文本生成图片），但在空间网格密集对齐任务中易破坏局部拓扑空间结构。 |
| 5 | **去噪扩散隐式模型<br>(DDIM, Denoising Diffusion Implicit Models)** | 由 Jiaming Song 等人于 2020 年提出的扩散采样加速理论。它构建了一类具有非马尔可夫前向过程但边缘分布与 DDPM 相同的高斯扩散模型。其逆向过程可配置为确定性采样（$\eta=0$），仅需 20~50 步离散步即可求解反向常微分方程，采样速度相比传统 DDPM（1000步）提升数十倍。 |
| 6 | **余弦方差调度<br>(Cosine Beta Schedule)** | 用于控制前向扩散各步方差 $\beta_t$ 大小的衰减曲线。传统线性调度（Linear Schedule）在加噪后期对图像破坏过快，而余弦调度使累乘信噪比 $\bar{\alpha}_t$ 沿着余弦半周缓慢下降，避免信息过早被白噪声完全抹除，能显著改善深层语义的学习效率。 |
| 7 | **样本预测目标<br>(Sample-prediction, $x_0$-prediction)** | 扩散模型中去噪网络的目标定义方式。传统的“噪声预测”（$\epsilon$-prediction）要求模型预测当前步添加的高斯噪声 $\epsilon$；而“样本预测”直接令网络输出最终的无噪样本 $\hat{x}_0$。在强驱动条件约束的降水降尺度任务中，样本预测避免了小 $\bar{\alpha}_t$ 时的除零发散，收敛更稳定。 |
| 8 | **分类器自由引导<br>(Classifier-Free Guidance, CFG)** | 由 Ho & Salimans 于 2021 年提出的一种平衡生成样本多样性与条件一致性的采样技术。训练时以一定概率随机丢弃条件（即训练无条件模型），推理时通过将条件预测噪声与无条件预测噪声沿差值方向进行线性外推放大。若模型未接受无条件训练，强行引入 CFG 会导致严重的分布外异常与极性翻转。 |
| 9 | **条件丢弃<br>(Condition Dropout)** | 为使模型具备 CFG 引导能力而在训练循环中引入的正则化操作。通常设置 10%~20% 的固定概率，在训练前向传播时将输入条件置为预定义的空掩码或全零向量，强制模型在同一套权重下兼顾纯无条件生成与有条件生成。 |
| 10 | **分布外输入<br>(Out-of-Distribution, OOD)** | 指测试或推理时输入给神经网络的数据样本，其统计分布、数值边界或结构模式显著偏离了模型在训练阶段所见到的先验训练集分布。OOD 输入会导致深度神经网络产生极度自信但完全错误的病态输出。 |
| 11 | **自适应组归一化<br>(AdaGN / FiLM Modulation)** | 自适应特征调制机制（Feature-wise Linear Modulation 在 GroupNorm 上的实现）。网络根据外部特征（如扩散时间步 $t$）通过线性投影生成通道维度的缩放因子 $\gamma$ 和平移因子 $\beta$，动态缩放归一化后的隐层特征图，实现外部时间条件对主干卷积特征的高效注入。 |
| 12 | **组归一化<br>(Group Normalization, GroupNorm)** | 介于层归一化（LayerNorm）与实例归一化（InstanceNorm）之间的一种通道维度局部归一化技术。将通道划分为若干组并在每组内部计算均值和方差。其归一化行为与批处理样本大小（Batch Size）无关，完美规避了气象大网格在显存受限、Batch Size 极小时批量归一化（BatchNorm）统计量失真的问题。 |
| 13 | **异常相关系数<br>(ACC, Anomaly Correlation Coefficient)** | 气象与水文学中评估空间预报技巧最核心的客观指标。它度量了预报要素空间距平场与观测要素空间距平场之间的皮尔逊相关系数（Pearson Correlation），取值范围在 $[-1, 1]$ 之间。ACC 越接近 1.0，表明模型对高压脊、低压槽和强雨带等空间动力形态的抓取越精准。 |
| 14 | **均方根误差<br>(RMSE, Root Mean Squared Error)** | 衡量预测场与观测场绝对物理幅度偏差的经典范数指标。通过对空间各测站或网格误差平方平均后再开方计算得到，单位与原始降水物理量（如 mm 或标准化距平）完全一致。 |
| 15 | **极性翻转<br>(Polarity Reversal)** | 气象时空场生成过程中出现的一种病态预测现象。即模型输出了与真实天气系统在空间形态上高度相似但正负号完全相反的降水异常分布（例如将原本暴雨的正异常区域生成为严重偏旱的负异常），导致 ACC 指标跌入大负数。 |
| 16 | **平移等变性<br>(Translation Equivariance)** | 空间卷积神经网络的核心数学性质。若输入空间场平移了 $(\Delta x, \Delta y)$，经过网络处理后的输出特征图也严格以相同的位移 $(\Delta x, \Delta y)$ 发生平移。该特性对于天气系统在欧几里得网格上的平流运动至关重要。 |
| 17 | **过平滑问题<br>(Over-smoothing)** | 传统判别式回归网络（如在 $L_2$ Loss 监督下的深度 CNN）在面对未来可能的多模态概率分支时，输出各可能解在欧几里得距离下的平均值，表现为空间场平滑模糊、抹去极值中心、无法再现对流尺度暴雨强度的固有缺陷。 |

---

## 5. 第一步实验设计、验证结果与审计

### 5.1 实验环境与数据配置
- **执行宿主环境**：Windows / CUDA 12.x / Python 3.11 (`nc` conda 虚拟环境)
- **计算设备**：NVIDIA Tesla V100-SXM2-32GB (`cuda:0`)
- **观测数据源**：`E:\Hydro_Workspace\cache\U_Net_3D\station_observations\hr_observations_ref1994_2010.npz`（基于 1994–2010 固定参考期构建的高分辨率地面站点插值降水距平，提取前 2 个样本 `1994-01` 与 `1994-02`）
- **低分辨率驱动数据源**：`E:\Hydro_Workspace\cache\HydroDiff\lr_ecmwf_lead0_raw.npz`（由原始 `MODESv21_ecmwf_seas51` NetCDF `time=0` Lead-0 10 通道场经双线性空间插值至观测网格；在 2 样本过拟合测试中仅在所选 2 个样本内部执行逐通道 Z-score 标准化，避免单月气候态减除导致条件退化为零）
- **空间切片选择**：中心区域 $[16:80, 32:96]$，空间大小 $64 \times 64$（有效地面测站网格覆盖率 **86.1%**）
- **模型规模**：`ConditionalUNet`（基通道数 64，倍率 `[1, 2, 4]`，残差块 2），可训练参数量 **12,534,785**
- **扩散参数**：时间步长 $T=100$，余弦方差调度，目标预测类型 `sample`
- **优化器参数**：AdamW，初始学习率 `5e-4`，余弦退火学习率调度（最低 `1e-6`），优化步数 2000 步
- **执行命令**：
  ```powershell
  & "C:\Users\fired\anaconda3\envs\nc\python.exe" "d:\HydroSynth\HydroDiff\sanity_check.py"
  ```

### 5.2 训练动态与收敛性分析
在 2000 步高频梯度迭代中，损失函数呈现出平滑且稳定的单调收敛轨迹：

```text
[优化过程记录]
Step [0001/2000] - Loss: 1.000000 | LR: 4.999997e-04
Step [0250/2000] - Loss: 0.100010 | LR: 4.810079e-04
Step [0500/2000] - Loss: 0.013679 | LR: 4.269231e-04
Step [0750/2000] - Loss: 0.000907 | LR: 3.459795e-04
Step [1000/2000] - Loss: 0.000314 | LR: 2.505000e-04
Step [1250/2000] - Loss: 0.000161 | LR: 1.550205e-04
Step [1500/2000] - Loss: 0.000116 | LR: 7.407686e-05
Step [1750/2000] - Loss: 0.000164 | LR: 1.999206e-05
Step [2000/2000] - Loss: 0.000150 | LR: 1.000000e-06
```
损失从初始纯高斯状态的 1.000000 快速下降至 **0.000150**，网络在无泄漏条件下精确吸收并记住了条件通道与目标降水之间的空间映射关系。

### 5.3 DDIM 逆向去噪与指标定量审计
利用保存的模型权重在固定初始高斯随机噪声（`seed=42`）下，执行 50 步确定性 DDIM 逆向采样（$\eta=0.0$），并经由 Z-score 逆向反标准化映射至物理量纲。

定量评测结果对比如下表所示（详见 `E:\Hydro_Workspace\results\HydroDiff\sanity_check\logs\sanity_check_metrics.json`）：

| 指标维度 | 评估参数 | 真实真值 (Ground Truth) | 模型重建值 (Reconstructed) | 达标判据 | 实验状态 |
|---|---|---|---|---|---|
| **相关性** | 空间异常相关系数 (ACC) | 1.0000 | **1.0000** (`0.999966`) | $\ge 0.95$ | **极佳 (完美对齐)** |
| **误差范数** | 均方根误差 (RMSE) | 0.0000 | **0.0066** (`0.006564`) | $\le 0.05$ | **极佳 (微量级)** |
| **空间一阶矩** | 空间均值 (Mean) | -0.3292 | **-0.3295** | 偏差 $< 1\%$ | **严格吻合** |
| **空间二阶矩** | 空间标准差 (Std) | 0.7895 | **0.7889** | 偏差 $< 1\%$ | **严格吻合** |
| **物理保真度** | 振幅比 (Recon/GT Ratio) | 1.0000 | **0.9992** | $1.00 \pm 0.02$ | **彻底解决量纲漂移** |
| **最大点位误差** | 最大绝对误差 (Max Abs Error) | 0.0000 | **0.0401** | $< 0.1$ | **高精度还原** |
| **优化指标** | 最终训练损失 (Final Loss)| - | **0.000150** | $< 0.001$ | **彻底收敛** |

### 5.4 可视化多联图空间场分析
生成的重构验证图文件位于 `E:\Hydro_Workspace\results\HydroDiff\sanity_check\figures\sanity_check_reconstruction.png`：

```
[ 图 1：HydroDiff 5 联图逆向去噪与误差分布可视化 ]
┌─────────────────┬─────────────────┬─────────────────┬─────────────────┬─────────────────┐
│  Ground Truth   │ Driving Cond 0  │ Initial Noise   │ DDIM Recon x0   │ Abs Error Map   │
│ (真实观测真值)  │ (无泄漏粗场条件)│ (初始随机噪声)  │ (DDIM 重建结果) │ (全域绝对误差)  │
│ Mean=-0.33      │ Coarse precip   │ Pure Gaussian   │ ACC=1.0000      │ Max Err=0.0401  │
│ Std=0.79        │ Z-scored field  │ noise x_T       │ RMSE=0.0066     │ Near Zero White │
└─────────────────┴─────────────────┴─────────────────┴─────────────────┴─────────────────┘
```
- **子图 1 (Ground Truth Observation)**：展现了研究子区域真实站点插值降水距平分布及有效测站陆海掩码轮廓。
- **子图 2 (Driving Condition Channel 0)**：来自 `lr_ecmwf_lead0_raw.npz` 的粗分辨率 ECMWF SEAS5 Lead-0 降水通道（仅在 2 样本内标准化）。
- **子图 3 (Initial Pure Noise $x_T$)**：DDIM 反向去噪采样的起点，展示均值为 0、方差为 1 的高斯白噪声。
- **子图 4 (DDIM Reconstructed $\hat{x}_0$)**：经过 50 步反向常微分迭代重构出的高精度降水距平场，与真值在空间模态与振幅上高度吻合（`ACC = 1.0000`, `Amplitude Ratio = 0.9992`）。
- **子图 5 (Absolute Error Map)**：全场绝对残差分布图，最大点位绝对残差仅为 **0.0401**。

---

## 6. 结论与后续演进路线 (Roadmap for Next Steps)

### 6.1 第一步结论
第一步极简过拟合与重建验证在数学自洽性、工程闭环性、物理尺度保持与无泄漏数据合规性四个层面均已完成验证：
1. **数学自洽**：证明了通道拼接条件 UNet 配合样本预测（$x_0$-prediction）在固定样本过拟合记忆测试中具有收敛保证与高保真重构能力（注意：2 样本过拟合仅用于验证网络与扩散引擎的正确性，不代表样本外泛化能力）。
2. **尺度闭环**：证明了严格的 Z-score 掩码数据管道彻底终结了此前需乘以 0.02 的幅度缩放灾难。
3. **工程合规**：所有日志、图表与检查点无缝对接 `utils.paths`，代码仓库 `d:\HydroSynth\HydroDiff` 保持高度纯净。

### 6.2 第二步与第三步演进规划
- **第二步：全域无泄漏时空切分与批处理数据管道**
  - 按严格时间顺序切分 366 个月（Train: `1994-01..2018-07` 共 292 月；Val: `2018-08..2021-07` 共 36 月；Test: `2021-08..2024-09` 共 38 月），全部 LR/HR 气候态与归一化统计量严格限定在训练集内部提取，并通过未来扰动不变性审计。
  - 支持全流域空间网格对称填充（从 $120 \times 140$ 填充为 $128 \times 144$ 整图输入）与残差先验分解。
- **第三步：全数据集训练、验证监控与多成员集合评估**
  - 在主训练循环中以验证集确定性 DDIM 采样跟踪泛化性能并触发早停机制。
  - 在独立测试集上生成 $K=10$ 成员集合预测，并与零异常基线、原始粗分辨率场（Raw LR Ch0）及训练集线性校准基线（Train OLS Prior）进行严格对等比较。
