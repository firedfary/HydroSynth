# Agent Workspace Rules

- Unless explicitly requested otherwise by the user, all Python scripts/commands must be executed using the `nc` Python virtual environment (`D:\venvs\nc\Scripts\python.exe`).
- Put all project-related literature/reference materials in `D:\HydroSynth\ref` by default, including Zotero exports, BibTeX/RIS files, PDFs, notes, literature reviews, and other non-code reference artifacts. The `ref` folder is intentionally not tracked by git to avoid uploading these materials to GitHub.

# Data & Workspace Architecture Rules (数据与工作空间管理规范)

- **代码仓库纯净原则**：代码仓库（`d:\HydroSynth`）必须保持纯净，仅存放代码、配置文件和文档。严禁在子项目文件夹内落盘生成原始数据、中间缓存（`cache/`）、模型权重（`.pt`/`.pth`）、日志（`logs/`）或实验结果（`results/`）。
- **统一路径调度规范 (`utils.paths`)**：所有子项目（如 `HydroGraph_S2S`、`FNO`、`U_Net_3D` 等）必须通过 `from utils.paths import SubprojectPaths` 动态解析路径：
  - 缓存目录：统一使用 `paths.cache_dir`（自动派生至 `<HYDRO_WORKSPACE>/cache/<子项目名>/`）。
  - 实验产物：统一使用 `paths.get_exp_dir("<exp_name>")`（自动派生至 `<HYDRO_WORKSPACE>/results/<子项目名>/<exp_name>/`，并自动创建 `checkpoints/`、`figures/`、`logs/`）。
  - 共享原始数据：统一通过 `paths.get_raw_data("<filename>")` 或 `.env` 环境变量引用，禁止修改原始数据。
- **环境配置解耦**：所有数据盘根路径统一在根目录 `.env` 中配置（如 `HYDRO_WORKSPACE`、`HYDRO_DATA_DIR`），严禁在 Python 源代码中硬编码本地绝对路径。

# Desktop Research & Document Asset Rules (桌面科研资产与文档流转规范)

- **核心资产库根路径**：所有学术论文、PPT 汇报、外审材料及调研报告的唯一桌面落盘中枢为 `C:\Users\fired\OneDrive\Desktop\文献与汇报\`。
- **严密二级拓扑架构**：
  - `01_外部文献与审稿/`：收纳所有精读的外部顶刊文献、课程研讨课件、阅读笔记，以及作为审稿人（Reviewer）进行同行评议的送审手稿与审稿意见。
  - `02_自研课题与论文/`：收纳课题组自主研发的所有课题资产（手稿初稿与演进、答辩与学术交流 PPT、基金与开题申报书、论文专用图表等）。
- **根目录纯净度红线**：`文献与汇报` 根目录及 `01`、`02` 下严禁散落孤立文件，所有文档必须严格归入具体课题/专题子目录中。未分类草案统归 `02_自研课题与论文/临时草稿与备份/`。

# Academic Paper & PPT Storage Rules (论文与演示文稿落盘禁忌)

- **代码仓库绝对纯净**：严禁在 `d:\HydroSynth` 或任何子项目代码目录下生成或保存学术论文手稿（`.docx`/`.tex`/`.pdf`）及汇报演示文稿（`.pptx`）。代码仓库仅保留纯净代码、配置文件与工程级纯技术文档。
- **自动对齐课题路径**：
  - 生成自研论文手稿、章节初稿、修改稿：直接落盘于 `C:\Users\fired\OneDrive\Desktop\文献与汇报\02_自研课题与论文/<对应自研课题>/`（涉及多版本演进的，归入其子目录 `手稿演进历程/`）。
  - 生成汇报与答辩演示文稿：自研成果汇报落盘于 `02_自研课题与论文/<对应自研课题>/`；外部文献分享或课程汇报落盘于 `01_外部文献与审稿/<对应专题>/`。

# Figure Dual-Preservation & Synchronization Rules (论文配图双重归档规范)

- **实验产物可复现性归档**：所有代码运行、模型评估输出的原生图像与图表，必须按 `utils.paths` 规范保存在实验产物路径 `<HYDRO_WORKSPACE>/results/<子项目名>/<exp_name>/figures/` 中，以保证实验记录完整与可复现。
- **论文配图自动桌面同步**：凡是选定用于学术论文、工作汇报或答辩 PPT 的配图，在生成或确定使用时，**必须同时复制一份**至桌面对应的自研课题文件夹中保留备份：
  - 目标路径：`C:\Users\fired\OneDrive\Desktop\文献与汇报\02_自研课题与论文/<对应自研课题>/figures/`（若配图数量较少或为单张核心流程图/架构图，亦可直接存放在该课题根目录下）。
- **图表格式与清晰度**：论文配图必须采用高清无损格式，优先保存矢量格式（`.svg`、`.pdf`）或高分辨率光栅图（`.png`，$\ge 300\text{ DPI}$），图名需反映学术内涵（如 `spatial_taylor_diagram.png` 或 `空间相关系数对比图.png`）。

# Figure & Slide Design Rules (配图与幻灯片设计总则)

- **强制调用技能**：任何 PPT 幻灯片、论文配图的创建、重绘、配色或版式修改，必须先调用 `research-visual-design` 技能（项目内路径 `.claude/skills/research-visual-design/SKILL.md`）。该技能中的问题—方案对照表、配色/色标/地图规范、事实核对与 QA 清单对本仓库具有约束力。
- **本仓红线（技能已详述，此处只列不可妥协者）**：
  - 配色按角色分配：基线灰、对照蓝紫、最终模型玫红 `#C8467E`；同一模型全文同色；原始马卡龙浅色不得直接填充主数据，第二指标用浅底 + 深色纹理。
  - 色标：降水距平保留 `BrBG`；技巧/相关/差值场使用深端—白—深端对称发散色标；非负归因量用白→玫红；同量纲子图共用一个色标。
  - 中国地图：国界深、省界浅；域外陆地浅灰、海洋白；保留南海小图；显著性必须在图上可见；统计量放图内而非标题。
  - 振幅诚实：不得用逐图归一化、截断或非线性色阶让弱振幅预报“看起来”与观测同等强度；若采用，必须在图内标注原始 RMS、色标与图注中说明。
  - 文字：期刊配图不加整图大标题；模型显示名禁用 `Flagship`、`Causal`、`Confirmatory`。
  - 落盘：重绘图写入新目录（`figures_<风格>修订`、`<exp>_v2`），不覆盖已投稿版本，并同时满足双重归档规范。
- **不要在本文件里继续展开细节**：新增或修改规则时改技能文件；AGENTS.md 只保留触发条件、红线和指向。

# Academic Paper Writing & Formatting Rules (学术论文写作与排版规范)

## 1. Word 手稿基础排版红线
- **正文文本格式**：正文字体统一使用 **Times New Roman**（中英文混排中仅中文使用宋体，严禁混用微软雅黑等非学术字体），字号为 **小四号（12 pt）**，**二倍行距**（`w:line="480"`, `w:lineRule="auto"`），**首行缩进 2 字符**（`w:firstLineChars="200"`, `w:firstLine="480"`），两端对齐，使用 `Normal`（正文）样式。
- **图片排版规范**：所有插图所在段落必须使用 **“正文”（`Normal`）** 样式，**居中对齐**（`w:jc="center"`），环绕文字必须选择 **嵌入型（`wp:inline`）**，严禁使用浮动锚定（`wp:anchor`）；**严禁保留段落标记**（如 Word 左侧显示方形黑点的 `w:keepNext`、“段中不分页”或多余段前/段后间距、首行缩进），段落属性仅保留居中对齐（`<w:jc w:val="center"/>`）。
- **数学公式规范**：所有独立编号公式以及正文中涉及分式、根号、求和、算子、上下标组合或矩阵的数学表达式，**必须使用 Word 原生公式（OMML，`<m:oMath>`）**（推荐通过 Office 自带 `MML2OMML.XSL` 将 MathML 转换生成），严禁以普通文本拼接 Unicode 符号代替；独立编号公式采用居中制表位放置公式本体、右对齐制表位放置公式编号（如 `(1)`）。

## 2. 内容严谨性、可复现性与语言自查清单（审稿防质疑准则）
- **严禁残留审稿回复语言**：正文中不得出现 `Reviewer #1`、`addressing Reviewer concerns` 等审稿回复措辞；所有补充分析与对照实验须改写为客观的科学动机陈述。
- **表内差值方向与舍入一致性**：同表相邻差值列（如 `ΔdACC`、`ΔMSEmm`）必须保持统一的方向定义（如统一按 `A − B` 计算），并在列名或表注中明示正负号物理意义；若差值或百分比由未舍入均值算得（与展示的 4 位小数存在 `±0.0001` 或 `0.1%` 尾差），须在表注或正文明确说明。
- **跨表/跨节数值、模型、区域与窗口严格对应**：引用指标数值时必须明确标注对应模型（避免将子模型成绩与集成模型混淆）、空间范围（严格区分全国指标与子区域如华南 `South China` 区域指标，严禁并列混淆）、评估窗口（如 `107m` 3-fold vs `128m` 4-fold）、季节划分口径（如 `MJJAS` vs `Warm AMJJAS`、`Cold ONDJFM`）及指标空间定义（如物理量空间 `MSESS` vs 标准化 `√P` 空间 `dMSESS`），严禁无标注混用或跨节口径不一致；括号内多组模型对比方向必须与主句主语保持一致并同时给出对照双方数值。
- **严禁表格反驳正文排名断言与样本量区间虚标**：正文总结排名时须逐列核对汇总表，若某模型仅在部分指标居首而在其余指标排第二或第三，严禁笼统称“全部指标最强”；各折/季节训练样本量区间须完整覆盖第一折至最后一折的实测样本数（如 `~118–174`）；倍数描述（如 `3.92×`）应如实表述为 `about 3.9-fold`。
- **禁止选择性报告（正反证据并列披露）**：独立盲测期或消融实验中的负面或中性结果（如盲测窗口空间 `dACC` 低于基线、去海洋输入后全季均值略高于完整模型）必须在摘要、正文及结论中诚实并列披露，并给出物理解释。
- **统计检验口径一致与慎用不显著及因果结论**：方法节声明的检验方向（如双侧 Wilcoxon / block-bootstrap）须与结果节一致；`p > 0.05` 的非显著差异严禁表述为“退化/证实因果”，应客观表述为“方向一致但统计不显著（n.s.）”；慎用 `verify`、`establish`、`confirm`、`operational` 等强断言动词；仅基于历史时序约束与扰动检验时，优先使用 `issue-time-constrained`、`non-anticipative` 或 `permutation controls`，避免滥用 `causal`。
- **数学近似、参数匹配与实验边界诚实表述**：使用气候学方差替代条件方差的 Jensen 纠偏须表述为 `climatological-variance Jensen correction`（不得称 `exact/unbiased`）；参数量存在 ~10% 差异的基线应表述为 `approximately parameter-matched`（不得称 `strictly capacity-matched`）；压缩倍率、研究区裁剪范围（区分宽域裁剪框 `0°–60°N` 与实际陆地格点掩膜）、缺测月份与上游文件的一一对应原因、滞后判定时点（如 `M − 2` Niño3.4）及混合方差缩放步骤均须前后一致且无矛盾。
- **指标清单、自定义量与训练细节闭环**：方法节列出的所有指标（如 `MAE`、`ACC_SPI`、`ACC_log1p`）均须在表格或正文中报告数值；自定义缩写与术语（`d` 前缀、`dMSESS`、`amp_ratio`、`Gain/Spread`、各变量组内正交 PC、高斯平滑格点/度数、多种子集合划分、分模块 `weight_decay` 与正则权重系数来源）须首次定义并保持模型名称全局统一（必要时在表注给出简称—图例映射）；避免 `IOD Dipole`、`increases by +62.6%` 等语义重复。
- **学术语态去浮夸与排版符号统一**：杜绝营销式或夸张修辞（如 `Flagship`、`catastrophic`、`ultra-compact`、`truly fair`、`candid`、`severe pitfalls` 及高频滥用 `strictly`）；全篇统一使用 Unicode 负号（`−`，U+2212）、规范上标单位（`mm month⁻¹`）及连接号（`–` vs `-`）；拆分 60 词以上超长句，消除摘要与 Highlights 的逐字重复；逐项核对作者上标、通讯作者脚注、基金号格式（`Grant Nos.`）及 `References` 标题规范。

# Naming Conventions & Organization Discipline (命名规范与条理化纪律)

- **20 字符长度红线（铁律）**：所有新建的文件夹名称以及非代码文件（Word 文档、PPT、PDF、说明文档）的 BaseName（不包含扩展名），**严格限制在 20 个汉字/字符以内**。
- **语义化命名称谓**：必须以简明能代表模型名称、核心方法或主要贡献的方式命名，严禁使用“新建文稿”、“草稿”、“ppt1”或自动时间戳长哈希。
- **多版本演进规范**：手稿修改过程必须具有可追溯性，统一采用 `课题名演进N_阶段说明.docx`（如 `ReMAP演进1_Stacking初稿.docx`）的标准命名结构。

# Work Report Rules

- Work Report Path: `C:\Users\fired\OneDrive\Desktop\工作汇报.docx`.
- Work Report Style: Strictly follow the academic, objective, and third-person narrative style of the previous reports.
- Text Formatting: All written text in paragraphs and tables must be plain text. Do NOT use bold, italics, custom colors, or other special text formatting in Word.
- Tables and Figures: Tables should use the standard Word "Table Grid" style with plain text. Figures should be added as inline pictures with captions (e.g., "图1 ...").
- Plan-First Workflow: Always present the proposed draft text, tables, and images in the implementation plan first. Wait for the user's explicit approval before modifying the original `.docx` file.
- 数值精度：所有数据如无特殊说明均须保留两位小数，包括表格中的数据。

# PPT Generation Rules (演示文稿视觉与结构化设计规范)

- **画布尺寸**：生成 PPT 时统一使用标准 16:9 宽屏画布（13.333 × 7.5 英寸 / 33.867 × 19.05 cm / 960 × 540 pt / 1280 × 720 px）。
- **底色与基调**：纯白底色（`#FFFFFF`），主板采用现代扁平卡片化（Card-based Modular UI）设计，严禁无结构的整页大文本框。
- **排版推荐工作流**：优先推荐使用 `ppt-master` 技能或基于 1280×720 SVG 的组件化渲染流程编译为 PPTX，确保容器阴影、圆角、标签对齐的像素级工业质感。
- **落盘路径约束**：严禁保存在代码仓库中，必须直接落盘于桌面上对应的项目文件夹（自研成果存入 `02_自研课题与论文/<对应课题名>/`，外部文献/课程汇报存入 `01_外部文献与审稿/<对应专题名>/`）。
- **单页文字预算红线（铁律）**：
  - 中文汇报：单页正文字数严格控制在 **250~350 汉字** 以内（不含图表标注与页脚）。
  - 英文汇报：单页正文字数严格控制在 **70~110 单词** 以内。
  - 单条 Bullet 长度红线：单条要点严禁超过 2 行（中文 ≤ 25 字，英文 ≤ 14 词）。
- **动宾/结论先导结构**：严禁出现整段自然语言解释、大段背景叙述或教科书式长句。必须采用 `【核心结论/关键技术】+ 简短论据/数据支撑` 的凝练格式，关键参数与对比数据加粗高亮。
- **信息图表化优先原则（拒绝纯文字铺开）**：任何单页幻灯片必须拥有明确的视觉重心（Visual Anchor）：
  - 凡对比必作表/图：多模型性能对比、消融实验一律使用“高对比度表格”或“原生矢量柱状图/折线图”呈现，禁止以列表文字念数据。
  - 凡机制必作流程轴/公式卡片：算法流程、海-云-气物理演变一律使用“带箭头流转卡片组”或“独立公式高亮胶囊”表达。
  - 核心指标必作 KPI 看板：突出关键成果时，必须提取大字号（28~36pt）彩色加粗数字徽章（如 `+107.80% ACC`、`p=99.60%`）。
- **版式细则统一走技能**：卡片版式、字体字号、KPI 看板与图表现代化规范见 `research-visual-design` 技能，本节不再重复。
- **多渠道图表资产自动装配流水线**：严禁在无图时退化为纯文本，按以下优先级装配：
  1. 第一优先级（课题原生图库）：主动检索桌面 `02_自研课题与论文/<课题>/figures/` 中已沉淀的高清实验评估图、架构图、Taylor 统计图。
  2. 第二优先级（手稿嵌入图提取）：若桌面存在相关课题 `.docx` 手稿，自动解压其 `word/media/` 提取高分辨率论文图。
  3. 第三优先级（原生代码矢量图）：性能时效对比、参数消融、技术路线图，直接在代码中生成原生 SVG/矢量形状与表格。
  4. 第四优先级（Nano Banana 概念生图）：仅在缺乏物理机制示意图或需要宏观科学概念封面图时，调用 `generate_image` 绘制简约学术插图。

# TECHNICAL_REPORT & TECHNICAL_DOCUMENTATION Rules

- 用语要学术化但是要足够详细，所有的技术词汇要详细解释，从概念开始逐步深入，要让外行人也能听懂。
- 模型架构讲解要格外非常详细，包括用到了哪些数据、数据如何输入输出、模型结构是怎么样的等所有概念
- 涉及到具体的操作步骤请给出命令或代码，每一个动作要给出如何分析问题、对应的思路
- 对于模型中的一些做法要给出具体的场景作为案例，说明其作用和效果。
