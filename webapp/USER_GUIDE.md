# ImmeDIAte Web 使用说明（v1）

**ImmeDIAte Web** 是面向 `RT-GPU-DIA (v2.2)` 引擎的离线 Web 工作台，聚焦 **队列结果浏览、定量矩阵分析、双层色谱可解释性核验** 以及 **轻量化文件夹搜库 / 零重读重定量**。

所有计算均在本地运行（零云端上传、断网实验室可用），不改动核心 DIA 搜库引擎代码，未来也可直接嵌入多仪器质谱平台。

---

## 一、如何启动与访问

### 1. 本机快速体验（含内置 12-run 演示队列）
```bash
# macOS / Linux
webapp/.venv/bin/python webapp/start_immediate_web.py --port 8080 --demo
```
启动后在浏览器打开：`http://127.0.0.1:8080`

### 2. Windows GPU 工作站常驻（局域网访问 + 加载真实队列）
```bat
python webapp\start_immediate_web.py --host 0.0.0.0 --port 8080 --cohort D:\dia_cohorts\my_cohort_output
```
启动后终端会打印本机地址（`http://127.0.0.1:8080`）与局域网地址（`http://<工作站IP>:8080`），同网段任意电脑浏览器均可直接访问。

---

## 二、顶部工具栏说明

| 控件 | 作用 |
| :--- | :--- |
| **队列切换下拉框** | 在已打开/收藏的多个队列目录与 Demo 队列之间一键切换 |
| **能力状态标签** | 显示当前队列是否具备 `Tier-1 .gpuquant`（零重读特征解释）与 `Tier-2 Raw XIC`（`.csrbin` 原始色谱图）；若缺少 `.csrbin`，可直接点 **Link .csrbin** 挂载本地目录解锁原始 XIC |
| **Open Cohort** | 打开服务器端任意已搜完库的结果目录（只读扫描 `pg_matrix.tsv` / `pr_matrix.tsv` / `gpuquant/` / `csrbin/`，不上传文件） |
| **Demo Cohort** | 一键加载内置的 12-run 仿真演示队列（包含真实格式的 `.gpuquant` v2.1 与 `.csrbin`，方便无 `.raw` 环境下体验全功能） |
| **刷新按钮** | 重新从磁盘读取当前队列目录，适用于外部 CLI 刚产出新结果时 |

---

## 三、四大页面功能详解

### 页面 1：Overview & Run QC（队列总览与单针物理质控）
**定位**：拿到一批队列结果后的第一站，30 秒内判断这批上机数据“整体深不深、稳不稳、哪一针出问题、原因是什么”。

- **顶部 6 张核心指标卡**：
  - `Cohort Runs`（总针数与实验分组数）
  - `Global 1% Proteins` / `Global 1% Precursors`（全局 1% FDR 蛋白组与前体数）
  - `Matrix Completeness`（MBR 后的矩阵非缺失完整度）
  - `Median Replicate CV`（组内生物学/技术重复的中位变异系数）
  - `FAIMS Causal QC`（健康针数 / 总针数，异常针高亮提醒）
- **Per-Run Identifications & Causal QC Status（逐针鉴定与因果质控图）**：
  - 柱状图展示每针蛋白数，折线展示前体数；柱子颜色代表 FAIMS 兼容四路物理因果质控结论：
    - 绿色 `NORMAL`：采集健康
    - 黄色 `MISSED INJECTION`：单孔漏吸/空瓶（0–0.8 min 溶剂基线正常但肽段信号骤降）
    - 蓝色 `COLUMN AGING`：色谱柱老化峰展宽（FWHM 膨胀）
    - 红色 `SPRAY LOST` / `PEG CONTAM`：堵针断喷或 PEG 去垢剂污染
  - **交互**：点击任意一根柱子，直接跳转到该针的色谱可解释性页面。
- **Calibration Stability & Hardware Telemetry（校准与硬件遥测图）**：
  - 直接从 `.gpuquant` v2.1 自包含 Footer 秒读，支持右上角三模式切换：
    1. `RT & FWHM`：查看各针 RT 校准误差（`RT MAD`）与实测峰宽变化；
    2. `MS1/MS2 ppm`：监控 MS1/MS2 质量轴漂移；
    3. `PEG & Solvent`：监控 3-Rung PEG 峰梳分数（含 `0.18` 警戒线）、`% MS1 at MaxIIT` 与 `0–0.8 min` 进梯度前溶剂背景 TIC。
- **Run Telemetry & Condition Groups（明细表、分组编辑与矩阵下载）**：
  - 点击 **Edit Condition Groups** 可直接修改每针的实验分组名（如 `Ctrl_46C`、`Drug_56C`），保存后 PCA、CV% 和火山图会自动按新分组重算；
  - 右上角支持一键下载 `pg_matrix.tsv`、`pr_matrix.tsv`、`qc_summary.tsv`。

---

### 页面 2：Matrix Analytics & Volcano（定量矩阵分析与差异火山图）
**定位**：评估队列定量质量、批次/分组聚类，并快速筛出显著差异蛋白。

- **Two-Group Differential Volcano Plot（两组差异火山图）**：
  - 选择任意两个分组（`Control` vs `Treatment`），可实时修改 `|log2FC|` 与 `FDR` 阈值，后端执行向量化 Welch t-test + Benjamini-Hochberg FDR 校正；
  - 仅自动标注上下调最显著的 Top-10 基因名防止重叠，鼠标悬停任意点可看完整 `log2FC`、`p-value` 与 `q-value`；
  - **核心联动**：**点击火山图上的任意一个蛋白点，直接跳入「Chromatographic Explainability Studio」查看该蛋白的原始 MS2/MS1 色谱峰！**
- **Sample PCA**：基于高覆盖蛋白 Log2 矩阵的二维主成分散点图，一眼看清不同处理组是否分离、是否存在异常离群样本。
- **Within-Group Replicate Precision (CV%)**：展示各组内定量 CV% 分布曲线，并统计 `<10%` 与 `<20%` 的蛋白占比。
- **Run-to-Run Log2 Pearson Correlation Heatmap**：全队列针间定量 Log2 Pearson $R$ 相关性热图。
- **Log2 Intensity Quantile Distribution**：每针 5% / 25% / 中位数 / 75% / 95% 强度分布箱线图，便于排查个别样本上样量偏低或进样异常。

> **小技巧**：所有图表右上角悬停都会出现 **SVG** 按钮，可一键导出矢量图直接用于组会 PPT 或论文配图。

---

### 页面 3：Chromatographic Explainability Studio（双层色谱可解释性工作室）
**定位**：ImmeDIAte 最核心的特色模块——不仅告诉你“定到了什么、定量是多少”，更用原始色谱和物理特征把 **“为什么这样鉴定、为什么这样定量、哪个碎片有干扰被剔除了”** 彻底讲清楚。

- **左侧蛋白列表（Protein Browser）**：
  - 支持按基因名（如 `HSP90`、`TP53`、`BRD4`）或 UniProt ID 毫秒级模糊检索；
  - 支持按丰度、完整度、CV%、基因字母排序；
  - **键盘快捷键**：选中列表后可直接按键盘 **`↑` / `↓` 方向键**连续翻看不同蛋白的色谱图。
- **顶部蛋白轨迹 & 前体选择器**：
  - 展示该蛋白在全队列各 Run 的 Log2 定量柱状图（按分组着色，点击任意柱子切换当前检视的 Run）；
  - 下方列出该蛋白下所有前体（`Precursor.Id`、完整度、预测 RT），点击切换检视对应前体。
- **Automated Chromatographic & Scoring Interpretation（自动解读提示条）**：
  - 自动用自然语言归纳当前 `(前体, Run)` 的关键结论：是 Stage 1 1% FDR 鉴定还是 Stage 2 MBR 救回、是否存在 `r < 0.70` 的嵌合干扰碎片被剔除、以及是否存在 MS1 `M-1` 共分离干扰。
- **Tier-2 真实逐扫描 XIC 色谱图（挂载 `.csrbin` 时自动激活）**：
  - **左图（MS2 12 碎片原始 XIC）**：
    - 实线为洁净共洗脱碎片（$r_{\text{LOO}} \ge 0.70$），**红色虚线**为检测到的嵌合干扰碎片（$r_{\text{LOO}} < 0.70$）；
    - 点击 **Hide Chimeric Frags** 可一键隐藏干扰碎片，直观对比去干扰前后的纯净共洗脱峰形；
    - 浅蓝阴影带为物理未平滑积分窗口，黑色胶囊为当前选中峰顶，底部虚线为校准预测 RT；
    - 支持切换 RT 窗口宽度（`±15s / ±25s / ±40s`）和质量容差（`±10 / ±15 / ±20 ppm`），**支持鼠标滚轮直接缩放 RT 轴**。
  - **右图（Orbitrap MS1 同位素包络 XIC）**：
    - 同步展示 `M-1`（嵌合共分离检验）、`M0`、`M+1`、`M+2` 的 MS1 原始色谱曲线；
    - **十字准星联动**：鼠标在左图 MS2 色谱上滑动时，右图 MS1 色谱同步跟随显示同一 RT 位置的信号强度。
  - **Apex Fragment Mass Error**：以标签条列出峰顶扫描处每个匹配碎片的实测 `ppm` 误差。
  - *注：如果当前 Run 没有 `.csrbin`，页面会提示一键切换至带有 `[Raw XIC]` 的 Run，或点击 **Link .csrbin Folder** 关联本地 `.csrbin` 目录；下方 Tier-1 面板不受影响始终完整可用。*
- **Tier-1 零重读可解释性面板（仅需 `.gpuquant`，无需 `.raw` 或 `.csrbin`）**：
  - **Top-3 Candidate Apex Competition（Top-3 候选峰竞争）**：展示该前体在本针保留的 `Rank 0 / 1 / 2` 三个候选峰的 Score、q-value、RT 偏差、余弦、LOO 共洗脱系数与洁净碎片数。**点击 Rank 1 或 Rank 2 卡片**，可立即切换检视落选峰或 MBR 救回峰的碎片与特征对比。
  - **6-Axis Physical Evidence Radar**：从 MS2 余弦、共洗脱、MS1 同位素、RT 对齐、质量精度、峰纯度 6 个维度直观打分。
  - **12-Fragment Library-vs-Observed Mirror & LOO Audit**：
    - 镜像柱状图上方为实测未平滑相对强度（青绿色 = `CLEAN` 参与定量；玫红色 = `PRUNED` 受干扰剔除），下方为谱图库理论相对强度；
    - 右侧明细表自动匹配展示理论 `b/y` 离子注释（如 `y7+`, `b4+`）、`m/z`、原始面积、`LOO r` 与定量去留状态。
  - **Cross-Run MBR Provenance & RT Alignment Residuals**：横跨全队列展示该前体在每一针的证据来源（绿 = Stage 1 鉴定、蓝 = Stage 2 MBR 救回、黄 = 未达阈值）与 `ΔRT` 残差，点击任意柱子即可切换到那一针继续深挖。
  - **Frozen 32-Feature Physical Evidence Decomposition**：完整展开冻结的 32 维物理特征（`FeatureIdx 0..31`），按 MS2 谱图保真度、色谱峰形与共洗脱、Orbitrap MS1 验证、RT 上下文 4 大板块分类，并带绿/黄/红阈值色标与悬停说明。

---

### 页面 4：Run Search（轻量化搜库与零重读重定量）
**定位**：替代繁琐命令行，直接选文件夹启动搜库或快速切换定量算法重算矩阵（单 GPU 串行排队防 OOM，子进程结束后自动彻底释放显存）。

- **三种运行模式**：
  1. **Library-Free (FASTA)**：选择 `.raw` 文件夹 + UniProt `.fasta` + 输出目录，自动走完 `AlphaPeptDeep 预测 → Pass-1 蒸馏 → Stage 1 + Stage 2` 全流程（需在 NVIDIA CUDA + `.NET 8 Raw2Csr.dll` 工作站执行）。
  2. **Spectral Library**：选择 `.raw` 文件夹 + 已有 `.parquet` 谱图库（`rtdia_empirical.parquet` 或 DIA-NN `report-lib.parquet`）+ 输出目录，直接跑 Stage 1 + Stage 2（需 GPU 工作站）。
  3. **Stage-2 Re-Quant（零重读重定量）**：选择已有含 `gpuquant/*.gpuquant` 和 `library_index.parquet` 的目录，无需重读 `.raw`，秒级切换 `SEB-Huber-BTF` / `MaxLFQ` / `DirectLFQ`、`joint_pass2` MBR 或独立隔离的 `STAVER` 临床后处理（**在 Mac CPU 上也可以直接跑！**）。
- **Reproducible Equivalent CLI Command**：表单下方实时生成完全等价的命令行语句，支持一键 **Copy**（在无 GPU 的 Mac 上配好参数后，可直接复制命令粘贴到 Windows RTX 工作站运行）。
- **右侧 Search Queue & 实时日志**：查看当前排队/运行状态、逐针鉴定与 QC 进度表、实时终端日志、点击 **Cancel** 安全中止任务；任务完成后点击绿色的 **Open in Explorer** 按钮即可直接打开结果浏览。

---

## 四、推荐日常使用闭环（3 步法）

1. **先看全局质控**：打开队列进入 **Overview & Run QC**，确认 `FAIMS Causal QC` 有无异常针，检查 `RT MAD`、`ppm` 与 `PEG` 曲线，并核对分组名称。
2. **再看定量与差异**：切到 **Matrix Analytics & Volcano**，看 PCA 分群与组内 CV%，在火山图选好对照/处理组筛出关注蛋白。
3. **最后验色谱真伪**：直接点击火山图上的目标蛋白跳入 **Chromatographic Explainability Studio**，核查它的 MS2 12 碎片 XIC、MS1 同位素包络、`LOO r` 剔除情况以及全队列 MBR 溯源，确认生物学差异由干净可靠的真实色谱峰支撑。

> **分享定位**：页面 URL 会自动同步当前 `?cohort=...&tab=...&protein=...&precursor=...&run=...` 参数，直接复制浏览器地址发给同局域网同事，对方打开即可落到完全相同的蛋白与色谱峰视图。
