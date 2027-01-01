# ImmeDIAte（`v2.3`）— 使用与技术文档

[English Documentation](DOCUMENTATION.md) | **中文文档** | [README (EN)](../README.md) | [中文首页](../README_zh.md)

**ImmeDIAte**（`rtdia`，`RT-GPU-DIA v2.3`）是一款面向数据非依赖采集（DIA）蛋白质组学的消费级 GPU 原生计算引擎。只需一张普通工作站显卡（如 NVIDIA RTX 3060 12 GB），即可本地端到端完成 **谱图库预测、实测经验库蒸馏、高速有库搜库、零重读跨针 MBR、鲁棒蛋白定量（`SEB-Huber-BTF`）、物理因果质控与离线色谱可视化核验**。

---

## 目录

1. [系统架构总览](#1-系统架构总览)
2. [硬件与软件环境要求](#2-硬件与软件环境要求)
3. [安装教程](#3-安装教程)
4. [预建谱图库说明与来源（GitHub Releases `v2.2.0`）](#4-预建谱图库说明与来源github-releases-v220)
5. [三条核心实战路线](#5-三条核心实战路线)
6. [命令行参数完整速查（`immediate` 与脚本）](#6-命令行参数完整速查immediate-与脚本)
7. [输出文件与字段字典](#7-输出文件与字段字典)
8. [核心算法组件说明](#8-核心算法组件说明)
9. [ImmeDIAte Web — 离线结果浏览器与色谱核验工作室](#9-immediate-web--离线结果浏览器与色谱核验工作室)
10. [开发者指南与单元测试](#10-开发者指南与单元测试)
11. [常见问题排错（FAQ）](#11-常见问题排错faq)
12. [开源协议（`MITNC-1.0`）与第三方依赖声明](#12-开源协议mitnc-10与第三方依赖声明)

---

## 1. 系统架构总览

ImmeDIAte 将建库、原始文件解码、GPU 信号提取、跨针队列定量与离线可视化拆分为清晰解耦的模块化阶段：

```mermaid
flowchart LR
    FASTA["UniProt FASTA"] -->|"immediate predict-lib"| PLIB["全库预测谱图库<br/>(predicted_lib.parquet)"]
    REL["GitHub Releases v2.2.0<br/>官方预建谱图库"] --> PLIB
    REL --> ELIB
    RAW["Thermo .raw 文件"] --> DEC[".NET 8 Raw2Csr 解码器<br/>动态分桶 CSR (.csrbin)"]
    PLIB -->|"immediate build-lib<br/>(分块 Pass-1 GPU 蒸馏)"| ELIB["仪器专属实测经验库<br/>(rtdia_empirical.parquet)"]
    DEC --> ELIB
    ELIB -->|"immediate search<br/>(Triton K1 + 3折 MLP)"| GQ["轻量中间文件 .gpuquant (ZSTD)<br/>Top-3 候选峰 + 32 维特征"]
    DEC --> GQ
    GQ -->|"Stage 2 零重读<br/>Joint MBR + SEB-Huber-BTF"| MAT["pg_matrix.tsv / pr_matrix.tsv<br/>qc_summary.tsv"]
    GQ -->|"immediate web"| WEB["ImmeDIAte Web 工作室<br/>Tier-1 特征解释 & Tier-2 原始 XIC"]
    DEC -.-> WEB
    MAT --> WEB
```

---

## 2. 硬件与软件环境要求

| 配置项 | 推荐配置（完整 GPU 搜库与定量） | 最低配置（仅 Web 浏览器 / 单元测试） |
| :--- | :--- | :--- |
| **显卡（GPU）** | 支持 CUDA 12.x 的 NVIDIA 显卡（显存 `≥ 8 GB`，实测 RTX 3060 12 GB 流畅运行） | 无需 GPU |
| **CPU / 内存** | 8–16 核及以上，内存 `≥ 32 GB`（>300 万前体多物种库建议 `64 GB`） | 4 核及以上，`8 GB` 内存 |
| **硬盘空间** | NVMe SSD（预留 `≥ 50 GB` 存放 `.raw`、`.csrbin`、`.gpuquant` 与缓存） | `2 GB` |
| **操作系统** | Windows 10/11（原生支持）或 Linux / WSL2（Ubuntu 22.04+） | Windows / Linux / macOS |
| **基础环境** | Python `3.10–3.12`、`.NET 8 SDK`（解码 `.raw` 用）、Node.js `18+`（编译前端用） | Python `3.10–3.12`、Node.js `18+` |

---

## 3. 安装教程

### 3.1 Windows GPU 工作站（原生运行）

```bat
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

conda create -n immediate python=3.11 -y
conda activate immediate

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "triton-windows>=3.2.0,<3.3.0" numpy scipy polars pyarrow
:: 可选：仅当需要从新 FASTA 自行预测库（`immediate predict-lib`）或对比 DirectLFQ 时安装
pip install peptdeep directlfq

:: 安装 `immediate` 统一命令行工具与 `rtdia` 核心引擎
pip install -e engine --no-deps

:: 编译 .NET 8 Raw2Csr 解码器（自动通过 NuGet 拉取官方 Thermo 组件）
powershell -ExecutionPolicy Bypass -File scripts\windows_bootstrap.ps1

:: 一次性确认 Thermo RawFileReader 许可协议
setx RTDIA_ACCEPT_THERMO_EULA 1
```

验证安装是否成功：
```bat
immediate --help
```

### 3.2 Linux / WSL2（NVIDIA CUDA 服务器）

```bash
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

bash scripts/cloud_bootstrap.sh
pip install -e engine --no-deps
# 可选：自定义 FASTA 预测与 DirectLFQ 对比后端
pip install peptdeep directlfq

export RTDIA_ACCEPT_THERMO_EULA=1
immediate --help
```

### 3.3 macOS / 纯 CPU 环境（Web 工作室与单元测试）

```bash
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

python3 -m venv webapp/.venv
source webapp/.venv/bin/activate
pip install numpy scipy polars pyarrow -r webapp/requirements-web.txt
pip install -e engine --no-deps

cd webapp/frontend && npm install && npm run build && cd ../..
immediate web --port 8080 --demo
```

---

## 4. 预建谱图库说明与来源（GitHub Releases `v2.2.0`）

我们在 [**GitHub Releases (`v2.2.0`)**](https://github.com/XiaomengXu5/ImmeDIAte/releases/tag/2.2.0) 挂好了两份可直接下载的 `.parquet` 谱图库（不放在 git 代码树里，避免拉仓库变慢）：

### 4.1 [`hye_PXD046444_empirical.parquet.zip`](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/hye_PXD046444_empirical.parquet.zip)（公开 6 针 HYE 实测经验库）
- **用途**：供新用户在公开数据上 1 分钟体验高速有库搜库，并复现三物种真值定量准确度（解压得 `rtdia_empirical.parquet`）。
- **如何得到（完整溯源）**：
  - 原始数据：PRIDE 公开 6 针 Orbitrap Astral 30 分钟 HYE `.raw` 文件（**`PXD046444`**：`E10H50Y40_01..03.raw` 与 `E40H50Y10_01..03.raw`）。
  - FASTA 序列库：UniProt Reviewed *Homo sapiens*（`UP000005640`）+ *Saccharomyces cerevisiae*（`UP000002311`）+ *Escherichia coli* K-12（`UP000000625`）合并库。
  - 生成命令：
    ```bash
    immediate build-lib \
      --fasta HYE_human_yeast_ecoli_reviewed.fasta \
      --raw-dir ./hye_demo/raw \
      --peptdeep-home ./peptdeep_cache \
      --chunk-targets 64000 \
      --distill-fdr 0.01 \
      --decoy-mode mutated \
      --out-dir ./hye_demo/lib_distill
    ```
- **怎么运行**：解压后直接把 `rtdia_empirical.parquet` 传给 `immediate search --speclib ./hye_demo/rtdia_empirical.parquet --rt-half-win 45.0 ...`（见下文路线 1）。

### 4.2 [`human_uniprot_2026_predicted.parquet.zip`](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/human_uniprot_2026_predicted.parquet.zip)（人类 UniProt 全库预测谱图库）
- **用途**：人类 DIA 用户下载后**无需安装 `peptdeep`，直接省掉 10 分钟 GPU 建库时间**。包含 `2,673,346` 条前体（`296.5 MB` ZSTD 压缩，解压得 `predicted_lib.parquet`），适用于任意液相梯度。
- **如何得到（完整溯源）**：
  - 原始序列库：UniProtKB Reviewed 人类 Swiss-Prot FASTA（`23,779` 条蛋白）。
  - 酶切与预测参数：胰蛋白酶切（`K/R`、`MC ≤ 1`、`7–30 AA`、N 端切 Met、固定修饰 `Carbamidomethyl@C`）、前体 `380–980 m/z`、电荷 `2, 3, 4`、Top-12 单同位素 `b/y` 碎片（`200–1800 m/z`）、AlphaPeptDeep 通用 GPU 模型（`NCE=27.0`、`instrument=Lumos`）。
  - 生成命令：
    ```bash
    immediate predict-lib \
      --fasta uniprot_human_reviewed.fasta \
      --out human_uniprot_2026_predicted.parquet \
      --peptdeep-home ./peptdeep_cache \
      --nce 27.0 --instrument Lumos --charges 2,3,4 \
      --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1
    ```
- **怎么运行**：解压后直接把 `predicted_lib.parquet` 传给 `immediate build-lib --predicted-lib ./libs/predicted_lib.parquet --raw-dir ...` 蒸馏出贴合你这台仪器的专属经验库，再极速搜大队列（见下文路线 2）。

---

## 5. 三条核心实战路线

### 路线 1：现成经验库直接高速搜库（`immediate search`）

适用场景：手里已有实测经验库 `.parquet`（如 Releases `v2.2.0` 的 `hye_PXD046444_empirical.parquet`、用 `immediate build-lib` 蒸馏出的库、或 DIA-NN `report-lib.parquet`）。

**公开 6 针 HYE 完整实操示例（`PXD046444`）：**
```bash
# 1. 下载 PRIDE 公开 6 针 HYE .raw 文件（直连请传 --proxy ""）
python benchmarks/download_hye_fast.py --out-dir ./hye_demo/raw --proxy "" --workers 8

# 2. 从 Releases v2.2.0 下载并解压 hye_PXD046444_empirical.parquet.zip
#    （解压出 rtdia_empirical.parquet），然后极速搜库与定量
immediate search \
  --raw-dir ./hye_demo/raw \
  --speclib ./hye_demo/rtdia_empirical.parquet \
  --rt-half-win 45.0 \
  --decoy-mode mutated \
  --out-dir ./hye_demo/out_search \
  --out-prefix immediate_hye

# 3. 评测三物种真值倍数准确度（可选，需准备合并的三物种 reviewed FASTA）
python benchmarks/audit_hye_quant.py \
  --fasta ./hye_demo/HYE_reviewed.fasta \
  --method ImmeDIAte=./hye_demo/out_search/immediate_hye.pg_matrix.tsv

# 4. 在完全相同的 .gpuquant 输入上零重读对比不同定量求解器（可选）
python benchmarks/bench_hye_ablation.py \
  --fasta ./hye_demo/HYE_reviewed.fasta \
  --cohort-dir ./hye_demo/out_search \
  --out-dir ./hye_demo/ablation
```

### 路线 2：下载人类预预测库 → 用代表性 `.raw` 蒸馏专属经验库 → 秒搜全队列

最适合**人类样本大队列**的黄金实战路线（兼容 5 分钟 / 8 分钟 / 30 分钟 / 60 分钟等任意梯度）：
```bash
# 第一步：下载并解压 human_uniprot_2026_predicted.parquet.zip 得到 ./libs/predicted_lib.parquet，
#         用 6 针代表性 .raw（不加 --pass1-max-runs 则用全部 .raw）蒸馏出你的仪器经验库
immediate build-lib \
  --predicted-lib ./libs/predicted_lib.parquet \
  --raw-dir ./my_cohort/raw \
  --pass1-max-runs 6 \
  --chunk-targets 128000 \
  --out-dir ./my_cohort/lib_distill

# 第二步：拿蒸馏好的专属经验库极速搜全部样本 + 零重读 MBR + SEB-Huber-BTF 定量
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --rt-half-win 20.0 \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```
> **梯度参数小贴士**：5–10 分钟超短梯度用 `--rt-half-win 20.0`；30–60 分钟梯度请改用 `--rt-half-win 45.0`（12 GB 显卡建议同时用 `--chunk-targets 64000`）。

### 路线 3：自定义 FASTA → GPU 预测建库 → Raw 蒸馏经验库 → 搜库

适合**非人物种**（小鼠、酵母、大肠杆菌、多物种混合）、**自定义修饰**（`--ox-m`、`--nterm-acetyl`）或**特殊 m/z 窗口**：
```bash
# 第一步：从 FASTA 在 GPU 上预测全蛋白质组谱图库
immediate predict-lib \
  --fasta ./my_species.fasta \
  --out ./libs/my_species_predicted.parquet \
  --peptdeep-home ./peptdeep_cache \
  --nce 27.0 --instrument Lumos --charges 2,3,4 \
  --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1

# 第二步：结合代表性 .raw 蒸馏贴合当前仪器的实测经验库
immediate build-lib \
  --predicted-lib ./libs/my_species_predicted.parquet \
  --raw-dir ./my_cohort/raw \
  --out-dir ./my_cohort/lib_distill

# 第三步：拿实测经验库极速搜全队列并定量
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```

*(补充：如果你希望一条命令自动串联“预测/读取预测库 → 蒸馏 → 精搜定量”，可直接运行 `immediate run-libfree --fasta <proteome.fasta> --raw-dir <raw_dir> --out-dir <out_dir>`，或只传 `--predicted-lib <已有预测库.parquet>` 免去 FASTA。)*

---

## 6. 命令行参数完整速查（`immediate` 与脚本）

安装 `pip install -e engine --no-deps` 后，既可直接运行 `immediate <子命令>`，也可用 `python -m rtdia.cli <子命令>`。

### 6.1 `immediate search` *（封装 `benchmarks/run_cohort_stage1.py`）*

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--raw-dir` | *(必填)* | 存放 Thermo `.raw` 文件的目录。 |
| `--raw-glob` | `*.raw` | 匹配 `.raw` 文件的通配符。 |
| `--speclib` | *(必填)* | 实测谱图库 `.parquet` 路径（ImmeDIAte 原生库或 DIA-NN `report-lib.parquet`）。 |
| `--out-dir` | *(必填)* | 输出目录（存放 `.gpuquant`、矩阵与 QC 报告）。 |
| `--out-prefix` | `immediate_cohort` | 导出 TSV 文件前缀。 |
| `--rt-half-win` | `20.0` | 校准后 RT 搜索半窗（秒）：5–10 分钟梯度用 `20.0`；30 分钟及以上梯度用 `45.0`。 |
| `--phys-quant-mode` | `trapz_hw1_ms1_7scan` | Triton 积分模式（`trapz_hw1_ms1_7scan`、`trapz_hw2_ms1_7scan`、`ms2_trapz_only`、`ms1_7scan_only`、`legacy`）。 |
| `--quant-backend` | `huber_irls` | 蛋白定量求解器：`huber_irls`（`SEB-Huber-BTF`）、`maxlfq` 或 `directlfq`。 |
| `--mbr-mode` | `joint_pass2` | 跨针 MBR 模式：`joint_pass2` 或 `legacy_marginal`。 |
| `--joint-max-pep` | `0.12` | Joint Pass-2 MBR 局部 PEP 上限。 |
| `--decoy-mode` | `pseudo_reverse` | 诱饵模式：`mutated`（推荐用于蒸馏库/无库）或 `pseudo_reverse`。 |
| `--no-soft-coel-prior` | `False` | 关闭 `SEB-Huber-BTF` 中的连续共洗脱软先验。 |
| `--threads` | `16` | `.NET 8 Raw2Csr` 解码并行线程数。 |
| `--skip-existing` | `False` | 复用已有 `.gpuquant`，直接秒跑 Stage 2 重定量。 |

### 6.2 `immediate predict-lib` *（封装 `rtdia.predict_lib`）*

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--fasta` | *(建库必填)* | 输入 UniProt FASTA 路径。 |
| `--out` | *(必填)* | 输出预测库 `.parquet` 路径。 |
| `--peptdeep-home` | `<out_dir>/_peptdeep_models` | AlphaPeptDeep 权重缓存目录。 |
| `--nce` / `--instrument` | `27.0` / `Lumos` | 碎裂能量与仪器嵌入类型。 |
| `--charges` | `2,3,4` | 逗号分隔的前体电荷。 |
| `--min-prec-mz` / `--max-prec-mz` | `380.0` / `980.0` | 前体母离子 `m/z` 范围。 |
| `--min-len` / `--max-len` | `7` / `30` | 肽段长度范围（氨基酸数）。 |
| `--missed-cleavages` | `1` | 最大胰蛋白酶漏切位点数。 |
| `--ox-m` / `--nterm-acetyl` | `False` | 开启可变修饰 `Oxidation@M` 或蛋白 N 端乙酰化。 |
| `--batch-size` | `50000` | GPU 预测批大小。 |
| `--finetune-rt-from` | `None` | 可选：传入 `rtdia_empirical.parquet` 对 `--base-predicted-lib` 做 GPU RT 迁移学习微调。 |

### 6.3 `immediate build-lib` 与 `immediate run-libfree` *（封装 `benchmarks/run_libfree_pipeline.py`）*

`immediate build-lib` 蒸馏出 `rtdia_empirical.parquet` 后即停止；`immediate run-libfree` 会继续执行 Pass-2 全队列搜库与定量。

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--predicted-lib` | `<out_dir>/predicted_lib.parquet` | 预预测 `.parquet` 库（若文件已存在则自动复用，无需再传 `--fasta`！）。 |
| `--fasta` | `None` | UniProt FASTA 路径（仅当 `--predicted-lib` 尚不存在时需要）。 |
| `--raw-dir` | *(必填)* | `.raw` 文件所在目录。 |
| `--out-dir` | *(必填)* | 输出目录。 |
| `--empirical-lib` | `<out_dir>/rtdia_empirical.parquet` | 蒸馏出的实测经验库保存路径。 |
| `--pass1-max-runs` | `None` *（全部针）* | 限制 Pass-1 蒸馏仅等间隔抽取 `K` 针代表性 `.raw`，大幅加快大队列建库速度。 |
| `--chunk-targets` | `128000` | 每批 GPU 前体数（12 GB 显卡跑 30–60 分钟大文件建议 `64000`）。 |
| `--distill-fdr` | `0.01` | 实测经验库蒸馏的全局 FDR 阈值。 |
| `--pass2-rt-half-win` | `20.0` | Pass-2 RT 搜索半窗（仅 `run-libfree` 使用）。 |
| `--skip-existing` | `False` | 断点续跑复用已有中间文件。 |

### 6.4 独立工具（`Raw2Csr` 解码与诱捕 FDR 审计）

- **独立 `.raw` → `.csrbin` 解码**：
  ```bash
  dotnet decoder/bin/Release/net8.0/Raw2Csr.dll \
    --input /path/to/Sample_01.raw \
    --output /path/to/Sample_01.csrbin \
    --threads 16
  ```
- **诱捕 FDR 独立审计**（Wen 等人，*Nature Methods* 2025）：
  ```bash
  python benchmarks/audit_entrapment_fdr.py \
    --human-fasta /path/to/human_reviewed.fasta \
    --entrap-fasta /path/to/entrapment.fasta \
    --predicted-lib /path/to/predicted_lib.parquet \
    --out-dir /path/to/entrapment_out \
    --out-prefix rtdia_entrapment
  ```

---

## 7. 输出文件与字段字典

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `<prefix>.pg_matrix.primary.tsv` | **主报告层高置信蛋白组矩阵**（仅含 `N.Sequences >= 2`、`Reporting.Tier == primary_2plus_pep`），推荐直接用于常规下游定量与差异分析。 |
| `<prefix>.pg_matrix.tsv` | **完整蛋白组定量矩阵**（名义 1% Picked-then-Stratified 蛋白 FDR；经验错误校准适用于主报告层 `N.Sequences >= 2`，`N.Sequences == 1` 行明确标记为探索性）。列为 `Protein.Group`、`Genes`、`N.Sequences`、`Reporting.Tier`（`primary_2plus_pep` 或 `exploratory_1pep`）与每针线性相对蛋白丰度（默认 `--quant-backend huber_irls` 输出 **ImmeDIAte / BTF protein intensity**，默认不做跨针强制归一化，缺失值保留为空/`NaN` 不做填补）。适用于同一蛋白跨样本的相对定量（不代表不同蛋白间的绝对分子浓度），可在排除缺失值后取 `log2` 并结合实验设计进行归一化与差异检验；极少数无共享肽段连接的多连通分量蛋白（典型队列中 `<0.1%`），跨分量比值依赖各分量参考锚定而非直接配对转移证据。 |
| `<prefix>.pr_matrix.tsv` | **前体定量矩阵**（全局 1% 前体 FDR + MBR 召回），列为 `Precursor.Id`、`Protein.Group`、`Genes` 与每针定量值。 |
| `<prefix>.qc_summary.tsv` | **单针物理因果质控表**：包含鉴定数、`RT_MAD`、实测 `FWHM`、MS1/MS2 `ppm` 偏差、PEG 评分、溶剂基线 TIC、`%MaxIIT`、故障分类与建议动作。 |
| `gpuquant/<run>.gpuquant` | **轻量 Stage 1 中间文件**（ZSTD Parquet），对称保存目标/诱饵 Top-3 候选峰、32 维物理特征、12 碎片面积与 LOO 评分、MS1 同位素面积与 JSON 页脚遥测。 |
| `library_index.parquet` | 轻量前体-蛋白-基因索引表，供 Stage 2 与 Web 工作室快速查询。 |
| `rtdia_empirical.parquet` | `immediate build-lib` 蒸馏产出的仪器专属实测经验库。 |
| `csrbin/<run>.csrbin` | *(可选保留)* 64 字节对齐动态分桶二进制文件（`RTDIAV21`），保留后可在 Web 工作室解锁毫秒级原始 MS1/MS2 XIC 查看。 |

---

## 8. 核心算法组件说明

1. **采样感知零溢出 Triton 核（`K1`，`triton_kernels.py`）**：64 寄存器、零溢出 `[16×16]` 两趟 GPU 核，结合经本针中位步长归一化的居中扫描间隔加权（Voronoi）MS2 积分、顶点居中 7 扫非均匀梯形 Orbitrap MS1 同位素积分，以及闭式留一法（LOO）单位范数共洗脱 Pearson $r_f^{\text{LOO}}$。
2. **双维度校准与残差 MLP 打分（`calibration.py`、`scoring.py`）**：2D RANSAC + PAVA 保序 RT 校准、MS1/MS2 质量偏差校准、序列分组 3 折无界残差 GPU MLP、折间诱饵尾部校准、2D 哈希对称共洗脱竞争与独立 1% 前体 / Picked-Protein FDR。
3. **零重读 Joint Pass-2 MBR（`joint_mbr.py`、`stage2_cohort.py`）**：构建全队列共识 iRT 映射，在缓存 Top-3 目标/诱饵候选上按去修饰肽段序列分组做 3 折两轮交叉验证联合打分；已有蛋白补回要求联合 $q \le 0.01$ 与局部 $\text{PEP} \le 0.12$，新建蛋白×针单元格默认施加前体层 1% 边际 q 保守过滤（`new_pg_cell_gate="marginal"`，以 `marginal_q <= 0.01` 替代联合 q/PEP，`marginal_pep` 则同时施加两者）。
4. **鲁棒加性联合定量（`SEB-Huber-BTF`，`quant_bilinear.py`）**：统一建模 MS2 碎片与 MS1 母离子信号，融合连续共洗脱软先验、Smyth 风格算术经验贝叶斯方差收缩，以及固定尺度/权重下的凸 Huber 目标（默认关闭非凸 Cauchy 精修），内层加权最小二乘子问题通过 GPU 批量 Flat-CSR Schur 补 PCG 求解（单次无矩阵乘为 `O(TR)`）。
5. **FAIMS 安全四路物理因果质控（`qc_plugin/causal_qc.py`）**：依据梯度前溶剂基线 TIC、`%MaxIIT`、3 阶 PEG 评分与 RT/FWHM 漂移自动诊断正常、空瓶漏进样、柱老化、喷针堵塞与 PEG 污染。

---

## 9. ImmeDIAte Web — 离线结果浏览器与色谱核验工作室

```bash
pip install -r webapp/requirements-web.txt
cd webapp/frontend && npm install && npm run build && cd ../..

# 零数据启动（内置 12 针演示队列，纯 CPU 运行）
immediate web --port 8080 --demo

# 或浏览你自己的队列输出目录
immediate web --host 0.0.0.0 --port 8080 --cohort /path/to/output
```

详细四大页面交互说明见 [`webapp/USER_GUIDE.md`](../webapp/USER_GUIDE.md) 与 [`webapp/README.md`](../webapp/README.md)。

---

## 10. 开发者指南与单元测试

- 核心包模块（`engine/rtdia/`）：`cli.py`、`protocol.py`、`speclib.py`、`predict_lib.py`、`calibration.py`、`triton_kernels.py`、`golden_pytorch.py`、`scoring.py`、`search_stage1.py`、`search_libfree.py`、`gpuquant.py`、`joint_mbr.py`、`quant_bilinear.py`、`stage2_cohort.py`、`postprocess.py`。
- 运行全部单元测试：
  ```bash
  PYTHONPATH=engine:. python -m unittest discover -s tests -v
  ```

---

## 11. 常见问题排错（FAQ）

- **问：能把 267 万前体的 `human_uniprot_2026_predicted.parquet` 直接传给 `immediate search` 吗？**  
  不建议。`immediate search` 会把整个库一次性载入显存，专为 2 万–50 万前体的实测经验库优化。对于百万级全库预测库，请先用 `immediate build-lib --predicted-lib human_uniprot_2026_predicted.parquet ...` 分块蒸馏出小经验库（或直接跑 `immediate run-libfree --predicted-lib ...`）。若误传超大库，`immediate search` 也会自动打印友好提示。
- **问：`Raw2Csr` 提示 Thermo 协议未同意？**  
  设置环境变量 `RTDIA_ACCEPT_THERMO_EULA=1`，或命令行附加 `--accept-thermo-license`。
- **问：8–12 GB 显卡跑 30–60 分钟大文件蒸馏时报显存不足？**  
  调小分块：`--chunk-targets 64000`（或 `32000`）。
- **问：跑 30–60 分钟长梯度时 `immediate search` 鉴定数偏少？**  
  请显式传入 `--rt-half-win 45.0`（默认 `20.0` 秒针对 5–10 分钟短梯度）。
- **问：`download_hye_fast.py` 连接代理失败？**  
  直连网络请显式传 `--proxy ""`。

---

## 12. 开源协议（`MITNC-1.0`）与第三方依赖声明

本项目采用 **`MIT + NO CLAUDE License (MITNC-1.0)`**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）发布——完整条款请查阅 [`LICENSE`](../LICENSE) 与 [`NOTICE`](../NOTICE)。所有外部依赖均遵循其各自原始许可协议。
