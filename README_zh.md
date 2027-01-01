<p align="center">
  <img src="docs/assets/immediate_logo.png" alt="ImmeDIAte Logo" width="440" />
</p>

<p align="center">
  <strong>消费级 GPU 加速、采样感知鲁棒定量与可解释 DIA 蛋白质组学引擎</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong> | <a href="docs/DOCUMENTATION.md">Full Documentation (EN)</a> | <a href="docs/DOCUMENTATION_ZH.md">完整使用文档 (中文)</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg" alt="License: MITNC-1.0" /></a>
  <a href="https://github.com/XiaomengXu5/ImmeDIAte/releases/tag/v2.3.1"><img src="https://img.shields.io/badge/Release-v2.3.1-0D9488.svg" alt="Release v2.3.1" /></a>
</p>

**ImmeDIAte**（`rtdia`）是一款干净构建的 GPU 原生数据非依赖采集（DIA）蛋白质组学引擎，可在单张消费级工作站显卡（如 NVIDIA RTX 3060 12 GB）上端到端完成 **谱图库预测、实测经验库蒸馏、高速有库队列搜库、零重读跨针 MBR、鲁棒蛋白定量（`SEB-Huber-BTF`）与离线色谱可视化**。

---

## 5 秒选对你的使用路线

| 你手里有什么 | 推荐路线 | 核心命令 |
| :--- | :--- | :--- |
| **已有实测经验库 `.parquet`**（或下载我们的公开 HYE 示例库） | **路线 1：现成库直接极速搜库** *（最快上手）* | `immediate search` |
| **人类 `.raw` 数据**（还没建过库） | **路线 2：下载预预测人类库 → 蒸馏专属经验库 → 秒搜全队列** *（免装 `peptdeep`）* | `immediate build-lib` → `immediate search` |
| **自定义物种 / 修饰 FASTA**（小鼠、酵母、细菌、自定义 m/z） | **路线 3：FASTA 建预测库 → Raw 蒸馏经验库 → 搜库** | `immediate predict-lib` → `immediate build-lib` → `immediate search` |
| **图形界面一键搜库 / 看结果（桌面原生窗口）** | **轻量原生桌面端** *（Win 搜库+可视化 / Mac 纯 CPU 可视化）* | `immediate app` *（或 `--demo`）* |
| **纯 CPU 浏览器 / 局域网共享看结果** | **离线 Web 可视化工作室** *（内置 12 针演示数据）* | `immediate web --demo` |

*(如果想把路线 2 + 路线 3 合并成一条无人值守命令，直接运行 `immediate run-libfree` 即可；`benchmarks/` 下的原始脚本也全部保留兼容。)*

---

## 预建谱图库下载（GitHub Releases `v2.2.0`）

现成的 `.parquet` 谱图库托管在 [**GitHub Releases (`v2.2.0`)**](https://github.com/XiaomengXu5/ImmeDIAte/releases/tag/2.2.0)（下载后解压即可）：

| 发布附件 | 类型 | 大小 | 推荐用法 |
| :--- | :--- | :---: | :--- |
| [**`hye_PXD046444_empirical.parquet.zip`**](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/hye_PXD046444_empirical.parquet.zip) | 实测经验库（公开 6 针 HYE） | `24 MB` | 解压（`rtdia_empirical.parquet`）→ `immediate search` |
| [**`human_uniprot_2026_predicted.parquet.zip`**](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/human_uniprot_2026_predicted.parquet.zip) | 人类全库预测库（`267 万`前体） | `295 MB` | 解压（`predicted_lib.parquet`）→ `immediate build-lib` |

<details>
<summary><b>展开查看这两个库的详细来源与生成命令</b></summary>

- **`hye_PXD046444_empirical.parquet.zip`** *（解压得 `rtdia_empirical.parquet`）*：由 PRIDE 公开 6 针 Orbitrap Astral 30 分钟 HYE `.raw` 数据（`PXD046444`：`E10H50Y40` 与 `E40H50Y10`）配合人+酵母+大肠杆菌 Swiss-Prot FASTA 在全局 1% FDR 下蒸馏生成：
  ```bash
  immediate build-lib --fasta HYE_reviewed.fasta --raw-dir ./hye_demo/raw --chunk-targets 64000 --decoy-mode mutated --out-dir ./hye_demo/lib_distill
  ```
- **`human_uniprot_2026_predicted.parquet.zip`** *（解压得 `predicted_lib.parquet`）*：基于 UniProtKB Reviewed 人类 Swiss-Prot FASTA（`2,673,346` 前体、`7–30 AA`、N 端切 Met、固定 `Carbamidomethyl@C`、`380–980 m/z`、`z=2–4`、AlphaPeptDeep 通用 GPU 模型 `NCE=27.0`、`Lumos`）：
  ```bash
  immediate predict-lib --fasta human_reviewed.fasta --out predicted_lib.parquet --nce 27.0 --instrument Lumos --charges 2,3,4 --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1
  ```

</details>

> **提示**：用 `human_uniprot_2026_predicted.parquet.zip` 只需在代表性 `.raw` 上蒸馏一次专属经验库（`rtdia_empirical.parquet`），后续即可用 `immediate search` 以十几秒/针极速搜完大队列，无需安装 `peptdeep`。

---

## 安装步骤

### Windows 工作站（NVIDIA GPU，Python 3.11 + CUDA 12.4）
```bat
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

conda create -n immediate python=3.11 -y
conda activate immediate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "triton-windows>=3.2.0,<3.3.0" numpy scipy polars pyarrow
:: 可选：仅当需要从新 FASTA 自行预测库（路线 3）或对比 DirectLFQ 时需要
pip install peptdeep directlfq

:: 以可编辑模式安装 `immediate` 命令与 `rtdia` 核心引擎
pip install -e engine --no-deps

:: 编译 .NET 8 Raw2Csr 解码器（自动拉取官方 Thermo NuGet 组件）
powershell -ExecutionPolicy Bypass -File scripts\windows_bootstrap.ps1

:: 一次性确认 Thermo RawFileReader 许可协议
setx RTDIA_ACCEPT_THERMO_EULA 1
```

### Linux / WSL2（NVIDIA GPU）
```bash
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

bash scripts/cloud_bootstrap.sh
pip install -e engine --no-deps
export RTDIA_ACCEPT_THERMO_EULA=1
```

---

## 三条核心实战路线

### 路线 1：下载现成经验库直接搜库（公开 6 针 HYE 示例 `PXD046444`）

```bash
# 1. 下载 PRIDE 公开 6 针 HYE .raw 文件（直连请传 --proxy ""）
python benchmarks/download_hye_fast.py --out-dir ./hye_demo/raw --proxy "" --workers 8

# 2. 从 GitHub Releases v2.2.0 下载并解压 hye_PXD046444_empirical.parquet.zip
#    （解压出 rtdia_empirical.parquet），然后一行开搜
immediate search \
  --raw-dir ./hye_demo/raw \
  --speclib ./hye_demo/rtdia_empirical.parquet \
  --rt-half-win 45.0 \
  --decoy-mode mutated \
  --out-dir ./hye_demo/out_search \
  --out-prefix immediate_hye

# 3. 评测三物种真值倍数准确度（可选，需提供合并的三物种 reviewed FASTA）
python benchmarks/audit_hye_quant.py \
  --fasta ./hye_demo/HYE_reviewed.fasta \
  --method ImmeDIAte=./hye_demo/out_search/immediate_hye.pg_matrix.tsv
```

### 路线 2：下载人类预测库 → 用代表性 `.raw` 蒸馏专属经验库 → 秒搜全队列

适合任意梯度的**人类样本队列**（5 分钟 / 8 分钟 / 30 分钟 / 60 分钟）：从 Releases `v2.2.0` 下载并解压 `human_uniprot_2026_predicted.parquet.zip`（解压出 `predicted_lib.parquet`），先挑几针代表性 `.raw`（如 `--pass1-max-runs 6` 或全队列）蒸馏出你的仪器经验库，再极速搜全部样本：

```bash
# 第一步：用代表性 .raw 蒸馏专属实测经验库（产出 ./my_cohort/lib_distill/rtdia_empirical.parquet）
immediate build-lib \
  --predicted-lib ./libs/predicted_lib.parquet \
  --raw-dir ./my_cohort/raw \
  --pass1-max-runs 6 \
  --chunk-targets 128000 \
  --out-dir ./my_cohort/lib_distill

# 第二步：拿专属经验库极速搜全队列 + 零重读 MBR + SEB-Huber-BTF 定量
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --rt-half-win 20.0 \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```
*(提示：5–10 分钟短梯度用 `--rt-half-win 20.0`；30–60 分钟长梯度建议 `--rt-half-win 45.0` 和 `--chunk-targets 64000`。)*

### 路线 3：提交自定义 FASTA 建预测库 → 蒸馏经验库 → 搜库

适合**非人物种**（小鼠、酵母、大肠杆菌、多物种混合）或**自定义修饰**（`--ox-m`、`--nterm-acetyl`）：

```bash
# 第一步：从 FASTA 在 GPU 上预测全库 .parquet
immediate predict-lib \
  --fasta ./my_species.fasta \
  --out ./libs/my_species_predicted.parquet \
  --peptdeep-home ./peptdeep_cache \
  --nce 27.0 --instrument Lumos --charges 2,3,4 \
  --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1

# 第二步：用代表性 .raw 蒸馏贴合仪器的实测经验库
immediate build-lib \
  --predicted-lib ./libs/my_species_predicted.parquet \
  --raw-dir ./my_cohort/raw \
  --out-dir ./my_cohort/lib_distill

# 第三步：拿蒸馏好的实测库极速搜全队列并定量
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```

### 轻量原生桌面端与离线 Web 工作室（`webapp/`）

ImmeDIAte 提供基于 `pywebview` 的**轻量原生桌面端**（约 2 MB，直接调用 Windows Edge WebView2 / macOS WKWebView，不打包 Chromium），支持原生文件/目录选择、窗口拖拽文件夹与 `.raw`/`.parquet`/`.fasta`、Finder/Explorer 定位以及 SVG 原生另存为；仓库已附带预编译离线前端，**Windows 工作站免装 Node.js**：

```bash
# 1. 安装轻量桌面壳依赖（一次性）
pip install -r webapp/requirements-desktop.txt

# 2. 启动原生桌面端（Win 侧重 GPU 搜库 + 可视化；Mac 侧重纯 CPU 结果展示 + Stage-2 重定量）
immediate app
immediate app --demo                        # 零数据体验内置 12 针演示队列（纯 CPU）
immediate app --cohort ./my_cohort/out      # 直接打开已有搜库输出目录
```

- **双击启动器**：Windows 使用 [`scripts/launch_immediate_windows.bat`](scripts/launch_immediate_windows.bat)，macOS 使用 [`scripts/launch_immediate_macos.command`](scripts/launch_immediate_macos.command)。
- **浏览器 / 局域网共享模式**：`immediate web --host 0.0.0.0 --port 8080 --cohort ./my_cohort/out`。
- *(仅在二次开发修改前端源码时需要 `cd webapp/frontend && npm install && npm run build`。)*

---

## 完整文档与单元测试

- **完整中文使用文档**：[`docs/DOCUMENTATION_ZH.md`](docs/DOCUMENTATION_ZH.md)
- **Full English Documentation**：[`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md)
- **桌面端与 Web 工作室使用说明**：[`webapp/USER_GUIDE.md`](webapp/USER_GUIDE.md) | [`webapp/README.md`](webapp/README.md)
- **运行单元测试**：
  ```bash
  PYTHONPATH=engine:. python -m unittest discover -s tests -v
  ```

---

## 许可协议

本项目采用 **MIT + NO CLAUDE License (`MITNC-1.0`)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）发布——除 [`LICENSE`](LICENSE) 第 2 条定义的受排除方（Excluded Parties）外，对其他所有用户均按宽松 MIT 条款开放使用（另见 [`NOTICE`](NOTICE)）。

Thermo `RawFileReader` 组件在构建时从官方 NuGet 自动获取，不在本仓库中再分发。
