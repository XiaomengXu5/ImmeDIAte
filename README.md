<p align="center">
  <img src="docs/assets/immediate_logo.png" alt="ImmeDIAte Logo" width="440" />
</p>

<p align="center">
  <strong>GPU-Accelerated, Sampling-Aware Robust Quantification &amp; Explainable Cohort Engine for DIA Proteomics</strong>
</p>

<p align="center">
  <strong>English</strong> | <a href="README_zh.md">中文</a> | <a href="docs/DOCUMENTATION.md">Full Documentation (EN)</a> | <a href="docs/DOCUMENTATION_ZH.md">完整使用文档 (中文)</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg" alt="License: MITNC-1.0" /></a>
  <a href="https://github.com/XiaomengXu5/ImmeDIAte/releases/tag/v2.3.1"><img src="https://img.shields.io/badge/Release-v2.3.1-0D9488.svg" alt="Release v2.3.1" /></a>
</p>

**ImmeDIAte** (`rtdia`) is a GPU-native, clean-room Data-Independent Acquisition (DIA) proteomics engine designed to run **spectral library prediction, empirical library distillation, fast library-based cohort search, zero-reread joint Match-Between-Runs (MBR), robust protein quantification (`SEB-Huber-BTF`), and offline chromatographic visualization** on a single consumer workstation GPU (e.g., NVIDIA RTX 3060 12 GB).

---

## Choose Your Workflow in 5 Seconds

| What You Have | Recommended Workflow | Core Commands |
| :--- | :--- | :--- |
| **An empirical `.parquet` library** (or our public HYE example library) | **Workflow 1: Fast Library Search** *(fastest start)* | `immediate search` |
| **Human `.raw` runs** (no empirical library yet) | **Workflow 2: Download Pre-Predicted Human Library → Distill → Search** *(no `peptdeep` needed)* | `immediate build-lib` → `immediate search` |
| **Custom FASTA** (mouse, yeast, multi-species, custom PTMs / m/z) | **Workflow 3: Predict from FASTA → Distill from `.raw` → Search** | `immediate predict-lib` → `immediate build-lib` → `immediate search` |
| **Want a lightweight native desktop app (Search + Results)** | **ImmeDIAte Desktop App** *(Windows Search+Viewer / macOS CPU Viewer)* | `immediate app` *(or `--demo`)* |
| **Want browser / LAN multi-user result exploration** | **Offline Web Studio** *(includes built-in 12-run demo)* | `immediate web --demo` |

*(Need Workflows 2+3 combined into a single unattended command? Run `immediate run-libfree`. All legacy scripts under `benchmarks/` remain fully supported.)*

---

## Pre-Built Libraries (GitHub Releases `v2.2.0`)

Ready-to-use `.parquet` spectral libraries are hosted on [**GitHub Releases (`v2.2.0`)**](https://github.com/XiaomengXu5/ImmeDIAte/releases/tag/2.2.0) (unzip after download):

| Release Asset | Type | Size | Recommended Use |
| :--- | :--- | :---: | :--- |
| [**`hye_PXD046444_empirical.parquet.zip`**](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/hye_PXD046444_empirical.parquet.zip) | Empirical (public 6-run HYE) | `24 MB` | Unzip (`rtdia_empirical.parquet`) → `immediate search` |
| [**`human_uniprot_2026_predicted.parquet.zip`**](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/human_uniprot_2026_predicted.parquet.zip) | Pre-Predicted Human (`2.67M` precs) | `295 MB` | Unzip (`predicted_lib.parquet`) → `immediate build-lib` |

<details>
<summary><b>How these libraries were generated (exact provenance &amp; commands)</b></summary>

- **`hye_PXD046444_empirical.parquet.zip`** *(extracts `rtdia_empirical.parquet`)*: Distilled at 1% global FDR from the 6 public Orbitrap Astral 30-min HYE `.raw` runs (`PXD046444`: `E10H50Y40` & `E40H50Y10`) against reviewed Human + Yeast + *E. coli* Swiss-Prot FASTA:
  ```bash
  immediate build-lib --fasta HYE_reviewed.fasta --raw-dir ./hye_demo/raw --chunk-targets 64000 --decoy-mode mutated --out-dir ./hye_demo/lib_distill
  ```
- **`human_uniprot_2026_predicted.parquet.zip`** *(extracts `predicted_lib.parquet`)*: Predicted from UniProtKB Reviewed *Homo sapiens* Swiss-Prot FASTA (`2,673,346` precursors, `7–30 AA`, N-term Met excision, fixed `Carbamidomethyl@C`, `380–980 m/z`, `z=2–4`, AlphaPeptDeep generic GPU models `NCE=27.0`, `Lumos`):
  ```bash
  immediate predict-lib --fasta human_reviewed.fasta --out predicted_lib.parquet --nce 27.0 --instrument Lumos --charges 2,3,4 --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1
  ```

</details>

> **Tip**: Distill a compact empirical library (`rtdia_empirical.parquet`) once from representative `.raw` runs using `human_uniprot_2026_predicted.parquet.zip`, then reuse it with `immediate search` to process large cohorts in seconds per run.

---

## Installation

### Windows Workstation (NVIDIA GPU, Python 3.11 + CUDA 12.4)
```bat
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

conda create -n immediate python=3.11 -y
conda activate immediate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "triton-windows>=3.2.0,<3.3.0" numpy scipy polars pyarrow
:: Optional: required only if predicting new libraries from FASTA (Workflow 3) or running DirectLFQ baseline
pip install peptdeep directlfq

:: Install the `immediate` CLI and `rtdia` engine in editable mode
pip install -e engine --no-deps

:: Build .NET 8 Raw2Csr decoder (auto-fetches official Thermo NuGet packages)
powershell -ExecutionPolicy Bypass -File scripts\windows_bootstrap.ps1

:: One-time Thermo RawFileReader EULA acknowledgment
setx RTDIA_ACCEPT_THERMO_EULA 1
```

### Linux / WSL2 (NVIDIA GPU)
```bash
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

bash scripts/cloud_bootstrap.sh
pip install -e engine --no-deps
export RTDIA_ACCEPT_THERMO_EULA=1
```

---

## Practical Examples

### Workflow 1: Fast Search with an Empirical Library (Public 6-Run HYE Example `PXD046444`)

```bash
# 1. Download the 6 public HYE .raw files from PRIDE (use --proxy "" for direct access)
python benchmarks/download_hye_fast.py --out-dir ./hye_demo/raw --proxy "" --workers 8

# 2. Download & unzip `hye_PXD046444_empirical.parquet.zip` from GitHub Releases v2.2.0
#    (extracts `rtdia_empirical.parquet`), then search + quantify
immediate search \
  --raw-dir ./hye_demo/raw \
  --speclib ./hye_demo/rtdia_empirical.parquet \
  --rt-half-win 45.0 \
  --decoy-mode mutated \
  --out-dir ./hye_demo/out_search \
  --out-prefix immediate_hye

# 3. Audit ground-truth three-species fold-change recovery (optional, requires HYE_reviewed.fasta)
python benchmarks/audit_hye_quant.py \
  --fasta ./hye_demo/HYE_reviewed.fasta \
  --method ImmeDIAte=./hye_demo/out_search/immediate_hye.pg_matrix.tsv
```

### Workflow 2: Build Your Own Empirical Library from `.raw` Runs Using Pre-Predicted Human Library

Ideal for human cohorts on any LC gradient (5 min, 8 min, 30 min, 60 min) — download & unzip `human_uniprot_2026_predicted.parquet.zip` from Releases `v2.2.0` (extracts `predicted_lib.parquet`), distill once on representative `.raw` runs (e.g., `--pass1-max-runs 6` or all runs), then fast-search your entire cohort:

```bash
# Step A: Distill an instrument-specific empirical library (`./my_cohort/lib_distill/rtdia_empirical.parquet`)
immediate build-lib \
  --predicted-lib ./libs/predicted_lib.parquet \
  --raw-dir ./my_cohort/raw \
  --pass1-max-runs 6 \
  --chunk-targets 128000 \
  --out-dir ./my_cohort/lib_distill

# Step B: Fast search + zero-reread MBR + SEB-Huber-BTF quantification across the full cohort
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --rt-half-win 20.0 \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```
*(Tip: Use `--rt-half-win 20.0` for 5–10 min fast gradients, or `--rt-half-win 45.0` and `--chunk-targets 64000` for 30–60 min gradients.)*

### Workflow 3: Custom FASTA → Predict Spectral Library → Distill & Search

For custom species (mouse, yeast, bacteria, multi-species) or variable modifications (`--ox-m`, `--nterm-acetyl`):

```bash
# Step A: Predict a whole-proteome spectral library from FASTA on GPU
immediate predict-lib \
  --fasta ./my_species.fasta \
  --out ./libs/my_species_predicted.parquet \
  --peptdeep-home ./peptdeep_cache \
  --nce 27.0 --instrument Lumos --charges 2,3,4 \
  --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1

# Step B: Distill empirical library from representative .raw runs
immediate build-lib \
  --predicted-lib ./libs/my_species_predicted.parquet \
  --raw-dir ./my_cohort/raw \
  --out-dir ./my_cohort/lib_distill

# Step C: Fast cohort search & quantification
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```

### Native Desktop App & Offline Web Studio (`webapp/`)

ImmeDIAte ships with a **lightweight native desktop app** powered by `pywebview` (~2 MB, uses OS Edge WebView2 on Windows and WKWebView on macOS — zero Chromium bundle). Prebuilt offline frontend assets (`webapp/frontend/dist`) are ready to use with **no Node.js required on Windows workstations**:

```bash
# 1. Install lightweight desktop shell dependencies (once)
pip install -r webapp/requirements-desktop.txt

# 2. Launch native Desktop App (Windows: GPU Search + Result Studio; macOS: CPU Result Studio + Stage-2 Re-Quant)
immediate app
immediate app --demo                        # Built-in 12-run demo cohort (pure CPU, no .raw needed)
immediate app --cohort ./my_cohort/out      # Open an existing cohort output folder directly
```

- **One-Click Launchers**: [`scripts/launch_immediate_windows.bat`](scripts/launch_immediate_windows.bat) (Windows) and [`scripts/launch_immediate_macos.command`](scripts/launch_immediate_macos.command) (macOS).
- **Browser / LAN Mode**: Run `immediate web --host 0.0.0.0 --port 8080 --cohort ./my_cohort/out` to share results over a lab network.
- *(Only needed if modifying frontend source code: `cd webapp/frontend && npm install && npm run build`.)*

---

## Documentation & Unit Tests

- **Full English Documentation**: [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md)
- **完整中文使用文档**: [`docs/DOCUMENTATION_ZH.md`](docs/DOCUMENTATION_ZH.md)
- **Desktop App & Web Studio Guide**: [`webapp/README.md`](webapp/README.md) | [`webapp/USER_GUIDE.md`](webapp/USER_GUIDE.md)
- **Run Unit Tests**:
  ```bash
  PYTHONPATH=engine:. python -m unittest discover -s tests -v
  ```

---

## License

ImmeDIAte is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — permissive MIT-style terms for everyone except Excluded Parties as defined in Section 2 of [`LICENSE`](LICENSE) (see also [`NOTICE`](NOTICE)).

Thermo `RawFileReader` assemblies are retrieved via official NuGet packages at build time and are not redistributed in this repository.
