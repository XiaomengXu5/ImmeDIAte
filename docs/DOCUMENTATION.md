# ImmeDIAte (`v2.3`) — User & Developer Documentation

**English** | [中文文档](DOCUMENTATION_ZH.md) | [README (EN)](../README.md) | [中文首页](../README_zh.md)

**ImmeDIAte** (`rtdia`, `RT-GPU-DIA v2.3`) is a GPU-native, clean-room Data-Independent Acquisition (DIA) proteomics engine built to run **spectral library prediction, empirical library distillation, fast library-based cohort search, zero-reread joint Match-Between-Runs (MBR), robust protein quantification (`SEB-Huber-BTF`), physical causal QC, and offline chromatographic visualization** on a single consumer workstation GPU (e.g., NVIDIA RTX 3060 12 GB).

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Hardware & Software Requirements](#2-hardware--software-requirements)
3. [Installation](#3-installation)
4. [Pre-Built Libraries (GitHub Releases `v2.2.0`)](#4-pre-built-libraries-github-releases-v220)
5. [Three Core Practical Workflows](#5-three-core-practical-workflows)
6. [Complete CLI Reference (`immediate` & Scripts)](#6-complete-cli-reference-immediate--scripts)
7. [Output Files & Data Schemas](#7-output-files--data-schemas)
8. [Algorithmic Components](#8-algorithmic-components)
9. [ImmeDIAte Web — Offline Explorer & XIC Studio](#9-immediate-web--offline-explorer--xic-studio)
10. [Developer Guide & Unit Tests](#10-developer-guide--unit-tests)
11. [Troubleshooting & FAQ](#11-troubleshooting--faq)
12. [License (`MITNC-1.0`) & Third-Party Notices](#12-license-mitnc-10--third-party-notices)

---

## 1. Architecture Overview

ImmeDIAte separates library generation, raw decoding, GPU extraction, cross-run cohort quantification, and interactive inspection into modular stages:

```mermaid
flowchart LR
    FASTA["UniProt FASTA"] -->|"immediate predict-lib"| PLIB["Pre-Predicted Library<br/>(predicted_lib.parquet)"]
    REL["GitHub Releases v2.2.0<br/>Pre-Built Libraries"] --> PLIB
    REL --> ELIB
    RAW["Thermo .raw files"] --> DEC[".NET 8 Raw2Csr Decoder<br/>Dynamic CSR (.csrbin)"]
    PLIB -->|"immediate build-lib<br/>(Chunked Pass-1 GPU)"| ELIB["Instrument-Specific<br/>Empirical Library<br/>(rtdia_empirical.parquet)"]
    DEC --> ELIB
    ELIB -->|"immediate search<br/>(Triton K1 + 3-Fold MLP)"| GQ["Compact .gpuquant (ZSTD)<br/>Top-3 Apexes + 32 Features"]
    DEC --> GQ
    GQ -->|"Stage 2 Zero-Reread<br/>Joint MBR + SEB-Huber-BTF"| MAT["pg_matrix.tsv / pr_matrix.tsv<br/>qc_summary.tsv"]
    GQ -->|"immediate web"| WEB["ImmeDIAte Web Studio<br/>Tier-1 Features & Tier-2 Raw XIC"]
    DEC -.-> WEB
    MAT --> WEB
```

---

## 2. Hardware & Software Requirements

| Component | Recommended (Full GPU Pipeline) | Minimum (Web Studio / CPU Tests) |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GPU with CUDA 12.x (`≥ 8 GB` VRAM; tested on RTX 3060 12 GB) | Not required |
| **CPU / RAM** | 8–16+ cores, `≥ 32 GB` RAM (`64 GB` recommended for >3M-precursor FASTAs) | 4+ cores, `8 GB` RAM |
| **Storage** | NVMe SSD (`≥ 50 GB` free for `.raw`, `.csrbin`, `.gpuquant`, and caches) | `2 GB` free |
| **OS** | Windows 10/11 (native) or Linux / WSL2 (Ubuntu 22.04+) | Windows, Linux, or macOS |
| **Runtime** | Python `3.10–3.12`, `.NET 8 SDK` (for `.raw` decoding), Node.js `18+` (for Web UI) | Python `3.10–3.12`, Node.js `18+` |

---

## 3. Installation

### 3.1 Windows Workstation (Native NVIDIA GPU)

```bat
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

conda create -n immediate python=3.11 -y
conda activate immediate

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "triton-windows>=3.2.0,<3.3.0" numpy scipy polars pyarrow
:: Optional: required only for `immediate predict-lib` (FASTA prediction) or DirectLFQ baseline
pip install peptdeep directlfq

:: Install the `immediate` command-line tool and `rtdia` package
pip install -e engine --no-deps

:: Build .NET 8 Raw2Csr decoder (auto-fetches official Thermo NuGet packages)
powershell -ExecutionPolicy Bypass -File scripts\windows_bootstrap.ps1

:: One-time Thermo RawFileReader EULA acknowledgment
setx RTDIA_ACCEPT_THERMO_EULA 1
```

Verify installation:
```bat
immediate --help
```

### 3.2 Linux / WSL2 (NVIDIA CUDA)

```bash
git clone https://github.com/XiaomengXu5/ImmeDIAte.git
cd ImmeDIAte

bash scripts/cloud_bootstrap.sh
pip install -e engine --no-deps
# Optional for FASTA library prediction & DirectLFQ baseline:
pip install peptdeep directlfq

export RTDIA_ACCEPT_THERMO_EULA=1
immediate --help
```

### 3.3 macOS / CPU-Only Setup (Web Explorer & Unit Tests)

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

## 4. Pre-Built Libraries (GitHub Releases `v2.2.0`)

Two ready-to-use `.parquet` spectral libraries are provided on [**GitHub Releases (`v2.2.0`)**](https://github.com/XiaomengXu5/ImmeDIAte/releases/tag/2.2.0):

### 4.1 [`hye_PXD046444_empirical.parquet.zip`](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/hye_PXD046444_empirical.parquet.zip) (Public 6-Run HYE Empirical Library)
- **Purpose**: 1-minute quick start and ground-truth quantification verification on public Orbitrap Astral data (unzips to `rtdia_empirical.parquet`).
- **How it was generated**:
  - Input raw runs: 6 public Orbitrap Astral 30-min HYE runs from PRIDE **`PXD046444`** (`20230324_OLEP08_200ng_30min_E10H50Y40_180K_2Th3p5ms_01..03.raw` and `E40H50Y10_01..03.raw`).
  - Input FASTA: Concatenated reviewed Swiss-Prot proteomes of *Homo sapiens* (`UP000005640`), *Saccharomyces cerevisiae* (`UP000002311`), and *Escherichia coli* K-12 (`UP000000625`).
  - Exact command:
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
- **How to run it**: Unzip and pass `rtdia_empirical.parquet` directly to `immediate search --speclib ./hye_demo/rtdia_empirical.parquet --rt-half-win 45.0 ...` (see Workflow 1 below).

### 4.2 [`human_uniprot_2026_predicted.parquet.zip`](https://github.com/XiaomengXu5/ImmeDIAte/releases/download/2.2.0/human_uniprot_2026_predicted.parquet.zip) (Pre-Predicted Human Swiss-Prot Library)
- **Purpose**: Lets human DIA users **skip installing `peptdeep` and skip 10-minute GPU prediction**. Contains `2,673,346` predicted precursors (`296.5 MB` ZSTD Parquet; unzips to `predicted_lib.parquet`) ready for chunked empirical distillation on any LC gradient.
- **How it was generated**:
  - Input FASTA: UniProtKB Reviewed *Homo sapiens* Swiss-Prot proteome (`23,779` accessions).
  - Digestion & prediction parameters: Trypsin (`K/R`, `MC ≤ 1`, `7–30 AA`, N-term Met excision, fixed `Carbamidomethyl@C`), `380–980 m/z`, charges `2, 3, 4`, Top-12 monoisotopic `b/y` fragments (`200–1800 m/z`), AlphaPeptDeep generic GPU models (`NCE=27.0`, `instrument=Lumos`).
  - Exact command:
    ```bash
    immediate predict-lib \
      --fasta uniprot_human_reviewed.fasta \
      --out human_uniprot_2026_predicted.parquet \
      --peptdeep-home ./peptdeep_cache \
      --nce 27.0 --instrument Lumos --charges 2,3,4 \
      --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1
    ```
- **How to run it**: Unzip and pass `predicted_lib.parquet` directly to `immediate build-lib --predicted-lib ./libs/predicted_lib.parquet --raw-dir ...` to distill a compact empirical library tailored to your instrument and gradient (see Workflow 2 below).

---

## 5. Three Core Practical Workflows

### Workflow 1: Fast Cohort Search with an Empirical Library (`immediate search`)

Use this whenever you already have an empirical `.parquet` library (from Releases `v2.2.0`, from `immediate build-lib`, or a DIA-NN `report-lib.parquet`).

**Public 6-run HYE example (`PXD046444`):**
```bash
# 1. Download the 6 public HYE .raw files from PRIDE (use --proxy "" for direct connection)
python benchmarks/download_hye_fast.py --out-dir ./hye_demo/raw --proxy "" --workers 8

# 2. Download & unzip `hye_PXD046444_empirical.parquet.zip` from Releases v2.2.0
#    (extracts `rtdia_empirical.parquet`), then search & quantify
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

# 4. Compare quantification solvers on the identical cached .gpuquant inputs (optional)
python benchmarks/bench_hye_ablation.py \
  --fasta ./hye_demo/HYE_reviewed.fasta \
  --cohort-dir ./hye_demo/out_search \
  --out-dir ./hye_demo/ablation
```

### Workflow 2: Pre-Predicted Human Library → Distill Instrument Empirical Library → Fast Cohort Search

Best practice for **human cohorts** on any LC gradient:
```bash
# Step A: Unzip `human_uniprot_2026_predicted.parquet.zip` -> `./libs/predicted_lib.parquet`,
#         then distill a compact empirical library (`./my_cohort/lib_distill/rtdia_empirical.parquet`)
#         from 6 representative .raw runs (or omit --pass1-max-runs to use all runs)
immediate build-lib \
  --predicted-lib ./libs/predicted_lib.parquet \
  --raw-dir ./my_cohort/raw \
  --pass1-max-runs 6 \
  --chunk-targets 128000 \
  --out-dir ./my_cohort/lib_distill

# Step B: Fast search + zero-reread MBR + SEB-Huber-BTF quantification across the entire cohort
immediate search \
  --raw-dir ./my_cohort/raw \
  --speclib ./my_cohort/lib_distill/rtdia_empirical.parquet \
  --rt-half-win 20.0 \
  --decoy-mode mutated \
  --out-dir ./my_cohort/out \
  --out-prefix my_cohort
```
> **Gradient Rule of Thumb**: Use `--rt-half-win 20.0` for 5–10 min fast gradients, and `--rt-half-win 45.0` (with `--chunk-targets 64000` on 12 GB GPUs) for 30–60 min gradients.

### Workflow 3: Custom FASTA → Predict Library → Distill Empirical Library → Search

Use this for **non-human species** (mouse, yeast, bacteria, multi-species), **custom PTMs** (`--ox-m`, `--nterm-acetyl`), or **custom m/z ranges**:
```bash
# Step A: Predict a whole-proteome spectral library from FASTA on GPU
immediate predict-lib \
  --fasta ./my_species.fasta \
  --out ./libs/my_species_predicted.parquet \
  --peptdeep-home ./peptdeep_cache \
  --nce 27.0 --instrument Lumos --charges 2,3,4 \
  --min-prec-mz 380 --max-prec-mz 980 --missed-cleavages 1

# Step B: Distill an instrument-specific empirical library from .raw runs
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

*(Bonus: Prefer running Step A/B/C in a single unattended command? Use `immediate run-libfree --fasta <proteome.fasta> --raw-dir <raw_dir> --out-dir <out_dir>` — or pass `--predicted-lib <existing.parquet>` without `--fasta`.)*

---

## 6. Complete CLI Reference (`immediate` & Scripts)

All commands are available both via `immediate <command>` (after `pip install -e engine --no-deps`) and via `python -m rtdia.cli <command>`.

### 6.1 `immediate search` *(wraps `benchmarks/run_cohort_stage1.py`)*

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--raw-dir` | *(required)* | Directory containing Thermo `.raw` files. |
| `--raw-glob` | `*.raw` | Glob pattern for selecting `.raw` files. |
| `--speclib` | *(required)* | Empirical spectral library `.parquet` path (ImmeDIAte native or DIA-NN `report-lib.parquet`). |
| `--out-dir` | *(required)* | Output directory for `.gpuquant`, matrices, and QC summary. |
| `--out-prefix` | `immediate_cohort` | Filename prefix for exported TSV matrices. |
| `--rt-half-win` | `20.0` | Calibrated RT search half-window in seconds (`20.0` for 5–10 min; `45.0` for ≥30 min). |
| `--phys-quant-mode` | `trapz_hw1_ms1_7scan` | Triton peak integration mode (`trapz_hw1_ms1_7scan`, `trapz_hw2_ms1_7scan`, `ms2_trapz_only`, `ms1_7scan_only`, `legacy`). |
| `--quant-backend` | `huber_irls` | Protein solver: `huber_irls` (`SEB-Huber-BTF`), `maxlfq`, or `directlfq`. |
| `--mbr-mode` | `joint_pass2` | Cross-run MBR mode: `joint_pass2` or `legacy_marginal`. |
| `--joint-max-pep` | `0.12` | Local PEP ceiling for Joint Pass-2 MBR rescue. |
| `--decoy-mode` | `pseudo_reverse` | Decoy mode: `mutated` (recommended for library-free/distilled libraries) or `pseudo_reverse`. |
| `--no-soft-coel-prior` | `False` | Disable continuous co-elution soft prior in `SEB-Huber-BTF`. |
| `--threads` | `16` | `.NET 8 Raw2Csr` decoding threads. |
| `--skip-existing` | `False` | Reuse existing `.gpuquant` files and run Stage 2 immediately. |

### 6.2 `immediate predict-lib` *(wraps `rtdia.predict_lib`)*

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--fasta` | *(required unless RT fine-tuning)* | Input UniProt FASTA path. |
| `--out` | *(required)* | Output predicted library `.parquet` path. |
| `--peptdeep-home` | `<out_dir>/_peptdeep_models` | Local cache directory for AlphaPeptDeep weights. |
| `--nce` / `--instrument` | `27.0` / `Lumos` | HCD collision energy and instrument embedding. |
| `--charges` | `2,3,4` | Comma-separated precursor charge states. |
| `--min-prec-mz` / `--max-prec-mz` | `380.0` / `980.0` | Precursor `m/z` range matching DIA acquisition. |
| `--min-len` / `--max-len` | `7` / `30` | Peptide length bounds (amino acids). |
| `--missed-cleavages` | `1` | Maximum tryptic missed cleavages. |
| `--ox-m` / `--nterm-acetyl` | `False` | Enable variable `Oxidation@M` or `Acetyl@Protein N-term`. |
| `--batch-size` | `50000` | Precursors per GPU inference batch. |
| `--finetune-rt-from` | `None` | Optional `rtdia_empirical.parquet` to run fast GPU RT transfer learning on `--base-predicted-lib`. |

### 6.3 `immediate build-lib` & `immediate run-libfree` *(wraps `benchmarks/run_libfree_pipeline.py`)*

`immediate build-lib` automatically stops right after distilling `rtdia_empirical.parquet`; `immediate run-libfree` continues directly into Pass-2 cohort search and quantification.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--predicted-lib` | `<out_dir>/predicted_lib.parquet` | Pre-predicted `.parquet` library (if existing, automatically reused with no `--fasta` needed!). |
| `--fasta` | `None` | UniProt FASTA path (required only if `--predicted-lib` does not exist yet). |
| `--raw-dir` | *(required)* | Directory containing Thermo `.raw` files. |
| `--out-dir` | *(required)* | Output directory. |
| `--empirical-lib` | `<out_dir>/rtdia_empirical.parquet` | Destination path for the distilled empirical library. |
| `--pass1-max-runs` | `None` *(all runs)* | Cap Pass-1 distillation to `K` evenly stratified runs for faster library building on large cohorts. |
| `--chunk-targets` | `128000` | Target precursors per GPU chunk (`64000` recommended for 30–60 min runs on 12 GB VRAM). |
| `--distill-fdr` | `0.01` | Global FDR cutoff for empirical library distillation. |
| `--pass2-rt-half-win` | `20.0` | Pass-2 RT half-window in seconds (only used by `run-libfree`). |
| `--skip-existing` | `False` | Reuse cached intermediate files cleanly. |

### 6.4 Standalone Tools (`Raw2Csr` & Entrapment FDR Audit)

- **Standalone `.raw` → `.csrbin` decoder**:
  ```bash
  dotnet decoder/bin/Release/net8.0/Raw2Csr.dll \
    --input /path/to/Sample_01.raw \
    --output /path/to/Sample_01.csrbin \
    --threads 16
  ```
- **Entrapment FDR audit** (Wen et al., *Nature Methods* 2025):
  ```bash
  python benchmarks/audit_entrapment_fdr.py \
    --human-fasta /path/to/human_reviewed.fasta \
    --entrap-fasta /path/to/entrapment.fasta \
    --predicted-lib /path/to/predicted_lib.parquet \
    --out-dir /path/to/entrapment_out \
    --out-prefix rtdia_entrapment
  ```

---

## 7. Output Files & Data Schemas

| File / Folder | Description |
| :--- | :--- |
| `<prefix>.pg_matrix.primary.tsv` | **Primary high-confidence protein-group matrix** (`N.Sequences >= 2`, `Reporting.Tier == primary_2plus_pep`). Recommended default input for downstream quantitative and differential proteomics analyses. |
| `<prefix>.pg_matrix.tsv` | **Complete protein-group quantification matrix** (nominal 1% Picked-then-Stratified Protein FDR; empirical calibration applies to the primary `N.Sequences >= 2` tier, while `N.Sequences == 1` rows are explicitly tagged as exploratory). Columns: `Protein.Group`, `Genes`, `N.Sequences`, `Reporting.Tier` (`primary_2plus_pep` or `exploratory_1pep`), followed by one column per run reporting linear-scale relative protein abundances (**ImmeDIAte / BTF protein intensity** under default `--quant-backend huber_irls`; unnormalized by default, missing entries written as empty/`NaN` with no imputation). Intended for within-protein cross-sample relative quantification (not cross-protein absolute concentration); supports standard downstream `log2` transformation, design-matched normalization, and differential testing. For rare proteins split into disconnected run components with no shared transitions (`<0.1%` in typical cohorts), cross-component ratios reflect per-component precursor reference anchoring rather than direct paired transitions. |
| `<prefix>.pr_matrix.tsv` | **Precursor quantification matrix** (global 1% precursor FDR + MBR rescues). Columns: `Precursor.Id`, `Protein.Group`, `Genes`, followed by per-run precursor quantities. |
| `<prefix>.qc_summary.tsv` | **Per-run physical causal QC & telemetry table**: `Run`, `N_Precursors_1pct`, `N_ProteinGroups_1pct`, `RT_MAD_sec`, `Empirical_FWHM_sec`, `MS2_PPM_Bias`, `MS1_PPM_Bias`, `PEG_Comb_Score`, `PreGrad_BG_TIC`, `Pct_MS1_MaxIIT`, `QC_Fault_State`, `Recommended_Action`. |
| `gpuquant/<run>.gpuquant` | **Compact Stage-1 intermediate** (ZSTD + `BYTE_STREAM_SPLIT` Parquet) retaining symmetric Top-3 Target/Decoy apexes, 32 physical features, 12 fragment areas & LOO scores, MS1 isotope areas, and JSON calibration/telemetry metadata in the footer. |
| `library_index.parquet` | Precursor-to-protein/gene lookup index used by Stage 2 and ImmeDIAte Web Studio. |
| `rtdia_empirical.parquet` | Distilled instrument-specific empirical spectral library produced by `immediate build-lib`. |
| `csrbin/<run>.csrbin` | *(Optional)* 64-byte aligned dynamic-window CSR file (`RTDIAV21`). Keeping `.csrbin` unlocks Tier-2 scan-by-scan MS1/MS2 raw XICs in ImmeDIAte Web Studio. |

---

## 8. Algorithmic Components

1. **Sampling-Aware Zero-Spill Triton Kernel (`K1`, `engine/rtdia/triton_kernels.py`)**: 64-register, zero-spill `[16×16]` two-pass Triton kernel combining centered scan-interval-weighted (Voronoi) MS2 quadrature (normalized by run median MS2 `dt`), apex-centered 7-scan non-uniform trapezoidal Orbitrap MS1 isotope integration (normalized by run median MS1 `dt`), and closed-form Leave-One-Out (`LOO`) unit-norm co-elution Pearson $r_f^{\text{LOO}}$.
2. **Calibration & Sequence-Grouped Residual MLP (`calibration.py`, `scoring.py`)**: 2D RANSAC + PAVA RT calibration, MS1/MS2 ppm calibration, sequence-grouped 3-fold unbounded residual GPU MLP, decoy-tail quantile alignment, symmetric 2D-hashed co-elution competition, and independent 1% precursor / Picked-Protein FDR.
3. **Zero-Reread Joint Pass-2 MBR (`joint_mbr.py`, `stage2_cohort.py`)**: Cohort consensus iRT map + sequence-grouped 3-fold 2-round cross-validated joint scoring over cached Top-3 Target/Decoy sketches. Existing-protein precursor reinforcement requires joint $q \le 0.01$ and local $\text{PEP} \le 0.12$; transfers creating brand-new protein×run cells apply a conservative precursor-level 1% marginal-q filter (`new_pg_cell_gate="marginal"`, replacing joint-q/PEP with `marginal_q <= 0.01`, whereas `marginal_pep` enforces both).
4. **Robust Additive Joint Quantification (`SEB-Huber-BTF`, `quant_bilinear.py`)**: Unites MS2 fragments and MS1 precursor envelopes via a continuous co-elution soft prior, Smyth-style arithmetic Empirical-Bayes variance shrinkage of robust transition variance estimates, and a convex Huber objective (at fixed scale/weights, Cauchy polish disabled by default) whose inner weighted least-squares subproblems are solved via batched Flat-CSR Schur-complement PCG (`O(TR)` per matrix-free matvec on GPU).
5. **FAIMS-Safe 4-Way Physical Causal QC (`qc_plugin/causal_qc.py`)**: Classifies `NORMAL`, `MISSED_INJECTION_EMPTY_VIAL`, `COLUMN_AGING_DRIFT`, `CLOGGED_EMITTER_SPRAY_LOST`, and `PEG_DETERGENT_CONTAMINATION` from pre-gradient solvent TIC, `%MaxIIT`, 3-rung PEG comb score, and RT/FWHM drift.

---

## 9. ImmeDIAte Web — Offline Explorer & XIC Studio

```bash
pip install -r webapp/requirements-web.txt
cd webapp/frontend && npm install && npm run build && cd ../..

# Launch with built-in 12-run demo cohort (pure CPU)
immediate web --port 8080 --demo

# Or browse your own cohort output folder
immediate web --host 0.0.0.0 --port 8080 --cohort /path/to/output
```

See [`webapp/README.md`](../webapp/README.md) and [`webapp/USER_GUIDE.md`](../webapp/USER_GUIDE.md) for the full 4-tab visual guide (Overview & QC, Matrix Analytics & Volcano, Two-Tier Chromatographic Explainability Studio, and Folder Search Runner).

---

## 10. Developer Guide & Unit Tests

- Core package layout (`engine/rtdia/`): `cli.py`, `protocol.py`, `speclib.py`, `predict_lib.py`, `calibration.py`, `triton_kernels.py`, `golden_pytorch.py`, `scoring.py`, `search_stage1.py`, `search_libfree.py`, `gpuquant.py`, `joint_mbr.py`, `quant_bilinear.py`, `stage2_cohort.py`, `postprocess.py`.
- Run all unit tests:
  ```bash
  PYTHONPATH=engine:. python -m unittest discover -s tests -v
  ```

---

## 11. Troubleshooting & FAQ

- **Q: Can I pass `human_uniprot_2026_predicted.parquet` directly to `immediate search`?**  
  No — `immediate search` loads the full library into VRAM at once and is optimized for empirical libraries (`~20k–500k` precursors). For 2.7M-precursor whole-proteome predicted libraries, run `immediate build-lib --predicted-lib human_uniprot_2026_predicted.parquet ...` first (or `immediate run-libfree --predicted-lib ...`). `immediate search` will also print a friendly reminder if you accidentally pass a >800k-row library.
- **Q: `Raw2Csr` exits with a Thermo license message.**  
  Set `RTDIA_ACCEPT_THERMO_EULA=1` or pass `--accept-thermo-license`.
- **Q: CUDA out-of-memory on 8–12 GB GPUs during 30–60 min library distillation.**  
  Set `--chunk-targets 64000` (or `32000`).
- **Q: Low identifications on 30–60 min gradients in `immediate search`.**  
  Pass `--rt-half-win 45.0` (the default `20.0` s is tuned for 5–10 min fast gradients).
- **Q: `download_hye_fast.py` fails to connect without a local proxy.**  
  Pass `--proxy ""` explicitly.

---

## 12. License (`MITNC-1.0`) & Third-Party Notices

ImmeDIAte is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`)** — see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE) for full terms. External dependencies remain governed by their respective licenses.
