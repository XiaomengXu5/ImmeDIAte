# ImmeDIAte Web v1 — Result Explorer & Chromatographic Explainability Studio

`ImmeDIAte Web` is a **standalone, engine-decoupled, 100% offline-capable** web viewer for `RT-GPU-DIA` (`rtdia`) cohorts. It runs purely on CPU (macOS, Windows, Linux — zero GPU or Thermo SDK dependency) and reads standard cohort artifacts in read-only mode so it can also be embedded directly into future multi-instrument proteomics platforms.

> **中文详细使用说明**：参见 [`USER_GUIDE.md`](./USER_GUIDE.md)（包含每个页面含义、交互功能、快捷键与推荐分析闭环）。

---

## Key Capabilities

1. **Overview & Run QC**
   - Global cohort KPIs, per-run Protein Group / Precursor identification bars colored by FAIMS-safe 4-way Physical Causal QC (`NORMAL`, `MISSED_INJECTION_EMPTY_VIAL`, `COLUMN_AGING_DRIFT`, `CLOGGED_EMITTER_SPRAY_LOST`, `PEG_DETERGENT_CONTAMINATION`).
   - Calibration & telemetry stability tracks (`RT_MAD`, empirical FWHM, MS1/MS2 ppm bias, 3-rung PEG comb score, `0–0.8 min` solvent baseline TIC, `%MaxIIT`) read directly from `.gpuquant` v2.1 footers (`< 1 ms/run`).
   - Inline Condition Group editor & one-click TSV downloads (`pg_matrix.tsv`, `pr_matrix.tsv`, `qc_summary.tsv`).

2. **Matrix Analytics & Differential Volcano**
   - Sample PCA (SVD), Within-Group Replicate CV% distribution, Log2 Pearson $R$ Correlation Heatmap, and Run Intensity Quantile Boxplot.
   - Vectorized Welch's t-test + Benjamini-Hochberg FDR **Volcano Plot** — clicking any protein dot jumps straight into its **Chromatographic Explainability Studio**.

3. **Two-Tier Chromatographic Explainability Studio**
   - **Tier-1 (Zero-Reread from `.gpuquant` + `library_index.parquet`, `< 10 ms`)**:
     - Interactive **Top-3 Candidate Apex Competition** (switch between Rank 0 / 1 / 2 to see why the primary peak won or why Stage-2 MBR rescued an apex).
     - **12-Fragment Library-vs-Observed Mirror Plot + LOO Co-Elution Audit** (`r_LOO >= 0.70` clean transitions vs `< 0.70` chimeric/interfered transitions pruned from quantification).
     - **Cross-Run MBR & RT Alignment Provenance** across the entire cohort.
     - **Frozen 32-Feature Physical Evidence Decomposition** (`FeatureIdx 0..31`) grouped into 4 physical pillars + 6-axis Evidence Radar.
   - **Tier-2 (True Scan-by-Scan XIC from `.csrbin` + spectral library `.parquet`, `< 5 ms` on CPU `mmap`)**:
     - Overlaid **12-Fragment MS2 Raw XIC traces** with toggleable *"Hide Chimeric Frags"*, shaded physical integration window (`|s - apex| <= hw`), Top-3 apex lines, and calibrated predicted iRT reference.
     - Synchronized **Orbitrap MS1 Isotope Envelope XIC** (`M-1` chimera check, `M0`, `M+1`, `M+2`) and apex fragment mass error (`ppm`) audit.
     - Works out-of-the-box when `.csrbin` files sit in `<cohort>/csrbin/` or are linked via **Link `.csrbin` Folder** in the UI.

---

## Quick Start

### 1. Install Lightweight Web Dependencies
Inside your existing Python environment (e.g., `W:\rtdia_env` on Windows or `webapp/.venv` on macOS/Linux):
```bash
pip install -r webapp/requirements-web.txt
```

### 2. Build Offline Frontend Bundle (one-time, requires Node 18+)
```bash
cd webapp/frontend
npm install
npm run build
cd ../..
```

### 3. Launch ImmeDIAte Web
**Windows Workstation (LAN access + pre-load a real cohort):**
```bat
python webapp\start_immediate_web.py --host 0.0.0.0 --port 8080 --cohort /path/to/cohort_output
```

**macOS / Linux (Launch with built-in 12-run authentic Demo Cohort including `.gpuquant` + `.csrbin`):**
```bash
webapp/.venv/bin/python webapp/start_immediate_web.py --port 8080 --demo
```

Open `http://127.0.0.1:8080` locally or `http://<workstation-lan-ip>:8080` from any lab browser.

---

## Embedding in Multi-Instrument Platforms

- **FastAPI Router Mount**:
  ```python
  from webapp.backend.app import create_api_router
  parent_app.include_router(create_api_router(), prefix="/immediate")
  ```
- **URL Deep-Linking (for iframe / external table links)**:
  ```text
  http://<host>:8080/?cohort=<cohort_id>&tab=explain&protein=P07900&run=Demo_Drug_56C_R1
  ```
- **Optional Root Path Restriction**: set `IMMEDIATE_ALLOWED_ROOTS` (`:` separated on POSIX, `;` separated on Windows) to restrict server-side directory browsing.
