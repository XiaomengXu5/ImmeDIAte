export interface BrowseRoot {
  label: string;
  path: string;
}

export interface DirectoryArtifacts {
  is_cohort_dir: boolean;
  has_pg_matrix: boolean;
  has_pr_matrix: boolean;
  has_qc_summary: boolean;
  has_staver: boolean;
  has_library_index: boolean;
  n_gpuquant: number;
  n_csrbin: number;
  n_speclib: number;
  n_raw?: number;
  n_fasta?: number;
  pg_matrix_names: string[];
}

export interface BrowseResponse {
  current_path: string;
  parent_path: string | null;
  roots: BrowseRoot[];
  current_artifacts: DirectoryArtifacts;
  directories: {
    name: string;
    path: string;
    is_cohort_dir: boolean;
    n_gpuquant: number;
    n_csrbin: number;
    n_raw?: number;
    has_pg_matrix: boolean;
  }[];
  files: {
    name: string;
    path: string;
    ext: string;
    size_mb: number;
  }[];
}

export interface PinnedCohort {
  id: string;
  label: string;
  path: string;
  exists: boolean;
  is_demo: boolean;
}

export interface RunQcRow {
  run_name: string;
  group: string;
  n_proteins: number;
  n_precursors: number;
  n_proteins_1pct: number;
  n_precursors_1pct: number;
  missing_pct: number;
  decode_s: number;
  stage1_total_s: number;
  ms2_kernel_ms: number;
  rt_mad_sec: number;
  ms2_ppm_bias: number;
  ms1_ppm_bias: number;
  peg_comb_score: number;
  pre_grad_bg_tic: number;
  grad_tic_mean: number;
  pct_ms1_at_max_iit: number;
  empirical_fwhm_sec: number;
  gpuquant_mb: number;
  qc_fault: string;
  qc_action: string;
  qc_reason: string;
  has_gpuquant: boolean;
  has_csrbin: boolean;
}

export interface CohortOverview {
  cohort_id: string;
  label: string;
  root_dir: string;
  artifacts: {
    pg_matrix: string | null;
    pr_matrix: string | null;
    qc_summary: string | null;
    staver_pg: string | null;
    library_index: string | null;
    speclib: string | null;
    n_gpuquant: number;
    n_csrbin: number;
    tier1_explain_ready: boolean;
    tier2_xic_ready: boolean;
  };
  kpis: {
    n_runs: number;
    n_proteins: number;
    n_precursors: number;
    matrix_completeness_pct: number;
    median_cv_pct: number;
    n_healthy_runs: number;
    n_groups: number;
  };
  groups: Record<string, string>;
  unique_groups: string[];
  runs: RunQcRow[];
}

export interface CohortAnalytics {
  run_names: string[];
  groups: Record<string, string>;
  correlation_matrix: number[][];
  intensity_quantiles: {
    run_name: string;
    group: string;
    q05: number;
    q25: number;
    median: number;
    q75: number;
    q95: number;
    n_detected: number;
    missing_pct: number;
  }[];
  pca: {
    points: {
      run_name: string;
      group: string;
      pc1: number;
      pc2: number;
    }[];
    explained_variance_pct: number[];
    n_features_used?: number;
  };
  cv: {
    overall_median_cv_pct: number;
    bin_edges: number[];
    groups: {
      group: string;
      n_runs: number;
      n_proteins: number;
      median_cv_pct: number;
      pct_under_20: number;
      pct_under_10: number;
    }[];
    hist_by_group: Record<string, number[]>;
  };
}

export interface VolcanoPoint {
  protein_group: string;
  genes: string;
  log2fc: number;
  neg_log10_p: number;
  pval: number;
  qval: number;
  mean_a: number;
  mean_b: number;
  regulation: 'up' | 'down' | 'ns';
}

export interface VolcanoResponse {
  group_a: string;
  group_b: string;
  n_runs_a: number;
  n_runs_b: number;
  fc_threshold: number;
  fdr_threshold: number;
  n_up: number;
  n_down: number;
  points: VolcanoPoint[];
  warning?: string;
}

export interface ProteinSummary {
  protein_group: string;
  genes: string;
  n_precursors: number;
  n_detected_runs: number;
  n_total_runs: number;
  completeness_pct: number;
  median_log2: number | null;
  cv_pct: number | null;
}

export interface ProteinDetail {
  protein_group: string;
  genes: string;
  profile: {
    run_name: string;
    group: string;
    intensity: number | null;
    log2_intensity: number | null;
    has_gpuquant: boolean;
    has_csrbin: boolean;
  }[];
  precursors: {
    precursor_id: number | null;
    precursor_str: string;
    pred_rt: number | null;
    proteotypic: boolean;
    n_detected_runs: number;
    completeness_pct: number;
    median_log2: number | null;
    runs: {
      run_name: string;
      log2_intensity: number | null;
      has_gpuquant: boolean;
      has_csrbin: boolean;
    }[];
  }[];
}

export interface Top3Apex {
  apex_rank: number;
  rt_sec: number;
  rt_calibrated: number;
  delta_rt_sec: number;
  stage1_score: number;
  stage1_qval: number;
  ms1_area_m0: number;
  cosine_raw: number;
  coelution_mean_r: number;
  n_matched_frags: number;
  n_clean_frags: number;
  is_recommended: boolean;
  is_selected: boolean;
  selection_reason: string;
}

export interface FragmentExplain {
  index: number;
  label: string;
  mz: number | null;
  lib_rel_int: number;
  obs_area: number;
  obs_rel_int: number;
  loo_corr: number;
  status: 'clean' | 'interfered' | 'missing';
  used_in_quant: boolean;
}

export interface FeaturePillar {
  id: string;
  title: string;
  features: {
    index: number;
    key: string;
    label: string;
    value: number;
    unit: string;
    status: 'good' | 'warn' | 'alert' | 'neutral';
    description: string;
  }[];
}

export interface PrecursorExplainResponse {
  available: boolean;
  reason?: string;
  precursor: {
    precursor_id: number | null;
    precursor_str: string;
    protein_group: string;
    genes: string;
    prec_mz: number;
    charge: number;
    pred_rt: number;
    frag_mz: number[];
    frag_int: number[];
    frag_labels: string[];
  };
  run_name: string;
  pr_final_quant: number | null;
  pr_final_log2?: number | null;
  has_csrbin: boolean;
  selected_rank?: number;
  top3_apexes: Top3Apex[];
  fragments: FragmentExplain[];
  feature_pillars: FeaturePillar[];
  radar?: { axis: string; score: number }[];
  interpretation_notes?: string[];
  run_calibration: Record<string, any>;
  run_telemetry: Record<string, any>;
}

export interface PrecursorProvenanceResponse {
  precursor: PrecursorExplainResponse['precursor'];
  runs: {
    run_name: string;
    group: string;
    evidence_state: 'stage1_id' | 'mbr_rescued' | 'candidate_only' | 'missing';
    log2_quant: number | null;
    rt_sec: number | null;
    delta_rt_sec: number | null;
    stage1_qval: number | null;
    stage1_score: number | null;
    apex_rank: number | null;
    n_clean_frags: number;
    coelution_mean_r: number | null;
    has_gpuquant: boolean;
    has_csrbin: boolean;
  }[];
}

export interface XicTraceResponse {
  available: boolean;
  reason?: string;
  precursor: PrecursorExplainResponse['precursor'];
  run_name: string;
  isolation_window?: [number, number];
  bucket_id?: number;
  center_rt_sec?: number;
  integration_window_rt?: [number, number];
  auto_half_scans?: number;
  ms2_tol_ppm?: number;
  ms1_tol_ppm?: number;
  ms2_ppm_bias?: number;
  ms1_ppm_bias?: number;
  rt_axis_ms2?: number[];
  ms2_traces?: {
    index: number;
    label: string;
    mz: number;
    lib_rel_int: number;
    loo_corr: number | null;
    status: 'clean' | 'interfered' | 'missing';
    intensities: number[];
  }[];
  rt_axis_ms1?: number[];
  ms1_traces?: {
    label: string;
    isotope_offset: number;
    mz: number;
    theo_rel_int: number;
    intensities: number[];
  }[];
  apex_ppm_errors?: {
    label: string;
    theo_mz: number;
    obs_mz: number;
    ppm_error: number;
    apex_intensity: number;
    status: string;
  }[];
  top3_apexes?: Top3Apex[];
}

export type SearchMode = 'libfree' | 'library' | 'stage2';

export interface SearchCapabilities {
  python_executable: string;
  has_torch: boolean;
  has_cuda: boolean;
  gpu_name: string | null;
  vram_gb: number | null;
  has_dotnet: boolean;
  has_raw2csr_dll: boolean;
  decoder_dll_path: string;
  can_run_raw_gpu: boolean;
  can_run_stage2_cpu: boolean;
}

export interface SearchJobRequestPayload {
  mode: SearchMode;
  out_dir: string;
  out_prefix: string;
  raw_dir?: string;
  raw_glob?: string;
  threads?: number;
  skip_existing?: boolean;
  max_runs?: number | null;
  fasta?: string;
  nce?: number;
  instrument?: string;
  missed_cleavages?: number;
  charges?: string;
  min_prec_mz?: number;
  max_prec_mz?: number;
  ox_m?: boolean;
  nterm_acetyl?: boolean;
  pass1_max_runs?: number | null;
  chunk_targets?: number;
  speclib?: string;
  rt_half_win?: number;
  decoy_mode?: 'mutated' | 'pseudo_reverse';
  phys_quant_mode?: 'trapz_hw1_ms1_7scan' | 'trapz_hw2_ms1_7scan' | 'legacy';
  cohort_dir?: string;
  quant_backend?: 'huber_irls' | 'maxlfq' | 'directlfq';
  mbr_mode?: 'joint_pass2' | 'legacy_marginal';
  joint_max_pep?: number;
  soft_coel_prior?: boolean;
  postprocess?: 'none' | 'staver';
}

export interface SearchJobRecord {
  job_id: string;
  mode: SearchMode;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  return_code: number | null;
  out_dir: string;
  out_prefix: string;
  cli_preview: string;
  request_summary: Record<string, any>;
  stage: string;
  runs_done: number;
  runs_total: number;
  error_message: string | null;
  recent_runs: {
    index: number;
    run_stem: string;
    n_precursors_1pct: number;
    n_proteins_1pct: number;
    rt_mad_sec: number;
    peg_comb_score: number;
    qc_fault: string;
  }[];
  log_count: number;
  logs?: string[];
}
