import type {
  BrowseResponse,
  CohortAnalytics,
  CohortOverview,
  PinnedCohort,
  PrecursorExplainResponse,
  PrecursorProvenanceResponse,
  ProteinDetail,
  ProteinSummary,
  SearchCapabilities,
  SearchJobRecord,
  SearchJobRequestPayload,
  VolcanoResponse,
  XicTraceResponse,
} from '../types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    fetchJson<{
      status: string;
      product: string;
      engine_protocol: string;
      platform: string;
      python: string;
    }>('/api/health'),

  browseFs: (path?: string) =>
    fetchJson<BrowseResponse>(
      path ? `/api/fs/browse?path=${encodeURIComponent(path)}` : '/api/fs/browse'
    ),

  listCohorts: () =>
    fetchJson<{ cohorts: PinnedCohort[]; roots: { label: string; path: string }[] }>('/api/cohorts'),

  openCohort: (path: string, reload = false) =>
    fetchJson<CohortOverview>('/api/cohorts/open', {
      method: 'POST',
      body: JSON.stringify({ path, pin: true, reload }),
    }),

  loadDemo: (force = false) =>
    fetchJson<CohortOverview>(`/api/cohorts/demo?force=${force ? 'true' : 'false'}`, {
      method: 'POST',
    }),

  getOverview: (cohortId: string) =>
    fetchJson<CohortOverview>(`/api/cohorts/${encodeURIComponent(cohortId)}/overview`),

  updateGroups: (cohortId: string, groups: Record<string, string>) =>
    fetchJson<{ groups: Record<string, string>; unique_groups: string[] }>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/groups`,
      { method: 'PUT', body: JSON.stringify({ groups }) }
    ),

  updateLinks: (cohortId: string, csrbin_dir?: string, speclib_path?: string) =>
    fetchJson<CohortOverview>(`/api/cohorts/${encodeURIComponent(cohortId)}/links`, {
      method: 'PUT',
      body: JSON.stringify({ csrbin_dir, speclib_path }),
    }),

  getAnalytics: (cohortId: string) =>
    fetchJson<CohortAnalytics>(`/api/cohorts/${encodeURIComponent(cohortId)}/analytics`),

  getVolcano: (
    cohortId: string,
    groupA: string,
    groupB: string,
    fcThreshold = 0.585,
    fdrThreshold = 0.05
  ) =>
    fetchJson<VolcanoResponse>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/volcano?group_a=${encodeURIComponent(
        groupA
      )}&group_b=${encodeURIComponent(groupB)}&fc_threshold=${fcThreshold}&fdr_threshold=${fdrThreshold}`
    ),

  searchProteins: (
    cohortId: string,
    q = '',
    offset = 0,
    limit = 60,
    sortBy = 'median_log2',
    descending = true
  ) =>
    fetchJson<{ total: number; offset: number; limit: number; items: ProteinSummary[] }>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/proteins?q=${encodeURIComponent(
        q
      )}&offset=${offset}&limit=${limit}&sort_by=${encodeURIComponent(sortBy)}&descending=${descending}`
    ),

  getProteinDetail: (cohortId: string, proteinGroup: string) =>
    fetchJson<ProteinDetail>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/proteins/${encodeURIComponent(proteinGroup)}`
    ),

  explainPrecursor: (cohortId: string, precursor: string, run: string, rank?: number) => {
    const qs = new URLSearchParams({ precursor, run });
    if (rank !== undefined) qs.set('rank', String(rank));
    return fetchJson<PrecursorExplainResponse>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/explain?${qs.toString()}`
    );
  },

  getProvenance: (cohortId: string, precursor: string) =>
    fetchJson<PrecursorProvenanceResponse>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/provenance?precursor=${encodeURIComponent(
        precursor
      )}`
    ),

  getXic: (
    cohortId: string,
    precursor: string,
    run: string,
    opts?: { center_rt?: number; half_win?: number; ms2_tol_ppm?: number; ms1_tol_ppm?: number }
  ) => {
    const qs = new URLSearchParams({ precursor, run });
    if (opts?.center_rt !== undefined) qs.set('center_rt', String(opts.center_rt));
    if (opts?.half_win !== undefined) qs.set('half_win', String(opts.half_win));
    if (opts?.ms2_tol_ppm !== undefined) qs.set('ms2_tol_ppm', String(opts.ms2_tol_ppm));
    if (opts?.ms1_tol_ppm !== undefined) qs.set('ms1_tol_ppm', String(opts.ms1_tol_ppm));
    return fetchJson<XicTraceResponse>(
      `/api/cohorts/${encodeURIComponent(cohortId)}/xic?${qs.toString()}`
    );
  },

  downloadUrl: (cohortId: string, artifact: 'pg_matrix' | 'pr_matrix' | 'qc_summary' | 'staver_pg') =>
    `/api/cohorts/${encodeURIComponent(cohortId)}/download/${artifact}`,

  searchCapabilities: () => fetchJson<SearchCapabilities>('/api/search/capabilities'),

  previewSearch: (payload: SearchJobRequestPayload) =>
    fetchJson<{ cli_preview: string; out_dir: string; n_matched_files: number; matched_label: string }>(
      '/api/search/preview',
      { method: 'POST', body: JSON.stringify(payload) }
    ),

  listSearchJobs: () => fetchJson<{ jobs: SearchJobRecord[] }>('/api/search/jobs'),

  submitSearchJob: (payload: SearchJobRequestPayload) =>
    fetchJson<SearchJobRecord>('/api/search/jobs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getSearchJob: (jobId: string) =>
    fetchJson<SearchJobRecord>(`/api/search/jobs/${encodeURIComponent(jobId)}`),

  cancelSearchJob: (jobId: string) =>
    fetchJson<SearchJobRecord>(`/api/search/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    }),
};
