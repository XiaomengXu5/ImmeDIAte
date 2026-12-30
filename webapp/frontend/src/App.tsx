import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  FolderOpen,
  FolderPlus,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
  Waves,
} from 'lucide-react';
import { api } from './api/client';
import { AnalyticsTab } from './components/AnalyticsTab';
import { ExplainTab } from './components/ExplainTab';
import { FolderBrowserModal } from './components/FolderBrowserModal';
import { OverviewTab } from './components/OverviewTab';
import { SearchTab } from './components/SearchTab';
import type { CohortOverview, PinnedCohort } from './types';

type TabKey = 'overview' | 'analytics' | 'explain' | 'search';

export default function App() {
  const [cohorts, setCohorts] = useState<PinnedCohort[]>([]);
  const [activeOverview, setActiveOverview] = useState<CohortOverview | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [browseOpen, setBrowseOpen] = useState(false);
  const [linkModalMode, setLinkModalMode] = useState<'none' | 'csrbin' | 'speclib'>('none');

  // Deep-link / cross-tab jump state
  const [jumpProtein, setJumpProtein] = useState<string | null>(null);
  const [jumpPrecursor, setJumpPrecursor] = useState<string | null>(null);
  const [jumpRun, setJumpRun] = useState<string | null>(null);

  const refreshCohortList = async () => {
    const res = await api.listCohorts();
    setCohorts(res.cohorts);
    return res.cohorts;
  };

  const loadCohortById = async (cid: string) => {
    setLoading(true);
    setError(null);
    try {
      const ov = await api.getOverview(cid);
      setActiveOverview(ov);
    } catch (e: any) {
      setError(e?.message || 'Failed to load cohort');
    } finally {
      setLoading(false);
    }
  };

  const handleOpenFolder = async (path: string) => {
    setBrowseOpen(false);
    setLoading(true);
    setError(null);
    try {
      const ov = await api.openCohort(path);
      setActiveOverview(ov);
      await refreshCohortList();
    } catch (e: any) {
      setError(e?.message || 'Failed to open cohort directory');
    } finally {
      setLoading(false);
    }
  };

  const handleLoadDemo = async () => {
    setLoading(true);
    setError(null);
    try {
      const ov = await api.loadDemo(false);
      setActiveOverview(ov);
      await refreshCohortList();
    } catch (e: any) {
      setError(e?.message || 'Failed to load demo cohort');
    } finally {
      setLoading(false);
    }
  };

  const handleLinkResource = async (path: string) => {
    if (!activeOverview) return;
    const mode = linkModalMode;
    setLinkModalMode('none');
    setLoading(true);
    try {
      const ov =
        mode === 'csrbin'
          ? await api.updateLinks(activeOverview.cohort_id, path, undefined)
          : await api.updateLinks(activeOverview.cohort_id, undefined, path);
      setActiveOverview(ov);
    } catch (e: any) {
      setError(e?.message || 'Failed to link resource');
    } finally {
      setLoading(false);
    }
  };

  // Initial boot: honor URL deep-link params (`?cohort=&tab=&protein=&precursor=&run=`) or auto-load first pinned cohort
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const urlCohort = params.get('cohort');
    const urlTab = params.get('tab') as TabKey | null;
    const urlProtein = params.get('protein');
    const urlPrecursor = params.get('precursor');
    const urlRun = params.get('run');

    if (urlTab && ['overview', 'analytics', 'explain', 'search'].includes(urlTab)) {
      setActiveTab(urlTab);
    }
    if (urlProtein) setJumpProtein(urlProtein);
    if (urlPrecursor) setJumpPrecursor(urlPrecursor);
    if (urlRun) setJumpRun(urlRun);

    (async () => {
      try {
        const list = await refreshCohortList();
        if (urlCohort) {
          await loadCohortById(urlCohort);
        } else if (list.length > 0 && list[0].exists) {
          await loadCohortById(list[0].id);
        } else {
          setLoading(false);
        }
      } catch (e: any) {
        setError(e?.message || 'Cannot connect to ImmeDIAte backend API');
        setLoading(false);
      }
    })();
  }, []);

  // Sync active workspace state to URL for shareable deep links & refresh recovery
  useEffect(() => {
    if (!activeOverview) return;
    const qs = new URLSearchParams();
    qs.set('cohort', activeOverview.cohort_id);
    qs.set('tab', activeTab);
    if (jumpProtein) qs.set('protein', jumpProtein);
    if (jumpPrecursor) qs.set('precursor', jumpPrecursor);
    if (jumpRun) qs.set('run', jumpRun);
    const nextUrl = `${window.location.pathname}?${qs.toString()}`;
    window.history.replaceState(null, '', nextUrl);
  }, [activeOverview?.cohort_id, activeTab, jumpProtein, jumpPrecursor, jumpRun]);

  const activeIsDemo = Boolean(
    activeOverview && cohorts.find((c) => c.id === activeOverview.cohort_id)?.is_demo
  );

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Top Instrument Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="max-w-[1560px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center gap-2.5 shrink-0">
              <div className="h-8 w-8 rounded-lg bg-[#1E40AF] flex items-center justify-center text-white">
                <Waves className="h-4 w-4" />
              </div>
              <div>
                <div className="text-[15px] font-bold tracking-tight text-slate-900 leading-none">
                  Imme<span className="text-[#1E40AF]">DIA</span>te
                </div>
                <div className="text-[11px] font-medium text-slate-500 mt-0.5">
                  Result Explorer &amp; XIC Studio
                </div>
              </div>
            </div>

            <div className="h-6 w-px bg-slate-200 hidden sm:block" />

            {/* Active Cohort Switcher */}
            {cohorts.length > 0 && (
              <select
                value={activeOverview?.cohort_id || ''}
                onChange={(e) => e.target.value && loadCohortById(e.target.value)}
                className="max-w-[260px] truncate rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-800 hover:border-slate-300"
              >
                {cohorts.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label} {c.is_demo ? '(Demo)' : ''}
                  </option>
                ))}
              </select>
            )}

            {activeOverview && (
              <div className="hidden xl:flex items-center gap-1.5">
                {activeOverview.artifacts.tier1_explain_ready && (
                  <span className="rounded-md bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-mono font-semibold text-emerald-700">
                    Tier-1 .gpuquant ({activeOverview.artifacts.n_gpuquant})
                  </span>
                )}
                {activeOverview.artifacts.tier2_xic_ready ? (
                  <span className="inline-flex items-center gap-1 rounded-md bg-indigo-50 border border-indigo-200 px-2 py-0.5 text-[10px] font-mono font-semibold text-indigo-700">
                    <Sparkles className="h-2.5 w-2.5" />
                    Tier-2 Raw XIC ({activeOverview.artifacts.n_csrbin})
                  </span>
                ) : (
                  <button
                    type="button"
                    onClick={() => setLinkModalMode('csrbin')}
                    className="inline-flex items-center gap-1 rounded-md border border-dashed border-slate-300 px-2 py-0.5 text-[10px] font-medium text-slate-500 hover:border-indigo-400 hover:text-indigo-700"
                  >
                    <FolderPlus className="h-3 w-3" />
                    Link .csrbin
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Right Workspace Actions */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setBrowseOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-blue-300 hover:text-blue-700 shadow-sm"
            >
              <FolderOpen className="h-3.5 w-3.5" />
              Open Cohort
            </button>
            <button
              type="button"
              onClick={handleLoadDemo}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 shadow-sm"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Demo Cohort
            </button>
            {activeOverview && (
              <button
                type="button"
                title="Reload cohort files from disk"
                onClick={() => handleOpenFolder(activeOverview.root_dir)}
                className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-500 hover:text-slate-900 hover:bg-slate-50"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="max-w-[1560px] mx-auto px-4 sm:px-6 flex items-center gap-1 border-t border-slate-100 overflow-x-auto">
          {(
            [
              ['overview', 'Overview & Run QC', Activity, !activeOverview],
              ['analytics', 'Matrix Analytics & Volcano', BarChart3, !activeOverview],
              ['explain', 'Chromatographic Explainability Studio', Waves, !activeOverview],
              ['search', 'Run Search', Play, false],
            ] as const
          ).map(([key, label, Icon, disabled]) => {
            const active = activeTab === key;
            return (
              <button
                key={key}
                type="button"
                disabled={disabled}
                onClick={() => setActiveTab(key)}
                className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold border-b-2 transition-colors whitespace-nowrap disabled:opacity-40 disabled:cursor-not-allowed ${
                  active
                    ? 'border-[#1E40AF] text-[#1E40AF]'
                    : 'border-transparent text-slate-600 hover:text-slate-900'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1560px] w-full mx-auto px-4 sm:px-6 py-5">
        {activeIsDemo && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/80 px-3.5 py-2 text-xs text-amber-900">
            <span>
              <strong>Sample Demo Dataset:</strong> Synthetic 12-run BON-1 cohort with genuine{' '}
              <code className="font-mono">.gpuquant</code> v2.1 and <code className="font-mono">RTDIAV21 .csrbin</code> files.
            </span>
            <button
              type="button"
              onClick={() => setBrowseOpen(true)}
              className="font-semibold text-[#1E40AF] hover:underline"
            >
              Open your own cohort folder
            </button>
          </div>
        )}

        {error && (
          <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700">
            {error}
          </div>
        )}

        {loading ? (
          <div className="flex flex-col items-center justify-center py-28 text-slate-400 gap-3">
            <Loader2 className="h-7 w-7 animate-spin text-blue-600" />
            <span className="text-sm font-medium text-slate-600">Loading cohort workspace...</span>
          </div>
        ) : activeTab === 'search' ? (
          <SearchTab
            activeOverview={activeOverview}
            onOpenCompletedCohort={async (dirPath) => {
              await handleOpenFolder(dirPath);
              setActiveTab('overview');
            }}
          />
        ) : !activeOverview ? (
          /* Empty Welcome State */
          <div className="max-w-2xl mx-auto my-14 rounded-2xl border border-slate-200 bg-white p-8 shadow-sm text-center space-y-5">
            <div className="mx-auto h-14 w-14 rounded-2xl bg-gradient-to-br from-blue-600 to-teal-600 flex items-center justify-center text-white shadow-md">
              <Waves className="h-7 w-7" />
            </div>
            <div className="space-y-1.5">
              <h1 className="text-xl font-bold text-slate-900">
                Welcome to ImmeDIAte Result Explorer
              </h1>
              <p className="text-sm text-slate-500 leading-relaxed">
                Standalone, engine-decoupled DIA proteomics result browser &amp; two-tier chromatographic explainability studio.
                Inspect <code className="font-mono text-xs">.pg_matrix.tsv</code>, <code className="font-mono text-xs">.gpuquant</code> v2.1 Top-3 apex sketches, LOO fragment co-elution, and zero-copy <code className="font-mono text-xs">.csrbin</code> MS1/MS2 raw XICs.
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
              <button
                type="button"
                onClick={() => setBrowseOpen(true)}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-800 hover:border-blue-400 hover:text-blue-700"
              >
                <FolderOpen className="h-4 w-4" />
                Open Existing Cohort Folder
              </button>
              <button
                type="button"
                onClick={handleLoadDemo}
                className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-blue-700"
              >
                <Sparkles className="h-4 w-4" />
                Launch Built-In 12-Run Demo Cohort
              </button>
            </div>
            <div className="pt-3 border-t border-slate-100 text-[11px] text-slate-400">
              100% offline &amp; zero-GPU · Embeddable across Thermo Astral, Exploris, Ascend &amp; future multi-instrument DIA platforms
            </div>
          </div>
        ) : (
          <>
            {activeTab === 'overview' && (
              <OverviewTab
                overview={activeOverview}
                onRefresh={() => loadCohortById(activeOverview.cohort_id)}
                onJumpToRun={(runName) => {
                  setJumpRun(runName);
                  setActiveTab('explain');
                }}
              />
            )}
            {activeTab === 'analytics' && (
              <AnalyticsTab
                overview={activeOverview}
                onInspectProtein={(pg) => {
                  setJumpProtein(pg);
                  setActiveTab('explain');
                }}
              />
            )}
            {activeTab === 'explain' && (
              <ExplainTab
                overview={activeOverview}
                initialProtein={jumpProtein}
                initialPrecursor={jumpPrecursor}
                initialRun={jumpRun}
                onSelectionChange={(sel) => {
                  if (sel.protein !== undefined) setJumpProtein(sel.protein);
                  if (sel.precursor !== undefined) setJumpPrecursor(sel.precursor);
                  if (sel.run !== undefined) setJumpRun(sel.run);
                }}
                onRequestLinkCsrbin={() => setLinkModalMode('csrbin')}
              />
            )}
          </>
        )}
      </main>

      {/* Modals */}
      <FolderBrowserModal
        open={browseOpen}
        onClose={() => setBrowseOpen(false)}
        onSelect={handleOpenFolder}
      />

      <FolderBrowserModal
        open={linkModalMode !== 'none'}
        mode={linkModalMode === 'speclib' ? 'file' : 'directory'}
        title={
          linkModalMode === 'csrbin'
            ? 'Link .csrbin Directory (Unlock Tier-2 Raw XICs)'
            : 'Link Spectral Library (.parquet)'
        }
        subtitle={
          linkModalMode === 'csrbin'
            ? 'Select the folder containing decoded RTDIAV21 .csrbin files matching your cohort runs.'
            : 'Select an rtdia_empirical.parquet, predicted_lib.parquet, or report-lib.parquet file.'
        }
        initialPath={activeOverview?.root_dir}
        onClose={() => setLinkModalMode('none')}
        onSelect={handleLinkResource}
      />
    </div>
  );
}
