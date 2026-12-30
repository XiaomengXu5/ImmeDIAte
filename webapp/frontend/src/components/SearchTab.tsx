import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  ExternalLink,
  FolderOpen,
  Loader2,
  Play,
  Square,
  Terminal,
  XCircle,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  CohortOverview,
  SearchCapabilities,
  SearchJobRecord,
  SearchJobRequestPayload,
  SearchMode,
} from '../types';
import { FolderBrowserModal } from './FolderBrowserModal';

interface SearchTabProps {
  activeOverview: CohortOverview | null;
  onOpenCompletedCohort: (outDir: string) => void;
}

type PickerTarget = null | 'raw_dir' | 'fasta' | 'speclib' | 'cohort_dir' | 'out_dir';

export const SearchTab: React.FC<SearchTabProps> = ({
  activeOverview,
  onOpenCompletedCohort,
}) => {
  const [caps, setCaps] = useState<SearchCapabilities | null>(null);
  const [mode, setMode] = useState<SearchMode>('libfree');

  // Form fields
  const [rawDir, setRawDir] = useState('');
  const [rawGlob, setRawGlob] = useState('*.raw');
  const [fasta, setFasta] = useState('');
  const [speclib, setSpeclib] = useState('');
  const [cohortDir, setCohortDir] = useState(activeOverview?.root_dir || '');
  const [outDir, setOutDir] = useState('');
  const [outPrefix, setOutPrefix] = useState('rtdia_cohort');

  // Shared & advanced options (v2.2 defaults)
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [threads, setThreads] = useState(16);
  const [skipExisting, setSkipExisting] = useState(true);
  const [nce, setNce] = useState(27.0);
  const [instrument, setInstrument] = useState('Lumos');
  const [missedCleavages, setMissedCleavages] = useState(1);
  const [charges, setCharges] = useState('2,3,4');
  const [oxM, setOxM] = useState(false);
  const [ntermAcetyl, setNtermAcetyl] = useState(false);
  const [pass1MaxRuns, setPass1MaxRuns] = useState<string>('');
  const [decoyMode, setDecoyMode] = useState<'mutated' | 'pseudo_reverse'>('mutated');
  const [physQuantMode, setPhysQuantMode] = useState<'trapz_hw1_ms1_7scan' | 'trapz_hw2_ms1_7scan' | 'legacy'>(
    'trapz_hw1_ms1_7scan'
  );
  const [quantBackend, setQuantBackend] = useState<'huber_irls' | 'maxlfq' | 'directlfq'>('huber_irls');
  const [mbrMode, setMbrMode] = useState<'joint_pass2' | 'legacy_marginal'>('joint_pass2');
  const [jointMaxPep, setJointMaxPep] = useState(0.12);
  const [softCoelPrior, setSoftCoelPrior] = useState(true);
  const [postprocess, setPostprocess] = useState<'none' | 'staver'>('none');

  // CLI Preview & submit state
  const [cliPreview, setCliPreview] = useState('');
  const [matchedLabel, setMatchedLabel] = useState('');
  const [copiedCli, setCopiedCli] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  // Jobs list & active job detail
  const [jobs, setJobs] = useState<SearchJobRecord[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [activeJobDetail, setActiveJobDetail] = useState<SearchJobRecord | null>(null);

  // File/folder picker modal
  const [picker, setPicker] = useState<PickerTarget>(null);

  useEffect(() => {
    api.searchCapabilities().then(setCaps).catch(() => {});
    api.listSearchJobs().then((r) => {
      setJobs(r.jobs);
      if (r.jobs.length > 0) setSelectedJobId(r.jobs[0].job_id);
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (activeOverview && !cohortDir) {
      setCohortDir(activeOverview.root_dir);
    }
  }, [activeOverview]);

  const payload = useMemo<SearchJobRequestPayload>(() => {
    const resolvedOut = outDir.trim() || (mode === 'stage2' ? cohortDir.trim() : '');
    return {
      mode,
      out_dir: resolvedOut || './rtdia_output',
      out_prefix: outPrefix.trim() || 'rtdia_cohort',
      raw_dir: rawDir.trim() || undefined,
      raw_glob: rawGlob.trim() || '*.raw',
      threads,
      skip_existing: skipExisting,
      fasta: fasta.trim() || undefined,
      nce,
      instrument,
      missed_cleavages: missedCleavages,
      charges,
      ox_m: oxM,
      nterm_acetyl: ntermAcetyl,
      pass1_max_runs: pass1MaxRuns.trim() ? Number(pass1MaxRuns) : null,
      speclib: speclib.trim() || undefined,
      decoy_mode: decoyMode,
      phys_quant_mode: physQuantMode,
      cohort_dir: cohortDir.trim() || undefined,
      quant_backend: quantBackend,
      mbr_mode: mbrMode,
      joint_max_pep: jointMaxPep,
      soft_coel_prior: softCoelPrior,
      postprocess,
    };
  }, [
    mode,
    outDir,
    outPrefix,
    rawDir,
    rawGlob,
    threads,
    skipExisting,
    fasta,
    nce,
    instrument,
    missedCleavages,
    charges,
    oxM,
    ntermAcetyl,
    pass1MaxRuns,
    speclib,
    decoyMode,
    physQuantMode,
    cohortDir,
    quantBackend,
    mbrMode,
    jointMaxPep,
    softCoelPrior,
    postprocess,
  ]);

  // Live CLI command preview
  useEffect(() => {
    const ready =
      (mode === 'libfree' && rawDir.trim() && fasta.trim()) ||
      (mode === 'library' && rawDir.trim() && speclib.trim()) ||
      (mode === 'stage2' && cohortDir.trim());
    if (!ready) {
      setCliPreview('');
      setMatchedLabel('');
      return;
    }
    const timer = setTimeout(() => {
      api
        .previewSearch(payload)
        .then((res) => {
          setCliPreview(res.cli_preview);
          setMatchedLabel(res.matched_label);
        })
        .catch(() => {
          setCliPreview('');
          setMatchedLabel('');
        });
    }, 200);
    return () => clearTimeout(timer);
  }, [payload, mode, rawDir, fasta, speclib, cohortDir]);

  // Poll jobs & active job logs
  const hasRunning = jobs.some((j) => j.status === 'running' || j.status === 'queued');
  useEffect(() => {
    const refresh = async () => {
      try {
        const r = await api.listSearchJobs();
        setJobs(r.jobs);
        if (selectedJobId) {
          const det = await api.getSearchJob(selectedJobId);
          setActiveJobDetail(det);
        }
      } catch {
        // ignore transient poll errors
      }
    };
    refresh();
    const interval = setInterval(refresh, hasRunning ? 1500 : 5000);
    return () => clearInterval(interval);
  }, [selectedJobId, hasRunning]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitError(null);
    setSubmitting(true);
    try {
      const rec = await api.submitSearchJob(payload);
      setJobs((prev) => [rec, ...prev.filter((j) => j.job_id !== rec.job_id)]);
      setSelectedJobId(rec.job_id);
      setActiveJobDetail(rec);
    } catch (err: any) {
      setSubmitError(err?.message || 'Failed to launch search job');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (jobId: string) => {
    try {
      const rec = await api.cancelSearchJob(jobId);
      setActiveJobDetail(rec);
      const r = await api.listSearchJobs();
      setJobs(r.jobs);
    } catch {
      // ignore
    }
  };

  const handleCopyCli = () => {
    if (!cliPreview) return;
    navigator.clipboard?.writeText(cliPreview);
    setCopiedCli(true);
    setTimeout(() => setCopiedCli(false), 1800);
  };

  const handlePickerSelect = (selectedPath: string) => {
    const target = picker;
    setPicker(null);
    if (target === 'raw_dir') {
      setRawDir(selectedPath);
      if (!outDir) {
        const sep = selectedPath.includes('\\') ? '\\' : '/';
        setOutDir(`${selectedPath}${sep}rtdia_out`);
      }
    } else if (target === 'fasta') {
      setFasta(selectedPath);
    } else if (target === 'speclib') {
      setSpeclib(selectedPath);
    } else if (target === 'cohort_dir') {
      setCohortDir(selectedPath);
      if (!outDir) setOutDir(selectedPath);
    } else if (target === 'out_dir') {
      setOutDir(selectedPath);
    }
  };

  const rawGpuBlocked = (mode === 'libfree' || mode === 'library') && caps && !caps.can_run_raw_gpu;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
      {/* Left: Search Configuration Form */}
      <form
        onSubmit={handleSubmit}
        className="xl:col-span-7 rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden"
      >
        <div className="border-b border-slate-200 px-5 py-4 bg-slate-50/70 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Launch DIA Search / Re-Quantification</h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Select server folders directly (no file upload) · Runs in an isolated single-GPU subprocess
            </p>
          </div>
          {caps && (
            <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs">
              <Cpu className={`h-3.5 w-3.5 ${caps.can_run_raw_gpu ? 'text-emerald-600' : 'text-amber-600'}`} />
              {caps.can_run_raw_gpu ? (
                <span className="font-mono text-emerald-800">
                  {caps.gpu_name} ({caps.vram_gb} GB) · Raw2Csr Ready
                </span>
              ) : (
                <span className="text-slate-700">
                  CPU Mode (Stage-2 ready · GPU workstation needed for .raw)
                </span>
              )}
            </div>
          )}
        </div>

        <div className="p-5 space-y-5">
          {/* 3-Mode Selector */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
            {(
              [
                ['libfree', 'Library-Free (FASTA)', 'FASTA + .raw folder → AlphaPeptDeep → Cohort'],
                ['library', 'Spectral Library', '.parquet library + .raw folder → Cohort'],
                ['stage2', 'Stage-2 Re-Quant', 'Existing .gpuquant folder → New Matrix (CPU/GPU)'],
              ] as const
            ).map(([k, title, desc]) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setMode(k);
                  setSubmitError(null);
                  if (k === 'stage2') setOutPrefix('rtdia_requant');
                  else if (k === 'libfree') setOutPrefix('rtdia_libfree');
                  else setOutPrefix('rtdia_cohort');
                }}
                className={`rounded-xl border p-3 text-left transition-colors ${
                  mode === k
                    ? 'border-[#1E40AF] bg-blue-50/70 ring-2 ring-blue-100'
                    : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <div className="text-xs font-semibold text-slate-900">{title}</div>
                <div className="text-[11px] text-slate-600 mt-0.5 leading-snug">{desc}</div>
              </button>
            ))}
          </div>

          {/* Host Capability Notice for .raw modes on CPU-only machines */}
          {rawGpuBlocked && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 flex items-start gap-2.5 text-xs text-amber-900">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-amber-600" />
              <div className="space-y-1">
                <div className="font-semibold">
                  Raw GPU search requires an NVIDIA CUDA workstation with compiled Raw2Csr.dll
                </div>
                <div className="text-amber-800">
                  On this host, you can still configure parameters and <strong>copy the exact CLI command</strong> for your Windows RTX 3060 workstation, or switch to <strong>Stage-2 Re-Quant</strong> to re-quantify any existing <code className="font-mono">.gpuquant</code> cohort directly on CPU.
                </div>
              </div>
            </div>
          )}

          {/* Mode-specific Path Inputs */}
          <div className="space-y-3.5">
            {mode !== 'stage2' ? (
              <>
                <PathInputRow
                  label=".raw Data Folder"
                  value={rawDir}
                  onChange={setRawDir}
                  placeholder="e.g. /data/hye_raw or D:\\dia_data\\raw"
                  badge={matchedLabel || undefined}
                  onBrowse={() => setPicker('raw_dir')}
                />
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-slate-700 mb-1">Filename Glob</label>
                    <input
                      type="text"
                      value={rawGlob}
                      onChange={(e) => setRawGlob(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono text-slate-800"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-700 mb-1">Decoder Threads</label>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      value={threads}
                      onChange={(e) => setThreads(Number(e.target.value) || 16)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono text-slate-800"
                    />
                  </div>
                  <div className="flex items-end pb-1">
                    <label className="inline-flex items-center gap-2 text-xs text-slate-700 select-none">
                      <input
                        type="checkbox"
                        checked={skipExisting}
                        onChange={(e) => setSkipExisting(e.target.checked)}
                        className="rounded border-slate-300 text-[#1E40AF]"
                      />
                      Skip existing (.gpuquant)
                    </label>
                  </div>
                </div>

                {mode === 'libfree' ? (
                  <PathInputRow
                    label="UniProt FASTA File"
                    value={fasta}
                    onChange={setFasta}
                    placeholder="e.g. /data/uniprot_human_reviewed.fasta"
                    onBrowse={() => setPicker('fasta')}
                  />
                ) : (
                  <PathInputRow
                    label="Spectral Library (.parquet)"
                    value={speclib}
                    onChange={setSpeclib}
                    placeholder="e.g. rtdia_empirical.parquet or report-lib.parquet"
                    onBrowse={() => setPicker('speclib')}
                  />
                )}
              </>
            ) : (
              <PathInputRow
                label="Existing Cohort Folder (contains gpuquant/*.gpuquant & library_index.parquet)"
                value={cohortDir}
                onChange={(v) => {
                  setCohortDir(v);
                  if (!outDir) setOutDir(v);
                }}
                placeholder="Select cohort folder..."
                badge={matchedLabel || undefined}
                onBrowse={() => setPicker('cohort_dir')}
              />
            )}

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="sm:col-span-2">
                <PathInputRow
                  label="Output Directory"
                  value={outDir}
                  onChange={setOutDir}
                  placeholder={mode === 'stage2' ? '(Defaults to cohort folder)' : 'e.g. /data/out_cohort or D:\\dia_out'}
                  onBrowse={() => setPicker('out_dir')}
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">Output Prefix</label>
                <input
                  type="text"
                  value={outPrefix}
                  onChange={(e) => setOutPrefix(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono text-slate-800"
                />
              </div>
            </div>
          </div>

          {/* Core Quantification & MBR Settings */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 border-t border-slate-100">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Quant Solver</label>
              <select
                value={quantBackend}
                onChange={(e) => setQuantBackend(e.target.value as any)}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="huber_irls">SEB-Huber-BTF (v2.2 Default)</option>
                <option value="maxlfq">Transition MaxLFQ</option>
                <option value="directlfq">DirectLFQ (Linear O(N))</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Stage-2 MBR Mode</label>
              <select
                value={mbrMode}
                onChange={(e) => setMbrMode(e.target.value as any)}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="joint_pass2">Joint Pass-2 MBR (Recommended)</option>
                <option value="legacy_marginal">Legacy Marginal MBR</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Isolated Postprocess</label>
              <select
                value={postprocess}
                onChange={(e) => setPostprocess(e.target.value as any)}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="none">None (Raw Core Matrix)</option>
                <option value="staver">STAVER Companion File (Isolated)</option>
              </select>
            </div>
          </div>

          {/* Collapsible Advanced Parameters */}
          <div className="border-t border-slate-100 pt-2">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900"
            >
              {showAdvanced ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
              Advanced Engine Parameters (v2.2)
            </button>

            {showAdvanced && (
              <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 rounded-lg bg-slate-50 border border-slate-200/80 p-3 text-xs">
                {mode === 'libfree' && (
                  <>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">NCE</label>
                      <input
                        type="number"
                        step="1"
                        value={nce}
                        onChange={(e) => setNce(Number(e.target.value) || 27)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">Instrument</label>
                      <input
                        type="text"
                        value={instrument}
                        onChange={(e) => setInstrument(e.target.value)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">Missed Cleavages</label>
                      <input
                        type="number"
                        min={0}
                        max={3}
                        value={missedCleavages}
                        onChange={(e) => setMissedCleavages(Number(e.target.value) || 1)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">Charges</label>
                      <input
                        type="text"
                        value={charges}
                        onChange={(e) => setCharges(e.target.value)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">Pass-1 Max Runs</label>
                      <input
                        type="number"
                        min={1}
                        placeholder="All"
                        value={pass1MaxRuns}
                        onChange={(e) => setPass1MaxRuns(e.target.value)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono"
                      />
                    </div>
                    <div className="col-span-3 flex flex-wrap items-end gap-4 pb-1">
                      <label className="inline-flex items-center gap-1.5 text-slate-700">
                        <input type="checkbox" checked={oxM} onChange={(e) => setOxM(e.target.checked)} />
                        Oxidation@M
                      </label>
                      <label className="inline-flex items-center gap-1.5 text-slate-700">
                        <input
                          type="checkbox"
                          checked={ntermAcetyl}
                          onChange={(e) => setNtermAcetyl(e.target.checked)}
                        />
                        N-term Acetyl
                      </label>
                    </div>
                  </>
                )}
                {mode !== 'stage2' && (
                  <>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">Decoy Mode</label>
                      <select
                        value={decoyMode}
                        onChange={(e) => setDecoyMode(e.target.value as any)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1"
                      >
                        <option value="mutated">mutated (v2.2)</option>
                        <option value="pseudo_reverse">pseudo_reverse</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-600 mb-1">Peak Integration</label>
                      <select
                        value={physQuantMode}
                        onChange={(e) => setPhysQuantMode(e.target.value as any)}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1"
                      >
                        <option value="trapz_hw1_ms1_7scan">trapz_hw1 + MS1 7-scan</option>
                        <option value="trapz_hw2_ms1_7scan">trapz_hw2 + MS1 7-scan</option>
                        <option value="legacy">legacy</option>
                      </select>
                    </div>
                  </>
                )}
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Joint MBR Max PEP</label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    max="0.5"
                    value={jointMaxPep}
                    onChange={(e) => setJointMaxPep(Number(e.target.value) || 0.12)}
                    className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono"
                  />
                </div>
                <div className="flex items-end pb-1">
                  <label className="inline-flex items-center gap-1.5 text-slate-700">
                    <input
                      type="checkbox"
                      checked={softCoelPrior}
                      onChange={(e) => setSoftCoelPrior(e.target.checked)}
                    />
                    Soft Co-elution Prior
                  </label>
                </div>
              </div>
            )}
          </div>

          {/* Equivalent CLI Command Preview */}
          {cliPreview && (
            <div className="rounded-lg border border-slate-200 bg-slate-900 text-slate-100 p-3 space-y-1.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span className="inline-flex items-center gap-1 font-medium">
                  <Terminal className="h-3 w-3" />
                  Reproducible Equivalent CLI Command
                </span>
                <button
                  type="button"
                  onClick={handleCopyCli}
                  className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-200 hover:bg-slate-700"
                >
                  {copiedCli ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                  {copiedCli ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="text-[11px] font-mono whitespace-pre-wrap break-all text-slate-200 max-h-24 overflow-y-auto">
                {cliPreview}
              </pre>
            </div>
          )}

          {submitError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
              {submitError}
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-1">
            <button
              type="submit"
              disabled={submitting || Boolean(rawGpuBlocked)}
              className="inline-flex items-center gap-2 rounded-lg bg-[#1E40AF] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-blue-800 disabled:opacity-45"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              {mode === 'stage2' ? 'Run Stage-2 Re-Quant' : 'Start GPU Search'}
            </button>
          </div>
        </div>
      </form>

      {/* Right: Job Queue & Live Log Monitor */}
      <div className="xl:col-span-5 space-y-4">
        <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
          <div className="border-b border-slate-200 px-4 py-3 bg-slate-50/70 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Search Queue ({jobs.length})</h3>
            <span className="text-[11px] text-slate-500">Single-GPU FIFO · Clean VRAM isolation</span>
          </div>

          {jobs.length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-500">
              No search jobs launched in this session yet. Configure a folder on the left and click Start.
            </div>
          ) : (
            <div className="divide-y divide-slate-100 max-h-56 overflow-y-auto">
              {jobs.map((j) => {
                const selected = j.job_id === selectedJobId;
                return (
                  <button
                    key={j.job_id}
                    type="button"
                    onClick={() => setSelectedJobId(j.job_id)}
                    className={`w-full text-left px-4 py-2.5 transition-colors flex items-center justify-between gap-2 ${
                      selected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <JobStatusIcon status={j.status} />
                        <span className="text-xs font-semibold text-slate-900 truncate">
                          {j.out_prefix} <span className="font-normal text-slate-500">({j.mode})</span>
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-500 truncate mt-0.5">{j.stage}</div>
                    </div>
                    <span className="text-[11px] font-mono text-slate-500 shrink-0">
                      {j.runs_total > 0 ? `${j.runs_done}/${j.runs_total}` : j.status}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Selected Job Live Progress & Terminal Logs */}
        {activeJobDetail && (
          <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
            <div className="border-b border-slate-200 px-4 py-3 bg-slate-50/70 flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-xs font-bold text-slate-900 truncate">
                  Job #{activeJobDetail.job_id} — {activeJobDetail.out_prefix}
                </div>
                <div className="text-[11px] text-slate-600 truncate">{activeJobDetail.stage}</div>
              </div>
              <div className="flex items-center gap-2">
                {(activeJobDetail.status === 'running' || activeJobDetail.status === 'queued') && (
                  <button
                    type="button"
                    onClick={() => handleCancel(activeJobDetail.job_id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-100"
                  >
                    <Square className="h-3 w-3" />
                    Cancel
                  </button>
                )}
                {activeJobDetail.status === 'completed' && (
                  <button
                    type="button"
                    onClick={() => onOpenCompletedCohort(activeJobDetail.out_dir)}
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open in Explorer
                  </button>
                )}
              </div>
            </div>

            <div className="p-4 space-y-3">
              {activeJobDetail.runs_total > 0 && (
                <div>
                  <div className="flex justify-between text-[11px] font-mono text-slate-600 mb-1">
                    <span>Progress</span>
                    <span>
                      {activeJobDetail.runs_done} / {activeJobDetail.runs_total} runs
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className="h-full bg-[#1E40AF] transition-all duration-300"
                      style={{
                        width: `${Math.min(
                          100,
                          activeJobDetail.status === 'completed'
                            ? 100
                            : Math.round((100 * activeJobDetail.runs_done) / Math.max(1, activeJobDetail.runs_total))
                        )}%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {activeJobDetail.recent_runs.length > 0 && (
                <div className="max-h-36 overflow-y-auto rounded-lg border border-slate-200">
                  <table className="w-full text-left text-[11px] tabular-nums">
                    <thead className="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
                      <tr>
                        <th className="px-2 py-1">Run</th>
                        <th className="px-2 py-1 text-right">PGs</th>
                        <th className="px-2 py-1 text-right">Precs</th>
                        <th className="px-2 py-1 text-right">QC</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {activeJobDetail.recent_runs.map((r) => (
                        <tr key={r.index}>
                          <td className="px-2 py-1 truncate max-w-[140px]">{r.run_stem}</td>
                          <td className="px-2 py-1 text-right">{r.n_proteins_1pct.toLocaleString()}</td>
                          <td className="px-2 py-1 text-right">{r.n_precursors_1pct.toLocaleString()}</td>
                          <td className="px-2 py-1 text-right">{r.qc_fault}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="rounded-lg bg-slate-900 text-slate-200 p-3 font-mono text-[11px] max-h-60 overflow-y-auto whitespace-pre-wrap">
                {activeJobDetail.logs && activeJobDetail.logs.length > 0
                  ? activeJobDetail.logs.slice(-80).join('\n')
                  : 'Waiting for subprocess output...'}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Picker Modal */}
      <FolderBrowserModal
        open={picker !== null}
        mode={picker === 'fasta' || picker === 'speclib' ? 'file' : 'directory'}
        fileExts={picker === 'fasta' ? ['.fasta', '.fa'] : ['.parquet']}
        title={
          picker === 'raw_dir'
            ? 'Select .raw Data Folder'
            : picker === 'fasta'
            ? 'Select UniProt FASTA File'
            : picker === 'speclib'
            ? 'Select Spectral Library (.parquet)'
            : picker === 'cohort_dir'
            ? 'Select Existing Cohort Directory (.gpuquant)'
            : 'Select Output Directory'
        }
        initialPath={activeOverview?.root_dir}
        onClose={() => setPicker(null)}
        onSelect={handlePickerSelect}
      />
    </div>
  );
};

const PathInputRow: React.FC<{
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder: string;
  badge?: string;
  onBrowse: () => void;
}> = ({ label, value, onChange, placeholder, badge, onBrowse }) => (
  <div>
    <div className="flex items-center justify-between mb-1">
      <label className="text-xs font-medium text-slate-700">{label}</label>
      {badge && (
        <span className="rounded bg-blue-50 border border-blue-200 px-1.5 py-0.5 text-[10px] font-mono text-blue-800">
          {badge}
        </span>
      )}
    </div>
    <div className="flex gap-2">
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono text-slate-800 focus:border-[#1E40AF] focus:outline-none"
      />
      <button
        type="button"
        onClick={onBrowse}
        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:border-blue-400 hover:text-[#1E40AF] shrink-0"
      >
        <FolderOpen className="h-3.5 w-3.5" />
        Browse
      </button>
    </div>
  </div>
);

const JobStatusIcon: React.FC<{ status: SearchJobRecord['status'] }> = ({ status }) => {
  if (status === 'completed') return <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" />;
  if (status === 'failed') return <XCircle className="h-3.5 w-3.5 text-rose-600 shrink-0" />;
  if (status === 'cancelled') return <Square className="h-3.5 w-3.5 text-slate-400 shrink-0" />;
  return <Loader2 className="h-3.5 w-3.5 text-[#1E40AF] animate-spin shrink-0" />;
};
