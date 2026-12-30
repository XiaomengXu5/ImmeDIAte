import React, { useEffect, useState } from 'react';
import {
  ArrowUp,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Folder,
  FolderOpen,
  HardDrive,
  Loader2,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { BrowseResponse } from '../types';

interface FolderBrowserModalProps {
  open: boolean;
  title?: string;
  subtitle?: string;
  mode?: 'cohort' | 'directory' | 'file';
  fileExts?: string[];
  initialPath?: string;
  onClose: () => void;
  onSelect: (path: string) => void;
}

export const FolderBrowserModal: React.FC<FolderBrowserModalProps> = ({
  open,
  title = 'Open ImmeDIAte Cohort Directory',
  subtitle = 'Browse server folders (local drives, NAS, or mounted directories). No raw files are uploaded.',
  mode = 'cohort',
  fileExts = ['.parquet', '.fasta', '.fa'],
  initialPath,
  onClose,
  onSelect,
}) => {
  const [data, setData] = useState<BrowseResponse | null>(null);
  const [pathInput, setPathInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDir = async (target?: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.browseFs(target);
      setData(res);
      setPathInput(res.current_path);
    } catch (e: any) {
      setError(e?.message || 'Failed to browse directory');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      loadDir(initialPath);
    }
  }, [open, initialPath]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-[2px] p-4">
      <div className="w-full max-w-3xl rounded-xl border border-slate-200 bg-white shadow-2xl overflow-hidden flex flex-col max-h-[84vh]">
        <div className="flex items-start justify-between border-b border-slate-200 px-5 py-4 bg-slate-50/70">
          <div>
            <h3 className="text-base font-semibold text-slate-900">{title}</h3>
            <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-200/60 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Path input & quick roots */}
        <div className="border-b border-slate-200 px-5 py-3 space-y-2.5 bg-white">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!data?.parent_path || loading}
              onClick={() => data?.parent_path && loadDir(data.parent_path)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              <ArrowUp className="h-3.5 w-3.5" />
              Up
            </button>
            <form
              className="flex-1 flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                loadDir(pathInput);
              }}
            >
              <input
                type="text"
                value={pathInput}
                onChange={(e) => setPathInput(e.target.value)}
                placeholder="Enter directory path..."
                className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono text-slate-800 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100"
              />
              <button
                type="submit"
                className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-700"
              >
                Go
              </button>
            </form>
          </div>

          {data && data.roots.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-medium text-slate-400 mr-1">Quick Roots:</span>
              {data.roots.map((r) => (
                <button
                  key={r.path}
                  type="button"
                  onClick={() => loadDir(r.path)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-600 hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700"
                >
                  <HardDrive className="h-3 w-3" />
                  {r.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Artifact status bar for current directory */}
        {data && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-blue-50/40 px-5 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2 text-slate-700">
              {data.current_artifacts.is_cohort_dir ? (
                <span className="inline-flex items-center gap-1 font-medium text-emerald-700">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  ImmeDIAte / RT-GPU-DIA Cohort Detected
                </span>
              ) : (
                <span className="text-slate-500">Current folder summary:</span>
              )}
              {data.current_artifacts.has_pg_matrix && (
                <span className="rounded bg-white px-1.5 py-0.5 text-[11px] font-mono border border-slate-200">
                  pg_matrix.tsv
                </span>
              )}
              {data.current_artifacts.n_gpuquant > 0 && (
                <span className="rounded bg-emerald-50 text-emerald-700 px-1.5 py-0.5 text-[11px] font-mono border border-emerald-200">
                  {data.current_artifacts.n_gpuquant} .gpuquant
                </span>
              )}
              {data.current_artifacts.n_csrbin > 0 && (
                <span className="rounded bg-indigo-50 text-indigo-700 px-1.5 py-0.5 text-[11px] font-mono border border-indigo-200">
                  {data.current_artifacts.n_csrbin} .csrbin (Tier-2 XIC)
                </span>
              )}
              {(data.current_artifacts.n_raw ?? 0) > 0 && (
                <span className="rounded bg-blue-50 text-blue-800 px-1.5 py-0.5 text-[11px] font-mono border border-blue-200">
                  {data.current_artifacts.n_raw} .raw
                </span>
              )}
            </div>
            {mode !== 'file' && (
              <button
                type="button"
                onClick={() => onSelect(data.current_path)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white shadow-sm hover:bg-blue-700"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Select This Folder
              </button>
            )}
          </div>
        )}

        {/* Directory & file list */}
        <div className="flex-1 overflow-y-auto px-5 py-3">
          {error && (
            <div className="mb-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {error}
            </div>
          )}
          {loading ? (
            <div className="flex items-center justify-center py-12 text-slate-400 gap-2 text-xs">
              <Loader2 className="h-4 w-4 animate-spin" />
              Scanning directory...
            </div>
          ) : data ? (
            <div className="space-y-1">
              {data.directories.map((d) => (
                <div
                  key={d.path}
                  className="group flex items-center justify-between rounded-lg px-2.5 py-2 hover:bg-slate-50 border border-transparent hover:border-slate-200"
                >
                  <button
                    type="button"
                    onClick={() => loadDir(d.path)}
                    className="flex flex-1 items-center gap-2.5 text-left min-w-0"
                  >
                    <Folder
                      className={`h-4 w-4 shrink-0 ${
                        d.is_cohort_dir ? 'text-blue-600' : 'text-slate-400'
                      }`}
                    />
                    <span className="truncate text-sm font-medium text-slate-800">{d.name}</span>
                    {d.is_cohort_dir && (
                      <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
                        COHORT
                      </span>
                    )}
                    {d.n_gpuquant > 0 && (
                      <span className="text-[11px] font-mono text-slate-500">
                        {d.n_gpuquant} .gpuquant
                      </span>
                    )}
                    {d.n_csrbin > 0 && (
                      <span className="text-[11px] font-mono text-indigo-600">
                        {d.n_csrbin} .csrbin
                      </span>
                    )}
                    {(d.n_raw ?? 0) > 0 && (
                      <span className="text-[11px] font-mono text-blue-700">
                        {d.n_raw} .raw
                      </span>
                    )}
                  </button>
                  {mode !== 'file' && (d.is_cohort_dir || (mode === 'directory' && (d.n_raw ?? 0) > 0)) && (
                    <button
                      type="button"
                      onClick={() => onSelect(d.path)}
                      className="opacity-0 group-hover:opacity-100 rounded-md bg-blue-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-blue-700"
                    >
                      Select
                    </button>
                  )}
                </div>
              ))}

              {data.files.map((f) => (
                <div
                  key={f.path}
                  className="flex items-center justify-between rounded-lg px-2.5 py-1.5 text-xs hover:bg-slate-50"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    {f.ext === '.parquet' ? (
                      <Database className="h-3.5 w-3.5 text-indigo-500 shrink-0" />
                    ) : (
                      <FileSpreadsheet className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                    )}
                    <span className="truncate font-mono text-slate-700">{f.name}</span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-[11px] text-slate-500">{f.size_mb} MB</span>
                    {mode === 'file' && fileExts.includes(f.ext) && (
                      <button
                        type="button"
                        onClick={() => onSelect(f.path)}
                        className="rounded-md bg-blue-600 px-2 py-0.5 text-[11px] font-medium text-white hover:bg-blue-700"
                      >
                        Select
                      </button>
                    )}
                  </div>
                </div>
              ))}

              {data.directories.length === 0 && data.files.length === 0 && (
                <div className="py-10 text-center text-xs text-slate-400">
                  No subdirectories or proteomics files found in this folder.
                </div>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};
