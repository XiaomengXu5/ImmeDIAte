import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  Edit3,
  Layers,
  Save,
  ShieldAlert,
  Sparkles,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type { CohortOverview } from '../types';
import { formatCompactNumber, shortenLabel } from '../utils/chartFormat';
import { EChartBox } from './EChartBox';

interface OverviewTabProps {
  overview: CohortOverview;
  onRefresh: () => void;
  onJumpToRun: (runName: string) => void;
}

const FAULT_STYLE: Record<string, { bg: string; text: string; bar: string; label: string }> = {
  NORMAL: {
    bg: 'bg-emerald-50 border-emerald-200',
    text: 'text-emerald-700',
    bar: '#10b981',
    label: 'NORMAL',
  },
  MISSED_INJECTION_EMPTY_VIAL: {
    bg: 'bg-amber-50 border-amber-200',
    text: 'text-amber-700',
    bar: '#f59e0b',
    label: 'MISSED INJECTION',
  },
  COLUMN_AGING_DRIFT: {
    bg: 'bg-sky-50 border-sky-200',
    text: 'text-sky-700',
    bar: '#0ea5e9',
    label: 'COLUMN AGING',
  },
  CLOGGED_EMITTER_SPRAY_LOST: {
    bg: 'bg-rose-50 border-rose-200',
    text: 'text-rose-700',
    bar: '#e11d48',
    label: 'SPRAY LOST',
  },
  PEG_DETERGENT_CONTAMINATION: {
    bg: 'bg-rose-50 border-rose-200',
    text: 'text-rose-700',
    bar: '#e11d48',
    label: 'PEG CONTAM',
  },
  SAMPLE_PREP_DIGESTION_ANOMALY: {
    bg: 'bg-violet-50 border-violet-200',
    text: 'text-violet-700',
    bar: '#7c3aed',
    label: 'DIGESTION',
  },
  BLANK_CARRYOVER_CHECK: {
    bg: 'bg-slate-100 border-slate-200',
    text: 'text-slate-600',
    bar: '#64748b',
    label: 'BLANK',
  },
};

export const OverviewTab: React.FC<OverviewTabProps> = ({
  overview,
  onRefresh,
  onJumpToRun,
}) => {
  const [calMode, setCalMode] = useState<'rt_fwhm' | 'ppm' | 'telemetry'>('rt_fwhm');
  const [editingGroups, setEditingGroups] = useState(false);
  const [draftGroups, setDraftGroups] = useState<Record<string, string>>(overview.groups);
  const [savingGroups, setSavingGroups] = useState(false);
  const [groupSaveError, setGroupSaveError] = useState<string | null>(null);

  const runLabels = useMemo(() => overview.runs.map((r) => r.run_name), [overview.runs]);

  const idBarOption = useMemo(() => {
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any[]) => {
          const idx = params[0]?.dataIndex ?? 0;
          const r = overview.runs[idx];
          if (!r) return '';
          return `
            <div style="font-size:12px">
              <div style="font-weight:600;margin-bottom:4px">${r.run_name} <span style="color:#64748b">(${r.group})</span></div>
              <div>Protein Groups: <b>${r.n_proteins.toLocaleString()}</b></div>
              <div>Precursors: <b>${r.n_precursors.toLocaleString()}</b></div>
              <div>Causal QC: <b>${r.qc_fault}</b></div>
              <div>RT MAD: <b>${r.rt_mad_sec.toFixed(2)} s</b> | PEG: <b>${r.peg_comb_score.toFixed(3)}</b></div>
            </div>
          `;
        },
      },
      legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
      grid: { top: 44, left: 56, right: 56, bottom: 20, containLabel: true },
      xAxis: {
        type: 'category',
        data: runLabels,
        axisLabel: {
          rotate: 35,
          interval: runLabels.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 18),
          fontSize: 10,
          color: '#475569',
          margin: 10,
        },
      },
      yAxis: [
        {
          type: 'value',
          name: 'Proteins',
          nameLocation: 'middle',
          nameGap: 44,
          nameTextStyle: { fontSize: 11, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569', formatter: formatCompactNumber },
          splitLine: { lineStyle: { color: '#f1f5f9' } },
        },
        {
          type: 'value',
          name: 'Precursors',
          nameLocation: 'middle',
          nameGap: 44,
          nameTextStyle: { fontSize: 11, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569', formatter: formatCompactNumber },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'Protein Groups',
          type: 'bar',
          barMaxWidth: 28,
          data: overview.runs.map((r) => ({
            value: r.n_proteins,
            itemStyle: {
              color: (FAULT_STYLE[r.qc_fault] || FAULT_STYLE.NORMAL).bar,
              borderRadius: [4, 4, 0, 0],
            },
          })),
        },
        {
          name: 'Precursors',
          type: 'line',
          yAxisIndex: 1,
          smooth: 0.15,
          symbolSize: 6,
          lineStyle: { width: 2, color: '#1d4ed8' },
          itemStyle: { color: '#1d4ed8' },
          data: overview.runs.map((r) => r.n_precursors),
        },
      ],
    };
  }, [overview.runs, runLabels]);

  const calOption = useMemo(() => {
    if (calMode === 'rt_fwhm') {
      return {
        tooltip: { trigger: 'axis' },
        legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
        grid: { top: 44, left: 54, right: 54, bottom: 20, containLabel: true },
        xAxis: {
          type: 'category',
          data: runLabels,
          axisLabel: {
            rotate: 35,
            interval: runLabels.length <= 16 ? 0 : 'auto',
            formatter: (v: string) => shortenLabel(v, 18),
            fontSize: 10,
            color: '#475569',
            margin: 10,
          },
        },
        yAxis: [
          {
            type: 'value',
            name: 'RT MAD (s)',
            nameLocation: 'middle',
            nameGap: 40,
            nameTextStyle: { fontSize: 11, color: '#475569' },
            axisLabel: { fontSize: 10, color: '#475569' },
            splitLine: { lineStyle: { color: '#f1f5f9' } },
          },
          {
            type: 'value',
            name: 'FWHM (s)',
            nameLocation: 'middle',
            nameGap: 40,
            nameTextStyle: { fontSize: 11, color: '#475569' },
            axisLabel: { fontSize: 10, color: '#475569' },
            splitLine: { show: false },
          },
        ],
        series: [
          {
            name: 'RT MAD (s)',
            type: 'line',
            smooth: 0.2,
            symbolSize: 6,
            lineStyle: { color: '#0f766e', width: 2 },
            itemStyle: { color: '#0f766e' },
            data: overview.runs.map((r) => r.rt_mad_sec),
          },
          {
            name: 'Empirical FWHM (s)',
            type: 'line',
            yAxisIndex: 1,
            smooth: 0.2,
            symbolSize: 6,
            lineStyle: { color: '#0284c7', width: 2, type: 'dashed' },
            itemStyle: { color: '#0284c7' },
            data: overview.runs.map((r) => r.empirical_fwhm_sec),
          },
        ],
      };
    }
    if (calMode === 'ppm') {
      return {
        tooltip: { trigger: 'axis' },
        legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
        grid: { top: 44, left: 56, right: 20, bottom: 20, containLabel: true },
        xAxis: {
          type: 'category',
          data: runLabels,
          axisLabel: {
            rotate: 35,
            interval: runLabels.length <= 16 ? 0 : 'auto',
            formatter: (v: string) => shortenLabel(v, 18),
            fontSize: 10,
            color: '#475569',
            margin: 10,
          },
        },
        yAxis: {
          type: 'value',
          name: 'Mass Bias (ppm)',
          nameLocation: 'middle',
          nameGap: 42,
          nameTextStyle: { fontSize: 11, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569' },
          splitLine: { lineStyle: { color: '#f1f5f9' } },
        },
        series: [
          {
            name: 'MS2 ppm Bias',
            type: 'line',
            symbolSize: 6,
            lineStyle: { color: '#2563eb', width: 2 },
            itemStyle: { color: '#2563eb' },
            data: overview.runs.map((r) => r.ms2_ppm_bias),
          },
          {
            name: 'MS1 ppm Bias',
            type: 'line',
            symbolSize: 6,
            lineStyle: { color: '#7c3aed', width: 2 },
            itemStyle: { color: '#7c3aed' },
            data: overview.runs.map((r) => r.ms1_ppm_bias),
          },
        ],
      };
    }
    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
      grid: { top: 44, left: 56, right: 58, bottom: 20, containLabel: true },
      xAxis: {
        type: 'category',
        data: runLabels,
        axisLabel: {
          rotate: 35,
          interval: runLabels.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 18),
          fontSize: 10,
          color: '#475569',
          margin: 10,
        },
      },
      yAxis: [
        {
          type: 'value',
          name: 'PEG / %MaxIIT',
          nameLocation: 'middle',
          nameGap: 42,
          nameTextStyle: { fontSize: 11, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569' },
          max: 1.0,
          splitLine: { lineStyle: { color: '#f1f5f9' } },
        },
        {
          type: 'value',
          name: 'Solvent TIC',
          nameLocation: 'middle',
          nameGap: 46,
          nameTextStyle: { fontSize: 11, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569', formatter: formatCompactNumber },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: '3-Rung PEG Comb',
          type: 'line',
          symbolSize: 6,
          lineStyle: { color: '#e11d48', width: 2 },
          itemStyle: { color: '#e11d48' },
          markLine: {
            silent: true,
            symbol: 'none',
            label: { position: 'insideEndTop', formatter: 'PEG ≥ 0.18', fontSize: 10, color: '#be123c' },
            lineStyle: { color: '#fda4af', type: 'dashed' },
            data: [{ yAxis: 0.18 }],
          },
          data: overview.runs.map((r) => r.peg_comb_score),
        },
        {
          name: '% MS1 at MaxIIT',
          type: 'line',
          symbolSize: 6,
          lineStyle: { color: '#d97706', width: 2 },
          itemStyle: { color: '#d97706' },
          data: overview.runs.map((r) => r.pct_ms1_at_max_iit),
        },
        {
          name: '0-0.8m Solvent TIC',
          type: 'bar',
          yAxisIndex: 1,
          barMaxWidth: 20,
          itemStyle: { color: 'rgba(148, 163, 184, 0.35)', borderRadius: [3, 3, 0, 0] },
          data: overview.runs.map((r) => Math.round(r.pre_grad_bg_tic)),
        },
      ],
    };
  }, [calMode, overview.runs, runLabels]);

  const handleSaveGroups = async () => {
    setSavingGroups(true);
    setGroupSaveError(null);
    try {
      await api.updateGroups(overview.cohort_id, draftGroups);
      setEditingGroups(false);
      onRefresh();
    } catch (e: any) {
      setGroupSaveError(e?.message || 'Could not save condition groups. Draft preserved.');
    } finally {
      setSavingGroups(false);
    }
  };

  const k = overview.kpis;
  const unhealthyCount = k.n_runs - k.n_healthy_runs;

  return (
    <div className="space-y-5">
      {/* KPI strip */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3.5">
        <KpiCard label="Cohort Runs" value={String(k.n_runs)} sub={`${k.n_groups} condition groups`} />
        <KpiCard
          label="Global 1% Proteins"
          value={k.n_proteins.toLocaleString()}
          sub="Picked-protein FDR"
          accent="text-blue-700"
        />
        <KpiCard
          label="Global 1% Precursors"
          value={k.n_precursors.toLocaleString()}
          sub="Quantified ions"
        />
        <KpiCard
          label="Matrix Completeness"
          value={`${k.matrix_completeness_pct.toFixed(1)}%`}
          sub="Post-MBR non-missing"
          accent="text-teal-700"
        />
        <KpiCard
          label="Median Replicate CV"
          value={k.median_cv_pct > 0 ? `${k.median_cv_pct.toFixed(2)}%` : '—'}
          sub="Within-group precision"
        />
        <KpiCard
          label="FAIMS Causal QC"
          value={`${k.n_healthy_runs} / ${k.n_runs}`}
          sub={unhealthyCount === 0 ? 'All runs healthy' : `${unhealthyCount} run(s) flagged`}
          accent={unhealthyCount === 0 ? 'text-emerald-700' : 'text-amber-600'}
        />
      </div>

      {/* Main 2-column QC charts */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Per-Run Identifications &amp; Causal QC Status
              </h3>
              <p className="text-xs text-slate-500">
                Bars colored by FAIMS-safe 4-way physical fault diagnosis (click any bar to inspect)
              </p>
            </div>
          </div>
          <EChartBox
            option={idBarOption}
            height={320}
            exportFilename={`${overview.label}_run_identifications`}
            onChartClick={(p) => {
              const run = overview.runs[p.dataIndex];
              if (run) onJumpToRun(run.run_name);
            }}
          />
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Calibration Stability &amp; Hardware Telemetry
              </h3>
              <p className="text-xs text-slate-500">
                Loaded directly from <code className="font-mono">.gpuquant</code> v2.1 self-contained footers
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px] font-medium">
              {(
                [
                  ['rt_fwhm', 'RT & FWHM'],
                  ['ppm', 'MS1/MS2 ppm'],
                  ['telemetry', 'PEG & Solvent'],
                ] as const
              ).map(([key, lbl]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setCalMode(key)}
                  className={`rounded-md px-2.5 py-1 transition-colors ${
                    calMode === key
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>
          <EChartBox
            option={calOption}
            height={320}
            exportFilename={`${overview.label}_${calMode}`}
          />
        </div>
      </div>

      {/* Run table + inline group editor + artifact export bar */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3 bg-slate-50/70">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-blue-600" />
            <h3 className="text-sm font-semibold text-slate-900">Run Telemetry &amp; Condition Groups</h3>
            <span className="text-xs text-slate-500">
              ({overview.artifacts.n_gpuquant} .gpuquant · {overview.artifacts.n_csrbin} .csrbin linked)
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {!editingGroups ? (
              <button
                type="button"
                onClick={() => {
                  setDraftGroups({ ...overview.groups });
                  setEditingGroups(true);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:border-blue-300 hover:text-blue-700"
              >
                <Edit3 className="h-3.5 w-3.5" />
                Edit Condition Groups
              </button>
            ) : (
              <>
                <button
                  type="button"
                  disabled={savingGroups}
                  onClick={handleSaveGroups}
                  className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-blue-700"
                >
                  <Save className="h-3.5 w-3.5" />
                  Save Groups
                </button>
                <button
                  type="button"
                  onClick={() => setEditingGroups(false)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  <X className="h-3.5 w-3.5" />
                  Cancel
                </button>
              </>
            )}

            <div className="h-4 w-px bg-slate-200 mx-1 hidden sm:block" />

            {overview.artifacts.pg_matrix && (
              <a
                href={api.downloadUrl(overview.cohort_id, 'pg_matrix')}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" />
                pg_matrix.tsv
              </a>
            )}
            {overview.artifacts.pr_matrix && (
              <a
                href={api.downloadUrl(overview.cohort_id, 'pr_matrix')}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" />
                pr_matrix.tsv
              </a>
            )}
            {overview.artifacts.qc_summary && (
              <a
                href={api.downloadUrl(overview.cohort_id, 'qc_summary')}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" />
                qc_summary.tsv
              </a>
            )}
          </div>
        </div>

        {groupSaveError && (
          <div className="border-b border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-800">
            {groupSaveError}
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-500 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5">Run Name</th>
                <th className="px-3 py-2.5">Condition Group</th>
                <th className="px-3 py-2.5 text-right">Proteins</th>
                <th className="px-3 py-2.5 text-right">Precursors</th>
                <th className="px-3 py-2.5 text-right">Missing %</th>
                <th className="px-3 py-2.5 text-right">RT MAD (s)</th>
                <th className="px-3 py-2.5 text-right">MS2 / MS1 ppm</th>
                <th className="px-3 py-2.5 text-right">PEG</th>
                <th className="px-3 py-2.5">Causal QC</th>
                <th className="px-3 py-2.5 text-right">Explainability</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {overview.runs.map((r) => {
                const fs = FAULT_STYLE[r.qc_fault] || FAULT_STYLE.NORMAL;
                return (
                  <tr key={r.run_name} className="hover:bg-slate-50/80 transition-colors">
                    <td className="px-4 py-2.5 font-mono font-medium text-slate-800">
                      <button
                        type="button"
                        onClick={() => onJumpToRun(r.run_name)}
                        className="hover:text-blue-700 hover:underline text-left"
                      >
                        {r.run_name}
                      </button>
                    </td>
                    <td className="px-3 py-2.5">
                      {editingGroups ? (
                        <input
                          type="text"
                          value={draftGroups[r.run_name] ?? r.group}
                          onChange={(e) =>
                            setDraftGroups((prev) => ({ ...prev, [r.run_name]: e.target.value }))
                          }
                          className="w-32 rounded border border-blue-300 px-2 py-0.5 text-xs focus:outline-none focus:ring-2 focus:ring-blue-100"
                        />
                      ) : (
                        <span className="inline-flex rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                          {r.group}
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right font-medium text-slate-900">
                      {r.n_proteins.toLocaleString()}
                    </td>
                    <td className="px-3 py-2.5 text-right text-slate-700">
                      {r.n_precursors.toLocaleString()}
                    </td>
                    <td className="px-3 py-2.5 text-right text-slate-600">{r.missing_pct.toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-700">
                      {r.rt_mad_sec.toFixed(2)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-600">
                      {r.ms2_ppm_bias >= 0 ? '+' : ''}
                      {r.ms2_ppm_bias.toFixed(1)} / {r.ms1_ppm_bias >= 0 ? '+' : ''}
                      {r.ms1_ppm_bias.toFixed(1)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-600">
                      {r.peg_comb_score.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5">
                      <span
                        title={r.qc_reason || r.qc_action}
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${fs.bg} ${fs.text}`}
                      >
                        {r.qc_fault === 'NORMAL' ? (
                          <CheckCircle2 className="h-3 w-3" />
                        ) : r.qc_fault.includes('CLOGGED') || r.qc_fault.includes('PEG') ? (
                          <ShieldAlert className="h-3 w-3" />
                        ) : (
                          <AlertTriangle className="h-3 w-3" />
                        )}
                        {fs.label}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <div className="inline-flex items-center gap-1">
                        {r.has_gpuquant && (
                          <span className="rounded bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-[10px] font-mono text-emerald-700">
                            Tier-1
                          </span>
                        )}
                        {r.has_csrbin && (
                          <span className="inline-flex items-center gap-0.5 rounded bg-indigo-50 border border-indigo-200 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-indigo-700">
                            <Sparkles className="h-2.5 w-2.5" />
                            XIC
                          </span>
                        )}
                        {!r.has_gpuquant && !r.has_csrbin && (
                          <span className="text-[10px] text-slate-400">Matrix only</span>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

const KpiCard: React.FC<{ label: string; value: string; sub: string; accent?: string }> = ({
  label,
  value,
  sub,
  accent = 'text-slate-900',
}) => (
  <div className="rounded-xl border border-slate-200 bg-white px-4 py-3.5 shadow-sm min-w-0">
    <div className="text-xs font-medium text-slate-600 truncate">{label}</div>
    <div className={`mt-1 text-xl xl:text-2xl font-bold tracking-tight tabular-nums truncate ${accent}`}>{value}</div>
    <div className="mt-0.5 text-xs text-slate-500 truncate">{sub}</div>
  </div>
);
