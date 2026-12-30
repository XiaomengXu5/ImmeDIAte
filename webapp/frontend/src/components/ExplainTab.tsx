import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  EyeOff,
  FolderPlus,
  Info,
  Layers,
  Loader2,
  Search,
  Sparkles,
  Waves,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  CohortOverview,
  PrecursorExplainResponse,
  PrecursorProvenanceResponse,
  ProteinDetail,
  ProteinSummary,
  XicTraceResponse,
} from '../types';
import { formatCompactNumber, shortenLabel } from '../utils/chartFormat';
import { EChartBox } from './EChartBox';

interface ExplainTabProps {
  overview: CohortOverview;
  initialProtein?: string | null;
  initialPrecursor?: string | null;
  initialRun?: string | null;
  onSelectionChange?: (sel: { protein?: string | null; precursor?: string | null; run?: string | null }) => void;
  onRequestLinkCsrbin: () => void;
}

const FRAG_COLORS = [
  '#1d4ed8',
  '#0f766e',
  '#0284c7',
  '#7c3aed',
  '#059669',
  '#2563eb',
  '#0891b2',
  '#4f46e5',
  '#15803d',
  '#0369a1',
  '#6d28d9',
  '#0d9488',
];

const GROUP_COLORS = ['#2563eb', '#0d9488', '#d97706', '#7c3aed', '#e11d48', '#0284c7'];

export const ExplainTab: React.FC<ExplainTabProps> = ({
  overview,
  initialProtein,
  initialPrecursor,
  initialRun,
  onSelectionChange,
  onRequestLinkCsrbin,
}) => {
  const [searchQ, setSearchQ] = useState('');
  const [sortBy, setSortBy] = useState<'median_log2' | 'completeness' | 'cv_pct' | 'genes'>('median_log2');
  const [proteins, setProteins] = useState<ProteinSummary[]>([]);
  const [totalProteins, setTotalProteins] = useState(0);
  const [loadingList, setLoadingList] = useState(false);

  const [selectedPg, setSelectedPg] = useState<string | null>(initialProtein || null);
  const [proteinDetail, setProteinDetail] = useState<ProteinDetail | null>(null);
  const [loadingProtein, setLoadingProtein] = useState(false);

  const [selectedPrecursor, setSelectedPrecursor] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<string>(
    initialRun ||
      overview.runs.find((r) => r.has_csrbin)?.run_name ||
      overview.runs[0]?.run_name ||
      ''
  );
  const [selectedRank, setSelectedRank] = useState<number | undefined>(undefined);

  const [explain, setExplain] = useState<PrecursorExplainResponse | null>(null);
  const [provenance, setProvenance] = useState<PrecursorProvenanceResponse | null>(null);
  const [xic, setXic] = useState<XicTraceResponse | null>(null);
  const [loadingExplain, setLoadingExplain] = useState(false);
  const [loadingXic, setLoadingXic] = useState(false);

  // XIC interactive controls
  const [hideInterfered, setHideInterfered] = useState(false);
  const [xicHalfWin, setXicHalfWin] = useState<number>(25);
  const [ms2TolPpm, setMs2TolPpm] = useState<number>(15);

  // Sync external navigation jumps (e.g. clicking a Volcano dot or Run bar!)
  useEffect(() => {
    if (initialProtein) setSelectedPg(initialProtein);
  }, [initialProtein]);

  useEffect(() => {
    if (initialRun) setSelectedRun(initialRun);
  }, [initialRun]);

  // Search proteins
  useEffect(() => {
    const t = setTimeout(() => {
      setLoadingList(true);
      api
        .searchProteins(overview.cohort_id, searchQ, 0, 80, sortBy, sortBy !== 'genes')
        .then((res) => {
          setProteins(res.items);
          setTotalProteins(res.total);
          if (!selectedPg && res.items.length > 0) {
            setSelectedPg(res.items[0].protein_group);
          }
        })
        .finally(() => setLoadingList(false));
    }, 120);
    return () => clearTimeout(t);
  }, [overview.cohort_id, searchQ, sortBy]);

  // Fetch protein detail
  useEffect(() => {
    if (!selectedPg) return;
    setLoadingProtein(true);
    api
      .getProteinDetail(overview.cohort_id, selectedPg)
      .then((det) => {
        setProteinDetail(det);
        setSelectedRank(undefined);
        if (det.precursors.length > 0) {
          const matchInit =
            initialPrecursor &&
            det.precursors.find((p) => p.precursor_str === initialPrecursor)?.precursor_str;
          const nextPr = matchInit || det.precursors[0].precursor_str;
          setSelectedPrecursor(nextPr);
          onSelectionChange?.({ protein: selectedPg, precursor: nextPr, run: selectedRun });
        } else {
          setSelectedPrecursor(null);
          onSelectionChange?.({ protein: selectedPg, precursor: null, run: selectedRun });
        }
      })
      .finally(() => setLoadingProtein(false));
  }, [overview.cohort_id, selectedPg]);

  // Fetch Tier-1 explainability + Cross-Run MBR provenance
  useEffect(() => {
    if (!selectedPrecursor || !selectedRun) return;
    setLoadingExplain(true);
    api
      .explainPrecursor(overview.cohort_id, selectedPrecursor, selectedRun, selectedRank)
      .then((res) => setExplain(res))
      .catch(() => setExplain(null))
      .finally(() => setLoadingExplain(false));
  }, [overview.cohort_id, selectedPrecursor, selectedRun, selectedRank]);

  useEffect(() => {
    if (!selectedPrecursor) return;
    api
      .getProvenance(overview.cohort_id, selectedPrecursor)
      .then((res) => setProvenance(res))
      .catch(() => setProvenance(null));
  }, [overview.cohort_id, selectedPrecursor]);

  // Fetch Tier-2 True Scan-by-Scan XIC when `.csrbin` is linked for `selectedRun`
  const activeRunMeta = overview.runs.find((r) => r.run_name === selectedRun);
  useEffect(() => {
    if (!selectedPrecursor || !selectedRun || !activeRunMeta?.has_csrbin) {
      setXic(null);
      return;
    }
    const selApex = explain?.top3_apexes.find((a) => a.is_selected);
    setLoadingXic(true);
    api
      .getXic(overview.cohort_id, selectedPrecursor, selectedRun, {
        center_rt: selApex?.rt_sec,
        half_win: xicHalfWin,
        ms2_tol_ppm: ms2TolPpm,
      })
      .then((res) => setXic(res))
      .catch(() => setXic(null))
      .finally(() => setLoadingXic(false));
  }, [
    overview.cohort_id,
    selectedPrecursor,
    selectedRun,
    activeRunMeta?.has_csrbin,
    xicHalfWin,
    ms2TolPpm,
    explain?.selected_rank,
  ]);

  const groupColorMap = useMemo(() => {
    const m: Record<string, string> = {};
    overview.unique_groups.forEach((g, idx) => {
      m[g] = GROUP_COLORS[idx % GROUP_COLORS.length];
    });
    return m;
  }, [overview.unique_groups]);

  // Protein abundance trajectory chart
  const proteinProfileOption = useMemo(() => {
    if (!proteinDetail) return {};
    return {
      tooltip: {
        trigger: 'axis',
        formatter: (params: any[]) => {
          const idx = params[0]?.dataIndex ?? 0;
          const item = proteinDetail.profile[idx];
          if (!item) return '';
          return `<div style="font-size:12px"><b>${item.run_name}</b> (${item.group})<br/>Log2 Intensity: <b>${
            item.log2_intensity !== null ? item.log2_intensity.toFixed(3) : 'Missing'
          }</b><br/><span style="color:#2563eb">Click bar to inspect this run</span></div>`;
        },
      },
      grid: { top: 18, left: 52, right: 16, bottom: 16, containLabel: true },
      xAxis: {
        type: 'category',
        data: proteinDetail.profile.map((p) => p.run_name),
        axisLabel: {
          rotate: 35,
          interval: proteinDetail.profile.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 18),
          fontSize: 9,
          color: '#475569',
          margin: 8,
        },
      },
      yAxis: {
        type: 'value',
        name: 'Log2 Quant',
        nameLocation: 'middle',
        nameGap: 38,
        scale: true,
        nameTextStyle: { fontSize: 10, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: [
        {
          type: 'bar',
          barMaxWidth: 24,
          data: proteinDetail.profile.map((p) => ({
            value: p.log2_intensity,
            itemStyle: {
              color: groupColorMap[p.group] || '#2563eb',
              opacity: p.run_name === selectedRun ? 1.0 : 0.65,
              borderColor: p.run_name === selectedRun ? '#0f172a' : 'transparent',
              borderWidth: p.run_name === selectedRun ? 2 : 0,
              borderRadius: [4, 4, 0, 0],
            },
          })),
        },
      ],
    };
  }, [proteinDetail, groupColorMap, selectedRun]);

  // Tier-2 MS2 12-Fragment Raw XIC Overlay
  const ms2XicOption = useMemo(() => {
    if (!xic?.available || !xic.rt_axis_ms2 || !xic.ms2_traces) return {};
    const rts = xic.rt_axis_ms2;
    const traces = hideInterfered
      ? xic.ms2_traces.filter((t) => t.status !== 'interfered')
      : xic.ms2_traces;

    const markLines: any[] = [];
    const selApex = (xic.top3_apexes || []).find((a) => a.is_selected);
    const selRt = selApex?.rt_sec ?? xic.center_rt_sec ?? 0;

    if (xic.precursor.pred_rt > 0) {
      // Place Pred RT label at bottom ('start') so it NEVER collides with the selected Apex label at top!
      markLines.push({
        xAxis: xic.precursor.pred_rt,
        name: 'Pred RT',
        lineStyle: { color: '#64748b', type: 'dotted', width: 1.5 },
        label: {
          position: 'insideStartBottom',
          formatter: `Pred ${xic.precursor.pred_rt}s`,
          fontSize: 9.5,
          color: '#475569',
          backgroundColor: 'rgba(248,250,252,0.9)',
          padding: [1, 4],
          borderRadius: 2,
        },
      });
    }
    (xic.top3_apexes || []).forEach((ap) => {
      const tooCloseToSelected = !ap.is_selected && Math.abs(ap.rt_sec - selRt) < 4.5;
      markLines.push({
        xAxis: ap.rt_sec,
        name: `Rank ${ap.apex_rank}`,
        lineStyle: {
          color: ap.is_selected ? '#0f172a' : '#cbd5e1',
          type: ap.is_selected ? 'solid' : 'dashed',
          width: ap.is_selected ? 1.8 : 1.1,
        },
        label: ap.is_selected
          ? {
              position: 'end',
              distance: 4,
              formatter: `Apex #${ap.apex_rank} (${ap.rt_sec}s)`,
              fontSize: 10,
              fontWeight: 600,
              color: '#ffffff',
              backgroundColor: '#0f172a',
              padding: [2, 5],
              borderRadius: 3,
            }
          : {
              show: !tooCloseToSelected,
              position: 'insideEndTop',
              formatter: `#${ap.apex_rank}`,
              fontSize: 9.5,
              color: '#64748b',
              backgroundColor: 'rgba(255,255,255,0.85)',
              padding: [1, 3],
              borderRadius: 2,
            },
      });
    });

    const intWin = xic.integration_window_rt;

    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross' },
      },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
      ],
      legend: {
        type: 'scroll',
        top: 4,
        left: 6,
        right: 64,
        textStyle: { fontSize: 10, color: '#334155' },
      },
      grid: { top: 54, left: 56, right: 20, bottom: 44, containLabel: true },
      xAxis: {
        type: 'value',
        name: 'Retention Time (s)',
        nameLocation: 'middle',
        nameGap: 26,
        nameTextStyle: { fontSize: 10, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        min: rts[0],
        max: rts[rts.length - 1],
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      yAxis: {
        type: 'value',
        name: 'Raw MS2 Intensity',
        nameLocation: 'middle',
        nameGap: 44,
        nameTextStyle: { fontSize: 10, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569', formatter: formatCompactNumber },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: traces.map((tr, idx) => {
        const isInterf = tr.status === 'interfered';
        const color = isInterf ? '#e11d48' : FRAG_COLORS[tr.index % FRAG_COLORS.length];
        const label = isInterf
          ? `${tr.label} [chimeric r=${tr.loo_corr?.toFixed(2) ?? '?'}]`
          : `${tr.label} (r=${tr.loo_corr?.toFixed(2) ?? '-'})`;
        return {
          name: label,
          type: 'line',
          showSymbol: false,
          smooth: 0.15,
          lineStyle: {
            width: isInterf ? 2.2 : 1.8,
            type: isInterf ? 'dashed' : 'solid',
            color,
            opacity: isInterf ? 0.85 : 0.95,
          },
          itemStyle: { color },
          data: rts.map((rt, k) => [rt, tr.intensities[k] ?? 0]),
          ...(idx === 0
            ? {
                markLine: { silent: true, symbol: 'none', data: markLines },
                markArea: intWin
                  ? {
                      silent: true,
                      label: { show: false },
                      itemStyle: { color: 'rgba(37, 99, 235, 0.09)' },
                      data: [[{ xAxis: intWin[0] }, { xAxis: intWin[1] }]],
                    }
                  : undefined,
              }
            : {}),
        };
      }),
    };
  }, [xic, hideInterfered]);

  // Tier-2 MS1 Precursor Isotope Envelope XIC (`M-1`, `M0`, `M+1`, `M+2`)
  const ms1XicOption = useMemo(() => {
    if (!xic?.available || !xic.rt_axis_ms1 || !xic.ms1_traces) return {};
    const rts = xic.rt_axis_ms1;
    const palette: Record<string, string> = {
      'M-1': '#e11d48',
      M0: '#1d4ed8',
      'M+1': '#0d9488',
      'M+2': '#7c3aed',
    };
    const intWin = xic.integration_window_rt;

    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0, filterMode: 'none' },
      ],
      legend: { type: 'scroll', top: 4, left: 6, right: 64, textStyle: { fontSize: 10, color: '#334155' } },
      grid: { top: 54, left: 56, right: 20, bottom: 44, containLabel: true },
      xAxis: {
        type: 'value',
        name: 'Retention Time (s)',
        nameLocation: 'middle',
        nameGap: 26,
        nameTextStyle: { fontSize: 10, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        min: rts[0],
        max: rts[rts.length - 1],
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      yAxis: {
        type: 'value',
        name: 'Orbitrap MS1 Intensity',
        nameLocation: 'middle',
        nameGap: 44,
        nameTextStyle: { fontSize: 10, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569', formatter: formatCompactNumber },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: xic.ms1_traces.map((tr, idx) => ({
        name: `${tr.label} (${tr.mz.toFixed(3)})`,
        type: 'line',
        showSymbol: false,
        smooth: 0.15,
        lineStyle: {
          width: tr.label === 'M0' ? 2.4 : 1.8,
          type: tr.label === 'M-1' ? 'dashed' : 'solid',
          color: palette[tr.label] || '#475569',
        },
        itemStyle: { color: palette[tr.label] || '#475569' },
        areaStyle: tr.label === 'M0' ? { opacity: 0.08, color: '#2563eb' } : undefined,
        data: rts.map((rt, k) => [rt, tr.intensities[k] ?? 0]),
        ...(idx === 0 && intWin
          ? {
              markArea: {
                silent: true,
                itemStyle: { color: 'rgba(13, 148, 136, 0.08)' },
                data: [[{ xAxis: intWin[0] }, { xAxis: intWin[1] }]],
              },
            }
          : {}),
      })),
    };
  }, [xic]);

  // Tier-1 12-Fragment Library-vs-Observed Mirror Plot
  const mirrorOption = useMemo(() => {
    if (!explain?.available || explain.fragments.length === 0) return {};
    const frags = explain.fragments;
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: any[]) => {
          const idx = params[0]?.dataIndex ?? 0;
          const f = frags[idx];
          if (!f) return '';
          return `
            <div style="font-size:12px">
              <b>${f.label}</b> ${f.mz ? `(${f.mz.toFixed(4)} m/z)` : ''}<br/>
              Observed Raw Area: <b>${f.obs_area.toLocaleString()}</b> (${(f.obs_rel_int * 100).toFixed(1)}%)<br/>
              Library Expected: <b>${(f.lib_rel_int * 100).toFixed(1)}%</b><br/>
              LOO Co-Elution r: <b>${f.loo_corr.toFixed(3)}</b> (${f.used_in_quant ? 'CLEAN · Used in Quant' : 'PRUNED · Interfered'})
            </div>
          `;
        },
      },
      legend: { type: 'scroll', top: 4, left: 6, right: 64, textStyle: { fontSize: 10, color: '#334155' } },
      grid: { top: 44, left: 54, right: 16, bottom: 26, containLabel: true },
      xAxis: {
        type: 'category',
        data: frags.map((f) => f.label),
        axisLabel: { interval: 0, rotate: frags.length > 9 ? 25 : 0, fontSize: 10, color: '#334155' },
      },
      yAxis: {
        type: 'value',
        min: -100,
        max: 100,
        axisLabel: { formatter: (v: number) => `${Math.abs(v)}%`, fontSize: 10, color: '#475569' },
        name: 'Obs (↑) / Lib (↓)',
        nameLocation: 'middle',
        nameGap: 40,
        nameTextStyle: { fontSize: 10, color: '#475569' },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: [
        {
          name: 'Observed Unsmoothed (colored by LOO r)',
          type: 'bar',
          stack: 'mirror',
          barMaxWidth: 26,
          data: frags.map((f) => ({
            value: Number((f.obs_rel_int * 100).toFixed(1)),
            itemStyle: {
              color: f.status === 'clean' ? '#0f766e' : f.status === 'interfered' ? '#e11d48' : '#cbd5e1',
              borderRadius: [3, 3, 0, 0],
            },
          })),
        },
        {
          name: 'Spectral Library Reference',
          type: 'bar',
          stack: 'mirror',
          barMaxWidth: 26,
          itemStyle: { color: '#94a3b8', borderRadius: [0, 0, 3, 3] },
          data: frags.map((f) => -Number((f.lib_rel_int * 100).toFixed(1))),
        },
      ],
    };
  }, [explain]);

  // Tier-1 6-Axis Physical Evidence Radar
  const radarOption = useMemo(() => {
    if (!explain?.radar || explain.radar.length === 0) return {};
    return {
      tooltip: { trigger: 'item' },
      radar: {
        center: ['50%', '54%'],
        radius: '55%',
        nameGap: 10,
        indicator: explain.radar.map((r) => ({ name: r.axis, max: 100 })),
        axisName: { color: '#334155', fontSize: 11, fontWeight: 500 },
        splitArea: { areaStyle: { color: ['#ffffff', '#f8fafc'] } },
      },
      series: [
        {
          type: 'radar',
          data: [
            {
              value: explain.radar.map((r) => r.score),
              name: `Apex #${explain.selected_rank ?? 0}`,
              areaStyle: { color: 'rgba(37, 99, 235, 0.18)' },
              lineStyle: { color: '#2563eb', width: 2 },
              itemStyle: { color: '#2563eb' },
            },
          ],
        },
      ],
    };
  }, [explain]);

  // Cross-Run MBR & RT Residual Provenance Chart
  const provenanceOption = useMemo(() => {
    if (!provenance || provenance.runs.length === 0) return {};
    const stateColor: Record<string, string> = {
      stage1_id: '#10b981',
      mbr_rescued: '#2563eb',
      candidate_only: '#f59e0b',
      missing: '#cbd5e1',
    };
    return {
      tooltip: {
        trigger: 'axis',
        formatter: (params: any[]) => {
          const idx = params[0]?.dataIndex ?? 0;
          const r = provenance.runs[idx];
          if (!r) return '';
          return `
            <div style="font-size:12px">
              <b>${r.run_name}</b> (${r.group})<br/>
              Evidence: <b>${r.evidence_state.toUpperCase()}</b><br/>
              ΔRT: <b>${r.delta_rt_sec !== null ? `${r.delta_rt_sec >= 0 ? '+' : ''}${r.delta_rt_sec} s` : '—'}</b> | Clean Frags: <b>${r.n_clean_frags}</b><br/>
              Stage-1 q-val: <b>${r.stage1_qval !== null ? r.stage1_qval.toFixed(4) : '—'}</b> | Log2 Quant: <b>${r.log2_quant ?? '—'}</b>
            </div>
          `;
        },
      },
      legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 10, color: '#334155' } },
      grid: { top: 42, left: 52, right: 50, bottom: 18, containLabel: true },
      xAxis: {
        type: 'category',
        data: provenance.runs.map((r) => r.run_name),
        axisLabel: {
          rotate: 35,
          interval: provenance.runs.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 18),
          fontSize: 9,
          color: '#475569',
          margin: 8,
        },
      },
      yAxis: [
        {
          type: 'value',
          name: 'ΔRT (s)',
          nameLocation: 'middle',
          nameGap: 38,
          nameTextStyle: { fontSize: 10, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569' },
          splitLine: { lineStyle: { color: '#f1f5f9' } },
        },
        {
          type: 'value',
          name: 'Clean Frags',
          nameLocation: 'middle',
          nameGap: 36,
          nameTextStyle: { fontSize: 10, color: '#475569' },
          axisLabel: { fontSize: 10, color: '#475569' },
          max: 12,
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'ΔRT Residual (s)',
          type: 'bar',
          barMaxWidth: 22,
          data: provenance.runs.map((r) => ({
            value: r.delta_rt_sec ?? 0,
            itemStyle: {
              color: stateColor[r.evidence_state] || '#94a3b8',
              borderColor: r.run_name === selectedRun ? '#0f172a' : 'transparent',
              borderWidth: r.run_name === selectedRun ? 2 : 0,
              borderRadius: [3, 3, 3, 3],
            },
          })),
        },
        {
          name: 'Clean Fragments',
          type: 'line',
          yAxisIndex: 1,
          symbolSize: 6,
          lineStyle: { color: '#0f766e', width: 2 },
          itemStyle: { color: '#0f766e' },
          data: provenance.runs.map((r) => r.n_clean_frags),
        },
      ],
    };
  }, [provenance, selectedRun]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
      {/* Left Rail: Protein Browser */}
      <div className="lg:col-span-3 rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden lg:sticky lg:top-4">
        <div className="border-b border-slate-200 p-3 bg-slate-50/70 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-800">
              Proteins ({totalProteins.toLocaleString()})
            </span>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as any)}
              className="rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[11px] text-slate-600"
            >
              <option value="median_log2">Sort: Abundance</option>
              <option value="completeness">Sort: Completeness</option>
              <option value="cv_pct">Sort: CV%</option>
              <option value="genes">Sort: Gene A-Z</option>
            </select>
          </div>
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-2" />
            <input
              type="text"
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="Filter gene or UniProt (e.g. HSP90, TP53)..."
              className="w-full rounded-lg border border-slate-300 bg-white pl-8 pr-3 py-1.5 text-xs focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100"
            />
          </div>
        </div>

        <div
          className="max-h-[72vh] overflow-y-auto divide-y divide-slate-100"
          role="listbox"
          aria-label="Protein list"
          onKeyDown={(e) => {
            if (!proteins.length) return;
            const cur = proteins.findIndex((p) => p.protein_group === selectedPg);
            if (e.key === 'ArrowDown') {
              e.preventDefault();
              const nxt = proteins[Math.min(proteins.length - 1, cur + 1)];
              if (nxt) setSelectedPg(nxt.protein_group);
            } else if (e.key === 'ArrowUp') {
              e.preventDefault();
              const prv = proteins[Math.max(0, cur - 1)];
              if (prv) setSelectedPg(prv.protein_group);
            }
          }}
        >
          {loadingList ? (
            <div className="flex items-center justify-center py-10 text-xs text-slate-400 gap-2">
              <Loader2 className="h-4 w-4 animate-spin" />
              Searching...
            </div>
          ) : (
            proteins.map((p) => {
              const active = p.protein_group === selectedPg;
              return (
                <button
                  key={p.protein_group}
                  type="button"
                  onClick={() => setSelectedPg(p.protein_group)}
                  className={`w-full text-left px-3 py-2.5 transition-colors ${
                    active ? 'bg-blue-50/90 border-l-4 border-l-blue-600' : 'hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className={`text-xs font-bold truncate ${active ? 'text-blue-900' : 'text-slate-900'}`}>
                      {p.genes || p.protein_group}
                    </span>
                    <span className="text-[10px] font-mono text-slate-500 shrink-0">
                      {p.completeness_pct}%
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-500 mt-0.5 font-mono">
                    <span className="truncate">{p.protein_group}</span>
                    <span>
                      {p.n_precursors} pr · {p.median_log2 !== null ? `L2 ${p.median_log2.toFixed(1)}` : '—'}
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Main Studio Panel */}
      <div className="lg:col-span-9 space-y-4">
        {/* 1. Protein Profile & Precursor Selector */}
        {loadingProtein || !proteinDetail ? (
          <div className="rounded-xl border border-slate-200 bg-white p-10 flex items-center justify-center text-xs text-slate-400 gap-2">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading protein &amp; precursor evidence...
          </div>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-bold text-slate-900">
                    {proteinDetail.genes || proteinDetail.protein_group}
                  </h2>
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 text-xs font-mono text-slate-600">
                    {proteinDetail.protein_group}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-0.5">
                  Protein Group quantitative trajectory across {proteinDetail.profile.length} runs (click any bar to switch active run)
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {overview.unique_groups.map((g) => (
                  <span
                    key={g}
                    className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-medium text-slate-700"
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: groupColorMap[g] || '#2563eb' }}
                    />
                    {g}
                  </span>
                ))}
              </div>
            </div>

            <EChartBox
              option={proteinProfileOption}
              height={220}
              exportFilename={`${proteinDetail.genes || proteinDetail.protein_group}_profile`}
              onChartClick={(p) => {
                const run = proteinDetail.profile[p.dataIndex]?.run_name;
                if (run) {
                  setSelectedRun(run);
                  setSelectedRank(undefined);
                }
              }}
            />

            {/* Constituent Precursors Strip */}
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Constituent Precursors ({proteinDetail.precursors.length}) — Select to inspect chromatogram &amp; scoring
              </div>
              <div className="flex flex-wrap gap-2">
                {proteinDetail.precursors.map((pr) => {
                  const active = pr.precursor_str === selectedPrecursor;
                  return (
                    <button
                      key={pr.precursor_str}
                      type="button"
                      onClick={() => {
                        setSelectedPrecursor(pr.precursor_str);
                        setSelectedRank(undefined);
                      }}
                      className={`rounded-lg border px-3 py-1.5 text-left transition-all ${
                        active
                          ? 'border-blue-600 bg-blue-50 ring-2 ring-blue-100'
                          : 'border-slate-200 bg-white hover:border-slate-300'
                      }`}
                    >
                      <div className="font-mono text-xs font-semibold text-slate-900">
                        {pr.precursor_str}
                      </div>
                      <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                        {pr.completeness_pct}% obs · RT {pr.pred_rt ?? '—'}s
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* 2. Selected Precursor x Run Explainability Studio */}
        {selectedPrecursor && (
          <>
            {/* Active Run Switcher & Plain-Language Scientific Interpretation */}
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <Waves className="h-4 w-4 text-blue-600" />
                  <span className="font-mono text-sm font-bold text-slate-900">
                    {selectedPrecursor}
                  </span>
                  {explain?.precursor && (
                    <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-mono text-slate-600">
                      m/z {explain.precursor.prec_mz.toFixed(4)} · z={explain.precursor.charge}+ · Pred RT {explain.precursor.pred_rt}s
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <label htmlFor="active-run-select" className="text-xs font-medium text-slate-600">
                    Active Run:
                  </label>
                  <select
                    id="active-run-select"
                    value={selectedRun}
                    onChange={(e) => {
                      const nxt = e.target.value;
                      setSelectedRun(nxt);
                      setSelectedRank(undefined);
                      onSelectionChange?.({ run: nxt });
                    }}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-mono font-medium text-slate-800"
                  >
                    {overview.runs.map((r) => (
                      <option key={r.run_name} value={r.run_name}>
                        {r.run_name} {r.has_csrbin ? '[Raw XIC]' : ''} ({r.group})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {explain?.interpretation_notes && explain.interpretation_notes.length > 0 && (
                <div className="rounded-lg border border-blue-200/80 bg-blue-50/60 px-3.5 py-2.5 space-y-1">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-blue-800">
                    <Info className="h-3.5 w-3.5" />
                    Automated Chromatographic &amp; Scoring Interpretation
                  </div>
                  <ul className="list-disc pl-4 space-y-0.5 text-xs text-slate-700">
                    {explain.interpretation_notes.map((n, i) => (
                      <li key={i}>{n}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {/* 3. TIER-2 HERO: True Scan-by-Scan MS2 & MS1 XIC Chromatograms */}
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Scan-by-Scan MS2 &amp; Orbitrap MS1 Chromatograms
                    </h3>
                    {loadingXic && (
                      <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                        <Loader2 className="h-3 w-3 animate-spin" />
                        Updating...
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Zero-copy <code className="font-mono">.csrbin</code> extraction · Scroll to zoom RT · Hover syncs MS2 and MS1 crosshairs
                    {xic?.available && xic.ms2_traces && (
                      <>
                        {' '}·{' '}
                        <strong>
                          {xic.ms2_traces.filter((t) => t.status === 'clean').length}/{xic.ms2_traces.length} clean
                        </strong>
                        {xic.ms2_traces.some((t) => t.status === 'interfered') && (
                          <span className="text-rose-700">
                            {' '}({xic.ms2_traces.filter((t) => t.status === 'interfered').length} interfered excluded from quant)
                          </span>
                        )}
                      </>
                    )}
                  </p>
                </div>

                {xic?.available && (
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => setHideInterfered((v) => !v)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                        hideInterfered
                          ? 'border-rose-300 bg-rose-50 text-rose-700'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {hideInterfered ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                      {hideInterfered ? 'Interfered Hidden' : 'Hide Chimeric Frags'}
                    </button>
                    <select
                      value={xicHalfWin}
                      onChange={(e) => setXicHalfWin(Number(e.target.value))}
                      className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono"
                    >
                      <option value={15}>±15 s window</option>
                      <option value={25}>±25 s window</option>
                      <option value={40}>±40 s window</option>
                    </select>
                    <select
                      value={ms2TolPpm}
                      onChange={(e) => setMs2TolPpm(Number(e.target.value))}
                      className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-mono"
                    >
                      <option value={10}>±10 ppm</option>
                      <option value={15}>±15 ppm</option>
                      <option value={20}>±20 ppm</option>
                    </select>
                  </div>
                )}
              </div>

              {loadingXic && !xic ? (
                <div className="flex items-center justify-center py-14 text-xs text-slate-500 gap-2">
                  <Loader2 className="h-4 w-4 animate-spin text-[#1E40AF]" />
                  Extracting raw MS1 &amp; MS2 XIC traces from .csrbin...
                </div>
              ) : xic?.available ? (
                <div className={`space-y-3 transition-opacity duration-150 ${loadingXic ? 'opacity-60' : 'opacity-100'}`}>
                  <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-700 bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5">
                    <span>
                      Isolation Window: <b>[{xic.isolation_window?.[0]}, {xic.isolation_window?.[1]}] m/z</b> (Bucket #{xic.bucket_id})
                    </span>
                    <span>
                      Integration: <b>[{xic.integration_window_rt?.[0]}s – {xic.integration_window_rt?.[1]}s]</b> (±{xic.auto_half_scans} scans)
                    </span>
                    <span>
                      Calibrated Bias: MS2 <b>{xic.ms2_ppm_bias! >= 0 ? '+' : ''}{xic.ms2_ppm_bias} ppm</b> · MS1 <b>{xic.ms1_ppm_bias! >= 0 ? '+' : ''}{xic.ms1_ppm_bias} ppm</b>
                    </span>
                  </div>

                  <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                    <div className="xl:col-span-7 rounded-lg border border-slate-200/80 bg-white p-2">
                      <div className="text-xs font-semibold text-slate-800 px-2 pt-1">
                        MS2 Fragment XIC Traces (Solid = Clean r ≥ 0.70 · Dashed Red = Chimeric Interference)
                      </div>
                      <EChartBox
                        option={ms2XicOption}
                        height={300}
                        syncGroup="immediate-xic-rt"
                        exportFilename={`${selectedPrecursor}_${selectedRun}_ms2_xic`}
                      />
                    </div>
                    <div className="xl:col-span-5 rounded-lg border border-slate-200/80 bg-white p-2">
                      <div className="text-xs font-semibold text-slate-800 px-2 pt-1">
                        Orbitrap MS1 Isotope Envelope XIC (M-1, M0, M+1, M+2)
                      </div>
                      <EChartBox
                        option={ms1XicOption}
                        height={300}
                        syncGroup="immediate-xic-rt"
                        exportFilename={`${selectedPrecursor}_${selectedRun}_ms1_xic`}
                      />
                    </div>
                  </div>

                  {/* Apex Fragment Mass Accuracy Strip */}
                  {xic.apex_ppm_errors && xic.apex_ppm_errors.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 pt-1">
                      <span className="text-[11px] font-semibold text-slate-500 mr-1">
                        Apex Fragment Mass Error:
                      </span>
                      {xic.apex_ppm_errors.map((e) => (
                        <span
                          key={e.label}
                          className={`rounded-md border px-2 py-0.5 text-[11px] font-mono ${
                            e.status === 'interfered'
                              ? 'border-rose-200 bg-rose-50 text-rose-700'
                              : Math.abs(e.ppm_error) <= 5
                              ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                              : 'border-amber-200 bg-amber-50 text-amber-700'
                          }`}
                        >
                          {e.label}: {e.ppm_error >= 0 ? '+' : ''}
                          {e.ppm_error.toFixed(1)} ppm
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-5 py-6 flex flex-wrap items-center justify-between gap-4">
                  <div className="space-y-1 max-w-2xl">
                    <div className="text-xs font-semibold text-slate-800">
                      Tier-2 Raw Scan-by-Scan XIC Not Attached for Run &ldquo;{selectedRun}&rdquo;
                    </div>
                    <p className="text-xs text-slate-500">
                      {overview.runs.some((r) => r.has_csrbin)
                        ? 'Switch Active Run above to a ★ [Raw XIC] run, or link a folder containing .csrbin files to view raw scan-by-scan MS1/MS2 traces. All Tier-1 .gpuquant explainability panels below remain fully active!'
                        : 'Link a local directory containing .csrbin files (and a .parquet spectral library) to unlock zero-copy scan-by-scan MS1/MS2 XIC traces. All Tier-1 .gpuquant explainability panels below work with zero .raw reread.'}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {overview.runs.some((r) => r.has_csrbin) && (
                      <button
                        type="button"
                        onClick={() => {
                          const firstCsr = overview.runs.find((r) => r.has_csrbin);
                          if (firstCsr) {
                            setSelectedRun(firstCsr.run_name);
                            onSelectionChange?.({ run: firstCsr.run_name });
                          }
                        }}
                        className="rounded-lg bg-[#1E40AF] px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-800"
                      >
                        Switch to Raw XIC Run
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={onRequestLinkCsrbin}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-blue-400 hover:text-blue-700"
                    >
                      <FolderPlus className="h-3.5 w-3.5" />
                      Link .csrbin Folder
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* 4. TIER-1 ZERO-REREAD EXPLAINABILITY PANELS */}
            {loadingExplain && !explain ? (
              <div className="rounded-xl border border-slate-200 bg-white p-8 flex items-center justify-center text-xs text-slate-500 gap-2">
                <Loader2 className="h-4 w-4 animate-spin" />
                Reading .gpuquant v2.1 Top-3 sketch &amp; 32 features...
              </div>
            ) : explain?.available ? (
              <div className={`space-y-4 transition-opacity duration-150 ${loadingExplain ? 'opacity-60' : 'opacity-100'}`}>
                {/* Top-3 Candidate Apex Competition + 6-Axis Radar */}
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                  <div className="xl:col-span-7 rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
                    <div className="flex items-center justify-between">
                      <div>
                        <span className="inline-flex rounded bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-[10px] font-bold uppercase text-emerald-700 mr-2">
                          Tier-1 Zero-Reread
                        </span>
                        <span className="text-sm font-semibold text-slate-900">
                          Top-3 Candidate Apex Competition
                        </span>
                      </div>
                      <span className="text-[11px] text-slate-500">Click any candidate to inspect its fragments &amp; features</span>
                    </div>

                    <div className="space-y-2">
                      {explain.top3_apexes.map((ap) => (
                        <button
                          key={ap.apex_rank}
                          type="button"
                          onClick={() => setSelectedRank(ap.apex_rank)}
                          className={`w-full text-left rounded-lg border p-3 transition-all ${
                            ap.is_selected
                              ? 'border-blue-600 bg-blue-50/70 ring-2 ring-blue-100'
                              : 'border-slate-200 hover:border-slate-300 bg-white'
                          }`}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span
                                className={`inline-flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-bold ${
                                  ap.is_recommended
                                    ? 'bg-emerald-600 text-white'
                                    : 'bg-slate-200 text-slate-700'
                                }`}
                              >
                                {ap.apex_rank}
                              </span>
                              <span className="text-xs font-semibold text-slate-900">
                                {ap.selection_reason}
                              </span>
                            </div>
                            <span className="font-mono text-xs font-semibold text-slate-800">
                              Score {ap.stage1_score.toFixed(2)} · q = {ap.stage1_qval.toFixed(4)}
                            </span>
                          </div>
                          <div className="mt-2 grid grid-cols-2 xl:grid-cols-4 gap-x-3 gap-y-1.5 text-[11px] font-mono text-slate-600">
                            <div className="whitespace-nowrap">
                              RT: <b className="text-slate-900">{ap.rt_sec}s</b> (Δ{ap.delta_rt_sec >= 0 ? '+' : ''}
                              {ap.delta_rt_sec}s)
                            </div>
                            <div className="whitespace-nowrap">
                              Cosine: <b className="text-slate-900">{ap.cosine_raw.toFixed(3)}</b>
                            </div>
                            <div className="whitespace-nowrap">
                              LOO r: <b className="text-slate-900">{ap.coelution_mean_r.toFixed(3)}</b>
                            </div>
                            <div className="whitespace-nowrap">
                              Clean: <b className="text-slate-900">{ap.n_clean_frags}/{ap.n_matched_frags}</b>
                            </div>
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="xl:col-span-5 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <h3 className="text-sm font-semibold text-slate-900">6-Axis Physical Evidence Radar</h3>
                    <p className="text-xs text-slate-500">Normalized quality profile of Apex #{explain.selected_rank}</p>
                    <EChartBox
                      option={radarOption}
                      height={265}
                      exportFilename={`${selectedPrecursor}_${selectedRun}_radar`}
                    />
                  </div>
                </div>

                {/* 12-Fragment Library-vs-Observed Mirror Plot + LOO Co-Elution Audit Table */}
                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">
                        12-Fragment Library-vs-Observed Mirror &amp; LOO Co-Elution Audit
                      </h3>
                      <p className="text-xs text-slate-500">
                        Teal = clean co-eluting transitions (r_LOO ≥ 0.70, used in SEB-Huber-BTF / MaxLFQ) · Crimson = chimeric interference automatically pruned
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
                    <div className="xl:col-span-7">
                      <EChartBox
                        option={mirrorOption}
                        height={280}
                        exportFilename={`${selectedPrecursor}_${selectedRun}_fragment_mirror`}
                      />
                    </div>
                    <div className="xl:col-span-5 overflow-x-auto max-h-[280px] overflow-y-auto border border-slate-200 rounded-lg">
                      <table className="w-full text-left text-[11px] tabular-nums">
                        <thead className="bg-slate-50 text-slate-500 font-semibold sticky top-0 border-b border-slate-200">
                          <tr>
                            <th className="px-2.5 py-2">Ion</th>
                            <th className="px-2 py-2 text-right">m/z</th>
                            <th className="px-2 py-2 text-right">Obs Area</th>
                            <th className="px-2 py-2 text-right">LOO r</th>
                            <th className="px-2 py-2 text-right">Quant</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {explain.fragments.map((f) => (
                            <tr key={f.index} className={f.status === 'interfered' ? 'bg-rose-50/50' : ''}>
                              <td className="px-2.5 py-1.5 font-semibold text-slate-800">{f.label}</td>
                              <td className="px-2 py-1.5 text-right text-slate-600">
                                {f.mz ? f.mz.toFixed(3) : '—'}
                              </td>
                              <td className="px-2 py-1.5 text-right text-slate-800">
                                {Math.round(f.obs_area).toLocaleString()}
                              </td>
                              <td
                                className={`px-2 py-1.5 text-right font-semibold ${
                                  f.loo_corr >= 0.7 ? 'text-emerald-700' : 'text-rose-600'
                                }`}
                              >
                                {f.loo_corr.toFixed(3)}
                              </td>
                              <td className="px-2 py-1.5 text-right">
                                {f.used_in_quant ? (
                                  <span className="rounded bg-emerald-100 text-emerald-800 px-1.5 py-0.5 text-[10px] font-sans font-semibold">
                                    CLEAN
                                  </span>
                                ) : f.status === 'interfered' ? (
                                  <span className="rounded bg-rose-100 text-rose-800 px-1.5 py-0.5 text-[10px] font-sans font-semibold">
                                    PRUNED
                                  </span>
                                ) : (
                                  <span className="text-slate-400 font-sans">MISS</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>

                {/* Cross-Run MBR & RT Alignment Provenance */}
                {provenance && (
                  <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          Cross-Run MBR Provenance &amp; RT Alignment Residuals
                        </h3>
                        <p className="text-xs text-slate-500">
                          Green = Stage 1 1% ID · Blue = Stage 2 MBR Rescued · Amber = Below Threshold (click any bar to switch run)
                        </p>
                      </div>
                    </div>
                    <EChartBox
                      option={provenanceOption}
                      height={250}
                      exportFilename={`${selectedPrecursor}_mbr_provenance`}
                      onChartClick={(p) => {
                        const r = provenance.runs[p.dataIndex]?.run_name;
                        if (r) {
                          setSelectedRun(r);
                          setSelectedRank(undefined);
                        }
                      }}
                    />
                  </div>
                )}

                {/* Full 32-Feature 4-Pillar Physical Contract Decomposition */}
                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Layers className="h-4 w-4 text-blue-600" />
                    <h3 className="text-sm font-semibold text-slate-900">
                      Frozen 32-Feature Physical Evidence Decomposition (<code className="font-mono text-xs">FeatureIdx 0..31</code>)
                    </h3>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                    {explain.feature_pillars.map((pillar) => (
                      <div
                        key={pillar.id}
                        className="rounded-lg border border-slate-200 bg-slate-50/50 p-3 space-y-2"
                      >
                        <div className="text-xs font-bold text-slate-800 border-b border-slate-200 pb-1.5">
                          {pillar.title}
                        </div>
                        <div className="space-y-1.5">
                          {pillar.features.map((f) => (
                            <div
                              key={f.key}
                              title={f.description}
                              className="flex items-center justify-between gap-2 text-xs"
                            >
                              <span className="text-slate-600 truncate">{f.label}</span>
                              <span
                                className={`font-mono font-semibold shrink-0 px-1.5 py-0.5 rounded text-[11px] ${
                                  f.status === 'good'
                                    ? 'bg-emerald-50 text-emerald-700'
                                    : f.status === 'warn'
                                    ? 'bg-amber-50 text-amber-700'
                                    : f.status === 'alert'
                                    ? 'bg-rose-50 text-rose-700'
                                    : 'text-slate-800'
                                }`}
                              >
                                {Number.isInteger(f.value) ? f.value : f.value.toFixed(3)}
                                {f.unit ? ` ${f.unit}` : ''}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-amber-200 bg-amber-50 p-5 flex items-start gap-3 text-xs text-amber-800">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <div>
                  <div className="font-semibold">No Tier-1 .gpuquant candidate recorded for this run</div>
                  <div className="mt-0.5">{explain?.reason || 'Select another run or precursor.'}</div>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};
