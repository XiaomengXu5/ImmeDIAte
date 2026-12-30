import React, { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Loader2, Sparkles } from 'lucide-react';
import { api } from '../api/client';
import type { CohortAnalytics, CohortOverview, VolcanoResponse } from '../types';
import { formatCompactNumber, shortenLabel } from '../utils/chartFormat';
import { EChartBox } from './EChartBox';

interface AnalyticsTabProps {
  overview: CohortOverview;
  onInspectProtein: (proteinGroup: string) => void;
}

const GROUP_PALETTE = [
  '#2563eb',
  '#0d9488',
  '#d97706',
  '#7c3aed',
  '#e11d48',
  '#0284c7',
  '#16a34a',
  '#9333ea',
];

export const AnalyticsTab: React.FC<AnalyticsTabProps> = ({ overview, onInspectProtein }) => {
  const [analytics, setAnalytics] = useState<CohortAnalytics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const uniqueGroups = overview.unique_groups;
  const [groupA, setGroupA] = useState<string>(uniqueGroups[0] || '');
  const [groupB, setGroupB] = useState<string>(uniqueGroups[uniqueGroups.length - 1] || '');
  const [fcThresh, setFcThresh] = useState<number>(0.585);
  const [fdrThresh, setFdrThresh] = useState<number>(0.05);
  const [volcano, setVolcano] = useState<VolcanoResponse | null>(null);
  const [loadingVolcano, setLoadingVolcano] = useState(false);

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .getAnalytics(overview.cohort_id)
      .then((res) => setAnalytics(res))
      .catch((e) => setError(e?.message || 'Failed to compute matrix analytics'))
      .finally(() => setLoading(false));
  }, [overview.cohort_id, overview.groups]);

  useEffect(() => {
    if (uniqueGroups.length >= 2) {
      if (!uniqueGroups.includes(groupA)) setGroupA(uniqueGroups[0]);
      if (!uniqueGroups.includes(groupB) || groupB === groupA) {
        setGroupB(uniqueGroups[uniqueGroups.length - 1]);
      }
    }
  }, [uniqueGroups]);

  useEffect(() => {
    if (!groupA || !groupB || groupA === groupB) {
      setVolcano(null);
      return;
    }
    setLoadingVolcano(true);
    api
      .getVolcano(overview.cohort_id, groupA, groupB, fcThresh, fdrThresh)
      .then((res) => setVolcano(res))
      .catch(() => setVolcano(null))
      .finally(() => setLoadingVolcano(false));
  }, [overview.cohort_id, groupA, groupB, fcThresh, fdrThresh]);

  const groupColors = useMemo(() => {
    const map: Record<string, string> = {};
    uniqueGroups.forEach((g, idx) => {
      map[g] = GROUP_PALETTE[idx % GROUP_PALETTE.length];
    });
    return map;
  }, [uniqueGroups]);

  const pcaOption = useMemo(() => {
    if (!analytics) return {};
    const exp = analytics.pca.explained_variance_pct;
    const byGroup: Record<string, any[]> = {};
    analytics.pca.points.forEach((pt) => {
      byGroup[pt.group] = byGroup[pt.group] || [];
      byGroup[pt.group].push({ value: [pt.pc1, pt.pc2], name: pt.run_name, group: pt.group });
    });
    return {
      tooltip: {
        trigger: 'item',
        formatter: (p: any) =>
          `<div style="font-size:12px"><b>${p.data.name}</b><br/>Group: ${p.data.group}<br/>PC1: ${p.data.value[0].toFixed(2)}, PC2: ${p.data.value[1].toFixed(2)}</div>`,
      },
      legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
      grid: { top: 44, left: 58, right: 24, bottom: 44, containLabel: true },
      xAxis: {
        type: 'value',
        name: `PC1 (${exp[0] ?? 0}%)`,
        nameLocation: 'middle',
        nameGap: 28,
        nameTextStyle: { fontSize: 11, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      yAxis: {
        type: 'value',
        name: `PC2 (${exp[1] ?? 0}%)`,
        nameLocation: 'middle',
        nameGap: 44,
        nameTextStyle: { fontSize: 11, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: Object.entries(byGroup).map(([g, pts]) => ({
        name: g,
        type: 'scatter',
        symbolSize: 12,
        itemStyle: { color: groupColors[g] || '#2563eb', opacity: 0.9, borderColor: '#fff', borderWidth: 1.5 },
        label: {
          show: analytics.pca.points.length <= 24,
          formatter: (p: any) => p.data.name.split('_').slice(-1)[0],
          position: 'top',
          distance: 5,
          fontSize: 10,
          color: '#334155',
        },
        labelLayout: { hideOverlap: true },
        data: pts,
      })),
    };
  }, [analytics, groupColors]);

  const cvOption = useMemo(() => {
    if (!analytics) return {};
    const edges = analytics.cv.bin_edges;
    const labels = edges.slice(0, -1).map((e, i) => `${e}-${edges[i + 1]}%`);
    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
      grid: { top: 44, left: 54, right: 18, bottom: 44, containLabel: true },
      xAxis: {
        type: 'category',
        data: labels,
        axisLabel: { interval: 4, fontSize: 10, color: '#475569' },
        name: 'Within-Group Protein CV (%)',
        nameLocation: 'middle',
        nameGap: 28,
        nameTextStyle: { fontSize: 11, color: '#475569' },
      },
      yAxis: {
        type: 'value',
        name: 'Proteins',
        nameLocation: 'middle',
        nameGap: 40,
        nameTextStyle: { fontSize: 11, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569', formatter: formatCompactNumber },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: Object.entries(analytics.cv.hist_by_group).map(([g, counts]) => ({
        name: g,
        type: 'line',
        smooth: 0.25,
        areaStyle: { opacity: 0.14 },
        lineStyle: { width: 2, color: groupColors[g] || '#2563eb' },
        itemStyle: { color: groupColors[g] || '#2563eb' },
        symbol: 'none',
        data: counts,
      })),
    };
  }, [analytics, groupColors]);

  const corrOption = useMemo(() => {
    if (!analytics || analytics.correlation_matrix.length === 0) return {};
    const names = analytics.run_names;
    const data: [number, number, number][] = [];
    let minVal = 1.0;
    analytics.correlation_matrix.forEach((row, i) => {
      row.forEach((v, j) => {
        data.push([j, i, v]);
        if (v > 0 && v < minVal) minVal = v;
      });
    });
    const lo = Math.max(0.5, Math.floor(minVal * 20) / 20);
    return {
      tooltip: {
        formatter: (p: any) => {
          const [x, y, val] = p.data;
          return `<div style="font-size:12px"><b>${names[y]}</b> vs <b>${names[x]}</b><br/>Log2 Pearson R = <b>${val.toFixed(4)}</b></div>`;
        },
      },
      grid: { top: 18, left: 16, right: 74, bottom: 16, containLabel: true },
      xAxis: {
        type: 'category',
        data: names,
        axisLabel: {
          rotate: 40,
          interval: names.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 16),
          fontSize: 9,
          color: '#475569',
          margin: 8,
        },
      },
      yAxis: {
        type: 'category',
        data: names,
        axisLabel: {
          interval: names.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 16),
          fontSize: 9,
          color: '#475569',
        },
      },
      visualMap: {
        min: lo,
        max: 1.0,
        calculable: true,
        orient: 'vertical',
        right: 4,
        top: 'center',
        itemHeight: 160,
        itemWidth: 12,
        inRange: { color: ['#eff6ff', '#93c5fd', '#2563eb', '#1e3a8a'] },
        textStyle: { fontSize: 10, color: '#475569' },
      },
      series: [
        {
          type: 'heatmap',
          data,
          label: {
            show: names.length <= 12,
            formatter: (p: any) => p.data[2].toFixed(2),
            fontSize: 8.5,
          },
          emphasis: { itemStyle: { borderColor: '#0f172a', borderWidth: 1 } },
        },
      ],
    };
  }, [analytics]);

  const boxplotOption = useMemo(() => {
    if (!analytics) return {};
    const qs = analytics.intensity_quantiles;
    return {
      tooltip: {
        trigger: 'axis',
        formatter: (params: any[]) => {
          const idx = params[0]?.dataIndex ?? 0;
          const q = qs[idx];
          if (!q) return '';
          return `<div style="font-size:12px"><b>${q.run_name}</b> (${q.group})<br/>Median Log2: <b>${q.median.toFixed(2)}</b><br/>IQR: [${q.q25.toFixed(2)}, ${q.q75.toFixed(2)}]<br/>Detected: <b>${q.n_detected}</b> (${q.missing_pct}% missing)</div>`;
        },
      },
      grid: { top: 24, left: 56, right: 20, bottom: 20, containLabel: true },
      xAxis: {
        type: 'category',
        data: qs.map((q) => q.run_name),
        axisLabel: {
          rotate: 35,
          interval: qs.length <= 16 ? 0 : 'auto',
          formatter: (v: string) => shortenLabel(v, 18),
          fontSize: 10,
          color: '#475569',
          margin: 10,
        },
      },
      yAxis: {
        type: 'value',
        name: 'Log2 Protein Intensity',
        nameLocation: 'middle',
        nameGap: 42,
        nameTextStyle: { fontSize: 11, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        scale: true,
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: [
        {
          name: 'Intensity Quantiles',
          type: 'boxplot',
          itemStyle: { borderColor: '#1d4ed8', color: '#dbeafe' },
          data: qs.map((q) => [q.q05, q.q25, q.median, q.q75, q.q95]),
        },
      ],
    };
  }, [analytics]);

  const volcanoOption = useMemo(() => {
    if (!volcano) return {};
    const up = volcano.points.filter((p) => p.regulation === 'up');
    const down = volcano.points.filter((p) => p.regulation === 'down');
    const ns = volcano.points.filter((p) => p.regulation === 'ns');

    // Only show persistent labels for top 10 up + top 10 down hits, with ECharts collision avoidance
    const topUpIds = new Set(
      [...up]
        .sort((a, b) => Math.abs(b.log2fc) * b.neg_log10_p - Math.abs(a.log2fc) * a.neg_log10_p)
        .slice(0, 10)
        .map((p) => p.protein_group)
    );
    const topDownIds = new Set(
      [...down]
        .sort((a, b) => Math.abs(b.log2fc) * b.neg_log10_p - Math.abs(a.log2fc) * a.neg_log10_p)
        .slice(0, 10)
        .map((p) => p.protein_group)
    );

    const toItem = (p: any, labelSet?: Set<string>) => ({
      value: [p.log2fc, p.neg_log10_p],
      protein_group: p.protein_group,
      genes: p.genes || p.protein_group,
      qval: p.qval,
      label: labelSet
        ? { show: labelSet.has(p.protein_group), formatter: p.genes || p.protein_group }
        : undefined,
    });

    return {
      tooltip: {
        trigger: 'item',
        formatter: (params: any) => {
          const d = params.data;
          if (!d) return '';
          return `
            <div style="font-size:12px">
              <div style="font-weight:700">${d.genes} <span style="color:#64748b;font-weight:400">(${d.protein_group})</span></div>
              <div>Log2 FC (${volcano.group_b} / ${volcano.group_a}): <b>${d.value[0] >= 0 ? '+' : ''}${d.value[0].toFixed(3)}</b></div>
              <div>-Log10(p): <b>${d.value[1].toFixed(2)}</b> | BH q-value: <b>${d.qval.toFixed(4)}</b></div>
              <div style="color:#1e40af;margin-top:3px">Click dot to inspect chromatograms</div>
            </div>
          `;
        },
      },
      legend: { top: 4, left: 6, right: 64, type: 'scroll', textStyle: { fontSize: 11, color: '#334155' } },
      grid: { top: 48, left: 58, right: 28, bottom: 46, containLabel: true },
      xAxis: {
        type: 'value',
        name: `Log2 Fold Change (${volcano.group_b} vs ${volcano.group_a})`,
        nameLocation: 'middle',
        nameGap: 28,
        nameTextStyle: { fontSize: 11, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      yAxis: {
        type: 'value',
        name: '-Log10(p-value)',
        nameLocation: 'middle',
        nameGap: 42,
        nameTextStyle: { fontSize: 11, color: '#475569' },
        axisLabel: { fontSize: 10, color: '#475569' },
        splitLine: { lineStyle: { color: '#f1f5f9' } },
      },
      series: [
        {
          name: `Unchanged (${ns.length})`,
          type: 'scatter',
          symbolSize: 7,
          itemStyle: { color: '#cbd5e1', opacity: 0.7 },
          data: ns.map((p) => toItem(p)),
        },
        {
          name: `Up-regulated (${up.length})`,
          type: 'scatter',
          symbolSize: 10,
          itemStyle: { color: '#e11d48', opacity: 0.9, borderColor: '#fff', borderWidth: 1 },
          label: {
            position: 'top',
            distance: 5,
            fontSize: 10,
            fontWeight: 600,
            color: '#9f1239',
            backgroundColor: 'rgba(255,255,255,0.85)',
            padding: [1, 3],
            borderRadius: 2,
          },
          labelLayout: { hideOverlap: true },
          markLine: {
            silent: true,
            symbol: 'none',
            label: { show: false },
            lineStyle: { type: 'dashed', color: '#94a3b8' },
            data: [{ xAxis: fcThresh }, { xAxis: -fcThresh }],
          },
          data: up.map((p) => toItem(p, topUpIds)),
        },
        {
          name: `Down-regulated (${down.length})`,
          type: 'scatter',
          symbolSize: 10,
          itemStyle: { color: '#2563eb', opacity: 0.9, borderColor: '#fff', borderWidth: 1 },
          label: {
            position: 'top',
            distance: 5,
            fontSize: 10,
            fontWeight: 600,
            color: '#1e40af',
            backgroundColor: 'rgba(255,255,255,0.85)',
            padding: [1, 3],
            borderRadius: 2,
          },
          labelLayout: { hideOverlap: true },
          data: down.map((p) => toItem(p, topDownIds)),
        },
      ],
    };
  }, [volcano, fcThresh]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24 text-slate-500 gap-2 text-sm">
        <Loader2 className="h-5 w-5 animate-spin text-blue-600" />
        Computing PCA, correlation heatmap, and replicate CV%...
      </div>
    );
  }

  if (error || !analytics) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-700">
        {error || 'No quantitative matrix available for analytics.'}
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Interactive Two-Group Volcano Plot (Hero workflow -> click dot to jump to XIC Studio!) */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Two-Group Differential Volcano Plot
              </h3>
              <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 border border-indigo-200 px-2 py-0.5 text-[10px] font-semibold text-indigo-700">
                <Sparkles className="h-2.5 w-2.5" />
                Click any protein to inspect raw XICs
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              Vectorized Welch&apos;s t-test with Benjamini-Hochberg FDR across quantified protein groups
            </p>
          </div>

          {uniqueGroups.length >= 2 && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={groupA}
                onChange={(e) => setGroupA(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
              >
                {uniqueGroups.map((g) => (
                  <option key={g} value={g}>
                    Control: {g}
                  </option>
                ))}
              </select>
              <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
              <select
                value={groupB}
                onChange={(e) => setGroupB(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
              >
                {uniqueGroups.map((g) => (
                  <option key={g} value={g}>
                    Treatment: {g}
                  </option>
                ))}
              </select>
              <label className="inline-flex items-center gap-1 text-slate-600 ml-1">
                |log2FC| ≥
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  max="5"
                  value={fcThresh}
                  onChange={(e) => setFcThresh(Number(e.target.value) || 0)}
                  className="w-16 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
              </label>
              <label className="inline-flex items-center gap-1 text-slate-600">
                FDR ≤
                <input
                  type="number"
                  step="0.01"
                  min="0.001"
                  max="0.5"
                  value={fdrThresh}
                  onChange={(e) => setFdrThresh(Number(e.target.value) || 0.05)}
                  className="w-16 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
              </label>
            </div>
          )}
        </div>

        {uniqueGroups.length < 2 ? (
          <div className="py-10 text-center text-xs text-slate-500">
            Assign at least 2 condition groups in the Overview tab to compute differential volcano plots.
          </div>
        ) : loadingVolcano ? (
          <div className="flex items-center justify-center py-16 text-xs text-slate-400 gap-2">
            <Loader2 className="h-4 w-4 animate-spin" />
            Running Welch&apos;s t-test...
          </div>
        ) : volcano?.warning ? (
          <div className="py-10 text-center text-xs text-amber-600">{volcano.warning}</div>
        ) : volcano ? (
          <EChartBox
            option={volcanoOption}
            height={340}
            exportFilename={`${overview.label}_volcano_${groupB}_vs_${groupA}`}
            onChartClick={(p) => {
              if (p?.data?.protein_group) {
                onInspectProtein(p.data.protein_group);
              }
            }}
          />
        ) : null}
      </div>

      {/* PCA + Replicate CV% */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">Sample PCA (Log2 Protein Matrix)</h3>
          <p className="text-xs text-slate-500 mb-2">
            SVD over {analytics.pca.n_features_used?.toLocaleString() ?? 0} well-observed protein groups
          </p>
          <EChartBox option={pcaOption} height={310} exportFilename={`${overview.label}_pca`} />
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Within-Group Replicate Precision (CV%)</h3>
              <p className="text-xs text-slate-500">
                Overall median CV:{' '}
                <strong className="font-mono text-slate-800">
                  {analytics.cv.overall_median_cv_pct.toFixed(2)}%
                </strong>
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {analytics.cv.groups.map((g) => (
                <span
                  key={g.group}
                  className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-mono text-slate-700"
                >
                  {g.group}: <b>{g.median_cv_pct}%</b> ({g.pct_under_20}% &lt;20%)
                </span>
              ))}
            </div>
          </div>
          <EChartBox option={cvOption} height={310} exportFilename={`${overview.label}_cv_distribution`} />
        </div>
      </div>

      {/* Correlation Heatmap + Intensity Boxplot */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">Run-to-Run Log2 Pearson Correlation Heatmap</h3>
          <p className="text-xs text-slate-500 mb-2">
            Pairwise quantitative consistency across all cohort runs
          </p>
          <EChartBox option={corrOption} height={410} exportFilename={`${overview.label}_correlation_heatmap`} />
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">Log2 Intensity Quantile Distribution</h3>
          <p className="text-xs text-slate-500 mb-2">
            Per-run 5th / 25th / Median / 75th / 95th percentile protein intensities
          </p>
          <EChartBox option={boxplotOption} height={410} exportFilename={`${overview.label}_intensity_boxplot`} />
        </div>
      </div>
    </div>
  );
};
