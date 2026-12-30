import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts';
import { Download } from 'lucide-react';

interface EChartBoxProps {
  option: echarts.EChartsCoreOption;
  height?: number | string;
  className?: string;
  exportFilename?: string;
  syncGroup?: string;
  onChartClick?: (params: any) => void;
}

export const EChartBox: React.FC<EChartBoxProps> = ({
  option,
  height = 320,
  className = '',
  exportFilename,
  syncGroup,
  onChartClick,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: 'svg' });
    instanceRef.current = chart;
    if (syncGroup) {
      chart.group = syncGroup;
      echarts.connect(syncGroup);
    }

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.dispose();
      instanceRef.current = null;
    };
  }, [syncGroup]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    chart.setOption(
      { animation: !reducedMotion, ...option },
      { notMerge: true, lazyUpdate: true }
    );
  }, [option]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    chart.off('click');
    if (onChartClick) {
      chart.on('click', onChartClick);
    }
  }, [onChartClick]);

  const handleExportSvg = () => {
    const chart = instanceRef.current;
    if (!chart) return;
    const url = chart.getDataURL({
      type: 'svg',
      backgroundColor: '#ffffff',
    });
    const a = document.createElement('a');
    a.href = url;
    a.download = `${exportFilename || 'immediate_plot'}.svg`;
    a.click();
  };

  return (
    <div className={`relative group ${className}`}>
      <div
        ref={containerRef}
        style={{ height: typeof height === 'number' ? `${height}px` : height, width: '100%' }}
      />
      {exportFilename && (
        <button
          type="button"
          onClick={handleExportSvg}
          aria-label="Export SVG figure"
          title="Export publication-ready SVG"
          className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-opacity duration-150 absolute top-1.5 right-1.5 z-10 inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white/95 px-2 py-1 text-[11px] font-medium text-slate-700 shadow-sm hover:border-blue-400 hover:text-blue-800"
        >
          <Download className="h-3 w-3" />
          SVG
        </button>
      )}
    </div>
  );
};
