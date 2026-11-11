import React, { useState } from "react";

interface HistogramProps {
  data: Array<{ bin_start: number; bin_end: number; count: number }>;
  columnName: string;
}

export const HistogramChart: React.FC<HistogramProps> = ({ data, columnName }) => {
  const [hovered, setHovered] = useState<{ bin_start: number; bin_end: number; count: number } | null>(null);

  if (!data || data.length === 0) {
    return <div className="text-xs text-slate-400 py-4">Aucune donnée de distribution disponible.</div>;
  }

  const maxCount = Math.max(...data.map((d) => d.count), 1);
  const height = 140;
  const width = 340;
  const barWidth = width / data.length;

  return (
    <div className="relative rounded-lg border border-slate-800/60 bg-slate-800/40 p-3">
      <div className="flex items-center justify-between text-xs font-medium text-slate-400 mb-2">
        <span>Histogramme de Distribution — {columnName}</span>
        {hovered && (
          <span className="font-mono text-blue-600 font-bold bg-blue-950/30 px-2 py-0.5 rounded border border-blue-500/20">
            [{hovered.bin_start} - {hovered.bin_end}]: {hovered.count} éch.
          </span>
        )}
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-36 overflow-visible">
        {data.map((d, i) => {
          const barHeight = (d.count / maxCount) * (height - 25);
          const y = height - barHeight - 15;
          const x = i * barWidth;
          const isHov = hovered === d;

          return (
            <g
              key={i}
              onMouseEnter={() => setHovered(d)}
              onMouseLeave={() => setHovered(null)}
              className="cursor-pointer transition"
            >
              <rect
                x={x + 1}
                y={y}
                width={Math.max(1, barWidth - 2)}
                height={barHeight}
                className={`transition-all duration-150 ${
                  isHov ? "fill-blue-600" : "fill-blue-400/80 hover:fill-blue-500"
                }`}
                rx="2"
              />
            </g>
          );
        })}
        {/* Baseline */}
        <line x1="0" y1={height - 15} x2={width} y2={height - 15} stroke="#334155" strokeWidth="1" />
      </svg>
      <div className="flex justify-between text-[10px] text-slate-400 mt-1 font-mono">
        <span>{data[0]?.bin_start}</span>
        <span>{data[Math.floor(data.length / 2)]?.bin_start}</span>
        <span>{data[data.length - 1]?.bin_end}</span>
      </div>
    </div>
  );
};

interface BoxplotProps {
  stats: {
    min: number;
    q25: number;
    median: number;
    q75: number;
    max: number;
    lower_fence: number;
    upper_fence: number;
  };
  columnName: string;
}

export const BoxplotChart: React.FC<BoxplotProps> = ({ stats, columnName }) => {
  if (!stats) return null;

  const width = 340;
  const height = 90;
  const padding = 25;

  const minVal = Math.min(stats.min, stats.lower_fence);
  const maxVal = Math.max(stats.max, stats.upper_fence);
  const range = maxVal - minVal || 1;

  const getX = (val: number) => padding + ((val - minVal) / range) * (width - 2 * padding);

  const xLower = getX(stats.lower_fence);
  const xQ25 = getX(stats.q25);
  const xMedian = getX(stats.median);
  const xQ75 = getX(stats.q75);
  const xUpper = getX(stats.upper_fence);

  const centerY = 45;
  const boxHeight = 32;

  return (
    <div className="rounded-lg border border-slate-800/60 bg-slate-800/40 p-3">
      <div className="flex justify-between text-xs font-medium text-slate-400 mb-1">
        <span>Boxplot (Boîte à Moustaches & IQR) — {columnName}</span>
        <span className="font-mono text-emerald-400 text-[11px]">
          Médiane: {stats.median} | IQR: {(stats.q75 - stats.q25).toFixed(2)}
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-20">
        {/* Whisker line */}
        <line
          x1={xLower}
          y1={centerY}
          x2={xUpper}
          y2={centerY}
          stroke="#64748b"
          strokeWidth="1.5"
          strokeDasharray="2 2"
        />
        {/* Lower & Upper Fences */}
        <line x1={xLower} y1={centerY - 10} x2={xLower} y2={centerY + 10} stroke="#64748b" strokeWidth="2" />
        <line x1={xUpper} y1={centerY - 10} x2={xUpper} y2={centerY + 10} stroke="#64748b" strokeWidth="2" />

        {/* Box (IQR) */}
        <rect
          x={xQ25}
          y={centerY - boxHeight / 2}
          width={Math.max(2, xQ75 - xQ25)}
          height={boxHeight}
          className="fill-blue-900/40 stroke-blue-400"
          strokeWidth="1.5"
          rx="3"
        />

        {/* Median line */}
        <line
          x1={xMedian}
          y1={centerY - boxHeight / 2}
          x2={xMedian}
          y2={centerY + boxHeight / 2}
          stroke="#1d4ed8"
          strokeWidth="2.5"
        />

        {/* Outliers dots */}
        {stats.min < stats.lower_fence && (
          <circle cx={getX(stats.min)} cy={centerY} r="3" className="fill-rose-500" />
        )}
        {stats.max > stats.upper_fence && (
          <circle cx={getX(stats.max)} cy={centerY} r="3" className="fill-rose-500" />
        )}
      </svg>
      <div className="flex justify-between text-[10px] text-slate-400 font-mono">
        <span>Min: {stats.min}</span>
        <span>Q1: {stats.q25}</span>
        <span>Q3: {stats.q75}</span>
        <span>Max: {stats.max}</span>
      </div>
    </div>
  );
};

interface CategoricalBarsProps {
  data: Array<{ value: string; count: number; pct: number }>;
  columnName: string;
}

export const CategoricalBarsChart: React.FC<CategoricalBarsProps> = ({ data, columnName }) => {
  if (!data || data.length === 0) return null;
  const maxPct = Math.max(...data.map((d) => d.pct), 1);

  return (
    <div className="rounded-lg border border-slate-800/60 bg-slate-800/40 p-3 space-y-2">
      <div className="flex justify-between text-xs font-medium text-slate-400 mb-2">
        <span>Top Modalités — {columnName}</span>
        <span className="text-[11px] text-slate-400">{data.length} affichées</span>
      </div>
      <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
        {data.map((item, idx) => (
          <div key={idx} className="space-y-0.5">
            <div className="flex justify-between text-xs text-slate-300">
              <span className="font-medium truncate max-w-[180px]">{item.value || "<vide>"}</span>
              <span className="font-mono text-slate-500 text-[11px]">
                {item.count} ({item.pct}%)
              </span>
            </div>
            <div className="h-2 w-full rounded-full bg-slate-200 overflow-hidden">
              <div
                className="h-full rounded-full bg-indigo-950/300 transition-all duration-300"
                style={{ width: `${(item.pct / maxPct) * 100}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

interface CorrelationMatrixProps {
  correlations: {
    columns: string[];
    pearson: { index: string[]; columns: string[]; data: number[][] };
  };
}

export const CorrelationHeatmap: React.FC<CorrelationMatrixProps> = ({ correlations }) => {
  const { columns, pearson } = correlations;
  if (!columns || columns.length < 2 || !pearson.data) {
    return <div className="text-xs text-slate-400 p-4">Pas assez de colonnes numériques pour la matrice de corrélation.</div>;
  }

  const getColor = (val: number) => {
    if (val > 0) {
      // Blue scale for positive correlation
      const opacity = Math.min(1, Math.abs(val));
      return `rgba(37, 99, 235, ${0.15 + opacity * 0.75})`;
    } else {
      // Red scale for negative correlation
      const opacity = Math.min(1, Math.abs(val));
      return `rgba(225, 29, 72, ${0.15 + opacity * 0.75})`;
    }
  };

  return (
    <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/60 p-4">
      <h4 className="text-sm font-semibold text-slate-200 mb-3">
        Matrice de Corrélation de Pearson
      </h4>
      <table className="text-[11px] border-collapse font-mono">
        <thead>
          <tr>
            <th className="p-2 border border-slate-800 bg-slate-800/50 text-left font-sans font-semibold text-slate-400">
              Feature
            </th>
            {columns.map((c) => (
              <th key={c} className="p-2 border border-slate-800 bg-slate-800/50 text-center font-sans font-medium text-slate-300 truncate max-w-[80px]" title={c}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {pearson.data.map((row, rIdx) => (
            <tr key={columns[rIdx]}>
              <td className="p-2 border border-slate-800 font-sans font-medium text-slate-200 bg-slate-800/50 truncate max-w-[120px]" title={columns[rIdx]}>
                {columns[rIdx]}
              </td>
              {row.map((val, cIdx) => (
                <td
                  key={cIdx}
                  className="p-2 border border-slate-800 text-center font-semibold text-white transition hover:scale-105"
                  style={{ backgroundColor: getColor(val) }}
                  title={`${columns[rIdx]} vs ${columns[cIdx]}: ${val}`}
                >
                  {val.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
