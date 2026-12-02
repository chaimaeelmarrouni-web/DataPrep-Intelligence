import React, { useState, useEffect } from "react";
import {
  TrendingUp,
  Sliders,
  BarChart2,
  Clock,
  Sparkles,
  Info,
  RefreshCw,
  AlertCircle,
} from "lucide-react";
import { ImputationExperimentReport, ScalerExperimentReport } from "../types";
import * as api from "../api";

interface WhatIfExperimentLabProps {
  sessionId: string;
  columns: string[];
  dtypes?: Record<string, string>;
}

export const WhatIfExperimentLab: React.FC<WhatIfExperimentLabProps> = ({
  sessionId,
  columns,
  dtypes = {},
}) => {
  const [activeTab, setActiveTab] = useState<"imputation" | "scalers">("imputation");

  const numericColumns = React.useMemo(() => {
    return columns.filter((col) => {
      const dt = (dtypes[col] || "").toLowerCase();
      return dt.includes("int") || dt.includes("float") || dt.includes("number");
    });
  }, [columns, dtypes]);

  const availableColumns = numericColumns.length > 0 ? numericColumns : columns;
  const [selectedColumn, setSelectedColumn] = useState<string>(availableColumns[0] || "");

  useEffect(() => {
    if (availableColumns.length > 0 && (!selectedColumn || !availableColumns.includes(selectedColumn))) {
      setSelectedColumn(availableColumns[0]);
    }
  }, [availableColumns, selectedColumn]);

  const [imputationReport, setImputationReport] = useState<ImputationExperimentReport | null>(null);
  const [scalerReport, setScalerReport] = useState<ScalerExperimentReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runExperiment = async () => {
    if (!sessionId || !selectedColumn) return;
    setLoading(true);
    setError(null);
    try {
      if (activeTab === "imputation") {
        const rep = await api.getImputationExperiment(sessionId, selectedColumn);
        setImputationReport(rep);
      } else {
        const rep = await api.getScalerExperiment(sessionId, selectedColumn);
        setScalerReport(rep);
      }
    } catch (err: any) {
      setError(err.message || "Échec de l'expérimentation.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedColumn) {
      runExperiment();
    }
  }, [sessionId, selectedColumn, activeTab]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 text-white shadow-md shadow-cyan-500/20">
              <TrendingUp className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              What-If Experiment Lab
            </h2>
            <span className="rounded-full border border-blue-500/30 bg-blue-950/50 px-2.5 py-0.5 text-xs font-semibold text-blue-300">
              Comparatif Empirique Sans Altération
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Comparez côte-à-côte les stratégies concurrentes (Moyenne vs Médiane vs KNN, Scalers)
            avec calcul en temps réel des variances, asymétries et latences.
          </p>
        </div>

        {/* Experiment Type Tabs */}
        <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/60 p-1 text-xs">
          <button
            onClick={() => setActiveTab("imputation")}
            className={`rounded-lg px-4 py-1.5 font-semibold transition ${activeTab === "imputation"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30"
                : "text-slate-400 hover:text-white"
              }`}
          >
            Imputation (Mean vs Med vs KNN)
          </button>
          <button
            onClick={() => setActiveTab("scalers")}
            className={`rounded-lg px-4 py-1.5 font-semibold transition ${activeTab === "scalers"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30"
                : "text-slate-400 hover:text-white"
              }`}
          >
            Scalers & Normalisation
          </button>
        </div>
      </div>

      {/* Feature Selector */}
      <div className="flex items-center gap-3 rounded-2xl border border-slate-800 bg-slate-950/70 p-4">
        <span className="text-xs font-bold text-slate-300">Variable à tester :</span>
        <select
          value={selectedColumn}
          onChange={(e) => setSelectedColumn(e.target.value)}
          className="rounded-xl border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs font-mono text-cyan-300 focus:outline-none focus:border-cyan-500"
        >
          {availableColumns.map((col) => (
            <option key={col} value={col}>
              {col}
            </option>
          ))}
        </select>
        <button
          onClick={runExperiment}
          disabled={loading}
          className="ml-auto flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-1.5 text-xs text-slate-200 hover:text-white hover:border-cyan-500/40 transition"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin text-cyan-400" : ""}`} />
          <span>Exécuter le Benchmark</span>
        </button>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Imputation Report Table */}
      {activeTab === "imputation" && imputationReport && (
        <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4 shadow-xl">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-cyan-400" />
              Résultats Comparatifs d'Imputation — Variable '{imputationReport.feature}'
            </h3>
            <span className="rounded bg-cyan-950 px-2.5 py-1 text-xs font-semibold text-cyan-300 border border-cyan-800/40">
              Recommandation : {imputationReport.recommendation}
            </span>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-800">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-slate-900/80 font-sans font-semibold text-slate-300 border-b border-slate-800">
                <tr>
                  <th className="py-3 px-4">Stratégie</th>
                  <th className="py-3 px-3 text-right">Valeur Estimée</th>
                  <th className="py-3 px-3 text-right">Moyenne Finale</th>
                  <th className="py-3 px-3 text-right">Écart-Type (σ)</th>
                  <th className="py-3 px-3 text-right">Asymétrie (Skew)</th>
                  <th className="py-3 px-3 text-right">Réduction Variance</th>
                  <th className="py-3 px-3 text-right">Latence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {imputationReport.benchmarks.map((b) => (
                  <tr key={b.strategy} className="hover:bg-slate-900/40 transition">
                    <td className="py-3 px-4 font-sans font-bold text-white">
                      <div>{b.strategy}</div>
                      <div className="text-[10px] text-slate-400 font-normal">{b.pros}</div>
                    </td>
                    <td className="py-3 px-3 text-right text-cyan-300">{b.imputed_value}</td>
                    <td className="py-3 px-3 text-right text-slate-200">{b.new_mean}</td>
                    <td className="py-3 px-3 text-right text-slate-200">{b.new_std}</td>
                    <td className="py-3 px-3 text-right text-slate-300">{b.new_skew}</td>
                    <td className="py-3 px-3 text-right text-amber-400">-{b.variance_reduction_pct}%</td>
                    <td className="py-3 px-3 text-right text-slate-400">{b.latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Scaler Report Table */}
      {activeTab === "scalers" && scalerReport && (
        <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4 shadow-xl">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <BarChart2 className="h-4 w-4 text-cyan-400" />
              Benchmark des Scalers — Variable '{scalerReport.feature}'
            </h3>
            <span className="text-xs font-mono text-slate-400">
              Min initial : {scalerReport.original_min} | Max initial : {scalerReport.original_max}
            </span>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-800">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-slate-900/80 font-sans font-semibold text-slate-300 border-b border-slate-800">
                <tr>
                  <th className="py-3 px-4">Transformateur</th>
                  <th className="py-3 px-3 text-right">Min</th>
                  <th className="py-3 px-3 text-right">Max</th>
                  <th className="py-3 px-3 text-right">Moyenne (μ)</th>
                  <th className="py-3 px-3 text-right">Écart-Type (σ)</th>
                  <th className="py-3 px-3 text-right">Skewness</th>
                  <th className="py-3 px-3 text-right">Temps (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {scalerReport.benchmarks.map((b) => (
                  <tr key={b.scaler} className="hover:bg-slate-900/40 transition">
                    <td className="py-3 px-4 font-sans font-bold text-white">
                      <div>{b.scaler}</div>
                      <div className="text-[10px] text-slate-400 font-normal">{b.description}</div>
                    </td>
                    <td className="py-3 px-3 text-right text-cyan-300">{b.min}</td>
                    <td className="py-3 px-3 text-right text-cyan-300">{b.max}</td>
                    <td className="py-3 px-3 text-right text-slate-200">{b.mean}</td>
                    <td className="py-3 px-3 text-right text-slate-200">{b.std}</td>
                    <td className="py-3 px-3 text-right text-slate-300">{b.skew}</td>
                    <td className="py-3 px-3 text-right text-slate-400">{b.latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

