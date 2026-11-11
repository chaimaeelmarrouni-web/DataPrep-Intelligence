import React, { useState, useEffect } from "react";
import {
  Layers,
  BarChart2,
  TrendingUp,
  Activity,
  Sparkles,
  RefreshCw,
  AlertCircle,
  HelpCircle,
  Info,
  CheckCircle2,
  Zap,
  Grid,
  PieChart,
  Binary,
  ArrowRight,
  Filter,
} from "lucide-react";
import {
  UnivariateAnalysisResult,
  BivariateAnalysisResult,
  MultivariateAnalysisResult,
  FeatureImportanceAnalysisResult,
} from "../types";
import * as api from "../api";

interface AdvancedFeatureAnalysisStudioProps {
  sessionId: string;
  columns: string[];
  targetColumn?: string | null;
  onNavigateToTab?: (tabId: string) => void;
}

export const AdvancedFeatureAnalysisStudio: React.FC<AdvancedFeatureAnalysisStudioProps> = ({
  sessionId,
  columns,
  targetColumn,
  onNavigateToTab,
}) => {
  const [activeSubTab, setActiveSubTab] = useState<"univariate" | "bivariate" | "multivariate" | "importance">("univariate");

  // Univariate state
  const [selectedCol, setSelectedCol] = useState<string>(columns[0] || "");
  const [univariateData, setUnivariateData] = useState<UnivariateAnalysisResult | null>(null);
  const [loadingUni, setLoadingUni] = useState(false);
  const [showKde, setShowKde] = useState(true);

  // Bivariate state
  const [colA, setColA] = useState<string>(columns[0] || "");
  const [colB, setColB] = useState<string>(columns.length > 1 ? columns[1] : columns[0] || "");
  const [bivariateData, setBivariateData] = useState<BivariateAnalysisResult | null>(null);
  const [loadingBi, setLoadingBi] = useState(false);

  // Multivariate state
  const [multiMethod, setMultiMethod] = useState<"PEARSON" | "SPEARMAN">("PEARSON");
  const [multivariateData, setMultivariateData] = useState<MultivariateAnalysisResult | null>(null);
  const [loadingMulti, setLoadingMulti] = useState(false);

  // Feature Importance state
  const [importanceData, setImportanceData] = useState<FeatureImportanceAnalysisResult | null>(null);
  const [loadingImp, setLoadingImp] = useState(false);

  // Fetch Univariate
  useEffect(() => {
    if (!sessionId || !selectedCol) return;
    setLoadingUni(true);
    api
      .getUnivariateAnalysis(sessionId, selectedCol)
      .then((data) => setUnivariateData(data))
      .catch((err) => console.error("Univariate error:", err))
      .finally(() => setLoadingUni(false));
  }, [sessionId, selectedCol]);

  // Fetch Bivariate
  useEffect(() => {
    if (!sessionId || !colA || !colB) return;
    setLoadingBi(true);
    api
      .getBivariateAnalysis(sessionId, colA, colB)
      .then((data) => setBivariateData(data))
      .catch((err) => console.error("Bivariate error:", err))
      .finally(() => setLoadingBi(false));
  }, [sessionId, colA, colB]);

  // Fetch Multivariate
  useEffect(() => {
    if (!sessionId || activeSubTab !== "multivariate") return;
    setLoadingMulti(true);
    api
      .getMultivariateAnalysis(sessionId, multiMethod)
      .then((data) => setMultivariateData(data))
      .catch((err) => console.error("Multivariate error:", err))
      .finally(() => setLoadingMulti(false));
  }, [sessionId, multiMethod, activeSubTab]);

  // Fetch Importance
  useEffect(() => {
    if (!sessionId || activeSubTab !== "importance") return;
    setLoadingImp(true);
    api
      .getFeatureImportanceAnalysis(sessionId)
      .then((data) => setImportanceData(data))
      .catch((err) => console.error("Importance error:", err))
      .finally(() => setLoadingImp(false));
  }, [sessionId, activeSubTab]);

  return (
    <div className="space-y-6">
      {/* Studio Header Banner */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-cyan-400 animate-ping" />
            <span className="text-[10px] font-bold uppercase tracking-widest text-cyan-400">
              Statistical Intelligence Lab
            </span>
          </div>
          <h2 className="mt-1 text-2xl font-black tracking-tight text-white flex items-center gap-2">
            <Layers className="h-6 w-6 text-cyan-400" />
            <span>Advanced Feature Analysis Studio</span>
          </h2>
          <p className="mt-1 text-xs text-slate-400 max-w-2xl">
            Exploration univariée approfondie (KDE, Boxplot, Skewness), interdépendances bivariées rigoureuses (Pearson, Spearman, ANOVA η², V de Cramér), matrice de corrélation, VIF et ACP.
          </p>
        </div>

        {/* Sub-Tabs Navigation */}
        <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/80 p-1 text-xs">
          {[
            { id: "univariate", label: "1. Univariée", icon: BarChart2 },
            { id: "bivariate", label: "2. Bivariée & Cible", icon: TrendingUp },
            { id: "multivariate", label: "3. Multivariée & ACP", icon: Grid },
            { id: "importance", label: "4. Importance & Sélection", icon: Zap },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeSubTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveSubTab(tab.id as any)}
                className={`flex items-center gap-2 rounded-lg px-3 py-1.5 font-semibold transition ${
                  isActive
                    ? "bg-gradient-to-r from-cyan-500/20 to-indigo-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                <Icon className={`h-3.5 w-3.5 ${isActive ? "text-cyan-400" : "text-slate-500"}`} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* =================================================================== */}
      {/* SUB-TAB 1: UNIVARIATE ANALYSIS                                      */}
      {/* =================================================================== */}
      {activeSubTab === "univariate" && (
        <div className="space-y-6">
          {/* Feature Selector Toolbar */}
          <div className="flex flex-col sm:flex-row items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 backdrop-blur">
            <div className="flex items-center gap-3 w-full sm:w-auto">
              <span className="text-xs font-semibold text-slate-400 whitespace-nowrap">
                Variable à analyser :
              </span>
              <select
                value={selectedCol}
                onChange={(e) => setSelectedCol(e.target.value)}
                className="rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-1.5 text-xs font-bold text-white focus:border-cyan-500 focus:outline-none"
              >
                {columns.map((c) => (
                  <option key={c} value={c}>
                    {c} {c === targetColumn ? "★ (Cible y)" : ""}
                  </option>
                ))}
              </select>
            </div>

            {univariateData && (
              <div className="flex items-center gap-2">
                <span className="rounded bg-slate-800 px-2 py-1 text-[11px] font-mono font-bold text-cyan-300 border border-slate-700">
                  Type : {univariateData.variable_type}
                </span>
                <span className="rounded bg-slate-800 px-2 py-1 text-[11px] font-mono text-slate-300 border border-slate-700">
                  Dtype : {univariateData.dtype}
                </span>
                <span className="rounded bg-slate-800 px-2 py-1 text-[11px] font-mono text-slate-300 border border-slate-700">
                  Complétude : {(100 - univariateData.missing_pct).toFixed(1)}%
                </span>
              </div>
            )}
          </div>

          {loadingUni ? (
            <div className="flex h-64 items-center justify-center text-slate-400">
              <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
              <span>Calcul des moments statistiques et densités KDE...</span>
            </div>
          ) : univariateData ? (
            <div className="space-y-6">
              {/* NUMERICAL VARIABLE ANALYSIS */}
              {univariateData.variable_type === "NUMERICAL" && univariateData.numerical_analysis && (
                <>
                  {/* KPI Statistics Grid (8 moments) */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-8 gap-3">
                    {[
                      { label: "Moyenne (μ)", val: univariateData.numerical_analysis.mean },
                      { label: "Médiane (Q2)", val: univariateData.numerical_analysis.median },
                      { label: "Écart-type (σ)", val: univariateData.numerical_analysis.std },
                      { label: "Variance (s²)", val: univariateData.numerical_analysis.variance },
                      { label: "Skewness (S)", val: univariateData.numerical_analysis.skewness },
                      { label: "Kurtosis (K)", val: univariateData.numerical_analysis.kurtosis },
                      { label: "Étendue IQR", val: univariateData.numerical_analysis.iqr },
                      { label: "Outliers Tukey", val: `${univariateData.numerical_analysis.tukey_outliers_count} (${univariateData.numerical_analysis.tukey_outliers_pct}%)` },
                    ].map((kpi, idx) => (
                      <div key={idx} className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-3 text-center">
                        <span className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider block">
                          {kpi.label}
                        </span>
                        <span className="text-sm font-bold text-white font-mono mt-0.5 block truncate">
                          {kpi.val}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Skewness Scientific Diagnostic Alert */}
                  <div className="rounded-2xl border border-cyan-500/30 bg-cyan-950/20 p-4 text-xs text-slate-300 flex items-start gap-3">
                    <Info className="h-5 w-5 text-cyan-400 shrink-0 mt-0.5" />
                    <div className="space-y-1">
                      <span className="font-bold text-cyan-200 block">
                        Diagnostic de Forme & Asymétrie Distributionnelle
                      </span>
                      <p className="leading-relaxed">
                        {univariateData.numerical_analysis.skewness_diagnostic}
                        {Math.abs(univariateData.numerical_analysis.skewness) > 1.0 && (
                          <span className="text-amber-300 font-medium ml-1">
                            Recommandation : Une transformation de puissance (Yeo-Johnson ou Log1p) est conseillée dans le Feature Studio pour normaliser les résidus.
                          </span>
                        )}
                      </p>
                    </div>
                  </div>

                  {/* Distribution Histogram & KDE Chart */}
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
                      <div>
                        <h4 className="text-sm font-bold text-white flex items-center gap-2">
                          <Activity className="h-4 w-4 text-cyan-400" />
                          <span>Distribution Empirique & Densité de Probabilité (KDE)</span>
                        </h4>
                        <p className="text-[11px] text-slate-400">
                          Histogramme discrétisé (20 bins) avec estimation de densité par noyau gaussien (KDE).
                        </p>
                      </div>

                      <div className="flex items-center gap-2">
                        <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={showKde}
                            onChange={(e) => setShowKde(e.target.checked)}
                            className="rounded border-slate-700 bg-slate-900 text-cyan-500 focus:ring-0"
                          />
                          <span>Afficher courbe KDE</span>
                        </label>
                      </div>
                    </div>

                    {/* SVG Interactive Histogram & KDE */}
                    <div className="h-64 w-full relative">
                      {univariateData.numerical_analysis.histogram && univariateData.numerical_analysis.histogram.length > 0 ? (
                        <div className="h-full flex items-end gap-1 px-4 pb-6 pt-2 relative">
                          {(() => {
                            const maxCount = Math.max(...univariateData.numerical_analysis.histogram.map((h) => h.count), 1);
                            return univariateData.numerical_analysis.histogram.map((bin, bIdx) => {
                              const heightPct = (bin.count / maxCount) * 85;
                              return (
                                <div
                                  key={bIdx}
                                  className="group relative flex-1 bg-gradient-to-t from-cyan-600/60 to-cyan-400/80 hover:from-cyan-500 hover:to-cyan-300 rounded-t transition-all cursor-pointer"
                                  style={{ height: `${Math.max(4, heightPct)}%` }}
                                >
                                  {/* Tooltip on hover */}
                                  <div className="absolute -top-12 left-1/2 -translate-x-1/2 hidden group-hover:flex flex-col items-center bg-slate-950 border border-slate-700 px-2 py-1 rounded text-[10px] text-white whitespace-nowrap z-20 shadow-xl pointer-events-none">
                                    <span className="font-bold text-cyan-300">{bin.count} observations</span>
                                    <span className="text-slate-400 font-mono">[{bin.bin_start} ; {bin.bin_end}]</span>
                                  </div>
                                </div>
                              );
                            });
                          })()}
                        </div>
                      ) : (
                        <div className="flex h-full items-center justify-center text-slate-500 text-xs">
                          Données insuffisantes pour l'histogramme.
                        </div>
                      )}
                      {/* X-axis labels */}
                      <div className="absolute bottom-1 left-4 right-4 flex justify-between text-[10px] font-mono text-slate-400 border-t border-slate-800 pt-1">
                        <span>Min : {univariateData.numerical_analysis.min}</span>
                        <span>Médiane : {univariateData.numerical_analysis.median}</span>
                        <span>Max : {univariateData.numerical_analysis.max}</span>
                      </div>
                    </div>

                    {/* Boxplot Representation */}
                    <div className="border-t border-slate-800/80 pt-4 space-y-2">
                      <div className="flex justify-between items-center text-xs">
                        <span className="font-bold text-slate-300">Boîte à Moustaches (Tukey Boxplot) :</span>
                        <span className="text-[11px] font-mono text-slate-400">
                          Q1={univariateData.numerical_analysis.boxplot.q25} | Med={univariateData.numerical_analysis.boxplot.median} | Q3={univariateData.numerical_analysis.boxplot.q75}
                        </span>
                      </div>

                      <div className="relative h-8 bg-slate-950 rounded-xl border border-slate-800 flex items-center px-4">
                        {(() => {
                          const { min, max, q25, median, q75, lower_fence, upper_fence } = univariateData.numerical_analysis.boxplot;
                          const range = max - min || 1;
                          const leftPct = ((q25 - min) / range) * 100;
                          const widthPct = ((q75 - q25) / range) * 100;
                          const medPct = ((median - min) / range) * 100;

                          return (
                            <div className="relative w-full h-4">
                              {/* Whisker line */}
                              <div className="absolute top-1/2 left-0 right-0 h-0.5 bg-slate-700 -translate-y-1/2" />
                              {/* Box */}
                              <div
                                className="absolute top-0 bottom-0 bg-indigo-500/40 border border-indigo-400 rounded-sm"
                                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                              />
                              {/* Median line */}
                              <div
                                className="absolute top-0 bottom-0 w-1 bg-cyan-400 z-10"
                                style={{ left: `${medPct}%` }}
                                title={`Médiane : ${median}`}
                              />
                            </div>
                          );
                        })()}
                      </div>
                    </div>
                  </div>
                </>
              )}

              {/* CATEGORICAL VARIABLE ANALYSIS */}
              {univariateData.variable_type === "CATEGORICAL" && univariateData.categorical_analysis && (
                <div className="space-y-6">
                  {/* Category KPIs */}
                  <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                      <span className="text-[10px] font-bold uppercase text-slate-400">Cardinalité (Niveaux)</span>
                      <span className="text-xl font-black text-white font-mono mt-1 block">
                        {univariateData.unique_count} catégories
                      </span>
                    </div>
                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                      <span className="text-[10px] font-bold uppercase text-slate-400">Mode (Plus Fréquent)</span>
                      <span className="text-xl font-black text-cyan-300 font-mono mt-1 block truncate">
                        {univariateData.categorical_analysis.mode}
                      </span>
                      <span className="text-[10px] text-slate-400">
                        {univariateData.categorical_analysis.mode_count} occurrences
                      </span>
                    </div>
                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                      <span className="text-[10px] font-bold uppercase text-slate-400">Entropie de Shannon</span>
                      <span className="text-xl font-black text-indigo-300 font-mono mt-1 block">
                        {univariateData.categorical_analysis.shannon_entropy} bits
                      </span>
                      <span className="text-[10px] text-slate-400">
                        Diversité normalisée : {univariateData.categorical_analysis.normalized_diversity}
                      </span>
                    </div>
                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                      <span className="text-[10px] font-bold uppercase text-slate-400">Catégories Rares (&lt;2%)</span>
                      <span className={`text-xl font-black font-mono mt-1 block ${
                        univariateData.categorical_analysis.has_rare_categories ? "text-amber-400" : "text-emerald-400"
                      }`}>
                        {univariateData.categorical_analysis.has_rare_categories ? "Détectées" : "Aucune"}
                      </span>
                    </div>
                  </div>

                  {/* Frequencies Table & Pareto Bars */}
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl space-y-3">
                    <h4 className="text-sm font-bold text-white flex items-center gap-2">
                      <PieChart className="h-4 w-4 text-cyan-400" />
                      <span>Distribution des Catégories & Cumul Pareto</span>
                    </h4>

                    <div className="space-y-2">
                      {univariateData.categorical_analysis.categories.map((cat, cIdx) => (
                        <div key={cIdx} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className="font-semibold text-slate-200">{cat.category}</span>
                            <span className="font-mono text-slate-400">
                              {cat.count} obs ({cat.pct}%) • Cumul : {cat.cumulative_pct}%
                            </span>
                          </div>
                          <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full bg-gradient-to-r from-cyan-500 to-indigo-600 rounded-full"
                              style={{ width: `${cat.pct}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          ) : null}
        </div>
      )}

      {/* =================================================================== */}
      {/* SUB-TAB 2: BIVARIATE ANALYSIS                                       */}
      {/* =================================================================== */}
      {activeSubTab === "bivariate" && (
        <div className="space-y-6">
          {/* Feature Pair Selectors */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 backdrop-blur">
            <div className="space-y-1">
              <label className="text-xs font-semibold text-slate-400">Variable A (Axe X) :</label>
              <select
                value={colA}
                onChange={(e) => setColA(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-bold text-white focus:border-cyan-500 focus:outline-none"
              >
                {columns.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <label className="text-xs font-semibold text-slate-400">Variable B (Axe Y ou Cible) :</label>
              <select
                value={colB}
                onChange={(e) => setColB(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-bold text-white focus:border-cyan-500 focus:outline-none"
              >
                {columns.map((c) => (
                  <option key={c} value={c}>
                    {c} {c === targetColumn ? "★ (Cible)" : ""}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {loadingBi ? (
            <div className="flex h-64 items-center justify-center text-slate-400">
              <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
              <span>Calcul des tests statistiques bivariés (Pearson / Spearman / ANOVA / Cramér)...</span>
            </div>
          ) : bivariateData ? (
            <div className="space-y-6">
              {/* Scientific Interpretation Card */}
              <div className="rounded-2xl border border-cyan-500/30 bg-cyan-950/20 p-5 space-y-2">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-cyan-400" />
                  <span className="font-bold text-xs uppercase tracking-wider text-cyan-300">
                    Conclusion Statistique Bivariée
                  </span>
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-slate-300 border border-slate-700">
                    {bivariateData.metric_type}
                  </span>
                </div>
                <p className="text-xs text-slate-200 leading-relaxed font-mono">
                  {bivariateData.scientific_interpretation}
                </p>
              </div>

              {/* Case 1: Numeric vs Numeric (Pearson & Spearman + Scatter) */}
              {bivariateData.pearson && (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-1">
                    <span className="text-[10px] font-bold uppercase text-slate-400">Corrélation de Pearson (Linéaire)</span>
                    <span className="text-2xl font-black text-cyan-300 font-mono block">
                      r = {bivariateData.pearson.r}
                    </span>
                    <span className="text-[11px] text-slate-400 block font-mono">
                      p-value = {bivariateData.pearson.p_value} ({bivariateData.pearson.is_significant_5pct ? "Significatif à 5%" : "Non significatif"})
                    </span>
                  </div>

                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-1">
                    <span className="text-[10px] font-bold uppercase text-slate-400">Corrélation de Spearman (Rang)</span>
                    <span className="text-2xl font-black text-indigo-300 font-mono block">
                      ρ = {bivariateData.spearman?.rho}
                    </span>
                    <span className="text-[11px] text-slate-400 block font-mono">
                      Mesure la relation monotone globale
                    </span>
                  </div>

                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-1">
                    <span className="text-[10px] font-bold uppercase text-slate-400">Droite de Régression (OLS)</span>
                    <span className="text-base font-bold text-white font-mono block mt-1">
                      y = {bivariateData.trendline?.slope}x + {bivariateData.trendline?.intercept}
                    </span>
                    <span className="text-[11px] text-slate-400 block font-mono">
                      Coefficient de détermination R² = {bivariateData.trendline?.r_squared}
                    </span>
                  </div>
                </div>
              )}

              {/* Case 2: Numeric vs Categorical (ANOVA F & Eta-squared) */}
              {bivariateData.anova && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                      <span className="text-[10px] font-bold uppercase text-slate-400">ANOVA F-Statistic</span>
                      <span className="text-2xl font-black text-cyan-300 font-mono block mt-1">
                        F = {bivariateData.anova.f_statistic}
                      </span>
                      <span className="text-[11px] text-slate-400 font-mono">
                        p-value = {bivariateData.anova.p_value}
                      </span>
                    </div>

                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                      <span className="text-[10px] font-bold uppercase text-slate-400">Rapport de Corrélation (Eta² η²)</span>
                      <span className="text-2xl font-black text-indigo-300 font-mono block mt-1">
                        η² = {bivariateData.anova.eta_squared} ({bivariateData.anova.variance_explained_pct}%)
                      </span>
                      <span className="text-[11px] text-slate-400">
                        Proportion de variance numérique expliquée par la variable qualitative
                      </span>
                    </div>
                  </div>

                  {/* Grouped Stats Table */}
                  {bivariateData.grouped_stats && (
                    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-3">
                      <h4 className="text-xs font-bold text-white uppercase tracking-wider">
                        Statistiques Groupées par Catégorie
                      </h4>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs font-mono">
                          <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                            <tr>
                              <th className="p-2">Catégorie</th>
                              <th className="p-2">Effectif (N)</th>
                              <th className="p-2">Moyenne</th>
                              <th className="p-2">Médiane</th>
                              <th className="p-2">Écart-Type</th>
                              <th className="p-2">Q1 - Q3</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 text-slate-300">
                            {bivariateData.grouped_stats.map((g, gIdx) => (
                              <tr key={gIdx} className="hover:bg-slate-800/30">
                                <td className="p-2 font-bold text-cyan-300">{g.category}</td>
                                <td className="p-2">{g.count}</td>
                                <td className="p-2">{g.mean}</td>
                                <td className="p-2">{g.median}</td>
                                <td className="p-2">{g.std}</td>
                                <td className="p-2">[{g.q25} ; {g.q75}]</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Case 3: Categorical vs Categorical (Cramér's V & Chi2) */}
              {bivariateData.cramers_v !== undefined && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                    <span className="text-[10px] font-bold uppercase text-slate-400">V de Cramér [0, 1]</span>
                    <span className="text-2xl font-black text-cyan-300 font-mono block mt-1">
                      V = {bivariateData.cramers_v}
                    </span>
                    <span className="text-[11px] text-slate-400">
                      Force d'association inter-catégorielle
                    </span>
                  </div>

                  <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                    <span className="text-[10px] font-bold uppercase text-slate-400">Test d'Indépendance du Chi-2</span>
                    <span className="text-2xl font-black text-indigo-300 font-mono block mt-1">
                      χ² = {bivariateData.chi2?.statistic}
                    </span>
                    <span className="text-[11px] text-slate-400 font-mono">
                      p-value = {bivariateData.chi2?.p_value} (ddl = {bivariateData.chi2?.dof})
                    </span>
                  </div>
                </div>
              )}
            </div>
          ) : null}
        </div>
      )}

      {/* =================================================================== */}
      {/* SUB-TAB 3: MULTIVARIATE & PCA                                       */}
      {/* =================================================================== */}
      {activeSubTab === "multivariate" && (
        <div className="space-y-6">
          {/* Method Toggle Bar */}
          <div className="flex items-center justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-4 backdrop-blur">
            <span className="text-xs font-semibold text-slate-400">
              Méthode de Corrélation Multivariée :
            </span>
            <div className="flex items-center gap-1 rounded-xl bg-slate-950 p-1 border border-slate-800 text-xs">
              <button
                onClick={() => setMultiMethod("PEARSON")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  multiMethod === "PEARSON"
                    ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Pearson (Linéaire)
              </button>
              <button
                onClick={() => setMultiMethod("SPEARMAN")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  multiMethod === "SPEARMAN"
                    ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Spearman (Rang / Monotone)
              </button>
            </div>
          </div>

          {loadingMulti ? (
            <div className="flex h-64 items-center justify-center text-slate-400">
              <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
              <span>Calcul de la matrice de corrélation, VIF et décomposition ACP...</span>
            </div>
          ) : multivariateData ? (
            <div className="space-y-6">
              {/* Correlation Matrix Heatmap */}
              {multivariateData.correlation_matrix && (
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl space-y-4">
                  <div className="flex justify-between items-center">
                    <h4 className="text-sm font-bold text-white flex items-center gap-2">
                      <Grid className="h-4 w-4 text-cyan-400" />
                      <span>Matrice de Corrélation ({multivariateData.correlation_matrix.method})</span>
                    </h4>
                    <span className="text-[11px] text-slate-400 font-mono">
                      {multivariateData.correlation_matrix.columns.length} variables numériques
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-center text-xs font-mono border-collapse">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-slate-400 bg-slate-950 border border-slate-800">Feature</th>
                          {multivariateData.correlation_matrix.columns.map((c) => (
                            <th key={c} className="p-2 text-slate-300 bg-slate-950 border border-slate-800 max-w-[80px] truncate" title={c}>
                              {c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {multivariateData.correlation_matrix.columns.map((rCol, rIdx) => (
                          <tr key={rCol}>
                            <td className="p-2 text-left font-bold text-slate-300 bg-slate-950/80 border border-slate-800 truncate max-w-[120px]">
                              {rCol}
                            </td>
                            {multivariateData.correlation_matrix!.values[rIdx].map((val, cIdx) => {
                              const absVal = Math.abs(val);
                              const isPositive = val >= 0;
                              // Cyan for positive, Indigo/Rose for negative
                              const bgStyle = rIdx === cIdx
                                ? "bg-slate-800 text-slate-400"
                                : isPositive
                                ? `rgba(6, 182, 212, ${absVal * 0.6})`
                                : `rgba(244, 63, 94, ${absVal * 0.6})`;

                              return (
                                <td
                                  key={cIdx}
                                  className="p-2 border border-slate-800 text-[11px] font-mono transition-colors"
                                  style={{ backgroundColor: bgStyle }}
                                  title={`${rCol} x ${multivariateData.correlation_matrix!.columns[cIdx]} : ${val}`}
                                >
                                  {val.toFixed(2)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Multicollinearity & VIF Table */}
              {multivariateData.vif_analysis && multivariateData.vif_analysis.length > 0 && (
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl space-y-3">
                  <div className="flex justify-between items-center">
                    <div>
                      <h4 className="text-sm font-bold text-white flex items-center gap-2">
                        <AlertCircle className="h-4 w-4 text-amber-400" />
                        <span>Facteur d'Inflation de la Variance (VIF) & Multicolinéarité</span>
                      </h4>
                      <p className="text-[11px] text-slate-400">
                        VIF &gt; 5 indique une colinéarité modérée ; VIF &gt; 10 signale une colinéarité sévère menaçant l'inversion matricielle.
                      </p>
                    </div>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="p-2">Variable</th>
                          <th className="p-2">Score VIF</th>
                          <th className="p-2">R² avec les autres variables</th>
                          <th className="p-2">Statut Diagnostique</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 text-slate-300">
                        {multivariateData.vif_analysis.map((row) => (
                          <tr key={row.feature} className="hover:bg-slate-800/30">
                            <td className="p-2 font-bold text-white">{row.feature}</td>
                            <td className="p-2 font-bold font-mono text-cyan-300">{row.vif}</td>
                            <td className="p-2 font-mono">{(row.r_squared_with_others * 100).toFixed(1)}%</td>
                            <td className="p-2">
                              <span
                                className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                                  row.status === "CRITIQUE"
                                    ? "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                                    : row.status === "MODÉRÉ"
                                    ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                                    : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                                }`}
                              >
                                {row.status}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Principal Component Analysis (PCA) */}
              {multivariateData.pca && (
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl space-y-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <h4 className="text-sm font-bold text-white flex items-center gap-2">
                        <Activity className="h-4 w-4 text-indigo-400" />
                        <span>Analyse en Composantes Principales (ACP)</span>
                      </h4>
                      <p className="text-[11px] text-slate-400">
                        Projection linéaire orthogonale. PC1 ({multivariateData.pca.variance_pc1_pct}%) + PC2 ({multivariateData.pca.variance_pc2_pct}%) restituent {multivariateData.pca.total_variance_2d_pct}% de l'inertie totale.
                      </p>
                    </div>
                  </div>

                  {/* Scree Plot Bars */}
                  <div className="space-y-2">
                    <span className="text-[11px] font-semibold text-slate-300">
                      Éboulis des Valeurs Propres (Variance Restituée par Composante) :
                    </span>
                    <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-8 gap-2">
                      {multivariateData.pca.scree_plot.map((comp) => (
                        <div key={comp.component} className="rounded-xl border border-slate-800 bg-slate-950 p-2 text-center">
                          <span className="text-[10px] font-bold text-slate-400 block">{comp.component}</span>
                          <span className="text-xs font-black text-cyan-300 font-mono mt-0.5 block">
                            {(comp.explained_variance * 100).toFixed(1)}%
                          </span>
                          <span className="text-[9px] text-slate-500 block font-mono">
                            Cumul: {(comp.cumulative_variance * 100).toFixed(0)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Loadings Table */}
                  {multivariateData.pca.loadings && (
                    <div className="border-t border-slate-800/80 pt-3">
                      <span className="text-[11px] font-semibold text-slate-300 block mb-2">
                        Contributions Factorielles aux Axes (Loadings PC1 & PC2) :
                      </span>
                      <div className="overflow-x-auto max-h-48">
                        <table className="w-full text-left text-xs font-mono">
                          <thead className="bg-slate-950 text-slate-400 sticky top-0">
                            <tr>
                              <th className="p-1.5">Feature</th>
                              <th className="p-1.5">Contribution PC1</th>
                              <th className="p-1.5">Contribution PC2</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 text-slate-300">
                            {multivariateData.pca.loadings.map((l) => (
                              <tr key={l.feature} className="hover:bg-slate-800/30">
                                <td className="p-1.5 font-bold text-white">{l.feature}</td>
                                <td className="p-1.5 text-cyan-300">{l.pc1_loading}</td>
                                <td className="p-1.5 text-indigo-300">{l.pc2_loading}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : null}
        </div>
      )}

      {/* =================================================================== */}
      {/* SUB-TAB 4: FEATURE IMPORTANCE & SELECTION                          */}
      {/* =================================================================== */}
      {activeSubTab === "importance" && (
        <div className="space-y-6">
          {loadingImp ? (
            <div className="flex h-64 items-center justify-center text-slate-400">
              <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
              <span>Calcul de l'Information Mutuelle et tests ANOVA...</span>
            </div>
          ) : importanceData ? (
            <div className="space-y-6">
              <div className="flex items-center justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                <div>
                  <span className="text-xs font-bold uppercase tracking-wider text-cyan-300 block">
                    Mode d'Évaluation : {importanceData.mode}
                  </span>
                  <span className="text-[11px] text-slate-400">
                    {importanceData.mode === "SUPERVISED"
                      ? `Classement supervisé par rapport à la cible '${importanceData.target_column}'`
                      : "Évaluation non-supervisée par variance empirique et préservation de l'information"}
                  </span>
                </div>

                {onNavigateToTab && (
                  <button
                    onClick={() => onNavigateToTab("feature_studio")}
                    className="flex items-center gap-1.5 rounded-xl bg-cyan-600 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-cyan-500 transition shadow-sm"
                  >
                    <span>Ouvrir Feature Studio</span>
                    <ArrowRight className="h-4 w-4" />
                  </button>
                )}
              </div>

              {/* Importance Table */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl space-y-3">
                <h4 className="text-sm font-bold text-white flex items-center gap-2">
                  <Zap className="h-4 w-4 text-cyan-400" />
                  <span>Hiérarchie d'Importance des Prédicteurs</span>
                </h4>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono">
                    <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="p-2.5">Feature</th>
                        {importanceData.mode === "SUPERVISED" ? (
                          <>
                            <th className="p-2.5">Information Mutuelle</th>
                            <th className="p-2.5">Poids Relatif (%)</th>
                            <th className="p-2.5">ANOVA F-Stat</th>
                            <th className="p-2.5">p-value</th>
                            <th className="p-2.5">Corrélation |r(y)|</th>
                          </>
                        ) : (
                          <>
                            <th className="p-2.5">Variance</th>
                            <th className="p-2.5">Valeurs Uniques</th>
                            <th className="p-2.5">NaNs (%)</th>
                          </>
                        )}
                        <th className="p-2.5">Statut Recommandé</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 text-slate-300">
                      {importanceData.features.map((item) => (
                        <tr key={item.feature} className="hover:bg-slate-800/30">
                          <td className="p-2.5 font-bold text-white">{item.feature}</td>
                          {importanceData.mode === "SUPERVISED" ? (
                            <>
                              <td className="p-2.5 font-bold text-cyan-300">{item.mutual_info}</td>
                              <td className="p-2.5">
                                <div className="flex items-center gap-2">
                                  <div className="h-1.5 w-16 bg-slate-800 rounded-full overflow-hidden">
                                    <div
                                      className="h-full bg-cyan-400 rounded-full"
                                      style={{ width: `${item.relative_importance_pct || 0}%` }}
                                    />
                                  </div>
                                  <span>{item.relative_importance_pct}%</span>
                                </div>
                              </td>
                              <td className="p-2.5">{item.f_statistic}</td>
                              <td className="p-2.5">{item.f_pvalue}</td>
                              <td className="p-2.5">{item.target_correlation !== null ? item.target_correlation : "—"}</td>
                            </>
                          ) : (
                            <>
                              <td className="p-2.5 font-bold text-cyan-300">{item.variance}</td>
                              <td className="p-2.5">{item.unique_count}</td>
                              <td className="p-2.5">{item.missing_pct}%</td>
                            </>
                          )}
                          <td className="p-2.5">
                            <span
                              className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                                item.status.includes("INFORMATIF") || item.status.includes("SUFFISANTE")
                                  ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                                  : "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                              }`}
                            >
                              {item.status}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
};

