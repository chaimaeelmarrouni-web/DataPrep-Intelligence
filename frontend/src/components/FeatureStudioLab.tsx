import React, { useState, useEffect } from "react";
import {
  Sliders,
  Filter,
  Sparkles,
  Zap,
  TrendingUp,
  Layers,
  ArrowRight,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  Binary,
  Divide,
  Percent,
  Compass,
  Target,
  Cpu,
} from "lucide-react";
import { FeatureImportanceItem } from "../types";
import * as api from "../api";

interface FeatureStudioLabProps {
  sessionId: string;
  columns: string[];
  targetColumn: string | null;
  onRefreshSession?: () => Promise<void>;
  showNotification?: (type: "success" | "error", message: string) => void;
}

export const FeatureStudioLab: React.FC<FeatureStudioLabProps> = ({
  sessionId,
  columns,
  targetColumn,
  onRefreshSession,
  showNotification,
}) => {
  const [activeSubTab, setActiveSubTab] = useState<"transform" | "engineering" | "selection">("selection");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Feature Selection State
  const [importances, setImportances] = useState<FeatureImportanceItem[]>([]);
  const [varThreshold, setVarThreshold] = useState<number>(0.01);
  const [corrThreshold, setCorrThreshold] = useState<number>(0.90);
  const [kTop, setKTop] = useState<number>(10);

  // Power Transform State
  const [powerMethod, setPowerMethod] = useState<"YEO_JOHNSON" | "BOX_COX" | "SQRT">("YEO_JOHNSON");
  const [selectedPowerCols, setSelectedPowerCols] = useState<string[]>([]);

  // Math Feature State
  const [colA, setColA] = useState<string>(columns[0] || "");
  const [colB, setColB] = useState<string>(columns[1] || columns[0] || "");
  const [mathOp, setMathOp] = useState<"RATIO" | "PRODUCT" | "SUM" | "DIFFERENCE" | "LOG_RATIO">("RATIO");
  const [customMathName, setCustomMathName] = useState<string>("");

  // Binning State
  const [binCol, setBinCol] = useState<string>(columns[0] || "");
  const [nBins, setNBins] = useState<number>(5);
  const [binStrategy, setBinStrategy] = useState<"QUANTILE" | "EQUAL_WIDTH">("QUANTILE");

  // Cyclical Encoding State
  const [cyclicalCol, setCyclicalCol] = useState<string>(columns[0] || "");
  const [cyclicalPeriod, setCyclicalPeriod] = useState<number>(12);

  // Target Encoding State
  const [targetEncCol, setTargetEncCol] = useState<string>(columns[0] || "");
  const [targetEncSplits, setTargetEncSplits] = useState<number>(5);

  // Polynomial Features State
  const [selectedPolyCols, setSelectedPolyCols] = useState<string[]>([]);
  const [polyDegree, setPolyDegree] = useState<number>(2);
  const [polyInteractionOnly, setPolyInteractionOnly] = useState<boolean>(false);

  const fetchImportance = async () => {
    if (!sessionId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getFeatureImportance(sessionId);
      setImportances(res.features);
    } catch (err: any) {
      setError(err.message || "Échec du calcul d'importance.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchImportance();
  }, [sessionId]);

  const handleApplyVariance = async () => {
    if (!sessionId) return;
    setLoading(true);
    try {
      const res = await api.applyVarianceThreshold(sessionId, varThreshold);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleApplyCorrelation = async () => {
    if (!sessionId) return;
    setLoading(true);
    try {
      const res = await api.applyCorrelationFilter(sessionId, corrThreshold);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleApplyTopK = async () => {
    if (!sessionId) return;
    setLoading(true);
    try {
      const res = await api.applyTopKSelection(sessionId, kTop);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePowerTransform = async () => {
    if (!sessionId || selectedPowerCols.length === 0) return;
    setLoading(true);
    try {
      const res = await api.powerTransform(sessionId, selectedPowerCols, powerMethod);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateMathFeature = async () => {
    if (!sessionId || !colA || !colB) return;
    setLoading(true);
    try {
      const res = await api.createMathFeature(sessionId, colA, colB, mathOp, customMathName || undefined);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
      setCustomMathName("");
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleBinFeature = async () => {
    if (!sessionId || !binCol) return;
    setLoading(true);
    try {
      const res = await api.binFeature(sessionId, binCol, nBins, binStrategy);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCyclicalEncode = async () => {
    if (!sessionId || !cyclicalCol) return;
    setLoading(true);
    try {
      const res = await api.cyclicalEncode(sessionId, cyclicalCol, cyclicalPeriod);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleTargetEncode = async () => {
    if (!sessionId || !targetEncCol) return;
    setLoading(true);
    try {
      const res = await api.targetEncode(sessionId, targetEncCol, targetColumn || undefined, targetEncSplits);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePolynomialFeatures = async () => {
    if (!sessionId || selectedPolyCols.length === 0) return;
    setLoading(true);
    try {
      const res = await api.polynomialFeatures(sessionId, selectedPolyCols, polyDegree, polyInteractionOnly);
      if (showNotification) showNotification("success", res.message);
      if (onRefreshSession) await onRefreshSession();
      await fetchImportance();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-indigo-600 text-white shadow-md shadow-cyan-500/20">
              <Sliders className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              Feature Studio & Sélection
            </h2>
            <span className="rounded-full border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
              Transformations Avancées & Filtres
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Ingénierie de variables, power transforms (Yeo-Johnson, Box-Cox), discrétisation
            et sélection basée sur la variance, colinéarité et information mutuelle.
          </p>
        </div>

        {/* Sub-tabs selector */}
        <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/60 p-1 text-xs">
          <button
            onClick={() => setActiveSubTab("selection")}
            className={`rounded-lg px-3.5 py-1.5 font-semibold transition ${
              activeSubTab === "selection"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Sélection & Importance
          </button>
          <button
            onClick={() => setActiveSubTab("engineering")}
            className={`rounded-lg px-3.5 py-1.5 font-semibold transition ${
              activeSubTab === "engineering"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Création de Features (Math & Binning)
          </button>
          <button
            onClick={() => setActiveSubTab("transform")}
            className={`rounded-lg px-3.5 py-1.5 font-semibold transition ${
              activeSubTab === "transform"
                ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Power Transformers (Yeo-Johnson / Box-Cox)
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Subtab 1: Feature Selection */}
      {activeSubTab === "selection" && (
        <div className="space-y-6">
          {/* Action filters bar */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {/* Variance filter */}
            <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4.5 space-y-3">
              <span className="font-bold text-xs text-white block">Filtre de Variance Minimale</span>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  step="0.005"
                  value={varThreshold}
                  onChange={(e) => setVarThreshold(parseFloat(e.target.value) || 0)}
                  className="w-24 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs font-mono text-cyan-300"
                />
                <button
                  onClick={handleApplyVariance}
                  disabled={loading}
                  className="flex-1 rounded-xl bg-cyan-600/80 hover:bg-cyan-500 py-1.5 px-3 text-xs font-bold text-white transition"
                >
                  Filtrer
                </button>
              </div>
              <span className="text-[10px] text-slate-400 block">
                Élimine les colonnes à variance &le; {varThreshold} (quasi-constantes).
              </span>
            </div>

            {/* Correlation filter */}
            <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4.5 space-y-3">
              <span className="font-bold text-xs text-white block">Filtre de Colinéarité (|r| max)</span>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  step="0.05"
                  min="0.5"
                  max="0.99"
                  value={corrThreshold}
                  onChange={(e) => setCorrThreshold(parseFloat(e.target.value) || 0.9)}
                  className="w-24 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs font-mono text-cyan-300"
                />
                <button
                  onClick={handleApplyCorrelation}
                  disabled={loading}
                  className="flex-1 rounded-xl bg-indigo-600/80 hover:bg-indigo-500 py-1.5 px-3 text-xs font-bold text-white transition"
                >
                  Filtrer Pairs
                </button>
              </div>
              <span className="text-[10px] text-slate-400 block">
                Supprime la variable la moins corrélée à la cible dans chaque paire |r| &ge; {corrThreshold}.
              </span>
            </div>

            {/* Top K Selection */}
            <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4.5 space-y-3">
              <span className="font-bold text-xs text-white block">Sélection Top-K Mutual Information</span>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min="1"
                  max="100"
                  value={kTop}
                  onChange={(e) => setKTop(parseInt(e.target.value) || 5)}
                  className="w-24 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs font-mono text-cyan-300"
                />
                <button
                  onClick={handleApplyTopK}
                  disabled={loading || !targetColumn}
                  className="flex-1 rounded-xl bg-emerald-600/80 hover:bg-emerald-500 py-1.5 px-3 text-xs font-bold text-white transition disabled:opacity-40"
                >
                  Garder Top {kTop}
                </button>
              </div>
              <span className="text-[10px] text-slate-400 block">
                Conserve les {kTop} variables ayant la plus forte information mutuelle avec la cible.
              </span>
            </div>
          </div>

          {/* Importance Table */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4 shadow-xl">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-cyan-400" />
                Tableau d'Évaluation de l'Importance des Features ({importances.length})
              </h3>
              <span className="text-xs font-mono text-cyan-300">
                Cible : {targetColumn || "Non sélectionnée (évaluation non-supervisée)"}
              </span>
            </div>

            <div className="overflow-x-auto rounded-2xl border border-slate-800">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-900/80 font-sans font-semibold text-slate-300 border-b border-slate-800">
                  <tr>
                    <th className="py-3 px-4">Feature</th>
                    <th className="py-3 px-3">Type</th>
                    <th className="py-3 px-3 text-right">Variance</th>
                    <th className="py-3 px-3 text-right">Uniques</th>
                    <th className="py-3 px-3 text-right">Corrélation Cible</th>
                    <th className="py-3 px-3 text-right">Mutual Information</th>
                    <th className="py-3 px-4">Statut & Avis</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {importances.map((item) => (
                    <tr key={item.feature} className="hover:bg-slate-900/40 transition">
                      <td className="py-3 px-4 font-bold text-white">{item.feature}</td>
                      <td className="py-3 px-3 text-slate-400">{item.dtype}</td>
                      <td className="py-3 px-3 text-right text-cyan-300">{item.variance}</td>
                      <td className="py-3 px-3 text-right text-slate-300">{item.unique_count}</td>
                      <td className="py-3 px-3 text-right text-slate-200">
                        {item.target_correlation !== null ? item.target_correlation : "—"}
                      </td>
                      <td className="py-3 px-3 text-right font-bold text-indigo-300">
                        {item.mutual_info_score !== null ? item.mutual_info_score : "—"}
                      </td>
                      <td className="py-3 px-4 font-sans">
                        <span
                          className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                            item.recommendation === "GARDER"
                              ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                              : "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                          }`}
                        >
                          {item.recommendation}
                        </span>
                        <span className="text-[10px] text-slate-400 block mt-0.5">{item.rationale}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Subtab 2: Feature Engineering (Math & Binning) */}
      {activeSubTab === "engineering" && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Math feature generator */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Zap className="h-4 w-4 text-cyan-400" />
              Générateur d'Interactions et Ratios Mathématiques
            </h3>
            <p className="text-xs text-slate-400">
              Créez une nouvelle feature combinant deux grandeurs (ex: Ratio Revenu / Dépense).
            </p>

            <div className="space-y-3 text-xs">
              <div>
                <label className="text-slate-300 font-semibold block mb-1">Variable A (Numérateur) :</label>
                <select
                  value={colA}
                  onChange={(e) => setColA(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-cyan-300"
                >
                  {columns.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Opération Mathématique :</label>
                <select
                  value={mathOp}
                  onChange={(e) => setMathOp(e.target.value as any)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-white"
                >
                  <option value="RATIO">Ratio (A / B avec epsilon anti-division par 0)</option>
                  <option value="PRODUCT">Produit d'interaction (A * B)</option>
                  <option value="SUM">Somme combinée (A + B)</option>
                  <option value="DIFFERENCE">Différence nette (A - B)</option>
                  <option value="LOG_RATIO">Log-Ratio log(A / B)</option>
                </select>
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Variable B (Dénominateur) :</label>
                <select
                  value={colB}
                  onChange={(e) => setColB(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-cyan-300"
                >
                  {columns.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Nom de la colonne créée (optionnel) :</label>
                <input
                  type="text"
                  placeholder={`Ex: ${colA}_sur_${colB}`}
                  value={customMathName}
                  onChange={(e) => setCustomMathName(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-white"
                />
              </div>

              <button
                onClick={handleCreateMathFeature}
                disabled={loading}
                className="w-full rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 py-2.5 font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98]"
              >
                Générer la Variable Dérivée
              </button>
            </div>
          </div>

          {/* Binning */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Layers className="h-4 w-4 text-indigo-400" />
              Discrétisation & Binning de Feature Continue
            </h3>
            <p className="text-xs text-slate-400">
              Transforme une variable quantitative en classes ordinales (ex: 5 quantiles équilibrés).
            </p>

            <div className="space-y-3 text-xs">
              <div>
                <label className="text-slate-300 font-semibold block mb-1">Variable continue :</label>
                <select
                  value={binCol}
                  onChange={(e) => setBinCol(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-cyan-300"
                >
                  {columns.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Nombre d'intervalles (Bins) :</label>
                <input
                  type="number"
                  min="2"
                  max="20"
                  value={nBins}
                  onChange={(e) => setNBins(parseInt(e.target.value) || 5)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-white"
                />
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Stratégie de découpage :</label>
                <select
                  value={binStrategy}
                  onChange={(e) => setBinStrategy(e.target.value as any)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-white"
                >
                  <option value="QUANTILE">Quantiles (Effectifs égaux par classe)</option>
                  <option value="EQUAL_WIDTH">Largeur Égale (Intervalles d'amplitude constante)</option>
                </select>
              </div>

              <div className="pt-8">
                <button
                  onClick={handleBinFeature}
                  disabled={loading}
                  className="w-full rounded-xl bg-gradient-to-r from-indigo-600 to-purple-600 py-2.5 font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98]"
                >
                  Appliquer le Binning
                </button>
              </div>
            </div>
          </div>

          {/* Cyclical Encoding */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Compass className="h-4 w-4 text-emerald-400" />
              Encodage Cyclique Périodique (Sin / Cos)
            </h3>
            <p className="text-xs text-slate-400">
              Transforme une variable circulaire (heure, mois, jour) en composantes orthogonales sin/cos pour préserver la continuité périodique sans saut artificiel de valeur.
            </p>

            <div className="space-y-3 text-xs">
              <div>
                <label className="text-slate-300 font-semibold block mb-1">Variable cyclique :</label>
                <select
                  value={cyclicalCol}
                  onChange={(e) => setCyclicalCol(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-cyan-300"
                >
                  {columns.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Période du cycle (T) :</label>
                <input
                  type="number"
                  min="2"
                  value={cyclicalPeriod}
                  onChange={(e) => setCyclicalPeriod(parseFloat(e.target.value) || 12)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-white"
                  placeholder="Ex: 12 (mois), 24 (heures), 7 (jours)"
                />
                <span className="text-[10px] text-slate-500 mt-1 block">
                  Ex: 12 pour mois (1-12), 24 pour heures (0-23), 7 pour jours de la semaine (1-7).
                </span>
              </div>

              <div className="pt-2">
                <button
                  onClick={handleCyclicalEncode}
                  disabled={loading}
                  className="w-full rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 py-2.5 font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98]"
                >
                  Générer les Composantes Sin / Cos
                </button>
              </div>
            </div>
          </div>

          {/* Out-of-Fold Target Encoding */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Target className="h-4 w-4 text-amber-400" />
              Target Encoding Out-of-Fold (Anti-Leakage K-Fold)
            </h3>
            <p className="text-xs text-slate-400">
              Remplace une variable catégorielle par la moyenne régularisée de la cible calculée en K-Fold out-of-fold avec lissage m-estimate pour éliminer tout risque de data leakage.
            </p>

            <div className="space-y-3 text-xs">
              <div>
                <label className="text-slate-300 font-semibold block mb-1">Variable catégorielle à encoder :</label>
                <select
                  value={targetEncCol}
                  onChange={(e) => setTargetEncCol(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 p-2 font-mono text-cyan-300"
                >
                  {columns.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-slate-300 font-semibold block mb-1">Nombre de plis K-Fold ({targetEncSplits}) :</label>
                <input
                  type="range"
                  min="2"
                  max="10"
                  step="1"
                  value={targetEncSplits}
                  onChange={(e) => setTargetEncSplits(parseInt(e.target.value) || 5)}
                  className="w-full accent-amber-500"
                />
                <div className="flex justify-between text-[10px] text-slate-500 mt-1">
                  <span>2 plis</span>
                  <span className="text-amber-400 font-bold">{targetEncSplits} plis K-Fold</span>
                  <span>10 plis</span>
                </div>
              </div>

              <div className="rounded-xl border border-amber-500/20 bg-amber-950/20 p-2.5 text-[11px] text-amber-300">
                <span className="font-semibold">Cible supervisée :</span>{" "}
                {targetColumn ? (
                  <span className="font-mono text-amber-200">{targetColumn}</span>
                ) : (
                  <span className="text-rose-400 font-medium">Aucune cible sélectionnée dans le dataset !</span>
                )}
              </div>

              <div className="pt-2">
                <button
                  onClick={handleTargetEncode}
                  disabled={loading || !targetColumn}
                  className="w-full rounded-xl bg-gradient-to-r from-amber-600 to-orange-600 py-2.5 font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98] disabled:opacity-40"
                >
                  Appliquer le Target Encoding Out-of-Fold
                </button>
              </div>
            </div>
          </div>

          {/* Polynomial Features */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4 md:col-span-2">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Cpu className="h-4 w-4 text-violet-400" />
              Features Polynomiales & Termes Croisés d'Interaction (Degré 2)
            </h3>
            <p className="text-xs text-slate-400">
              Génère les interactions multiplicatives (x_i · x_j) et les termes quadratiques (x_i²) pour capter les non-linéarités complexes. Protection active : maximum 5 features sélectionnées.
            </p>

            <div className="space-y-4 text-xs">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <label className="text-slate-300 font-semibold">
                    Sélectionnez les variables numériques (Max 5, actuelles : {selectedPolyCols.length}) :
                  </label>
                  {selectedPolyCols.length > 5 && (
                    <span className="text-rose-400 font-bold text-[11px]">
                      Veuillez désélectionner {selectedPolyCols.length - 5} colonne(s).
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
                  {columns.map((c) => (
                    <label
                      key={c}
                      className={`flex items-center gap-2 rounded-xl border p-2 text-xs font-mono cursor-pointer transition ${
                        selectedPolyCols.includes(c)
                          ? "border-violet-500/50 bg-violet-950/40 text-violet-200"
                          : "border-slate-800 bg-slate-900/40 text-slate-400"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={selectedPolyCols.includes(c)}
                        onChange={() => {
                          setSelectedPolyCols((prev) =>
                            prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c]
                          );
                        }}
                        className="accent-violet-500 rounded"
                      />
                      <span className="truncate">{c}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-slate-800">
                <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={polyInteractionOnly}
                    onChange={(e) => setPolyInteractionOnly(e.target.checked)}
                    className="accent-violet-500 rounded"
                  />
                  <span>Interactions pures uniquement (x_i · x_j, exclut les puissances x_i²)</span>
                </label>

                <button
                  onClick={handlePolynomialFeatures}
                  disabled={loading || selectedPolyCols.length === 0 || selectedPolyCols.length > 5}
                  className="rounded-xl bg-gradient-to-r from-violet-600 to-purple-600 px-6 py-2.5 font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98] disabled:opacity-40"
                >
                  Générer les Features Polynomiales ({selectedPolyCols.length} variables)
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Subtab 3: Power Transformers */}
      {activeSubTab === "transform" && (
        <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <TrendingUp className="h-4 w-4 text-cyan-400" />
            Power Transformers (Normalisation de Variance & Skewness)
          </h3>
          <p className="text-xs text-slate-400">
            Stabilisation de la variance et correction de l'asymétrie pour approcher une loi normale.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div
              onClick={() => setPowerMethod("YEO_JOHNSON")}
              className={`cursor-pointer rounded-2xl border p-4 transition ${
                powerMethod === "YEO_JOHNSON"
                  ? "border-cyan-400 bg-cyan-950/30 ring-2 ring-cyan-500/20"
                  : "border-slate-800 bg-slate-900/60"
              }`}
            >
              <div className="flex items-center justify-between text-sm font-bold text-white">
                <span>Yeo-Johnson</span>
                <input type="radio" checked={powerMethod === "YEO_JOHNSON"} onChange={() => {}} className="accent-cyan-500" />
              </div>
              <p className="text-xs text-slate-400 mt-2">
                Universel : supporte les valeurs strictement positives, nulles et négatives.
              </p>
            </div>

            <div
              onClick={() => setPowerMethod("BOX_COX")}
              className={`cursor-pointer rounded-2xl border p-4 transition ${
                powerMethod === "BOX_COX"
                  ? "border-cyan-400 bg-cyan-950/30 ring-2 ring-cyan-500/20"
                  : "border-slate-800 bg-slate-900/60"
              }`}
            >
              <div className="flex items-center justify-between text-sm font-bold text-white">
                <span>Box-Cox (x &gt; 0)</span>
                <input type="radio" checked={powerMethod === "BOX_COX"} onChange={() => {}} className="accent-cyan-500" />
              </div>
              <p className="text-xs text-slate-400 mt-2">
                Classique : requiert impérativement des valeurs strictement positives.
              </p>
            </div>

            <div
              onClick={() => setPowerMethod("SQRT")}
              className={`cursor-pointer rounded-2xl border p-4 transition ${
                powerMethod === "SQRT"
                  ? "border-cyan-400 bg-cyan-950/30 ring-2 ring-cyan-500/20"
                  : "border-slate-800 bg-slate-900/60"
              }`}
            >
              <div className="flex items-center justify-between text-sm font-bold text-white">
                <span>Racine Carrée (SQRT)</span>
                <input type="radio" checked={powerMethod === "SQRT"} onChange={() => {}} className="accent-cyan-500" />
              </div>
              <p className="text-xs text-slate-400 mt-2">
                Modérée : stabilise les données de comptage (x &ge; 0).
              </p>
            </div>
          </div>

          <div className="space-y-2 pt-2">
            <span className="text-xs font-semibold text-slate-300 block">Sélectionnez les variables à transformer :</span>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
              {columns.map((c) => (
                <label
                  key={c}
                  className={`flex items-center gap-2 rounded-xl border p-2 text-xs font-mono cursor-pointer transition ${
                    selectedPowerCols.includes(c)
                      ? "border-cyan-500/50 bg-cyan-950/40 text-cyan-200"
                      : "border-slate-800 bg-slate-900/40 text-slate-400"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selectedPowerCols.includes(c)}
                    onChange={() => {
                      setSelectedPowerCols((prev) =>
                        prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c]
                      );
                    }}
                    className="accent-cyan-500 rounded"
                  />
                  <span className="truncate">{c}</span>
                </label>
              ))}
            </div>
          </div>

          <button
            onClick={handlePowerTransform}
            disabled={loading || selectedPowerCols.length === 0}
            className="w-full rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 py-2.5 font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98] disabled:opacity-40"
          >
            Exécuter la Transformation {powerMethod}
          </button>
        </div>
      )}
    </div>
  );
};

