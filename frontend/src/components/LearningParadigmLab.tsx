import React, { useState, useEffect, useCallback } from "react";
import {
  BrainCircuit,
  Target,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  HelpCircle,
  TrendingUp,
  Scale,
  RefreshCw,
  Layers,
  ArrowRight,
  ShieldCheck,
} from "lucide-react";
import { LearningParadigmAnalysis, CandidateTarget } from "../types";
import * as api from "../api";

interface LearningParadigmLabProps {
  sessionId: string;
  onRefreshSession?: () => Promise<void>;
  onNavigateToTab?: (tabId: string) => void;
  showNotification?: (type: "success" | "error", message: string) => void;
}

export const LearningParadigmLab: React.FC<LearningParadigmLabProps> = ({
  sessionId,
  onRefreshSession,
  onNavigateToTab,
  showNotification,
}) => {
  const [analysis, setAnalysis] = useState<LearningParadigmAnalysis | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Selected state
  const [selectedParadigm, setSelectedParadigm] = useState<string>("SUPERVISED_CLASSIFICATION");
  const [selectedSubtask, setSelectedSubtask] = useState<string>("BINARY_CLASSIFICATION");
  const [selectedTarget, setSelectedTarget] = useState<string | null>(null);

  const fetchAnalysis = useCallback(async () => {
    if (!sessionId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getLearningParadigm(sessionId);
      setAnalysis(res.analysis);
      setSelectedParadigm(res.analysis.active_paradigm || res.analysis.recommended_paradigm);
      setSelectedSubtask(res.analysis.recommended_subtask);
      setSelectedTarget(res.analysis.active_target || res.analysis.recommended_target);
    } catch (err: any) {
      setError(err.message || "Échec du chargement de l'analyse du paradigme.");
    } finally {
      setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    fetchAnalysis();
  }, [fetchAnalysis]);

  const handleApply = async () => {
    if (!sessionId) return;
    setSaving(true);
    setError(null);
    try {
      await api.setLearningParadigm(
        sessionId,
        selectedParadigm,
        selectedSubtask,
        selectedParadigm === "UNSUPERVISED" ? null : selectedTarget
      );
      if (showNotification) {
        showNotification("success", "Paradigme d'apprentissage configuré avec succès !");
      }
      if (onRefreshSession) {
        await onRefreshSession();
      }
      await fetchAnalysis();
    } catch (err: any) {
      setError(err.message || "Impossible d'appliquer le paradigme.");
      if (showNotification) {
        showNotification("error", err.message);
      }
    } finally {
      setSaving(false);
    }
  };

  if (loading && !analysis) {
    return (
      <div className="flex h-72 items-center justify-center text-slate-400">
        <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
        <span>Analyse cognitive du paradigme et scoring des cibles...</span>
      </div>
    );
  }

  const isSupervised = selectedParadigm !== "UNSUPERVISED";

  return (
    <div className="space-y-6">
      {/* 1. Header & Rationale Banner */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="space-y-1">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 text-white shadow-md shadow-cyan-500/20">
                <BrainCircuit className="h-5 w-5" />
              </div>
              <h2 className="text-xl font-bold tracking-tight text-white">
                Learning Paradigm Intelligence
              </h2>
              <span className="rounded-full border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
                Décision & Orientation ML
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Détection automatique du paradigme d'apprentissage (Supervisé vs Non-Supervisé)
              et classement probant des cibles par scoring multi-factoriel explicable.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={handleApply}
              disabled={saving}
              className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-5 py-2.5 text-xs font-bold text-white shadow-lg shadow-cyan-500/20 transition hover:brightness-110 active:scale-[0.98] disabled:opacity-50"
            >
              {saving ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin" />
                  <span>Enregistrement...</span>
                </>
              ) : (
                <>
                  <CheckCircle2 className="h-4 w-4" />
                  <span>Confirmer la Configuration</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Explainable Rationale Box */}
        {analysis?.rationale && (
          <div className="mt-4 rounded-2xl border border-cyan-500/30 bg-cyan-950/20 p-4 text-xs text-slate-200">
            <div className="flex items-center justify-between pb-1 font-bold text-cyan-300">
              <span className="flex items-center gap-1.5">
                <Sparkles className="h-4 w-4 text-cyan-400" />
                Diagnostic Cognitif Automatique
              </span>
              <span className="font-mono text-[11px] text-cyan-400/80">
                Indice de confiance : {Math.round(analysis.confidence * 100)}%
              </span>
            </div>
            <p className="mt-1 leading-relaxed text-slate-300">{analysis.rationale}</p>
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* 2. Paradigm Selector Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Classification */}
        <div
          onClick={() => {
            setSelectedParadigm("SUPERVISED_CLASSIFICATION");
            setSelectedSubtask("BINARY_CLASSIFICATION");
          }}
          className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 ${
            selectedParadigm === "SUPERVISED_CLASSIFICATION"
              ? "border-cyan-500 bg-cyan-950/30 ring-2 ring-cyan-500/20 shadow-lg"
              : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-sm font-bold text-white">Apprentissage Supervisé (Classification)</span>
            <input
              type="radio"
              checked={selectedParadigm === "SUPERVISED_CLASSIFICATION"}
              onChange={() => setSelectedParadigm("SUPERVISED_CLASSIFICATION")}
              className="accent-cyan-500 h-4 w-4"
            />
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Prédit une variable cible discrète ou catégorielle. Active l'évaluation du déséquilibre
            de classe et le laboratoire de rééchantillonnage (SMOTE, ROS, RUS).
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            <span className="rounded bg-cyan-500/20 px-2 py-0.5 text-[10px] font-mono text-cyan-300">
              Métriques : ROC-AUC, F1, Recall
            </span>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-slate-300">
              Stratification activée
            </span>
          </div>
        </div>

        {/* Regression */}
        <div
          onClick={() => {
            setSelectedParadigm("SUPERVISED_REGRESSION");
            setSelectedSubtask("REGRESSION");
          }}
          className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 ${
            selectedParadigm === "SUPERVISED_REGRESSION"
              ? "border-cyan-500 bg-cyan-950/30 ring-2 ring-cyan-500/20 shadow-lg"
              : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-sm font-bold text-white">Apprentissage Supervisé (Régression)</span>
            <input
              type="radio"
              checked={selectedParadigm === "SUPERVISED_REGRESSION"}
              onChange={() => setSelectedParadigm("SUPERVISED_REGRESSION")}
              className="accent-cyan-500 h-4 w-4"
            />
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Prédit une grandeur numérique quantitative continue (prix, durée, score).
            Désactive le rééquilibrage de classes pour éviter les interpolations catégorielles erronées.
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            <span className="rounded bg-blue-500/20 px-2 py-0.5 text-[10px] font-mono text-blue-300">
              Métriques : RMSE, MAE, R²
            </span>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-slate-300">
              Pas de SMOTE
            </span>
          </div>
        </div>

        {/* Unsupervised */}
        <div
          onClick={() => {
            setSelectedParadigm("UNSUPERVISED");
            setSelectedSubtask("CLUSTERING");
            setSelectedTarget(null);
          }}
          className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 ${
            selectedParadigm === "UNSUPERVISED"
              ? "border-cyan-500 bg-cyan-950/30 ring-2 ring-cyan-500/20 shadow-lg"
              : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-sm font-bold text-white">Apprentissage Non-Supervisé</span>
            <input
              type="radio"
              checked={selectedParadigm === "UNSUPERVISED"}
              onChange={() => setSelectedParadigm("UNSUPERVISED")}
              className="accent-cyan-500 h-4 w-4"
            />
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Aucune variable cible requise. Orienté vers le partitionnement (Clustering K-Means/DBSCAN),
            la réduction de dimension (ACP/PCA, UMAP) ou la détection d'anomalies (Isolation Forest).
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            <span className="rounded bg-purple-500/20 px-2 py-0.5 text-[10px] font-mono text-purple-300">
              Silhouette, Davies-Bouldin
            </span>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-slate-300">
              Cible libre
            </span>
          </div>
        </div>
      </div>

      {/* 3. Candidate Target Ranking & Evidence Breakdown */}
      {isSupervised && analysis && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Target className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-bold text-white">
                Sélection de la Variable Cible (Target Column)
              </h3>
            </div>
            <span className="text-xs text-slate-400">
              Classées par score de pertinence prédictive [0.0 - 1.0]
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {analysis.candidate_targets.map((cand) => {
              const isSelected = selectedTarget === cand.column;
              return (
                <div
                  key={cand.column}
                  onClick={() => {
                    setSelectedTarget(cand.column);
                    setSelectedSubtask(cand.suggested_subtask);
                  }}
                  className={`cursor-pointer rounded-2xl border p-4 transition-all space-y-3 relative ${
                    isSelected
                      ? "border-cyan-400 bg-cyan-950/40 ring-2 ring-cyan-500/30 shadow-lg"
                      : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:bg-slate-900/80"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 truncate">
                      <input
                        type="radio"
                        checked={isSelected}
                        onChange={() => {
                          setSelectedTarget(cand.column);
                          setSelectedSubtask(cand.suggested_subtask);
                        }}
                        className="accent-cyan-500 h-4 w-4"
                      />
                      <span className="font-mono font-bold text-sm text-white truncate">
                        {cand.column}
                      </span>
                    </div>

                    <span
                      className={`rounded-md px-2 py-0.5 text-xs font-mono font-bold ${
                        cand.target_score >= 0.70
                          ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                          : cand.target_score >= 0.40
                          ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30"
                          : "bg-slate-800 text-slate-400"
                      }`}
                    >
                      Score : {cand.target_score}
                    </span>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-slate-400 border-t border-slate-800/80 pt-2">
                    <span>Type : <code className="text-slate-300">{cand.dtype}</code></span>
                    <span>{cand.unique_count} modalité(s)</span>
                    <span>{cand.missing_pct}% NaNs</span>
                  </div>

                  {/* Evidence factors breakdown */}
                  <div className="space-y-1 text-[10px]">
                    {cand.evidence.map((ev, i) => (
                      <div
                        key={i}
                        className={`flex items-start justify-between rounded px-1.5 py-0.5 ${
                          ev.weight > 0 ? "text-slate-300 bg-slate-950/40" : "text-rose-300 bg-rose-950/30"
                        }`}
                      >
                        <span className="leading-snug pr-1 text-[10px]">{ev.detail}</span>
                        <span className="font-mono font-semibold ml-1">
                          {ev.weight > 0 ? `+${ev.weight}` : ev.weight}
                        </span>
                      </div>
                    ))}
                  </div>

                  <div className="rounded-lg bg-slate-950/60 p-2 text-[10px] text-cyan-300/90 font-mono">
                    Tâche suggérée : {cand.suggested_subtask}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 4. Downstream Impact Matrix */}
      <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-5 space-y-3">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-cyan-400" />
          Impact Direct du Choix du Paradigme sur le Pipeline
        </h4>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <span className="text-[10px] text-slate-400 block uppercase font-semibold">Data Balancing Lab</span>
            <span className="font-bold text-white mt-1 block">
              {selectedParadigm === "SUPERVISED_CLASSIFICATION" ? "Activé (ROS / RUS / SMOTE)" : "Désactivé (Non applicable)"}
            </span>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <span className="text-[10px] text-slate-400 block uppercase font-semibold">Découpage Train/Test</span>
            <span className="font-bold text-white mt-1 block">
              {isSupervised ? "Partitionnement étanche (80/20)" : "Dataset complet non partitionné"}
            </span>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <span className="text-[10px] text-slate-400 block uppercase font-semibold">Stratification</span>
            <span className="font-bold text-white mt-1 block">
              {selectedSubtask.includes("CLASSIFICATION") ? "Stratifiée par classe" : "Aléatoire uniforme"}
            </span>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <span className="text-[10px] text-slate-400 block uppercase font-semibold">Cible Actuelle</span>
            <span className="font-mono font-bold text-cyan-300 mt-1 block truncate">
              {selectedTarget || "Aucune (Mode Non-Supervisé)"}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

