import React, { useState, useEffect, useCallback } from "react";
import {
  Scale,
  ShieldCheck,
  AlertCircle,
  Info,
  Sparkles,
  Sliders,
  CheckCircle2,
  RefreshCw,
  Play,
  ArrowRight,
  TrendingUp,
  Cpu,
  Layers,
  HelpCircle,
} from "lucide-react";
import {
  BalancingStatus,
  BalancingPreview,
  BalancingResult,
} from "../types";
import * as api from "../api";

interface BalancingLabProps {
  sessionId: string;
  onRefreshSession?: () => Promise<void>;
  onNavigateToMLSplit?: () => void;
  showNotification?: (type: "success" | "error", message: string) => void;
}

export const BalancingLab: React.FC<BalancingLabProps> = ({
  sessionId,
  onRefreshSession,
  onNavigateToMLSplit,
  showNotification,
}) => {
  // State
  const [status, setStatus] = useState<BalancingStatus | null>(null);
  const [loadingStatus, setLoadingStatus] = useState<boolean>(true);
  const [method, setMethod] = useState<"ROS" | "RUS" | "SMOTE" | "SMOTENC">("SMOTE");
  const [samplingStrategy, setSamplingStrategy] = useState<number>(1.0);
  const [kNeighbors, setKNeighbors] = useState<number>(5);
  const [randomState, setRandomState] = useState<number>(42);
  const [selectedCategoricalFeatures, setSelectedCategoricalFeatures] = useState<string[]>([]);

  const [preview, setPreview] = useState<BalancingPreview | null>(null);
  const [loadingPreview, setLoadingPreview] = useState<boolean>(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [loadingApply, setLoadingApply] = useState<boolean>(false);
  const [applyResult, setApplyResult] = useState<BalancingResult | null>(null);
  const [generalError, setGeneralError] = useState<string | null>(null);

  // Fetch status
  const fetchStatus = useCallback(async () => {
    if (!sessionId) return;
    setLoadingStatus(true);
    setGeneralError(null);
    try {
      const data = await api.getBalancingStatus(sessionId);
      setStatus(data);
      if (data.categorical_columns && data.categorical_columns.length > 0) {
        setSelectedCategoricalFeatures((prev) => (prev.length === 0 ? data.categorical_columns || [] : prev));
      }
      // Auto-fallback if SMOTE is blocked and user currently selected SMOTE
      if (!data.ready_for_smote && method === "SMOTE" && data.has_split) {
        if (data.ready_for_smotenc) {
          setMethod("SMOTENC");
        } else {
          setMethod("ROS");
        }
      }
    } catch (err: any) {
      setGeneralError(err.message || "Impossible de charger le statut de rééquilibrage");
    } finally {
      setLoadingStatus(false);
    }
  }, [sessionId, method]);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  // Fetch Preview whenever parameters change
  const fetchPreview = useCallback(async () => {
    if (!sessionId || !status?.has_split) return;
    setLoadingPreview(true);
    setPreviewError(null);
    try {
      const prev = await api.previewBalancing(
        sessionId,
        method,
        samplingStrategy,
        kNeighbors,
        method === "SMOTENC" ? selectedCategoricalFeatures : undefined
      );
      setPreview(prev);
    } catch (err: any) {
      setPreviewError(err.message || "Échec de la prévisualisation");
    } finally {
      setLoadingPreview(false);
    }
  }, [sessionId, status?.has_split, method, samplingStrategy, kNeighbors, selectedCategoricalFeatures]);

  useEffect(() => {
    if (status?.has_split) {
      fetchPreview();
    }
  }, [fetchPreview, status?.has_split]);

  // Apply balancing
  const handleApply = async () => {
    if (!sessionId || !status?.has_split) return;
    setLoadingApply(true);
    setGeneralError(null);
    try {
      const res = await api.applyBalancing(
        sessionId,
        method,
        samplingStrategy,
        kNeighbors,
        randomState,
        method === "SMOTENC" ? selectedCategoricalFeatures : undefined
      );
      setApplyResult(res);
      if (showNotification) {
        showNotification("success", res.message);
      }
      if (onRefreshSession) {
        await onRefreshSession();
      }
      await fetchStatus();
    } catch (err: any) {
      const msg = err.message || "Échec lors de l'application du rééquilibrage";
      setGeneralError(msg);
      if (showNotification) {
        showNotification("error", msg);
      }
    } finally {
      setLoadingApply(false);
    }
  };

  if (loadingStatus && !status) {
    return (
      <div className="flex h-72 items-center justify-center">
        <RefreshCw className="h-7 w-7 animate-spin text-blue-600" />
        <span className="ml-3 text-sm font-medium text-slate-400">
          Chargement du laboratoire de rééquilibrage...
        </span>
      </div>
    );
  }

  const dist = status?.distribution;
  const isImbalanced = dist?.is_imbalanced ?? false;

  return (
    <div className="space-y-6">
      {/* 1. Header & Scientific Integrity Guard Banner */}
      <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-6 shadow-sm">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-md shadow-indigo-500/20">
              <Scale className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              Data Balancing Lab
            </h2>
            <span className="rounded-full bg-indigo-950/30 px-2.5 py-0.5 text-xs font-semibold text-indigo-300 border border-indigo-500/20">
              ROS • RUS • SMOTE • SMOTENC
            </span>
          </div>
          <p className="text-xs text-slate-500">
            Laboratoire de rééchantillonnage scientifique pour apprentissage supervisé.
            Garantit l'absence totale de fuite de données (<span className="font-semibold text-slate-300">Zero Data Leakage</span>).
          </p>
        </div>

        {/* Badges and Shortcuts */}
        <div className="flex flex-wrap items-center gap-2">
          {status?.has_split ? (
            <div className="flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-3 py-1.5 text-xs font-semibold text-emerald-300 shadow-sm">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              <span>Train Partition Only (Anti-Leakage Actif)</span>
            </div>
          ) : (
            <div className="flex items-center gap-2">
              <span className="flex items-center gap-1.5 rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-1.5 text-xs font-semibold text-amber-300">
                <AlertCircle className="h-4 w-4 text-amber-600" />
                Train/Test Split requis
              </span>
              {onNavigateToMLSplit && (
                <button
                  onClick={onNavigateToMLSplit}
                  className="flex items-center gap-1 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white shadow hover:bg-blue-700 transition"
                >
                  Effectuer le Split (Étape 8)
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}

          {status?.has_pipeline && (
            <div className="flex items-center gap-1 rounded-lg border border-blue-500/30 bg-blue-950/30 px-3 py-1.5 text-xs font-medium text-blue-300">
              <Cpu className="h-3.5 w-3.5 text-blue-600" />
              <span>Pipeline normalisé actif (Scaled Features)</span>
            </div>
          )}
        </div>
      </div>

      {/* General Error Banner */}
      {generalError && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300 flex items-start gap-2.5">
          <AlertCircle className="h-4 w-4 text-rose-600 mt-0.5 shrink-0" />
          <div>
            <span className="font-bold">Erreur : </span>
            {generalError}
          </div>
        </div>
      )}

      {/* Warning if no split */}
      {!status?.has_split && (
        <div className="rounded-2xl border border-amber-500/30 bg-amber-950/30 p-6 space-y-3">
          <div className="flex items-start gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-950/300 text-white shrink-0">
              <AlertCircle className="h-5 w-5" />
            </div>
            <div className="space-y-1">
              <h3 className="text-sm font-bold text-amber-300">
                Règle Méthodologique Fondamentale : Aucun Rééquilibrage Avant le Partitionnement
              </h3>
              <p className="text-xs text-amber-300 leading-relaxed">
                Appliquer un rééchantillonnage (qu'il soit par duplication ROS ou génération synthétique SMOTE)
                sur l'ensemble du dataset avant le découpage Train/Test est une erreur de modélisation critique appelée{" "}
                <strong className="underline">Data Leakage (fuite de données)</strong>. Les points synthétiques
                se retrouveraient à la fois dans le jeu d'entraînement et dans le jeu de test, faussant irrémédiablement
                l'évaluation de la performance réelle.
              </p>
              <div className="pt-2">
                {onNavigateToMLSplit && (
                  <button
                    onClick={onNavigateToMLSplit}
                    className="inline-flex items-center gap-2 rounded-lg bg-amber-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-amber-700 transition"
                  >
                    Aller à l'Étape 8 (Préparation ML & Split)
                    <ArrowRight className="h-4 w-4" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 2. Target Variable & Initial Class Distribution Card */}
      {status?.has_split && dist && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Diagnostic overview */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4 shadow-sm">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                Variable Cible ({status.target_column})
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                  isImbalanced
                    ? "bg-rose-950/30 text-rose-400 border border-rose-500/30"
                    : "bg-emerald-950/30 text-emerald-400 border border-emerald-500/30"
                }`}
              >
                {isImbalanced ? "Déséquilibré" : "Équilibré"}
              </span>
            </div>

            <div className="space-y-2">
              <div className="flex items-baseline justify-between">
                <span className="text-2xl font-black text-white">
                  {dist.imbalance_ratio}:1
                </span>
                <span className="text-xs text-slate-500">Ratio Majoritaire / Minoritaire</span>
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                {isImbalanced ? (
                  <>
                    La classe majoritaire <code className="font-semibold text-white">"{dist.majority_class}"</code> est{" "}
                    <strong>{dist.imbalance_ratio} fois</strong> plus fréquente que la classe minoritaire{" "}
                    <code className="font-semibold text-white">"{dist.minority_class}"</code> dans le Train Set.
                  </>
                ) : (
                  "Les classes sont harmonieusement réparties dans la partition d'entraînement."
                )}
              </p>
            </div>

            <div className="border-t border-slate-800/60 pt-3 space-y-1.5 text-xs text-slate-400">
              <div className="flex justify-between">
                <span className="text-slate-500">Total Train :</span>
                <span className="font-semibold text-white">{dist.total_samples} observations</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Nombre de classes :</span>
                <span className="font-semibold text-white">{dist.n_classes}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Statut Rééquilibrage :</span>
                <span className="font-semibold text-indigo-600">
                  {status.is_already_resampled ? `Appliqué (${status.resampled_method})` : "Non appliqué"}
                </span>
              </div>
            </div>
          </div>

          {/* Detailed Class Bars */}
          <div className="lg:col-span-2 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-3 shadow-sm flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between pb-2 border-b border-slate-800/60">
                <h3 className="text-sm font-bold text-white">
                  Répartition Initiale des Classes dans Train (X_train, y_train)
                </h3>
                <span className="text-xs text-slate-400">Effectifs réels</span>
              </div>

              <div className="mt-4 space-y-3.5">
                {Object.entries(dist.counts).map(([clsLabel, cnt]) => {
                  const pct = dist.percentages[clsLabel] ?? 0;
                  const isMaj = String(clsLabel) === String(dist.majority_class);
                  const isMin = String(clsLabel) === String(dist.minority_class);

                  return (
                    <div key={clsLabel} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-white font-mono">Classe {clsLabel}</span>
                          {isMaj && (
                            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold text-slate-300">
                              Majoritaire
                            </span>
                          )}
                          {isMin && (
                            <span className="rounded bg-rose-950/30 px-1.5 py-0.5 text-[10px] font-semibold text-rose-400 border border-rose-500/30">
                              Minoritaire
                            </span>
                          )}
                        </div>
                        <div className="flex items-center gap-2 font-mono">
                          <span className="font-semibold text-slate-200">{cnt} obs</span>
                          <span className="text-slate-400">({pct}%)</span>
                        </div>
                      </div>

                      {/* Progress bar */}
                      <div className="h-2.5 w-full rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${
                            isMin
                              ? "bg-rose-950/300"
                              : isMaj
                              ? "bg-indigo-600"
                              : "bg-blue-400"
                          }`}
                          style={{ width: `${Math.min(100, Math.max(5, pct))}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="rounded-xl bg-slate-800/50 p-2.5 text-[11px] text-slate-500 flex items-center justify-between">
              <span>Rappel : La partition Test (X_test, y_test) reste strictement intacte pour l'évaluation.</span>
              <ShieldCheck className="h-4 w-4 text-emerald-600 shrink-0 ml-2" />
            </div>
          </div>
        </div>
      )}

      {/* 3. Method Selection Cards */}
      {status?.has_split && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-white">
              1. Choix de l'Algorithme de Rééquilibrage
            </h3>
            <span className="text-xs text-slate-500">Sélectionnez la technique adaptée à vos contraintes de données</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {/* ROS Card */}
            <div
              onClick={() => setMethod("ROS")}
              className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 relative ${
                method === "ROS"
                  ? "border-blue-600 bg-blue-950/30 ring-2 ring-blue-500/20 shadow-md"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:shadow-sm"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-sm text-white">Random Over-Sampling (ROS)</span>
                <input
                  type="radio"
                  name="method"
                  checked={method === "ROS"}
                  onChange={() => setMethod("ROS")}
                  className="h-4 w-4 text-blue-600"
                />
              </div>

              <div className="flex flex-wrap gap-1">
                <span className="rounded bg-blue-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-blue-300">
                  Sur-échantillonnage
                </span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                  Avec remise
                </span>
              </div>

              <p className="text-xs text-slate-400 leading-relaxed">
                Duplique aléatoirement des observations de la classe minoritaire avec remise jusqu'à atteindre l'équilibre désiré.
              </p>

              <div className="border-t border-slate-800/60 pt-2 text-[11px] space-y-1">
                <div className="text-emerald-400 font-medium">✓ Ne perd aucune information d'origine</div>
                <div className="text-amber-700">⚠ Risque d'overfitting sur doublons</div>
              </div>
            </div>

            {/* RUS Card */}
            <div
              onClick={() => setMethod("RUS")}
              className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 relative ${
                method === "RUS"
                  ? "border-blue-600 bg-blue-950/30 ring-2 ring-blue-500/20 shadow-md"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:shadow-sm"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-sm text-white">Random Under-Sampling (RUS)</span>
                <input
                  type="radio"
                  name="method"
                  checked={method === "RUS"}
                  onChange={() => setMethod("RUS")}
                  className="h-4 w-4 text-blue-600"
                />
              </div>

              <div className="flex flex-wrap gap-1">
                <span className="rounded bg-purple-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-purple-300">
                  Sous-échantillonnage
                </span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                  Sans remise
                </span>
              </div>

              <p className="text-xs text-slate-400 leading-relaxed">
                Supprime aléatoirement des observations de la classe majoritaire pour abaisser sa taille au niveau cible.
              </p>

              <div className="border-t border-slate-800/60 pt-2 text-[11px] space-y-1">
                <div className="text-emerald-400 font-medium">✓ Réduit considérablement le temps d'entraînement</div>
                <div className="text-rose-400">⚠ Perte potentielle d'informations utiles</div>
              </div>
            </div>

            {/* SMOTE Card */}
            <div
              onClick={() => {
                if (status.ready_for_smote) {
                  setMethod("SMOTE");
                }
              }}
              className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 relative ${
                !status.ready_for_smote
                  ? "opacity-60 bg-slate-800/50 border-dashed border-slate-700 cursor-not-allowed"
                  : method === "SMOTE"
                  ? "border-blue-600 bg-blue-950/30 ring-2 ring-blue-500/20 shadow-md"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:shadow-sm"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <span className="font-bold text-sm text-white">SMOTE (Numérique)</span>
                  <Sparkles className="h-4 w-4 text-amber-500" />
                </div>
                <input
                  type="radio"
                  name="method"
                  checked={method === "SMOTE"}
                  disabled={!status.ready_for_smote}
                  onChange={() => setMethod("SMOTE")}
                  className="h-4 w-4 text-blue-600"
                />
              </div>

              <div className="flex flex-wrap gap-1">
                <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                  Standard Académique
                </span>
                <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                  Interpolation Convexe
                </span>
              </div>

              <p className="text-xs text-slate-400 leading-relaxed">
                Génère des observations synthétiques le long des segments reliant les $k$ plus proches voisins
                (<code className="text-[10px] bg-slate-800 px-1 py-0.5 rounded">x_new = x_i + λ(x_j - x_i)</code>).
              </p>

              <div className="border-t border-slate-800/60 pt-2 text-[11px] space-y-1">
                <div className="text-emerald-400 font-medium">✓ Frontière de décision lissée</div>
                {status.ready_for_smote ? (
                  <div className="text-blue-400">Prêt à l'emploi (Features 100% numériques)</div>
                ) : (
                  <div className="text-rose-400 font-medium">
                    Bloqué : {status.smote_blocking_reasons[0] ?? "Préalables requis"}
                  </div>
                )}
              </div>
            </div>

            {/* SMOTENC Card */}
            <div
              onClick={() => {
                if (status.ready_for_smotenc) {
                  setMethod("SMOTENC");
                }
              }}
              className={`cursor-pointer rounded-2xl border p-5 transition-all space-y-3 relative ${
                !status.ready_for_smotenc
                  ? "opacity-60 bg-slate-800/50 border-dashed border-slate-700 cursor-not-allowed"
                  : method === "SMOTENC"
                  ? "border-indigo-600 bg-indigo-950/30 ring-2 ring-indigo-500/20 shadow-md"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:shadow-sm"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <span className="font-bold text-sm text-white">SMOTENC (Mixte)</span>
                  <Layers className="h-4 w-4 text-indigo-400" />
                </div>
                <input
                  type="radio"
                  name="method"
                  checked={method === "SMOTENC"}
                  disabled={!status.ready_for_smotenc}
                  onChange={() => setMethod("SMOTENC")}
                  className="h-4 w-4 text-indigo-600"
                />
              </div>

              <div className="flex flex-wrap gap-1">
                <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-300">
                  Numérique + Catégoriel
                </span>
                <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300">
                  k-NN & Médiane / Mode
                </span>
              </div>

              <p className="text-xs text-slate-400 leading-relaxed">
                Extension de SMOTE conçue pour datasets mixtes : interpole les variables continues et assigne le mode le plus fréquent aux variables catégorielles.
              </p>

              <div className="border-t border-slate-800/60 pt-2 text-[11px] space-y-1">
                <div className="text-emerald-400 font-medium">✓ Support natif des colonnes catégorielles</div>
                {status.ready_for_smotenc ? (
                  <div className="text-indigo-400">Prêt à l'emploi (Features mixtes validées)</div>
                ) : (
                  <div className="text-rose-400 font-medium">
                    Bloqué : {status.smotenc_blocking_reasons?.[0] ?? "Préalables requis"}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 4. Hyperparameter Controls & Live Preview */}
      {status?.has_split && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Controls Column (5 cols) */}
          <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-5 shadow-sm">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800/60">
              <div className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-blue-600" />
                <h3 className="text-sm font-bold text-white">2. Configuration des Paramètres</h3>
              </div>
              <span className="text-[11px] font-mono text-slate-400">Méthode: {method}</span>
            </div>

            {/* Sampling strategy slider */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label className="font-semibold text-slate-300 flex items-center gap-1">
                  Ratio Cible (sampling_strategy α)
                  <span className="text-slate-400 font-normal">:</span>
                </label>
                <span className="rounded bg-indigo-950/30 px-2 py-0.5 font-mono font-bold text-indigo-300 text-xs">
                  {samplingStrategy.toFixed(2)} ({Math.round(samplingStrategy * 100)}%)
                </span>
              </div>

              <input
                type="range"
                min="0.10"
                max="1.00"
                step="0.05"
                value={samplingStrategy}
                onChange={(e) => setSamplingStrategy(parseFloat(e.target.value))}
                className="w-full accent-blue-600 cursor-pointer"
              />

              <div className="flex justify-between text-[10px] text-slate-400">
                <span>0.10 (Léger ajustement)</span>
                <span>0.50 (Ratio 2:1)</span>
                <span>1.00 (Parité Parfaite 50/50)</span>
              </div>

              <p className="text-[11px] text-slate-500 italic">
                {samplingStrategy === 1.0
                  ? "Parité complète : les classes minoritaires atteindront 100% de la taille de la classe de référence."
                  : `Rééquilibrage partiel : les classes cibles atteindront au moins ${Math.round(samplingStrategy * 100)}% de la classe de référence.`}
              </p>
            </div>

            {/* Categorical Features Selector for SMOTENC */}
            {method === "SMOTENC" && (
              <div className="space-y-3 border-t border-slate-800/60 pt-3">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                    <Layers className="h-3.5 w-3.5 text-indigo-400" />
                    <span>Variables Catégorielles pour SMOTENC :</span>
                  </label>
                  <span className="text-[11px] font-mono text-indigo-300 bg-indigo-950/40 px-2 py-0.5 rounded border border-indigo-500/20">
                    {selectedCategoricalFeatures.length} / {status.categorical_columns?.length || 0} sélectionnée(s)
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedCategoricalFeatures(status.categorical_columns || [])}
                    className="text-[10px] font-semibold text-indigo-400 hover:text-indigo-300 underline"
                  >
                    Tout sélectionner
                  </button>
                  <span className="text-slate-600">•</span>
                  <button
                    type="button"
                    onClick={() => setSelectedCategoricalFeatures([])}
                    className="text-[10px] font-semibold text-slate-400 hover:text-slate-300 underline"
                  >
                    Tout désélectionner
                  </button>
                </div>

                {status.categorical_columns && status.categorical_columns.length > 0 ? (
                  <div className="max-h-40 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/40 p-2.5 space-y-1.5">
                    {status.categorical_columns.map((col) => {
                      const isSelected = selectedCategoricalFeatures.includes(col);
                      return (
                        <label
                          key={col}
                          className={`flex items-center justify-between p-1.5 rounded-lg text-xs cursor-pointer transition ${
                            isSelected
                              ? "bg-indigo-950/40 text-indigo-200 border border-indigo-500/20"
                              : "text-slate-400 hover:bg-slate-800/40"
                          }`}
                        >
                          <div className="flex items-center gap-2 truncate">
                            <input
                              type="checkbox"
                              checked={isSelected}
                              onChange={(e) => {
                                if (e.target.checked) {
                                  setSelectedCategoricalFeatures((prev) => [...prev, col]);
                                } else {
                                  setSelectedCategoricalFeatures((prev) => prev.filter((c) => c !== col));
                                }
                              }}
                              className="rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500 h-3.5 w-3.5"
                            />
                            <span className="font-mono text-[11px] truncate">{col}</span>
                          </div>
                          <span className="text-[10px] text-slate-500 uppercase">Catégoriel</span>
                        </label>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-xs text-rose-400 bg-rose-950/20 p-2.5 rounded-xl border border-rose-500/20">
                    Aucune variable catégorielle candidate détectée dans le dataset d'entraînement.
                  </div>
                )}

                {selectedCategoricalFeatures.length === 0 && (
                  <div className="text-[11px] text-rose-400 flex items-center gap-1.5">
                    <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                    <span>Sélectionnez au moins une colonne catégorielle pour exécuter SMOTENC.</span>
                  </div>
                )}
              </div>
            )}

            {/* k-Neighbors slider (SMOTE and SMOTENC) */}
            {(method === "SMOTE" || method === "SMOTENC") && (
              <div className="space-y-2 border-t border-slate-800/60 pt-3">
                <div className="flex items-center justify-between text-xs">
                  <label className="font-semibold text-slate-300 flex items-center gap-1">
                    Voisins k-NN (k_neighbors) :
                  </label>
                  <span className="rounded bg-amber-950/30 px-2 py-0.5 font-mono font-bold text-amber-700 text-xs">
                    k = {kNeighbors}
                  </span>
                </div>

                <input
                  type="range"
                  min="1"
                  max="15"
                  step="1"
                  value={kNeighbors}
                  onChange={(e) => setKNeighbors(parseInt(e.target.value, 10))}
                  className="w-full accent-amber-600 cursor-pointer"
                />

                <p className="text-[11px] text-slate-500">
                  Nombre de plus proches voisins utilisés pour l'interpolation.
                  (Garde-fou actif : si $N_{"{min}"} \le k$, le moteur clamp automatiquement à $N_{"{min}"} - 1$).
                </p>
              </div>
            )}

            {/* Random State input */}
            <div className="space-y-1.5 border-t border-slate-800/60 pt-3">
              <div className="flex items-center justify-between text-xs">
                <label className="font-semibold text-slate-300">Graine Aléatoire (random_state) :</label>
                <input
                  type="number"
                  value={randomState}
                  onChange={(e) => setRandomState(parseInt(e.target.value, 10) || 0)}
                  className="w-20 rounded-lg border border-slate-700 px-2.5 py-1 text-xs font-mono text-right"
                />
              </div>
              <p className="text-[10px] text-slate-400">
                Fixe la reproductibilité exacte des tirages pour ton rapport et ta soutenance.
              </p>
            </div>

            {/* Apply Action Button */}
            <div className="border-t border-slate-800/60 pt-4 space-y-2">
              <button
                onClick={handleApply}
                disabled={
                  loadingApply ||
                  !preview?.can_apply ||
                  (method === "SMOTENC" && selectedCategoricalFeatures.length === 0)
                }
                className={`w-full flex items-center justify-center gap-2 rounded-xl py-3 px-4 text-xs font-bold text-white shadow-md transition ${
                  loadingApply ||
                  !preview?.can_apply ||
                  (method === "SMOTENC" && selectedCategoricalFeatures.length === 0)
                    ? "bg-slate-300 cursor-not-allowed shadow-none"
                    : "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-500/25 active:scale-[0.99]"
                }`}
              >
                {loadingApply ? (
                  <>
                    <RefreshCw className="h-4 w-4 animate-spin" />
                    <span>Exécution du rééquilibrage sur Train...</span>
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4 fill-white" />
                    <span>Appliquer {method} sur Train (Zero Leakage)</span>
                  </>
                )}
              </button>

              {status.is_already_resampled && (
                <div className="text-center text-[11px] text-amber-700 font-medium">
                  ℹ Attention : un rééquilibrage ({status.resampled_method}) a déjà été exécuté. Une nouvelle application écrasera la précédente version dans X_train_resampled.
                </div>
              )}
            </div>
          </div>

          {/* Live Preview Column (7 cols) */}
          <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4 shadow-sm flex flex-col justify-between">
            <div className="space-y-3">
              <div className="flex items-center justify-between pb-2 border-b border-slate-800/60">
                <div className="flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-emerald-600" />
                  <h3 className="text-sm font-bold text-white">
                    3. Prévisualisation Instantanée (Non-destructive)
                  </h3>
                </div>
                {loadingPreview && (
                  <span className="flex items-center gap-1 text-xs text-blue-600">
                    <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                    Calcul...
                  </span>
                )}
              </div>

              {previewError && (
                <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-3 text-xs text-rose-300">
                  {previewError}
                </div>
              )}

              {preview && (
                <div className="space-y-4">
                  {/* Summary Metric Badges */}
                  <div className="grid grid-cols-3 gap-3 text-center">
                    <div className="rounded-xl bg-slate-800/50 p-2.5 border border-slate-800/60">
                      <span className="text-[10px] text-slate-500 uppercase font-semibold">Taille Train</span>
                      <div className="text-sm font-bold text-white">
                        {preview.initial_distribution.total_samples} → {preview.simulated_distribution.total_samples}
                      </div>
                      <span className="text-[10px] text-indigo-600 font-medium">
                        {preview.net_change >= 0 ? `+${preview.net_change}` : preview.net_change} obs
                      </span>
                    </div>

                    <div className="rounded-xl bg-slate-800/50 p-2.5 border border-slate-800/60">
                      <span className="text-[10px] text-slate-500 uppercase font-semibold">Ratio Imbalance</span>
                      <div className="text-sm font-bold text-white">
                        {preview.initial_distribution.imbalance_ratio}:1 →{" "}
                        <span className="text-emerald-600">{preview.simulated_distribution.imbalance_ratio}:1</span>
                      </div>
                      <span className="text-[10px] text-emerald-600 font-medium">
                        {preview.simulated_distribution.imbalance_ratio <= 1.2 ? "Équilibre Optimal" : "Réduit"}
                      </span>
                    </div>

                    <div className="rounded-xl bg-slate-800/50 p-2.5 border border-slate-800/60">
                      <span className="text-[10px] text-slate-500 uppercase font-semibold">Impact Partition</span>
                      <div className="text-sm font-bold text-white">
                        {method === "RUS" ? "Sous-échantillonné" : "Sur-échantillonné"}
                      </div>
                      <span className="text-[10px] text-slate-500">Test: 100% Intact</span>
                    </div>
                  </div>

                  {/* Comparison Table */}
                  <div className="overflow-hidden rounded-xl border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-800/50 font-semibold text-slate-300 border-b border-slate-800">
                        <tr>
                          <th className="py-2.5 px-3">Classe</th>
                          <th className="py-2.5 px-3 text-right">Avant (Obs)</th>
                          <th className="py-2.5 px-3 text-right">Simulation (Obs)</th>
                          <th className="py-2.5 px-3 text-right">Delta (Δ)</th>
                          <th className="py-2.5 px-3 text-right">Part Finale</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 font-mono">
                        {Object.entries(preview.simulated_distribution.counts).map(([cls, newCnt]) => {
                          const oldCnt = preview.initial_distribution.counts[cls] ?? 0;
                          const delta = preview.samples_delta[cls] ?? 0;
                          const pct = preview.simulated_distribution.percentages[cls] ?? 0;

                          return (
                            <tr key={cls} className="hover:bg-slate-800/40">
                              <td className="py-2 px-3 font-sans font-bold text-white">
                                Classe {cls}
                              </td>
                              <td className="py-2 px-3 text-right text-slate-500">{oldCnt}</td>
                              <td className="py-2 px-3 text-right font-bold text-white">{newCnt}</td>
                              <td
                                className={`py-2 px-3 text-right font-bold ${
                                  delta > 0
                                    ? "text-emerald-600"
                                    : delta < 0
                                    ? "text-rose-600"
                                    : "text-slate-400"
                                }`}
                              >
                                {delta > 0 ? `+${delta}` : delta}
                              </td>
                              <td className="py-2 px-3 text-right text-slate-300">{pct}%</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {/* Can Apply Banner / Reason */}
                  {!preview.can_apply && (
                    <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-3 text-xs text-rose-300 flex items-center gap-2">
                      <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
                      <span>{preview.reason || "Impossible d'appliquer cette méthode sur ce jeu de données."}</span>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Scientific Integrity Footnote */}
            <div className="rounded-xl bg-slate-800/50 p-3 text-[11px] text-slate-400 space-y-1">
              <div className="flex items-center gap-1.5 font-bold text-slate-200">
                <Info className="h-3.5 w-3.5 text-blue-600" />
                <span>Traçabilité & Reproductibilité Académique :</span>
              </div>
              <p>
                Chaque rééquilibrage exécuté est automatiquement consigné dans le journal d'audit (Audit Trail)
                et apparaîtra sur une ligne distincte dans la feuille Excel <code>Transformation_Audit_Log</code>.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* 5. Post-Apply Confirmation Card */}
      {applyResult && (
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/30/70 p-6 space-y-4">
          <div className="flex items-start justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-white shadow-md shadow-emerald-500/20">
                <CheckCircle2 className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-base font-bold text-emerald-300">
                  {applyResult.message}
                </h3>
                <p className="text-xs text-emerald-300">
                  Le jeu d'entraînement rééquilibré est prêt et stocké dans la session ML.
                </p>
              </div>
            </div>

            <span className="rounded-full bg-emerald-500/20 px-3 py-1 text-xs font-bold text-emerald-300 border border-emerald-500/40">
              Zero Data Leakage Vérifié ✓
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
            <div className="rounded-xl bg-slate-900/60 p-3 border border-emerald-500/30">
              <span className="text-slate-500 block text-[10px] uppercase font-semibold">Taille X_train</span>
              <span className="font-mono font-bold text-white">
                {applyResult.train_shape_before[0]} → {applyResult.train_shape_after[0]} lignes
              </span>
            </div>

            <div className="rounded-xl bg-slate-900/60 p-3 border border-emerald-500/30">
              <span className="text-slate-500 block text-[10px] uppercase font-semibold">Taille X_test (Intact)</span>
              <span className="font-mono font-bold text-white">
                {applyResult.test_shape[0]} lignes × {applyResult.test_shape[1]} cols
              </span>
            </div>

            <div className="rounded-xl bg-slate-900/60 p-3 border border-emerald-500/30">
              <span className="text-slate-500 block text-[10px] uppercase font-semibold">Ratio de Déséquilibre</span>
              <span className="font-mono font-bold text-white">
                {applyResult.dist_before.imbalance_ratio}:1 → {applyResult.dist_after.imbalance_ratio}:1
              </span>
            </div>

            <div className="rounded-xl bg-slate-900/60 p-3 border border-emerald-500/30">
              <span className="text-slate-500 block text-[10px] uppercase font-semibold">Features Utilisées</span>
              <span className="font-semibold text-white truncate block">
                {applyResult.method === "SMOTENC"
                  ? `SMOTENC (Mixtes : ${applyResult.details.categorical_features?.length || 0} cat.)`
                  : applyResult.used_transformed_train
                  ? "Pipeline (Scaled & Encoded)"
                  : "Features Numériques Brutes"}
              </span>
            </div>
          </div>

          {applyResult.details?.scaling_advisory && (
            <div className="rounded-xl bg-amber-950/30 p-3 border border-amber-500/30 text-xs text-amber-300 flex items-start gap-2">
              <AlertCircle className="h-4 w-4 text-amber-600 mt-0.5 shrink-0" />
              <span>{applyResult.details.scaling_advisory}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

