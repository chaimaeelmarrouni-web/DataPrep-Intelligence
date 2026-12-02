import React, { useState, useEffect } from "react";
import {
  Binary,
  Layers,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  HelpCircle,
  Cpu,
  Hash,
  Filter,
  BarChart2,
  Target,
  ListOrdered,
  Shuffle,
  Tag,
  ArrowRight,
  Eye,
  Check,
  RotateCcw,
  ShieldCheck,
  AlertCircle,
  Database,
  Sliders,
} from "lucide-react";
import {
  EncodingMethodType,
  EncodingRecommendation,
  EncodingPreviewResponse,
  EncodingAnalysisResponse,
} from "../types";
import * as api from "../api";

interface EncodingStudioLabProps {
  sessionId: string;
  columns: string[];
  targetColumn: string | null;
  onRefreshSession?: () => Promise<void>;
  showNotification?: (type: "success" | "error", message: string) => void;
}

interface MethodInfo {
  id: EncodingMethodType;
  title: string;
  badge: string;
  icon: React.ElementType;
  description: string;
  principle: string;
  useCase: string;
  avoidCase: string;
  warning: string;
}

const METHODS_CATALOG: MethodInfo[] = [
  {
    id: "ONE_HOT",
    title: "One-Hot Encoding",
    badge: "Faible Cardinalité (K ≤ 10)",
    icon: Binary,
    description: "Projette chaque modalité sur un axe orthogonal binaire dédié (0 ou 1).",
    principle: "Crée K colonnes indicatrices sans introduire de fausse relation d'ordre entre les catégories.",
    useCase: "Variables nominales sans hiérarchie avec peu de modalités (ex: Pays, Sexe, Statut).",
    avoidCase: "Variables à forte cardinalité (ex: Code Postal, ID) sous peine d'explosion combinatoire.",
    warning: "Risque de matrice creuse (curse of dimensionality) et de multicolinéarité si drop_first=False sur modèles linéaires.",
  },
  {
    id: "ORDINAL",
    title: "Ordinal Encoding",
    badge: "Hiérarchie & Ordre Intrinsèque",
    icon: ListOrdered,
    description: "Mappe chaque catégorie à un entier selon un ordre logique ou hiérarchique explicite.",
    principle: "Attribue des entiers croissants respectant la hiérarchie qualitative (ex: Faible=0, Moyen=1, Élevé=2).",
    useCase: "Variables qualitatives ordonnées (ex: Échelle de satisfaction, Niveau d'études, Risque).",
    avoidCase: "Variables nominales pures (ex: Couleurs, Départements) car le modèle supposerait un espacement métrique arbitraire.",
    warning: "N'inventez jamais un ordre artificiel pour des données nominales : cela biaise les modèles linéaires et réseaux.",
  },
  {
    id: "BINARY",
    title: "Binary Encoding",
    badge: "Moyenne / Haute Cardinalité",
    icon: Cpu,
    description: "Convertit les catégories en entiers ordinaux, puis décompose ces entiers en bits binaires (0/1).",
    principle: "Génère ⌈log₂(K + 1)⌉ colonnes binaires. Pour 1 000 catégories, seulement 10 colonnes sont créées !",
    useCase: "Variables nominales avec 15 à 1 000 modalités distinctes (ex: Ville, Code Produit).",
    avoidCase: "Très faible cardinalité (≤ 3 classes) où One-Hot est plus lisible et interprétable.",
    warning: "Compacité maximale sans supposer d'ordre linéaire direct, mais interprétabilité directe des bits plus faible.",
  },
  {
    id: "FREQUENCY",
    title: "Frequency / Count Encoding",
    badge: "Compacité & Signal de Fréquence",
    icon: BarChart2,
    description: "Remplace chaque modalité par sa fréquence relative (proportion [0, 1]) ou son comptage d'occurrences.",
    principle: "Représente l'importance statistique et la popularité de chaque classe en 1 seule colonne numérique.",
    useCase: "Haute cardinalité où la fréquence d'apparition est corrélée avec la cible (ex: Marque, Modèle, Fournisseur).",
    avoidCase: "Deux catégories différentes ayant exactement la même fréquence recevront la même valeur encodée.",
    warning: "Peut créer des collisions si deux modalités distinctes ont une fréquence identique dans le dataset.",
  },
  {
    id: "TARGET",
    title: "Target / Mean Encoding",
    badge: "Supervisé • Anti-Leakage K-Fold",
    icon: Target,
    description: "Remplace la catégorie par la moyenne conditionnelle de la variable cible avec lissage m-estimate.",
    principle: "Calcul out-of-fold par K-Fold sur Train avec lissage Bayésien : S_c = (n_c·ȳ_c + m·μ) / (n_c + m).",
    useCase: "Apprentissage supervisé avec forte cardinalité nominale (Classification binaire ou Régression).",
    avoidCase: "Apprentissage non supervisé (sans Target) ou sur la variable Target elle-même.",
    warning: "Risque critique de Data Leakage si calculé sans validation croisée out-of-fold. Notre moteur garantit le K-Fold étanche.",
  },
  {
    id: "HASHING",
    title: "Feature Hashing (Hash Trick)",
    badge: "Très Haute Cardinalité / Streaming",
    icon: Hash,
    description: "Projette les modalités dans un nombre fixe de N buckets modulo N via une fonction de hachage déterministe.",
    principle: "Fonction hash() déterministe (MD5) avec signe alterné (+1 / -1) pour limiter le biais des collisions.",
    useCase: "Vocabulaire ouvert, streaming, catégories inconnues massives ou cardinalité extrême (> 1 000).",
    avoidCase: "Quand la réversibilité et l'interprétabilité exacte des modalités sont obligatoires (audit réglementaire).",
    warning: "Transformation irréversible : deux modalités peuvent collisionner dans le même bucket si N est trop petit.",
  },
  {
    id: "RARE_LABEL",
    title: "Rare Label Encoding",
    badge: "Regroupement & Filtrage du Bruit",
    icon: Filter,
    description: "Isole les classes majoritaires et fusionne toutes les modalités marginales sous le label 'Rare'.",
    principle: "Filtre par seuil de fréquence (< 2% ou < 5%) ou conserve uniquement le Top-K des catégories.",
    useCase: "Distributions à longue traîne (long-tail) où 80% des modalités n'apparaissent qu'une ou deux fois.",
    avoidCase: "Quand les classes rares possèdent un signal critique rare (ex: anomalies rares déjà labellisées).",
    warning: "Idéal comme étape préliminaire avant d'appliquer One-Hot ou Target Encoding sur les classes résiduelles.",
  },
  {
    id: "LEAVE_ONE_OUT",
    title: "Leave-One-Out Encoding",
    badge: "Supervisé • Régularisé par Bruit",
    icon: Shuffle,
    description: "Pour chaque observation, calcule la moyenne de la cible en excluant strictement l'observation elle-même.",
    principle: "Élimine l'auto-mémorisation en soustrayant y_i du numérateur et ajoute un bruit gaussien protecteur.",
    useCase: "Apprentissage supervisé avec forte cardinalité où K-Fold réduirait trop le volume d'échantillons par pli.",
    avoidCase: "Absence de cible supervisée ou modalité apparaissant une seule fois (n_c = 1 repli sur la moyenne globale).",
    warning: "Exige une régularisation par bruit stochastique contrôlé pour neutraliser l'apprentissage par cœur.",
  },
  {
    id: "LABEL",
    title: "Label Encoding",
    badge: "Target (y) ou Arbres GBDT",
    icon: Tag,
    description: "Convertit chaque modalité en un entier séquentiel [0, 1, ..., C-1].",
    principle: "Distinction stricte entre le mode Target (normalisation de y) et le mode Feature (X pour modèles d'arbres).",
    useCase: "Normalisation de la variable Target y pour les classifieurs scikit-learn, ou features pour XGBoost/LightGBM.",
    avoidCase: "Features explicatives destinées à des modèles linéaires, SVM ou réseaux de neurones.",
    warning: "N'encodez la Target qu'en mode Target dédié pour ne pas contaminer la matrice des prédicteurs.",
  },
];

export const EncodingStudioLab: React.FC<EncodingStudioLabProps> = ({
  sessionId,
  columns,
  targetColumn,
  onRefreshSession,
  showNotification,
}) => {
  const [loading, setLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [selectedColumn, setSelectedColumn] = useState<string>("");
  const [selectedMethod, setSelectedMethod] = useState<EncodingMethodType>("ONE_HOT");
  const [analysisData, setAnalysisData] = useState<EncodingAnalysisResponse | null>(null);
  const [previewData, setPreviewData] = useState<EncodingPreviewResponse | null>(null);

  // Method parameters state
  const [oheDropFirst, setOheDropFirst] = useState(false);
  const [ordinalOrder, setOrdinalOrder] = useState<string>("");
  const [binaryDropOriginal, setBinaryDropOriginal] = useState(true);
  const [frequencyNormalize, setFrequencyNormalize] = useState(true);
  const [frequencyDropOriginal, setFrequencyDropOriginal] = useState(false);
  const [targetSplits, setTargetSplits] = useState(5);
  const [targetSmoothing, setTargetSmoothing] = useState(10.0);
  const [hashingFeatures, setHashingFeatures] = useState(8);
  const [hashingAltSign, setHashingAltSign] = useState(true);
  const [rareMode, setRareMode] = useState<"frequency" | "top_k">("frequency");
  const [rareThreshold, setRareThreshold] = useState(0.02);
  const [rareTopK, setRareTopK] = useState(5);
  const [rareLabel, setRareLabel] = useState("Rare");
  const [looNoise, setLooNoise] = useState(0.02);
  const [looSmoothing, setLooSmoothing] = useState(1.0);
  const [labelIsTarget, setLabelIsTarget] = useState(false);

  // Fetch analysis for session
  const fetchAnalysis = async (colToSelect?: string) => {
    if (!sessionId) return;
    setAnalyzing(true);
    try {
      const res = await api.getEncodingAnalysis(sessionId);
      setAnalysisData(res);

      const targetCol = colToSelect || selectedColumn || res.categorical_columns[0] || columns[0] || "";
      setSelectedColumn(targetCol);

      if (res.analysis && res.analysis[targetCol]) {
        const rec = res.analysis[targetCol];
        setSelectedMethod(rec.recommended_method);
        // Pre-fill ordinal order if available
        if (rec.top_categories) {
          setOrdinalOrder(Object.keys(rec.top_categories).join(", "));
        }
      }
    } catch (err: any) {
      if (showNotification) showNotification("error", err.message || "Erreur d'analyse d'encodage.");
    } finally {
      setAnalyzing(false);
    }
  };

  useEffect(() => {
    fetchAnalysis();
  }, [sessionId]);

  // When column changes, update recommendation
  const handleColumnChange = (newCol: string) => {
    setSelectedColumn(newCol);
    setPreviewData(null);
    if (analysisData?.analysis && analysisData.analysis[newCol]) {
      const rec = analysisData.analysis[newCol];
      setSelectedMethod(rec.recommended_method);
      if (rec.top_categories) {
        setOrdinalOrder(Object.keys(rec.top_categories).join(", "));
      }
      setLabelIsTarget(newCol === targetColumn);
    }
  };

  // Build params payload for current method
  const buildCurrentParams = () => {
    switch (selectedMethod) {
      case "ONE_HOT":
        return { drop_first: oheDropFirst, prefix_sep: "_" };
      case "ORDINAL":
        return {
          categories_order: ordinalOrder
            ? ordinalOrder.split(",").map((s) => s.trim()).filter(Boolean)
            : undefined,
        };
      case "BINARY":
        return { drop_original: binaryDropOriginal };
      case "FREQUENCY":
        return { normalize: frequencyNormalize, drop_original: frequencyDropOriginal };
      case "TARGET":
        return {
          target_column: targetColumn || undefined,
          n_splits: targetSplits,
          smoothing: targetSmoothing,
          drop_original: false,
        };
      case "HASHING":
        return {
          n_features: hashingFeatures,
          alternate_sign: hashingAltSign,
          drop_original: true,
        };
      case "RARE_LABEL":
        return {
          mode: rareMode,
          threshold: rareThreshold,
          top_k: rareTopK,
          rare_label: rareLabel,
        };
      case "LEAVE_ONE_OUT":
        return {
          target_column: targetColumn || undefined,
          noise_level: looNoise,
          smoothing: looSmoothing,
          drop_original: false,
        };
      case "LABEL":
        return {
          is_target: labelIsTarget || selectedColumn === targetColumn,
          drop_original: true,
        };
      default:
        return {};
    }
  };

  // Preview Encoding
  const handlePreview = async () => {
    if (!sessionId || !selectedColumn) return;
    setLoading(true);
    try {
      const params = buildCurrentParams();
      const res = await api.previewEncoding(sessionId, selectedColumn, selectedMethod, params);
      setPreviewData(res);
      if (showNotification) showNotification("success", "Aperçu Avant / Après généré avec succès.");
    } catch (err: any) {
      if (showNotification) showNotification("error", err.message || "Échec de la prévisualisation.");
    } finally {
      setLoading(false);
    }
  };

  // Apply Encoding
  const handleApply = async () => {
    if (!sessionId || !selectedColumn) return;
    setLoading(true);
    try {
      const params = buildCurrentParams();
      const res = await api.applyEncoding(sessionId, selectedColumn, selectedMethod, params);
      if (showNotification) showNotification("success", res.message);
      setPreviewData(null);
      if (onRefreshSession) await onRefreshSession();
      await fetchAnalysis(selectedColumn);
    } catch (err: any) {
      if (showNotification) showNotification("error", err.message || "Échec de l'application de l'encodage.");
    } finally {
      setLoading(false);
    }
  };

  const currentRec: EncodingRecommendation | undefined =
    analysisData?.analysis ? analysisData.analysis[selectedColumn] : undefined;
  const currentMethodInfo = METHODS_CATALOG.find((m) => m.id === selectedMethod) || METHODS_CATALOG[0];

  return (
    <div className="space-y-8 text-white">
      {/* Header Banner */}
      <div className="relative overflow-hidden rounded-3xl border border-slate-800 bg-gradient-to-r from-slate-950 via-slate-900 to-indigo-950/40 p-6 sm:p-8 shadow-2xl backdrop-blur-xl">
        <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-950/60 px-3 py-1 text-xs font-semibold text-cyan-300">
              <ShieldCheck className="h-4 w-4 text-cyan-400" />
              <span>Architecture Zero Data Leakage • 9 Méthodes d'Encodage</span>
            </div>
            <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-white flex items-center gap-3">
              <Binary className="h-8 w-8 text-cyan-400" />
              Encoding Studio
            </h2>
            <p className="text-xs sm:text-sm text-slate-300 max-w-2xl leading-relaxed">
              Moteur scientifique d'encodage des variables catégorielles. Analyse automatique de la cardinalité,
              recommandation mathématique adaptée, cross-fitting out-of-fold étanche et robustesse aux catégories inconnues.
            </p>
          </div>

          {/* Telemetry pill */}
          <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3 border border-slate-800/80 bg-slate-900/90 rounded-2xl p-4 shadow-inner">
            <div className="text-xs">
              <span className="text-slate-400 block font-medium">Cible Supervisée :</span>
              <span className="font-mono font-bold text-amber-300">
                {targetColumn || "Aucune (Non Supervisé)"}
              </span>
            </div>
            <div className="h-8 w-[1px] bg-slate-800 hidden sm:block" />
            <div className="text-xs">
              <span className="text-slate-400 block font-medium">Variables Catégorielles :</span>
              <span className="font-mono font-bold text-cyan-300">
                {analysisData?.categorical_columns?.length || 0} détectée(s)
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Column Selection & Smart AI Recommendation */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Column Picker */}
        <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6 space-y-4 backdrop-blur shadow-sm">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Layers className="h-4 w-4 text-cyan-400" />
              Sélection de la Variable
            </h3>
            <span className="text-[11px] font-mono text-slate-400">
              {columns.length} colonnes
            </span>
          </div>

          <div className="space-y-2">
            <label className="text-xs text-slate-300 font-semibold block">
              Variable à encoder :
            </label>
            <select
              value={selectedColumn}
              onChange={(e) => handleColumnChange(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-xs font-mono text-cyan-300 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
            >
              {columns.map((c) => {
                const isCat = analysisData?.categorical_columns?.includes(c);
                return (
                  <option key={c} value={c}>
                    {c} {isCat ? "★ [Catégorielle]" : "[Numérique]"}
                  </option>
                );
              })}
            </select>
          </div>

          {currentRec && (
            <div className="space-y-3 pt-3 border-t border-slate-800/80 text-xs">
              <div className="flex justify-between items-center text-slate-300">
                <span className="text-slate-400">Modalités distinctes :</span>
                <span className="font-mono font-bold text-white bg-slate-800 px-2 py-0.5 rounded">
                  {currentRec.n_unique} classes
                </span>
              </div>
              <div className="flex justify-between items-center text-slate-300">
                <span className="text-slate-400">Taux de cardinalité :</span>
                <span className="font-mono text-cyan-300">
                  {(currentRec.cardinality_ratio * 100).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between items-center text-slate-300">
                <span className="text-slate-400">Classes très rares (&lt;2%) :</span>
                <span className={`font-mono font-bold ${currentRec.rare_categories_count_2pct > 0 ? "text-amber-400" : "text-slate-400"}`}>
                  {currentRec.rare_categories_count_2pct} classe(s)
                </span>
              </div>

              {/* Top modalities preview */}
              <div className="pt-2">
                <span className="text-[11px] font-semibold text-slate-400 block mb-1.5">
                  Top modalités observées :
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(currentRec.top_categories || {}).slice(0, 5).map(([cat, freq]) => (
                    <span
                      key={cat}
                      className="rounded-lg bg-slate-800/80 border border-slate-700/60 px-2 py-0.5 text-[10px] font-mono text-slate-300"
                    >
                      {cat} <span className="text-cyan-400">({(freq * 100).toFixed(0)}%)</span>
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* AI Recommendation Banner */}
        <div className="lg:col-span-2 rounded-3xl border border-indigo-500/30 bg-gradient-to-br from-indigo-950/40 via-slate-900/80 to-purple-950/20 p-6 space-y-4 backdrop-blur shadow-lg flex flex-col justify-between">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-500/20 border border-indigo-500/40 px-3 py-1 text-xs font-bold text-indigo-300">
                <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
                Recommandation Intelligente de l'IA
              </span>
              {currentRec && (
                <span className="font-mono text-xs text-slate-400">
                  Cible : {currentRec.has_target ? "Supervisée ✓" : "Non définie"}
                </span>
              )}
            </div>

            {currentRec ? (
              <div className="space-y-2">
                <div className="flex items-center gap-3">
                  <h4 className="text-xl font-extrabold text-white">
                    {METHODS_CATALOG.find((m) => m.id === currentRec.recommended_method)?.title}
                  </h4>
                  <span className="rounded-md bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 px-2 py-0.5 text-[11px] font-bold">
                    Score Optimal
                  </span>
                </div>
                <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                  {currentRec.recommendation_rationale}
                </p>
              </div>
            ) : (
              <div className="text-xs text-slate-400 py-4">
                Analyse en cours... Veuillez patienter.
              </div>
            )}
          </div>

          <div className="flex items-center justify-between pt-4 border-t border-indigo-500/20 text-xs">
            <span className="text-slate-400">
              L'IA vous conseille sans imposer : vous êtes libre de choisir toute méthode.
            </span>
            {currentRec && selectedMethod !== currentRec.recommended_method && (
              <button
                onClick={() => setSelectedMethod(currentRec.recommended_method)}
                className="rounded-xl bg-indigo-600 hover:bg-indigo-500 px-3 py-1.5 text-xs font-semibold text-white transition active:scale-95 flex items-center gap-1.5"
              >
                <Check className="h-3.5 w-3.5" />
                Appliquer cette recommandation
              </button>
            )}
          </div>
        </div>
      </div>

      {/* 9 Methods Grid */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <Sliders className="h-5 w-5 text-cyan-400" />
            Sélectionnez une Méthode d'Encodage (9 Disponibles)
          </h3>
          <span className="text-xs text-slate-400">
            Méthode active : <strong className="text-cyan-300">{currentMethodInfo.title}</strong>
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {METHODS_CATALOG.map((method) => {
            const isSelected = selectedMethod === method.id;
            const isRec = currentRec?.recommended_method === method.id;
            const assessment = currentRec?.methods_assessment?.[method.id];
            const Icon = method.icon;

            return (
              <button
                key={method.id}
                onClick={() => setSelectedMethod(method.id)}
                className={`relative rounded-2xl border p-4 text-left transition-all duration-300 flex flex-col justify-between gap-3 ${
                  isSelected
                    ? "border-cyan-400 bg-slate-900 shadow-lg shadow-cyan-500/10 ring-1 ring-cyan-400"
                    : "border-slate-800 bg-slate-900/60 hover:border-slate-700 hover:bg-slate-900/90"
                }`}
              >
                {/* Badges top right */}
                <div className="flex items-start justify-between w-full">
                  <div className={`p-2.5 rounded-xl ${isSelected ? "bg-cyan-500/20 text-cyan-300" : "bg-slate-800 text-slate-300"}`}>
                    <Icon className="h-5 w-5" />
                  </div>
                  <div className="flex flex-col items-end gap-1">
                    {isRec && (
                      <span className="rounded-full bg-emerald-500/20 border border-emerald-500/40 px-2 py-0.5 text-[10px] font-bold text-emerald-300 flex items-center gap-1">
                        <Sparkles className="h-2.5 w-2.5" /> Recommandé
                      </span>
                    )}
                    {assessment && (
                      <span
                        className={`rounded px-1.5 py-0.5 text-[9px] font-bold ${
                          assessment.status === "RECOMMENDED"
                            ? "bg-emerald-950 text-emerald-300 border border-emerald-800"
                            : assessment.status === "ACCEPTABLE"
                            ? "bg-blue-950 text-blue-300 border border-blue-800"
                            : assessment.status === "NOT_RECOMMENDED"
                            ? "bg-amber-950 text-amber-300 border border-amber-800"
                            : "bg-rose-950 text-rose-300 border border-rose-800"
                        }`}
                      >
                        {assessment.status === "RECOMMENDED"
                          ? "Recommandé"
                          : assessment.status === "ACCEPTABLE"
                          ? "Compatible"
                          : assessment.status === "NOT_RECOMMENDED"
                          ? "Déconseillé"
                          : "Interdit"}
                      </span>
                    )}
                  </div>
                </div>

                <div>
                  <h4 className="font-bold text-sm text-white flex items-center gap-2">
                    {method.title}
                  </h4>
                  <span className="text-[10px] text-cyan-400 font-semibold block mt-0.5">
                    {method.badge}
                  </span>
                  <p className="text-xs text-slate-400 line-clamp-2 mt-1.5 leading-relaxed">
                    {method.description}
                  </p>
                </div>

                <div className="w-full pt-2 border-t border-slate-800/80 flex items-center justify-between text-[11px] text-slate-400">
                  <span>Impact colonne :</span>
                  <span className="font-mono font-semibold text-slate-300">
                    {assessment?.generated_columns_estimate !== undefined
                      ? assessment.generated_columns_estimate === 0
                        ? "0 (in-place)"
                        : `+${assessment.generated_columns_estimate} col.`
                      : "Variable"}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Active Method Configuration & Methodological Warnings */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Methodological Guide Card */}
        <div className="rounded-3xl border border-slate-800 bg-slate-900/80 p-6 space-y-4 backdrop-blur shadow-sm">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-cyan-500/20 text-cyan-300">
              <currentMethodInfo.icon className="h-6 w-6" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white">
                {currentMethodInfo.title}
              </h3>
              <span className="text-xs text-cyan-400 font-medium">
                {currentMethodInfo.badge}
              </span>
            </div>
          </div>

          <div className="space-y-3 text-xs leading-relaxed">
            <div className="rounded-2xl border border-slate-800 bg-slate-950/60 p-3.5 space-y-1">
              <span className="font-bold text-cyan-300 block">Principe Mathématique :</span>
              <p className="text-slate-300">{currentMethodInfo.principle}</p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="rounded-2xl border border-emerald-500/20 bg-emerald-950/20 p-3 space-y-1">
                <span className="font-bold text-emerald-400 block flex items-center gap-1">
                  <CheckCircle2 className="h-3.5 w-3.5" /> Quand l'utiliser :
                </span>
                <p className="text-slate-300">{currentMethodInfo.useCase}</p>
              </div>

              <div className="rounded-2xl border border-rose-500/20 bg-rose-950/20 p-3 space-y-1">
                <span className="font-bold text-rose-400 block flex items-center gap-1">
                  <AlertCircle className="h-3.5 w-3.5" /> Quand l'éviter :
                </span>
                <p className="text-slate-300">{currentMethodInfo.avoidCase}</p>
              </div>
            </div>

            <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-3.5 space-y-1">
              <span className="font-bold text-amber-300 flex items-center gap-1.5">
                <AlertTriangle className="h-4 w-4 text-amber-400" /> Avertissement Méthodologique :
              </span>
              <p className="text-amber-200/90">{currentMethodInfo.warning}</p>
            </div>
          </div>
        </div>

        {/* Configuration Parameters Panel */}
        <div className="rounded-3xl border border-slate-800 bg-slate-900/80 p-6 space-y-5 backdrop-blur shadow-sm flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Sliders className="h-4 w-4 text-cyan-400" />
                Paramètres de Configuration
              </h3>
              <span className="text-[11px] font-mono text-cyan-300">
                Colonne : {selectedColumn}
              </span>
            </div>

            {/* Dynamic Controls based on selectedMethod */}
            {selectedMethod === "ONE_HOT" && (
              <div className="space-y-4 text-xs">
                <label className="flex items-start gap-3 p-3 rounded-xl border border-slate-800 bg-slate-950 cursor-pointer hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={oheDropFirst}
                    onChange={(e) => setOheDropFirst(e.target.checked)}
                    className="mt-0.5 rounded text-cyan-400"
                  />
                  <div>
                    <span className="font-bold text-white block">drop_first = True</span>
                    <span className="text-slate-400 block mt-0.5">
                      Supprime la première colonne binaire pour éliminer la colinéarité parfaite (indispensable pour Régression Linéaire et Logistique).
                    </span>
                  </div>
                </label>
              </div>
            )}

            {selectedMethod === "ORDINAL" && (
              <div className="space-y-3 text-xs">
                <div>
                  <label className="font-bold text-slate-300 block mb-1">
                    Ordre explicite des catégories (séparées par une virgule) :
                  </label>
                  <textarea
                    rows={2}
                    value={ordinalOrder}
                    onChange={(e) => setOrdinalOrder(e.target.value)}
                    placeholder="Ex: Faible, Moyen, Élevé"
                    className="w-full rounded-xl border border-slate-800 bg-slate-950 p-2.5 font-mono text-cyan-300 focus:border-cyan-500 focus:outline-none"
                  />
                  <span className="text-[10px] text-slate-400 block mt-1">
                    Les valeurs inconnues au moment du test recevront automatiquement la valeur -1.
                  </span>
                </div>
              </div>
            )}

            {selectedMethod === "BINARY" && (
              <div className="space-y-4 text-xs">
                <label className="flex items-start gap-3 p-3 rounded-xl border border-slate-800 bg-slate-950 cursor-pointer hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={binaryDropOriginal}
                    onChange={(e) => setBinaryDropOriginal(e.target.checked)}
                    className="mt-0.5 rounded text-cyan-400"
                  />
                  <div>
                    <span className="font-bold text-white block">drop_original = True</span>
                    <span className="text-slate-400 block mt-0.5">
                      Supprime la colonne catégorielle d'origine et la remplace par ses bits binaires.
                    </span>
                  </div>
                </label>
              </div>
            )}

            {selectedMethod === "FREQUENCY" && (
              <div className="space-y-4 text-xs">
                <label className="flex items-start gap-3 p-3 rounded-xl border border-slate-800 bg-slate-950 cursor-pointer hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={frequencyNormalize}
                    onChange={(e) => setFrequencyNormalize(e.target.checked)}
                    className="mt-0.5 rounded text-cyan-400"
                  />
                  <div>
                    <span className="font-bold text-white block">Fréquence relative (Proportion [0, 1])</span>
                    <span className="text-slate-400 block mt-0.5">
                      Si décoché, utilise le comptage absolu des occurrences.
                    </span>
                  </div>
                </label>
                <label className="flex items-start gap-3 p-3 rounded-xl border border-slate-800 bg-slate-950 cursor-pointer hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={frequencyDropOriginal}
                    onChange={(e) => setFrequencyDropOriginal(e.target.checked)}
                    className="mt-0.5 rounded text-cyan-400"
                  />
                  <div>
                    <span className="font-bold text-white block">Remplacer la colonne d'origine</span>
                    <span className="text-slate-400 block mt-0.5">
                      Si décoché, crée une nouvelle colonne <code>{selectedColumn}_freq</code>.
                    </span>
                  </div>
                </label>
              </div>
            )}

            {selectedMethod === "TARGET" && (
              <div className="space-y-4 text-xs">
                <div className="rounded-xl border border-amber-500/20 bg-amber-950/20 p-3 text-amber-200">
                  <span className="font-bold">Cible supervisée :</span>{" "}
                  <span className="font-mono font-bold text-amber-400">
                    {targetColumn || "Aucune cible définie !"}
                  </span>
                </div>
                <div>
                  <div className="flex justify-between font-semibold mb-1">
                    <span className="text-slate-300">Plis K-Fold (Out-of-Fold) :</span>
                    <span className="text-cyan-400 font-mono">{targetSplits} plis</span>
                  </div>
                  <input
                    type="range"
                    min="2"
                    max="10"
                    value={targetSplits}
                    onChange={(e) => setTargetSplits(parseInt(e.target.value) || 5)}
                    className="w-full accent-cyan-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between font-semibold mb-1">
                    <span className="text-slate-300">Lissage m-estimate (m) :</span>
                    <span className="text-cyan-400 font-mono">{targetSmoothing}</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="50"
                    step="1"
                    value={targetSmoothing}
                    onChange={(e) => setTargetSmoothing(parseFloat(e.target.value) || 10.0)}
                    className="w-full accent-cyan-500"
                  />
                  <span className="text-[10px] text-slate-500 mt-1 block">
                    Plus m est grand, plus les classes rares sont lissées vers la moyenne globale du dataset.
                  </span>
                </div>
              </div>
            )}

            {selectedMethod === "HASHING" && (
              <div className="space-y-4 text-xs">
                <div>
                  <label className="font-bold text-slate-300 block mb-1">
                    Nombre de buckets de hachage (n_features) :
                  </label>
                  <select
                    value={hashingFeatures}
                    onChange={(e) => setHashingFeatures(parseInt(e.target.value) || 8)}
                    className="w-full rounded-xl border border-slate-800 bg-slate-950 p-2.5 font-mono text-cyan-300"
                  >
                    <option value={4}>4 buckets</option>
                    <option value={8}>8 buckets (Standard)</option>
                    <option value={16}>16 buckets</option>
                    <option value={32}>32 buckets (Recommandé si forte cardinalité)</option>
                    <option value={64}>64 buckets</option>
                  </select>
                </div>
                <label className="flex items-start gap-3 p-3 rounded-xl border border-slate-800 bg-slate-950 cursor-pointer hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={hashingAltSign}
                    onChange={(e) => setHashingAltSign(e.target.checked)}
                    className="mt-0.5 rounded text-cyan-400"
                  />
                  <div>
                    <span className="font-bold text-white block">Signe alterné (+1 / -1)</span>
                    <span className="text-slate-400 block mt-0.5">
                      Annule en espérance le biais d'accumulation lors des collisions de hash.
                    </span>
                  </div>
                </label>
              </div>
            )}

            {selectedMethod === "RARE_LABEL" && (
              <div className="space-y-4 text-xs">
                <div className="grid grid-cols-2 gap-3">
                  <button
                    onClick={() => setRareMode("frequency")}
                    className={`p-2.5 rounded-xl border font-semibold ${
                      rareMode === "frequency"
                        ? "border-cyan-500 bg-cyan-950/40 text-cyan-300"
                        : "border-slate-800 bg-slate-950 text-slate-400"
                    }`}
                  >
                    Seuil de fréquence (%)
                  </button>
                  <button
                    onClick={() => setRareMode("top_k")}
                    className={`p-2.5 rounded-xl border font-semibold ${
                      rareMode === "top_k"
                        ? "border-cyan-500 bg-cyan-950/40 text-cyan-300"
                        : "border-slate-800 bg-slate-950 text-slate-400"
                    }`}
                  >
                    Conserver Top-K
                  </button>
                </div>

                {rareMode === "frequency" ? (
                  <div>
                    <div className="flex justify-between font-semibold mb-1">
                      <span className="text-slate-300">Seuil minimal d'apparition :</span>
                      <span className="text-cyan-400 font-mono">{(rareThreshold * 100).toFixed(1)}%</span>
                    </div>
                    <input
                      type="range"
                      min="0.01"
                      max="0.10"
                      step="0.005"
                      value={rareThreshold}
                      onChange={(e) => setRareThreshold(parseFloat(e.target.value) || 0.02)}
                      className="w-full accent-cyan-500"
                    />
                  </div>
                ) : (
                  <div>
                    <div className="flex justify-between font-semibold mb-1">
                      <span className="text-slate-300">Nombre de classes Top-K à conserver :</span>
                      <span className="text-cyan-400 font-mono">{rareTopK} classes</span>
                    </div>
                    <input
                      type="range"
                      min="2"
                      max="20"
                      value={rareTopK}
                      onChange={(e) => setRareTopK(parseInt(e.target.value) || 5)}
                      className="w-full accent-cyan-500"
                    />
                  </div>
                )}

                <div>
                  <label className="font-bold text-slate-300 block mb-1">Nom du label de regroupement :</label>
                  <input
                    type="text"
                    value={rareLabel}
                    onChange={(e) => setRareLabel(e.target.value)}
                    className="w-full rounded-xl border border-slate-800 bg-slate-950 p-2.5 font-mono text-cyan-300"
                  />
                </div>
              </div>
            )}

            {selectedMethod === "LEAVE_ONE_OUT" && (
              <div className="space-y-4 text-xs">
                <div className="rounded-xl border border-amber-500/20 bg-amber-950/20 p-3 text-amber-200">
                  <span className="font-bold">Cible supervisée :</span>{" "}
                  <span className="font-mono font-bold text-amber-400">
                    {targetColumn || "Aucune cible définie !"}
                  </span>
                </div>
                <div>
                  <div className="flex justify-between font-semibold mb-1">
                    <span className="text-slate-300">Niveau de bruit gaussien (σ) :</span>
                    <span className="text-cyan-400 font-mono">{looNoise}</span>
                  </div>
                  <input
                    type="range"
                    min="0.0"
                    max="0.1"
                    step="0.005"
                    value={looNoise}
                    onChange={(e) => setLooNoise(parseFloat(e.target.value) || 0.02)}
                    className="w-full accent-cyan-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between font-semibold mb-1">
                    <span className="text-slate-300">Lissage m-estimate :</span>
                    <span className="text-cyan-400 font-mono">{looSmoothing}</span>
                  </div>
                  <input
                    type="range"
                    min="0.0"
                    max="10.0"
                    step="0.5"
                    value={looSmoothing}
                    onChange={(e) => setLooSmoothing(parseFloat(e.target.value) || 1.0)}
                    className="w-full accent-cyan-500"
                  />
                </div>
              </div>
            )}

            {selectedMethod === "LABEL" && (
              <div className="space-y-4 text-xs">
                <label className="flex items-start gap-3 p-3 rounded-xl border border-slate-800 bg-slate-950 cursor-pointer hover:border-slate-700">
                  <input
                    type="checkbox"
                    checked={labelIsTarget || selectedColumn === targetColumn}
                    onChange={(e) => setLabelIsTarget(e.target.checked)}
                    className="mt-0.5 rounded text-cyan-400"
                  />
                  <div>
                    <span className="font-bold text-white block">Mode Target (Variable Cible y)</span>
                    <span className="text-slate-400 block mt-0.5">
                      Cochez si vous encodez les labels qualitatifs de la Target (ex: "Fraud" / "Legit" → 1 / 0).
                    </span>
                  </div>
                </label>
              </div>
            )}
          </div>

          {/* Action Trigger Buttons */}
          <div className="flex flex-col sm:flex-row items-center gap-3 pt-4 border-t border-slate-800">
            <button
              onClick={handlePreview}
              disabled={loading || !selectedColumn}
              className="w-full sm:flex-1 rounded-xl border border-cyan-500/40 bg-cyan-950/40 hover:bg-cyan-900/40 py-2.5 text-xs font-bold text-cyan-300 transition flex items-center justify-center gap-2 active:scale-95 disabled:opacity-40"
            >
              <Eye className="h-4 w-4" />
              Prévisualiser Avant / Après
            </button>
            <button
              onClick={handleApply}
              disabled={loading || !selectedColumn}
              className="w-full sm:flex-1 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:brightness-110 py-2.5 text-xs font-bold text-white transition flex items-center justify-center gap-2 active:scale-95 shadow-md shadow-cyan-500/20 disabled:opacity-40"
            >
              <Check className="h-4 w-4" />
              Confirmer et Appliquer
            </button>
          </div>
        </div>
      </div>

      {/* Live Before / After Preview Table */}
      {previewData && (
        <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 space-y-4 backdrop-blur shadow-xl animate-in fade-in duration-300">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
            <div>
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Eye className="h-4 w-4 text-cyan-400" />
                Aperçu Avant / Après ({previewData.sample_rows_count} lignes échantillons)
              </h3>
              <p className="text-xs text-slate-400">
                Comparaison exacte des valeurs de la colonne originale et des nouvelles colonnes encodées.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <span className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs font-mono text-slate-300">
                Colonnes : {previewData.n_columns_before} → {previewData.n_columns_after}
              </span>
              <span className="rounded-lg bg-cyan-500/20 border border-cyan-500/40 px-2.5 py-1 text-xs font-mono font-bold text-cyan-300">
                {previewData.delta_columns >= 0 ? `+${previewData.delta_columns}` : previewData.delta_columns} colonne(s)
              </span>
            </div>
          </div>

          {/* Generated Columns Pills */}
          {previewData.new_columns_generated && previewData.new_columns_generated.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-slate-400 font-semibold">Nouvelles colonnes générées :</span>
              {previewData.new_columns_generated.map((c) => (
                <span
                  key={c}
                  className="rounded-md bg-indigo-950/60 border border-indigo-500/30 px-2 py-0.5 text-[11px] font-mono text-indigo-300"
                >
                  {c}
                </span>
              ))}
            </div>
          )}

          {/* Comparison Table */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Before */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-2">
              <div className="flex items-center justify-between text-xs font-bold text-slate-400">
                <span>AVANT : Colonne '{previewData.column}'</span>
                <span className="text-slate-500">Valeur brute</span>
              </div>
              <div className="space-y-1 font-mono text-xs">
                {previewData.preview_before.map((row, idx) => (
                  <div
                    key={idx}
                    className="flex justify-between items-center p-2 rounded-lg bg-slate-950/60 border border-slate-800/40 text-slate-300"
                  >
                    <span className="text-slate-500 text-[10px]">Ligne {idx + 1}</span>
                    <span className="text-cyan-300 font-bold">{String(row[previewData.column])}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* After */}
            <div className="rounded-2xl border border-cyan-500/30 bg-slate-900/60 p-4 space-y-2">
              <div className="flex items-center justify-between text-xs font-bold text-cyan-300">
                <span>APRÈS : Résultat Encodé</span>
                <span className="text-cyan-400">Valeurs transformées</span>
              </div>
              <div className="space-y-1 font-mono text-xs max-h-64 overflow-y-auto">
                {previewData.preview_after.map((row, idx) => (
                  <div
                    key={idx}
                    className="p-2 rounded-lg bg-cyan-950/20 border border-cyan-500/20 text-slate-200 flex flex-wrap gap-2 items-center justify-between"
                  >
                    <span className="text-slate-500 text-[10px]">Ligne {idx + 1}</span>
                    <div className="flex flex-wrap gap-2">
                      {Object.entries(row).map(([colName, val]) => (
                        <span key={colName} className="text-white">
                          <span className="text-slate-400 text-[10px]">{colName}: </span>
                          <strong className="text-emerald-400">
                            {typeof val === "number" ? val.toFixed(3) : String(val)}
                          </strong>
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

