import React, { useState, useEffect } from "react";
import {
  Upload,
  BarChart3,
  Layers,
  AlertTriangle,
  Lightbulb,
  Sparkles,
  Sliders,
  Cpu,
  History,
  CheckCircle2,
  FileDown,
  RefreshCw,
  Trash2,
  Filter,
  Check,
  AlertCircle,
  FileText,
  TrendingUp,
  BrainCircuit,
  Wand2,
  Scale,
  Bot,
  Target,
  Zap,
  ShieldCheck,
  Compass,
  GitBranch,
  FlaskConical,
  Activity,
  ArrowRight,
  Database,
  Eye,
  FileCheck2,
  Info,
  Binary,
} from "lucide-react";
import { Navbar } from "./components/Navbar";
import { BalancingLab } from "./components/BalancingLab";
import { DataTensorCenterpiece } from "./components/DataTensorCenterpiece";
import { ReadinessGauge3D } from "./components/ReadinessGauge3D";
import { LearningParadigmLab } from "./components/LearningParadigmLab";
import { IntelligenceDiagnosticsLab } from "./components/IntelligenceDiagnosticsLab";
import { AdvancedFeatureAnalysisStudio } from "./components/AdvancedFeatureAnalysisStudio";
import { PipelineBuilderLab } from "./components/PipelineBuilderLab";
import { LeakageGuardianLab } from "./components/LeakageGuardianLab";
import { WhatIfExperimentLab } from "./components/WhatIfExperimentLab";
import { FeatureStudioLab } from "./components/FeatureStudioLab";
import { EncodingStudioLab } from "./components/EncodingStudioLab";
import { CopilotLab } from "./components/CopilotLab";
import { VersionTrackerLab } from "./components/VersionTrackerLab";
import {
  HistogramChart,
  BoxplotChart,
  CategoricalBarsChart,
  CorrelationHeatmap,
} from "./components/ChartComponents";
import { PedagogicalAlert } from "./components/PedagogicalAlert";
import * as api from "./api";
import {
  DatasetSummary,
  ColumnProfile,
  QualityIssue,
  FeatureRecommendation,
  TransformationEntry,
  ValidationReport,
  LearningParadigmAnalysis,
  DataReadinessReport,
} from "./types";

// ---------------------------------------------------------------------------
// Helpers de traduction et d'harmonisation linguistique pour la Qualité
// ---------------------------------------------------------------------------
function translateQualityCategory(category: string): string {
  const map: Record<string, string> = {
    "Multicollinearity": "Multicolinéarité",
    "Mixed Data Types": "Types de données mixtes",
    "Class Imbalance": "Déséquilibre des classes",
    "Duplicates": "Lignes dupliquées",
    "Missing Values": "Valeurs manquantes",
    "Degenerate Feature": "Feature dégénérée",
    "Outliers": "Valeurs aberrantes (Outliers)",
    "Distribution Asymmetry": "Asymétrie de distribution",
    "High Cardinality / ID": "Forte cardinalité / Identifiant",
    "High Cardinality": "Forte cardinalité",
  };
  return map[category] || category;
}

function translateQualityAction(action: string): string {
  const map: Record<string, string> = {
    "DROP_ONE_OR_PCA": "DROP_ONE_OR_PCA (Supprimer une variable ou appliquer une ACP/PCA)",
    "STANDARDIZE_TYPES": "STANDARDIZE_TYPES (Standardiser les types)",
    "SMOTE_OR_CLASS_WEIGHTS": "SMOTE_OR_CLASS_WEIGHTS (SMOTE ou pondération des classes)",
    "DROP_DUPLICATES": "DROP_DUPLICATES (Supprimer les lignes dupliquées)",
    "DROP_COLUMN": "DROP_COLUMN (Supprimer la colonne)",
    "IMPUTE": "IMPUTE (Imputation des valeurs manquantes)",
    "WINSORIZE_OR_FILTER": "WINSORIZE_OR_FILTER (Winsorisation ou filtrage)",
    "LOG1P_TRANSFORM": "LOG1P_TRANSFORM (Transformation Log1p)",
    "TOP_K_OR_ORDINAL": "TOP_K_OR_ORDINAL (Sélection Top-K ou encodage ordinal)",
  };
  return map[action] || action;
}

function translateQualitySeverity(severity: string): { label: string; badgeClass: string; iconClass: string } {
  switch (severity) {
    case "CRITICAL":
      return {
        label: "CRITIQUE",
        badgeClass: "bg-rose-500/20 text-rose-300 border-rose-500/40",
        iconClass: "bg-rose-600 text-white",
      };
    case "WARNING":
      return {
        label: "AVERTISSEMENT",
        badgeClass: "bg-amber-500/20 text-amber-300 border-amber-500/40",
        iconClass: "bg-amber-500 text-white",
      };
    case "INFO":
    default:
      return {
        label: "INFORMATION",
        badgeClass: "bg-blue-500/20 text-blue-300 border-blue-500/40",
        iconClass: "bg-blue-600 text-white",
      };
  }
}

function translateQualityTitle(title: string): string {
  let t = title;
  t = t.replace(/^High Collinearity between '(.*?)' & '(.*?)' \(r = (.*?)\)$/, "Forte colinéarité entre '$1' et '$2' (r = $3)");
  t = t.replace(/^Mixed Data Types in '(.*?)' \((.*?)\)$/, "Types de données mixtes dans '$1' ($2)");
  t = t.replace(/^Class Imbalance on Target '(.*?)' \(Ratio (.*?):1\)$/, "Déséquilibre des classes sur la Target '$1' (Ratio $2:1)");
  t = t.replace(/^(\d+) Duplicate Rows Detected \((.*?)\)$/, "$1 lignes dupliquées détectées ($2)");
  t = t.replace(/^Critical Missing Rate on '(.*?)' \((.*?)\)$/, "Taux critique de valeurs manquantes sur '$1' ($2)");
  t = t.replace(/^Missing Values on '(.*?)' \((.*?)\)$/, "Valeurs manquantes sur '$1' ($2)");
  t = t.replace(/^Constant Column '(.*?)' \(Zero Variance\)$/, "Colonne constante '$1' (Variance nulle)");
  t = t.replace(/^Quasi-Constant Column '(.*?)' \((.*?) single value\)$/, "Colonne quasi-constante '$1' ($2 de valeur unique)");
  t = t.replace(/^(\d+) Outlier Values in '(.*?)' \((.*?)\)$/, "$1 valeurs aberrantes (Outliers) dans '$2' ($3)");
  t = t.replace(/^High Asymmetry \(Skewness = (.*?)\) on '(.*?)'$/, "Forte asymétrie (Skewness = $1) sur '$2'");
  t = t.replace(/^Identifier Column '(.*?)' Detected$/, "Colonne identifiant '$1' détectée");
  t = t.replace(/^High Cardinality on Categorical '(.*?)' \((.*?) levels\)$/, "Forte cardinalité sur la variable catégorielle '$1' ($2 modalités)");
  return t;
}

function translateQualityDescription(desc: string): string {
  let d = desc;
  // Multicolinéarité
  d = d.replace(
    /Features '(.*?)' and '(.*?)' exhibit strong linear correlation \(\|r\| = (.*?) >= (.*?)\)\. High collinearity can destabilize linear models and inflate parameter variance\. Manual review recommended \(never auto-dropped\)\./,
    "Les Features '$1' et '$2' présentent une forte corrélation linéaire (|r| = $3 >= $4). Une forte colinéarité peut déstabiliser les modèles linéaires et gonfler la variance des coefficients. Examen manuel recommandé (aucune suppression automatique)."
  );
  // Types mixtes
  d = d.replace(
    /Column '(.*?)' contains heterogeneous types: (.*?)\. Non-dominant types represent (.*?) of values \((exceeds|below) severity threshold of (.*?)\)\./,
    (_, col, breakdown, pct, cmp, th) => {
      const cmpStr = cmp === "exceeds" ? "dépassant" : "inférieur à";
      return `La colonne '${col}' contient des types de données hétérogènes : ${breakdown}. Les types non dominants représentent ${pct} des valeurs (${cmpStr} le seuil de sévérité de ${th}).`;
    }
  );
  // Déséquilibre de classes
  d = d.replace(
    /Target feature '(.*?)' shows class imbalance\. Majority class '(.*?)' has (.*?) instances \((.*?)\), while minority class '(.*?)' has (.*?) instances \((.*?)\)\. Imbalance ratio is (.*?)\. Models may bias heavily toward the majority class\. Consider class weights, threshold adjustment, or resampling \(never applied automatically\)\./,
    "La variable Target '$1' présente un déséquilibre de classes. La classe majoritaire '$2' compte $3 observations ($4), tandis que la classe minoritaire '$5' compte $6 observations ($7). Le ratio de déséquilibre est de $8. Les modèles risquent d'être fortement biaisés en faveur de la classe majoritaire. Envisagez une pondération des classes, un ajustement de seuil ou un rééchantillonnage (SMOTE) (jamais appliqué automatiquement)."
  );
  // Lignes dupliquées
  d = d.replace(
    "Exact duplicate records can introduce bias and cause overfitting in machine learning models.",
    "Des enregistrements strictement dupliqués peuvent introduire un biais et provoquer du surapprentissage (Overfitting) dans les modèles de Machine Learning."
  );
  // Valeurs manquantes critiques
  d = d.replace(
    "More than half of the observations are missing. Imputation might introduce excessive artificial noise.",
    "Plus de la moitié des observations sont manquantes. Une imputation risquerait d'introduire un bruit artificiel excessif."
  );
  // Valeurs manquantes modérées
  d = d.replace(
    /(\d+) entries are null and require an imputation strategy \(mean, median, mode, or KNN\)\./,
    "$1 entrées sont nulles et nécessitent une stratégie d'imputation (moyenne, médiane, mode ou KNN)."
  );
  // Colonne constante
  d = d.replace(
    "This feature carries 0 variance and provides zero predictive information.",
    "Cette feature présente une variance nulle (0) et n'apporte aucune information prédictive."
  );
  // Colonne quasi-constante
  d = d.replace(
    /95%\+ of samples hold the value '(.*?)'\. May cause convergence issues or dead neurons\./,
    "Plus de 95% des échantillons possèdent la valeur unique '$1'. Risque d'engendrer des problèmes de convergence ou des neurones morts."
  );
  // Valeurs aberrantes (Outliers)
  d = d.replace(
    /Values found outside 1\.5x IQR boundaries \[(.*?)\]. Can distort linear models and MSE\./,
    "Valeurs identifiées en dehors des limites 1.5x IQR [$1]. Elles peuvent biaiser les modèles linéaires et gonfler l'erreur quadratique moyenne (MSE)."
  );
  // Asymétrie (Skewness)
  d = d.replace(
    "Right- or left-tailed distribution. Log-transformation (log1p) or RobustScaler is highly recommended.",
    "Distribution asymétrique étalée à droite ou à gauche. Une transformation logarithmique (Log1p) ou un RobustScaler est fortement recommandée."
  );
  // Identifiant
  d = d.replace(
    "This column appears to be a primary key, index, or hash. It should be excluded from model training to avoid severe overfitting.",
    "Cette colonne semble être une clé primaire, un index ou un hash. Elle doit être conservée pour la traçabilité métier mais exclue de l'entraînement du modèle pour éviter un surapprentissage (Overfitting) sévère."
  );
  // Forte cardinalité
  d = d.replace(
    "Applying standard One-Hot Encoding would generate over 40 sparse columns, inflating dataset dimensionality.",
    "L'application d'un One-Hot Encoding classique générerait plus de 40 colonnes creuses (spares), augmentant excessivement la dimensionnalité du dataset."
  );
  return d;
}

export default function App() {
  // Session State
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [filename, setFilename] = useState<string | null>(null);
  const [shape, setShape] = useState<number[] | null>(null);
  const [rawShape, setRawShape] = useState<number[] | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [dtypes, setDtypes] = useState<Record<string, string>>({});
  const [activeSectionId, setActiveSectionId] = useState<string>("section_overview");
  const [activeTab, setActiveTab] = useState<string>("overview");

  // Master Intelligence State
  const [readinessReport, setReadinessReport] = useState<DataReadinessReport | null>(null);
  const [readinessInitial, setReadinessInitial] = useState<number | null>(null);
  const [readinessDelta, setReadinessDelta] = useState<number | null>(null);
  const [learningParadigm, setLearningParadigm] = useState<LearningParadigmAnalysis | null>(null);

  // Undo / Redo
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);

  // Data payloads
  const [previewRows, setPreviewRows] = useState<any[]>([]);
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [classifications, setClassifications] = useState<Record<string, any>>({});
  const [colProfiles, setColProfiles] = useState<Record<string, ColumnProfile>>({});
  const [correlations, setCorrelations] = useState<any>(null);
  const [qualityIssues, setQualityIssues] = useState<QualityIssue[]>([]);
  const [qualitySeverityFilter, setQualitySeverityFilter] = useState<string>("ALL");
  const [recommendations, setRecommendations] = useState<Record<string, FeatureRecommendation>>({});
  const [auditLog, setAuditLog] = useState<TransformationEntry[]>([]);
  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [beforeAfter, setBeforeAfter] = useState<any>(null);

  // Selected feature in Feature Analysis tab
  const [selectedFeature, setSelectedFeature] = useState<string>("");

  // Loading & notification
  const [loading, setLoading] = useState(false);
  const [notification, setNotification] = useState<{ type: "success" | "error"; message: string } | null>(null);

  // Cleaning Form States
  const [selectedColsToDrop, setSelectedColsToDrop] = useState<string[]>([]);
  const [imputeTargetCol, setImputeTargetCol] = useState<string>("");
  const [imputeStrategy, setImputeStrategy] = useState<string>("MEAN");
  const [imputeCustomVal, setImputeCustomVal] = useState<string>("");
  const [knnCols, setKnnCols] = useState<string[]>([]);
  const [knnNeighbors, setKnnNeighbors] = useState<number>(5);
  const [outlierCol, setOutlierCol] = useState<string>("");
  const [outlierMethod, setOutlierMethod] = useState<string>("IQR");
  const [outlierAction, setOutlierAction] = useState<string>("WINSORIZE");

  // Transformation Form States
  const [transformSubTab, setTransformSubTab] = useState<"scalers" | "encoding">("scalers");
  const [scaleCols, setScaleCols] = useState<string[]>([]);
  const [scaleMethod, setScaleMethod] = useState<string>("STANDARD");
  const [log1pCols, setLog1pCols] = useState<string[]>([]);
  const [oheCols, setOheCols] = useState<string[]>([]);
  const [oheDropFirst, setOheDropFirst] = useState<boolean>(false);
  const [ordinalCol, setOrdinalCol] = useState<string>("");
  const [datetimeCol, setDatetimeCol] = useState<string>("");

  // ML Prep Form States
  const [targetColumn, setTargetColumn] = useState<string>("");
  const [isTargetUserConfirmed, setIsTargetUserConfirmed] = useState<boolean>(false);
  const [testSize, setTestSize] = useState<number>(0.2);
  const [stratify, setStratify] = useState<boolean>(true);
  const [mlSplitResult, setMlSplitResult] = useState<any>(null);

  const showNotification = (type: "success" | "error", message: string) => {
    setNotification({ type, message });
    setTimeout(() => setNotification(null), 4000);
  };

  // Refresh data after each transformation
  const refreshAll = async (sid: string) => {
    try {
      const [prevData, profData, qualData, recData, auditData, valData, baData] = await Promise.all([
        api.getDatasetPreview(sid, 15),
        api.getDatasetProfile(sid),
        api.getQualityIssues(sid),
        api.getRecommendations(sid),
        api.getAuditTrail(sid),
        api.getValidationChecklist(sid, targetColumn || undefined),
        api.getBeforeAfter(sid),
      ]);

      setPreviewRows(prevData.preview || []);
      setShape(prevData.shape);
      setRawShape(prevData.raw_shape);
      setColumns(prevData.columns || []);
      setDtypes(prevData.dtypes || {});

      // Synchronize ML Split state with backend
      if (!prevData.has_split && mlSplitResult) {
        setMlSplitResult(null);
      }
      if (prevData.target_column !== undefined) {
        setTargetColumn(prevData.target_column || "");
      }

      setSummary(profData.summary);
      setClassifications(profData.classifications || {});
      setColProfiles(profData.columns || {});
      setCorrelations(profData.correlations || null);

      setQualityIssues(qualData.issues || []);
      setRecommendations(recData.recommendations || {});

      setAuditLog(auditData.audit_log || []);
      setCanUndo(auditData.can_undo);
      setCanRedo(auditData.can_redo);

      setValidation(valData);
      setBeforeAfter(baData);

      if (!selectedFeature && prevData.columns && prevData.columns.length > 0) {
        setSelectedFeature(prevData.columns[0]);
      }

      // Fetch Master Intelligence data
      try {
        const [readinessRes, paradigmRes] = await Promise.allSettled([
          api.getDataReadiness(sid),
          api.getLearningParadigm(sid),
        ]);
        if (readinessRes.status === "fulfilled") {
          setReadinessReport(readinessRes.value.current);
          setReadinessInitial(readinessRes.value.initial_raw_score);
          setReadinessDelta(readinessRes.value.delta);
        }
        if (paradigmRes.status === "fulfilled") {
          setLearningParadigm(paradigmRes.value.analysis);
          if (paradigmRes.value.analysis.active_target) {
            setTargetColumn(paradigmRes.value.analysis.active_target);
          }
          const isConfirmed = Boolean(paradigmRes.value.session_state?.user_confirmed);
          setIsTargetUserConfirmed(isConfirmed);
        }
      } catch (e) {
        console.warn("Failed fetching readiness or paradigm", e);
      }
    } catch (err: any) {
      console.error(err);
    }
  };

  // File Upload handler
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setLoading(true);
    try {
      const res = await api.uploadDataset(file);
      setSessionId(res.session_id);
      setFilename(res.filename);
      setShape(res.shape);
      setColumns(res.columns);
      setDtypes(res.dtypes);
      if (res.columns.length > 0) {
        setSelectedFeature(res.columns[0]);
        setTargetColumn(res.columns[res.columns.length - 1]);
      }
      setIsTargetUserConfirmed(false);
      await refreshAll(res.session_id);
      navigateToTab("overview");
      showNotification("success", `Dataset '${res.filename}' importé et analysé avec succès !`);
    } catch (err: any) {
      showNotification("error", `Erreur d'import : ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadSampleFraud = async () => {
    setLoading(true);
    try {
      const res = await api.loadSampleBankingFraud();
      setSessionId(res.session_id);
      setFilename(res.filename);
      setShape(res.shape);
      setColumns(res.columns);
      setDtypes(res.dtypes);
      if (res.columns.length > 0) {
        setSelectedFeature(res.columns[0]);
        setTargetColumn(res.columns.includes("is_fraud") ? "is_fraud" : res.columns[res.columns.length - 1]);
      }
      setIsTargetUserConfirmed(false);
      await refreshAll(res.session_id);
      navigateToTab("overview");
      showNotification("success", `Dataset de référence '${res.filename}' chargé avec succès !`);
    } catch (err: any) {
      showNotification("error", `Erreur : ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  // Undo / Redo / Reset Handlers
  const handleUndo = async () => {
    if (!sessionId) return;
    try {
      await api.undoTransformation(sessionId);
      await refreshAll(sessionId);
      showNotification("success", "Dernière action annulée.");
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleRedo = async () => {
    if (!sessionId) return;
    try {
      await api.redoTransformation(sessionId);
      await refreshAll(sessionId);
      showNotification("success", "Action rétablie.");
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleReset = async () => {
    if (!sessionId) return;
    if (!confirm("Voulez-vous vraiment réinitialiser le dataset aux données brutes initiales ?")) return;
    try {
      await api.resetDataset(sessionId);
      await refreshAll(sessionId);
      showNotification("success", "Dataset réinitialisé aux données d'origine.");
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  // Semantic type override
  const handleTypeOverride = async (col: string, newType: string) => {
    if (!sessionId) return;
    try {
      await api.overrideSemanticType(sessionId, col, newType);
      await refreshAll(sessionId);
      showNotification("success", `Type sémantique de '${col}' mis à jour vers ${newType}.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  // Cleaning actions
  const handleDropDuplicates = async () => {
    if (!sessionId) return;
    try {
      const res = await api.dropDuplicates(sessionId);
      await refreshAll(sessionId);
      showNotification("success", `${res.details.dropped_count} doublons supprimés.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleDropColumns = async () => {
    if (!sessionId || selectedColsToDrop.length === 0) return;
    try {
      await api.dropColumns(sessionId, selectedColsToDrop);
      setSelectedColsToDrop([]);
      await refreshAll(sessionId);
      showNotification("success", `Colonnes supprimées avec succès.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleImpute = async () => {
    if (!sessionId || !imputeTargetCol) return;
    try {
      const res = await api.imputeColumn(
        sessionId,
        imputeTargetCol,
        imputeStrategy,
        imputeCustomVal || undefined
      );
      await refreshAll(sessionId);
      showNotification("success", `Imputation réussie (${res.details.imputed_count} valeurs traitées).`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleKNNImpute = async () => {
    if (!sessionId || knnCols.length === 0) return;
    try {
      await api.imputeKnn(sessionId, knnCols, knnNeighbors);
      await refreshAll(sessionId);
      showNotification("success", `KNN Imputation (k=${knnNeighbors}) appliquée avec succès.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleIterativeImpute = async () => {
    if (!sessionId || knnCols.length === 0) return;
    try {
      await api.imputeIterative(sessionId, knnCols, 10, 42);
      await refreshAll(sessionId);
      showNotification("success", `Imputation Itérative MICE appliquée avec succès sur ${knnCols.length} variables.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleOutliersAction = async () => {
    if (!sessionId || !outlierCol) return;
    try {
      const res = await api.handleOutliers(sessionId, outlierCol, outlierMethod, outlierAction);
      await refreshAll(sessionId);
      showNotification("success", `Traitement des outliers appliqué (${res.details.outliers_count} anomalies).`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  // Transformation actions
  const handleScale = async () => {
    if (!sessionId || scaleCols.length === 0) return;
    try {
      await api.scaleFeatures(sessionId, scaleCols, scaleMethod);
      await refreshAll(sessionId);
      showNotification("success", `Mise à l'échelle (${scaleMethod}) appliquée.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleLog1p = async () => {
    if (!sessionId || log1pCols.length === 0) return;
    try {
      await api.transformLog1p(sessionId, log1pCols);
      await refreshAll(sessionId);
      showNotification("success", `Transformation log1p appliquée.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleOneHot = async () => {
    if (!sessionId || oheCols.length === 0) return;
    try {
      const res = await api.oneHotEncode(sessionId, oheCols, oheDropFirst);
      await refreshAll(sessionId);
      showNotification("success", `One-Hot Encoding appliqué (+${res.details.new_columns_generated.length} colonnes).`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleOrdinal = async () => {
    if (!sessionId || !ordinalCol) return;
    try {
      await api.ordinalEncode(sessionId, ordinalCol);
      await refreshAll(sessionId);
      showNotification("success", `Ordinal Encoding appliqué sur '${ordinalCol}'.`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  const handleDatetime = async () => {
    if (!sessionId || !datetimeCol) return;
    try {
      const res = await api.extractDatetime(sessionId, datetimeCol, ["year", "month", "day", "dayofweek", "is_weekend"]);
      await refreshAll(sessionId);
      showNotification("success", `Composantes temporelles extraites (${res.details.created_columns.join(", ")}).`);
    } catch (err: any) {
      showNotification("error", err.message);
    }
  };

  // ML Split
  const handleMLSplit = async () => {
    if (!sessionId || !targetColumn) return;
    setLoading(true);
    try {
      const res = await api.prepareMlSplit(sessionId, targetColumn, testSize, stratify);
      setMlSplitResult(res);
      await refreshAll(sessionId);
      showNotification("success", `Train/Test split généré sans fuite de données !`);
    } catch (err: any) {
      showNotification("error", err.message);
    } finally {
      setLoading(false);
    }
  };

  // Confirm Target Column
  const handleConfirmTarget = async (target: string) => {
    if (!sessionId || !learningParadigm) return;
    setLoading(true);
    try {
      setTargetColumn(target);
      await api.setLearningParadigm(
        sessionId,
        learningParadigm.recommended_paradigm,
        learningParadigm.recommended_subtask,
        target
      );
      setIsTargetUserConfirmed(true);
      await refreshAll(sessionId);
      showNotification("success", `Variable cible '${target}' confirmée avec succès par l'utilisateur.`);
    } catch (err: any) {
      showNotification("error", err.message || "Échec de configuration de la variable cible.");
    } finally {
      setLoading(false);
    }
  };

  // ---------------------------------------------------------------------------
  // 7 Main Sections Hierarchical Navigation Architecture
  // ---------------------------------------------------------------------------
  interface SubSectionItem {
    id: string;
    label: string;
    icon: React.ElementType;
    description: string;
    badge?: string;
    disabled?: boolean;
  }

  interface MainSection {
    id: string;
    number: string;
    title: string;
    icon: React.ElementType;
    description: string;
    items: SubSectionItem[];
  }

  const mainSections: MainSection[] = [
    {
      id: "section_overview",
      number: "1",
      title: "Tableau de bord",
      icon: Activity,
      description: "Cockpit central 3D, indicateurs de santé, cycle de vie et import de données",
      items: [
        {
          id: "overview",
          label: "Tableau de bord & Tenseur 3D",
          icon: Activity,
          description: "Cockpit central 3D, Readiness Score, 6 piliers et cycle de vie ML.",
        },
        {
          id: "upload",
          label: "Import Universel",
          icon: Upload,
          description: "Chargement de fichiers CSV, Excel, JSON, Parquet et dataset démo.",
        },
      ],
    },
    {
      id: "section_intelligence",
      number: "2",
      title: "Intelligence des données",
      icon: BrainCircuit,
      description: "Profilage statistique, analyse des variables, détection de qualité et recommandations",
      items: [
        {
          id: "dashboard",
          label: "Profilage Global",
          icon: BarChart3,
          description: "Statistiques descriptives complètes, types, distribution et santé des données.",
          disabled: !sessionId,
        },
        {
          id: "features",
          label: "Analyse des variables",
          icon: Layers,
          description: "Distributions univariées, corrélations, boxplots et détection des asymétries.",
          disabled: !sessionId,
        },
        {
          id: "quality",
          label: "Qualité & Diagnostics",
          icon: AlertTriangle,
          description: "Détection avancée des anomalies, doublons, multicolinéarité et types mixtes.",
          disabled: !sessionId,
        },
        {
          id: "paradigm",
          label: "Paradigme d'apprentissage",
          icon: Compass,
          description: "Détection automatique de la cible, type de problème ML et compatibilité.",
          disabled: !sessionId,
        },
        {
          id: "diagnostics",
          label: "Diagnostic décisionnel",
          icon: BrainCircuit,
          description: "Moteur de recommandations décisionnelles et heuristiques de préparation.",
          disabled: !sessionId,
        },
        {
          id: "recommendations",
          label: "Recommandations des variables",
          icon: Lightbulb,
          description: "Suggestions d'actions par colonne pour optimiser le score de préparation.",
          disabled: !sessionId,
        },
      ],
    },
    {
      id: "section_prep",
      number: "3",
      title: "Préparation & Feature Studio",
      icon: Sparkles,
      description: "Nettoyage, transformations, encodage, partitionnement Train/Test et rééquilibrage",
      items: [
        {
          id: "cleaning",
          label: "Nettoyage & Imputation",
          icon: Sparkles,
          description: "Traitement des valeurs manquantes, suppression des doublons et filtres.",
          disabled: !sessionId,
        },
        {
          id: "transform",
          label: "Transformations & Scalers",
          icon: Sliders,
          description: "Normalisation, standardisation, Log1p et Studio d'Encodage (9 méthodes).",
          disabled: !sessionId,
        },
        {
          id: "feature_studio",
          label: "Studio des variables & Sélection",
          icon: Zap,
          description: "Ingénierie de nouvelles features, interactions et sélection de variables.",
          disabled: !sessionId,
        },
        {
          id: "mlprep",
          label: "Partitionnement Train/Test",
          icon: Database,
          description: "Découpage Train/Test avec stratification et isolation anti-leakage.",
          disabled: !sessionId,
        },
        {
          id: "balancing",
          label: "Laboratoire de rééquilibrage",
          icon: Scale,
          description: "Rééchantillonnage scientifique : ROS, RUS, SMOTE et SMOTENC.",
          disabled: !sessionId,
        },
      ],
    },
    {
      id: "section_workflow",
      number: "4",
      title: "Workflow & Validation ML",
      icon: ShieldCheck,
      description: "Contrôle anti-leakage, validation de conformité ML-Ready et export de pipeline",
      items: [
        {
          id: "leakage",
          label: "Data Leakage Guardian",
          icon: ShieldCheck,
          description: "Surveillance stricte anti-fuite, isolation Train/Test et contrôle d'intégrité.",
          disabled: !sessionId,
        },
        {
          id: "validation",
          label: "Validation ML-Ready",
          icon: CheckCircle2,
          description: "Vérifications finales et matrice d'éligibilité pour les algorithmes ML.",
          disabled: !sessionId,
        },
        {
          id: "pipeline_builder",
          label: "Générateur de Pipeline",
          icon: GitBranch,
          description: "Construction et export du Pipeline scikit-learn / ColumnTransformer.",
          disabled: !sessionId,
        },
      ],
    },
    {
      id: "section_experiment",
      number: "5",
      title: "Expérimentation & What-If",
      icon: FlaskConical,
      description: "Simulations What-If, comparateur avant/après et assistance IA conversationnelle",
      items: [
        {
          id: "what_if",
          label: "Expérimentations What-If",
          icon: FlaskConical,
          description: "Simulation interactive de l'impact des transformations sur le Readiness Score.",
          disabled: !sessionId,
        },
        {
          id: "beforeafter",
          label: "Comparateur Avant / Après",
          icon: TrendingUp,
          description: "Comparaison visuelle et statistique des données avant et après préparation.",
          disabled: !sessionId,
        },
        {
          id: "copilot",
          label: "Copilote IA Data Scientist",
          icon: Bot,
          description: "Conseils méthodologiques et interprétation experte du dataset.",
          disabled: !sessionId,
        },
      ],
    },
    {
      id: "section_audit",
      number: "6",
      title: "Audit & Traçabilité",
      icon: FileText,
      description: "Historique réversible des versions et journal d'audit complet des transformations",
      items: [
        {
          id: "audit",
          label: "Piste d'audit & Traçabilité",
          icon: FileText,
          description: "Journal complet et horodaté des transformations appliquées.",
          disabled: !sessionId,
        },
        {
          id: "versions",
          label: "Points de contrôle & Restauration",
          icon: History,
          description: "Sauvegardes intermédiaires et restauration de versions antérieures.",
          disabled: !sessionId,
        },
      ],
    },
    {
      id: "section_export",
      number: "7",
      title: "Export & Rapports",
      icon: FileDown,
      description: "Export des données traitées, rapport Excel multi-onglets et code reproductible",
      items: [
        {
          id: "export",
          label: "Export & Rapports",
          icon: FileDown,
          description: "Téléchargement des données nettoyées, rapports Excel et scripts de production.",
          disabled: !sessionId,
        },
      ],
    },
  ];

  // Helper de navigation intelligente et synchronisée
  const navigateToTab = (tabId: string) => {
    const sec = mainSections.find((s) => s.items.some((item) => item.id === tabId));
    if (sec) {
      setActiveSectionId(sec.id);
    }
    setActiveTab(tabId);
  };

  const handleSelectSection = (sectionId: string) => {
    setActiveSectionId(sectionId);
    if (sectionId === "section_overview") {
      setActiveTab("overview");
    } else {
      setActiveTab("hub");
    }
  };

  const activeSection = mainSections.find((s) => s.id === activeSectionId) || mainSections[0];
  const activeItem = activeSection.items.find((item) => item.id === activeTab);

  return (
    <div className="min-h-screen bg-[#070A12] text-slate-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <Navbar
        sessionId={sessionId}
        filename={filename}
        shape={shape}
        rawShape={rawShape}
        healthScore={summary?.health?.score ?? null}
        healthGrade={summary?.health?.grade ?? null}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onReset={handleReset}
      />

      {/* Notification Toast */}
      {notification && (
        <div
          className={`fixed bottom-6 right-6 z-50 flex items-center gap-2 rounded-xl px-4 py-3 text-sm font-medium shadow-xl transition-all ${notification.type === "success"
              ? "bg-emerald-600 text-white"
              : "bg-rose-600 text-white"
            }`}
        >
          {notification.type === "success" ? <Check className="h-4 w-4" /> : <AlertCircle className="h-4 w-4" />}
          {notification.message}
        </div>
      )}

      {/* Main Body Layout */}
      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar Navigation - Exclusivement les 7 grandes sections principales */}
        <aside className="w-72 border-r border-slate-800/80 bg-[#0B0F19]/95 p-3 flex flex-col justify-between shrink-0 backdrop-blur-xl select-none">
          <div className="space-y-3 overflow-y-auto max-h-[calc(100vh-140px)] pr-1">
            <div className="px-2.5 py-1 text-[10px] font-extrabold uppercase tracking-wider text-slate-400">
              <span>Navigation Principale</span>
            </div>

            <div className="space-y-1.5">
              {mainSections.map((section) => {
                const SectionIcon = section.icon;
                const isSectionActive = activeSectionId === section.id;
                return (
                  <button
                    key={section.id}
                    onClick={() => handleSelectSection(section.id)}
                    className={`group flex w-full items-center justify-between rounded-xl p-2.5 text-xs transition-all ${
                      isSectionActive
                        ? "bg-gradient-to-r from-cyan-500/20 via-blue-500/15 to-indigo-500/20 text-cyan-300 font-bold border border-cyan-500/40 shadow-[0_0_20px_rgba(6,182,212,0.18)]"
                        : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent"
                    }`}
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div
                        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border transition ${
                          isSectionActive
                            ? "bg-cyan-500/20 border-cyan-400/50 text-cyan-300"
                            : "bg-slate-900 border-slate-800 text-slate-400 group-hover:border-slate-700 group-hover:text-slate-200"
                        }`}
                      >
                        <SectionIcon className="h-4 w-4" />
                      </div>

                      <div className="text-left min-w-0">
                        <div className="flex items-center gap-1.5 truncate">
                          <span className={`font-mono text-[11px] font-bold ${isSectionActive ? "text-cyan-400" : "text-slate-500"}`}>
                            {section.number}.
                          </span>
                          <span className="truncate font-semibold text-xs text-white">
                            {section.title}
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-500 truncate">
                          {section.items.length} modules
                        </div>
                      </div>
                    </div>

                    <div className="shrink-0 pl-1">
                      {isSectionActive ? (
                        <span className="flex h-2 w-2 rounded-full bg-cyan-400 shadow-[0_0_8px_rgba(6,182,212,0.8)]" />
                      ) : (
                        <ArrowRight className="h-3.5 w-3.5 text-slate-600 opacity-0 group-hover:opacity-100 transition" />
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Telemetry card at bottom of sidebar */}
          <div className="mt-3 rounded-xl border border-slate-800/90 bg-slate-900/60 p-3 text-[11px] space-y-1.5 backdrop-blur-md">
            <div className="flex items-center justify-between text-slate-400">
              <span className="flex items-center gap-1.5 font-medium">
                <span className="h-1.5 w-1.5 rounded-full bg-cyan-400 animate-pulse" />
                Readiness Score :
              </span>
              <span className="font-bold text-cyan-300 font-mono">
                {readinessReport ? `${readinessReport.overall_score}/100` : summary?.health?.score ? `${summary.health.score}/100` : "En attente"}
              </span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>Complétude globale :</span>
              <span className="font-semibold text-slate-200 font-mono">
                {summary ? `${summary.global_completeness_pct}%` : "—"}
              </span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>Actions traçables :</span>
              <span className="font-semibold text-indigo-400 font-mono">{auditLog.length}</span>
            </div>
          </div>
        </aside>

        {/* Content Area */}
        <main className="flex-1 overflow-y-auto p-6 max-w-7xl mx-auto w-full space-y-6">
          {/* SECTION HEADER, BREADCRUMB & SUB-NAVIGATION */}
          <div className="space-y-3 pb-2 border-b border-slate-800/80">
            {/* Breadcrumb & Section Navigation Strip */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs">
                <button
                  onClick={() => handleSelectSection("section_overview")}
                  className="text-slate-400 hover:text-cyan-400 transition"
                >
                  Tableau de bord
                </button>
                <span className="text-slate-600">/</span>
                <button
                  onClick={() => handleSelectSection(activeSection.id)}
                  className={`hover:text-cyan-400 transition font-medium ${
                    activeTab === "hub" || activeSection.id === "section_overview" ? "text-cyan-300 font-semibold" : "text-slate-400"
                  }`}
                >
                  {activeSection.number}. {activeSection.title}
                </button>
                {activeTab !== "hub" && activeItem && activeSection.id !== "section_overview" && (
                  <>
                    <span className="text-slate-600">/</span>
                    <span className="text-white font-semibold">{activeItem.label}</span>
                  </>
                )}
              </div>

              {/* Back to section hub button */}
              {activeTab !== "hub" && activeSection.id !== "section_overview" && (
                <button
                  onClick={() => setActiveTab("hub")}
                  className="flex items-center gap-1.5 text-xs text-slate-400 hover:text-cyan-300 font-medium transition"
                >
                  <span>← Sommaire de la section ({activeSection.items.length} modules)</span>
                </button>
              )}
            </div>

            {/* Section Sub-Navigation Pills (internal navigation) */}
            <div className="flex flex-wrap items-center gap-2 pt-1">
              {/* If section is not Section 1, allow opening the Hub */}
              {activeSection.id !== "section_overview" && (
                <button
                  onClick={() => setActiveTab("hub")}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    activeTab === "hub"
                      ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-[0_0_12px_rgba(6,182,212,0.15)]"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" />
                  <span>Vue d'ensemble de la section</span>
                </button>
              )}

              {/* Sub-items pills */}
              {activeSection.items.map((item) => {
                const ItemIcon = item.icon;
                const isItemActive = activeTab === item.id;
                const isDisabled = item.disabled;
                return (
                  <button
                    key={item.id}
                    onClick={() => !isDisabled && navigateToTab(item.id)}
                    disabled={isDisabled}
                    className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      isItemActive
                        ? "bg-gradient-to-r from-cyan-500/20 to-indigo-500/20 text-cyan-300 font-bold border border-cyan-500/30 shadow-[0_0_12px_rgba(6,182,212,0.15)]"
                        : isDisabled
                        ? "cursor-not-allowed text-slate-600 opacity-40"
                        : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent"
                    }`}
                  >
                    <ItemIcon className={`h-3.5 w-3.5 ${isItemActive ? "text-cyan-400" : "text-slate-500"}`} />
                    <span>{item.label}</span>
                    {item.badge && (
                      <span className="rounded bg-indigo-500/20 px-1 py-0.2 text-[9px] font-mono font-bold text-indigo-300 border border-indigo-500/30">
                        {item.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          {/* SECTION HUB PAGE (CARDS VIEW) */}
          {activeTab === "hub" && activeSection.id !== "section_overview" && (
            <div className="space-y-6">
              {/* Section Header Card */}
              <div className="rounded-2xl border border-slate-800 bg-gradient-to-r from-slate-900/90 via-slate-900/60 to-indigo-950/20 p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="flex items-start gap-4">
                  <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500/20 to-indigo-500/20 text-cyan-400 border border-cyan-500/30 shrink-0 shadow-lg shadow-cyan-500/10">
                    {React.createElement(activeSection.icon, { className: "h-6 w-6" })}
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-cyan-400">Étape {activeSection.number}</span>
                      <span className="text-slate-600">•</span>
                      <span className="text-xs text-slate-400">{activeSection.items.length} modules disponibles</span>
                    </div>
                    <h2 className="text-xl font-bold text-white mt-0.5">{activeSection.title}</h2>
                    <p className="text-xs text-slate-400 mt-1 max-w-2xl">{activeSection.description}</p>
                  </div>
                </div>

                {filename && (
                  <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs text-slate-300 shrink-0">
                    <span className="text-slate-500">Dataset actif :</span>
                    <span className="font-mono font-bold text-white">{filename}</span>
                  </div>
                )}
              </div>

              {/* Dataset required warning if !sessionId */}
              {!sessionId && (
                <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-6 flex items-start gap-4">
                  <AlertCircle className="h-6 w-6 text-amber-400 shrink-0 mt-0.5" />
                  <div className="space-y-2">
                    <h3 className="text-sm font-bold text-amber-200">Dataset Requis pour Débloquer cette Section</h3>
                    <p className="text-xs text-slate-300 leading-relaxed">
                      Pour accéder aux fonctionnalités de <strong>{activeSection.title}</strong>, veuillez d'abord charger un jeu de données ou utiliser le dataset bancaire de démonstration.
                    </p>
                    <button
                      onClick={() => navigateToTab("upload")}
                      className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 px-4 py-2 text-xs font-semibold text-white transition shadow"
                    >
                      <Upload className="h-4 w-4" />
                      <span>Importer un Dataset Maintenant</span>
                    </button>
                  </div>
                </div>
              )}

              {/* Interactive Cards Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
                {activeSection.items.map((item, idx) => {
                  const ItemIcon = item.icon;
                  const isDisabled = item.disabled;
                  return (
                    <div
                      key={item.id}
                      onClick={() => !isDisabled && navigateToTab(item.id)}
                      className={`group rounded-2xl border p-5 transition-all duration-200 flex flex-col justify-between ${
                        isDisabled
                          ? "border-slate-800/40 bg-slate-900/20 opacity-50 cursor-not-allowed"
                          : "border-slate-800 bg-slate-900/60 hover:border-cyan-500/50 hover:bg-slate-900/90 hover:shadow-lg hover:shadow-cyan-500/5 cursor-pointer hover:-translate-y-0.5"
                      }`}
                    >
                      <div className="space-y-3">
                        <div className="flex items-center justify-between">
                          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-800/80 border border-slate-700/50 text-cyan-400 group-hover:bg-cyan-500/20 group-hover:border-cyan-500/40 transition">
                            <ItemIcon className="h-5 w-5" />
                          </div>
                          <div className="flex items-center gap-1.5">
                            {item.badge && (
                              <span className="rounded-md bg-indigo-500/20 px-2 py-0.5 text-[10px] font-mono font-bold text-indigo-300 border border-indigo-500/30">
                                {item.badge}
                              </span>
                            )}
                            <span className="text-[11px] font-mono text-slate-500 font-semibold">
                              {activeSection.number}.{idx + 1}
                            </span>
                          </div>
                        </div>

                        <div>
                          <h3 className="text-sm font-bold text-white group-hover:text-cyan-300 transition">
                            {item.label}
                          </h3>
                          <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                            {item.description}
                          </p>
                        </div>
                      </div>

                      <div className="pt-4 mt-3 border-t border-slate-800/60 flex items-center justify-between">
                        <span className="text-[11px] font-medium text-slate-400 group-hover:text-cyan-400 transition">
                          {isDisabled ? "Dataset requis" : "Ouvrir ce module"}
                        </span>
                        <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-slate-800/60 text-slate-400 group-hover:bg-cyan-500 group-hover:text-white transition">
                          <ArrowRight className="h-3.5 w-3.5" />
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* TAB 0: OVERVIEW & 3D COCKPIT */}
          {activeTab === "overview" && !sessionId && (
            <div className="space-y-8 py-4">
              <div className="relative overflow-hidden rounded-3xl border border-slate-800 bg-gradient-to-br from-slate-950 via-indigo-950/30 to-slate-950 p-10 shadow-2xl backdrop-blur-2xl">
                <div className="absolute -top-24 -right-24 h-96 w-96 rounded-full bg-cyan-500/10 blur-3xl pointer-events-none" />
                <div className="absolute -bottom-24 -left-24 h-96 w-96 rounded-full bg-indigo-950/300/10 blur-3xl pointer-events-none" />

                <div className="relative z-10 max-w-3xl space-y-6">
                  <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-950/40 px-3.5 py-1 text-xs font-semibold text-cyan-300">
                    <Activity className="h-3.5 w-3.5 text-cyan-400 animate-pulse" />
                    <span>Plateforme Professionnelle de Data Preparation & ML Preprocessing</span>
                  </div>

                  <h1 className="text-4xl sm:text-5xl font-black tracking-tight text-white leading-tight">
                    DataPrep <span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-sky-300 to-indigo-400">Intelligence</span>
                  </h1>

                  <p className="text-base text-slate-300 leading-relaxed">
                    Environnement unifié d'ingénierie des données scientifiques : diagnostic décisionnel automatique, prévention stricte du data leakage, rééquilibrage avancé (ROS, RUS, SMOTE), traçabilité intégrale et export de pipelines scikit-learn reproductibles.
                  </p>

                  <div className="flex flex-wrap gap-4 pt-2">
                    <button
                      onClick={() => navigateToTab("upload")}
                      className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-6 py-3.5 text-sm font-bold text-white shadow-lg shadow-cyan-500/25 hover:from-cyan-400 hover:to-blue-500 transition-all hover:scale-105"
                    >
                      <Upload className="h-4 w-4" />
                      <span>Importer un Dataset pour Démarrer</span>
                      <ArrowRight className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              </div>

              {/* Feature Pillars Showcase */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/40 p-6 backdrop-blur-xl space-y-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-950 border border-cyan-800/50 text-cyan-400">
                    <Compass className="h-5 w-5" />
                  </div>
                  <h3 className="text-base font-bold text-white">Learning Paradigm Intelligence</h3>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Détection automatique du paradigme (Supervisé classification/régression vs Non-Supervisé) avec scoring multi-critères explicable des variables cibles candidates.
                  </p>
                </div>

                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/40 p-6 backdrop-blur-xl space-y-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-950 border border-indigo-800/50 text-indigo-400">
                    <ShieldCheck className="h-5 w-5" />
                  </div>
                  <h3 className="text-base font-bold text-white">Data Leakage Guardian</h3>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Audit de sécurité à 6 points garantissant une étanchéité absolue entre Train et Test : fit des scalers exclusif sur Train, isolement du SMOTE.
                  </p>
                </div>

                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/40 p-6 backdrop-blur-xl space-y-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-950 border border-emerald-800/50 text-emerald-400">
                    <GitBranch className="h-5 w-5" />
                  </div>
                  <h3 className="text-base font-bold text-white">Pipeline Builder & What-If Lab</h3>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Générateur de code Python Scikit-Learn prêt pour la production et banc d'essai comparatif empirique en temps réel (Imputation, Scalers).
                  </p>
                </div>
              </div>
            </div>
          )}

          {activeTab === "overview" && sessionId && (
            <div className="space-y-6">
              {/* Header Telemetry Banner - Compact & Professional */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-xl border border-slate-800 bg-gradient-to-r from-slate-900/90 via-slate-900/70 to-indigo-950/30 px-5 py-3.5 shadow-lg backdrop-blur-xl">
                <div className="flex items-center gap-3">
                  <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-cyan-500/10 border border-cyan-500/20 text-cyan-400">
                    <Activity className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="flex h-1.5 w-1.5 rounded-full bg-cyan-400 animate-ping" />
                      <h2 className="text-base font-bold tracking-tight text-white">
                        Cockpit & Intelligence Globale
                      </h2>
                      <span className="hidden md:inline rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-slate-300 border border-slate-700">
                        {filename || "Dataset actif"}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400">
                      Vue d'ensemble télémétrique, préparation ML-Ready et cycle de gouvernance
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    onClick={() => navigateToTab("paradigm")}
                    className="flex items-center gap-1.5 rounded-lg border border-cyan-500/30 bg-cyan-950/30 px-3 py-1.5 text-xs font-semibold text-cyan-300 hover:bg-cyan-900/40 hover:border-cyan-500 transition shadow-sm"
                  >
                    <Compass className="h-3.5 w-3.5 text-cyan-400" />
                    <span>Paradigm Lab</span>
                  </button>
                  <button
                    onClick={() => navigateToTab("leakage")}
                    className="flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-1.5 text-xs font-semibold text-rose-300 hover:bg-rose-900/40 hover:border-rose-500 transition shadow-sm"
                  >
                    <ShieldCheck className="h-3.5 w-3.5 text-rose-400" />
                    <span>Leakage Guardian</span>
                  </button>
                  <button
                    onClick={() => navigateToTab("copilot")}
                    className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-600 to-cyan-600 px-3.5 py-1.5 text-xs font-bold text-white hover:opacity-95 transition shadow-sm shadow-indigo-500/20"
                  >
                    <Bot className="h-3.5 w-3.5" />
                    <span>Copilot IA</span>
                  </button>
                </div>
              </div>

              {/* 6-Stage Scientific Lifecycle Progress Stepper - Strict User Action Distinction */}
              <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4 shadow-lg backdrop-blur">
                <div className="flex items-center justify-between mb-3">
                  <div className="flex items-center gap-2">
                    <Layers className="h-4 w-4 text-cyan-400" />
                    <span className="text-xs font-bold uppercase tracking-wider text-white">
                      Cycle de Vie du Dataset : Du Brut au ML-Ready
                    </span>
                  </div>
                  <span className="text-[11px] font-mono text-cyan-400 bg-cyan-950/60 px-2.5 py-0.5 rounded border border-cyan-800/60">
                    {mlSplitResult
                      ? (readinessReport?.overall_score ?? 0) >= 80
                        ? "Étape 6/6 : Validation & Export ML-Ready"
                        : "Étape 6/6 : Optimisation requise"
                      : isTargetUserConfirmed
                      ? auditLog.length > 0
                        ? "Étape 5/6 : Partitionnement Train/Test (À réaliser)"
                        : "Étape 4/6 : Nettoyage & Préparation (À réaliser)"
                      : (targetColumn || learningParadigm?.recommended_target)
                      ? "Étape 3/6 : Cible ML suggérée (À confirmer par l'utilisateur)"
                      : "Étape 2/6 : Examen du diagnostic (Action requise)"}
                  </span>
                </div>
                <div className="grid grid-cols-2 md:grid-cols-6 gap-2 text-xs">
                  {/* Step 1 - Automatique après import */}
                  <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-2.5 space-y-1">
                    <div className="flex items-center justify-between text-[10px] font-bold text-emerald-400">
                      <span>1. IMPORT & PROFIL</span>
                      <span className="text-[9px] uppercase px-1.5 py-0.2 rounded bg-emerald-900/60 text-emerald-300">Auto ✓</span>
                    </div>
                    <div className="font-semibold text-slate-200 text-[11px] truncate">{filename || "Dataset"}</div>
                    <div className="text-[10px] text-emerald-300/80">{shape?.[0]} lig. × {shape?.[1]} col.</div>
                  </div>

                  {/* Step 2 - À examiner par l'utilisateur */}
                  <div className="rounded-xl border border-cyan-500/40 bg-cyan-950/20 p-2.5 space-y-1 ring-1 ring-cyan-500/20">
                    <div className="flex items-center justify-between text-[10px] font-bold text-cyan-400">
                      <span>2. DIAGNOSTIC 8 AXES</span>
                      <span className="text-[9px] uppercase px-1.5 py-0.2 rounded bg-cyan-900/60 text-cyan-300">À examiner</span>
                    </div>
                    <div className="font-semibold text-slate-200 text-[11px]">Audit Qualité</div>
                    <div className="text-[10px] text-cyan-300/80">{qualityIssues.length} anomalie(s) détectée(s)</div>
                  </div>

                  {/* Step 3 - Cible ML avec distinction stricte Détectée / Suggérée / Confirmée */}
                  <div className={`rounded-xl border p-2.5 space-y-1 ${
                    isTargetUserConfirmed && targetColumn
                      ? "border-emerald-500/30 bg-emerald-950/20"
                      : (targetColumn || learningParadigm?.recommended_target)
                      ? "border-amber-500/30 bg-amber-950/10"
                      : "border-slate-800 bg-slate-900/40"
                  }`}>
                    <div className="flex items-center justify-between text-[10px] font-bold">
                      <span className={isTargetUserConfirmed && targetColumn ? "text-emerald-400" : (targetColumn || learningParadigm?.recommended_target) ? "text-amber-400" : "text-slate-400"}>
                        3. CIBLE ML
                      </span>
                      <span className={`text-[9px] uppercase px-1.5 py-0.2 rounded ${
                        isTargetUserConfirmed && targetColumn
                          ? "bg-emerald-900/60 text-emerald-300"
                          : (targetColumn || learningParadigm?.recommended_target)
                          ? "bg-amber-900/60 text-amber-300"
                          : "bg-slate-800 text-slate-400"
                      }`}>
                        {isTargetUserConfirmed && targetColumn
                          ? "Confirmée par l'utilisateur ✓"
                          : (targetColumn || learningParadigm?.recommended_target)
                          ? "Suggérée — À confirmer"
                          : "Non définie"}
                      </span>
                    </div>
                    <div className="font-semibold text-slate-200 text-[11px] truncate">
                      {targetColumn || learningParadigm?.recommended_target || "Aucune (Clustering)"}
                    </div>
                    <div className="text-[10px] flex items-center justify-between">
                      <span className={isTargetUserConfirmed && targetColumn ? "text-emerald-300/80" : "text-amber-300/80"}>
                        {isTargetUserConfirmed && targetColumn
                          ? "Supervisé validé"
                          : (targetColumn || learningParadigm?.recommended_target)
                          ? "Détectée automatiquement"
                          : "Mode non-supervisé"}
                      </span>
                      {!isTargetUserConfirmed && (targetColumn || learningParadigm?.recommended_target) && (
                        <button
                          onClick={() => handleConfirmTarget(targetColumn || learningParadigm?.recommended_target || "")}
                          className="text-[9px] font-semibold text-cyan-300 underline hover:text-cyan-200 ml-1"
                        >
                          Valider
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Step 4 - Nettoyage */}
                  <div className={`rounded-xl border p-2.5 space-y-1 ${auditLog.length > 0 ? "border-emerald-500/30 bg-emerald-950/20" : "border-slate-800 bg-slate-900/40"
                    }`}>
                    <div className={`flex items-center justify-between text-[10px] font-bold ${auditLog.length > 0 ? "text-emerald-400" : "text-slate-400"
                      }`}>
                      <span>4. NETTOYAGE</span>
                      <span className={`text-[9px] uppercase px-1.5 py-0.2 rounded ${auditLog.length > 0 ? "bg-emerald-900/60 text-emerald-300" : "bg-slate-800 text-slate-400"}`}>
                        {auditLog.length > 0 ? `${auditLog.length} action(s) ✓` : "Non démarré"}
                      </span>
                    </div>
                    <div className="font-semibold text-slate-200 text-[11px]">Audit Trail</div>
                    <div className={`text-[10px] ${auditLog.length > 0 ? "text-emerald-300/80" : "text-slate-400"}`}>
                      {auditLog.length > 0 ? "Traçabilité active" : "Recommandations prêtes"}
                    </div>
                  </div>

                  {/* Step 5 - Split Train/Test */}
                  <div className={`rounded-xl border p-2.5 space-y-1 ${mlSplitResult ? "border-emerald-500/30 bg-emerald-950/20" : "border-slate-800 bg-slate-900/40"
                    }`}>
                    <div className={`flex items-center justify-between text-[10px] font-bold ${mlSplitResult ? "text-emerald-400" : "text-slate-400"
                      }`}>
                      <span>5. PARTITIONNEMENT</span>
                      <span className={`text-[9px] uppercase px-1.5 py-0.2 rounded ${mlSplitResult ? "bg-emerald-900/60 text-emerald-300" : "bg-slate-800 text-slate-400"}`}>
                        {mlSplitResult ? "Isolé ✓" : "Non exécuté"}
                      </span>
                    </div>
                    <div className="font-semibold text-slate-200 text-[11px]">
                      {mlSplitResult ? "Disjoint & Isolé" : "Split Train/Test"}
                    </div>
                    <div className={`text-[10px] ${mlSplitResult ? "text-emerald-300/80" : "text-slate-400"}`}>
                      {mlSplitResult ? `${mlSplitResult.shapes.X_train[0]} / ${mlSplitResult.shapes.X_test[0]}` : "Zero Leakage requis"}
                    </div>
                  </div>

                  {/* Step 6 - Validation ML-Ready */}
                  <div className={`rounded-xl border p-2.5 space-y-1 ${mlSplitResult && (readinessReport?.overall_score ?? 0) >= 80 ? "border-emerald-500/30 bg-emerald-950/20" : "border-slate-800 bg-slate-900/40"
                    }`}>
                    <div className={`flex items-center justify-between text-[10px] font-bold ${mlSplitResult && (readinessReport?.overall_score ?? 0) >= 80 ? "text-emerald-400" : "text-slate-400"
                      }`}>
                      <span>6. ML-READY</span>
                      <span className={`text-[9px] uppercase px-1.5 py-0.2 rounded ${mlSplitResult && (readinessReport?.overall_score ?? 0) >= 80 ? "bg-emerald-900/60 text-emerald-300" : "bg-slate-800 text-slate-400"}`}>
                        {mlSplitResult && (readinessReport?.overall_score ?? 0) >= 80 ? "ML-Ready ✓" : "Non atteint"}
                      </span>
                    </div>
                    <div className="font-semibold text-slate-200 text-[11px]">Export & Code</div>
                    <div className={`text-[10px] ${mlSplitResult && (readinessReport?.overall_score ?? 0) >= 80 ? "text-emerald-300/80" : "text-slate-400"}`}>
                      Score : {readinessReport?.overall_score ?? summary?.health?.score ?? 0}/100
                    </div>
                  </div>
                </div>
              </div>

              {/* Scores & 6 Pillars + 3D Tensor Centerpiece Grid */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-6 flex flex-col">
                  <ReadinessGauge3D
                    report={readinessReport}
                    initialScore={readinessInitial ?? undefined}
                    delta={readinessDelta ?? undefined}
                    onNavigateToTab={(tabId) => navigateToTab(tabId)}
                  />
                </div>
                <div className="lg:col-span-6 flex flex-col">
                  <DataTensorCenterpiece
                    nRows={shape?.[0] || 0}
                    nCols={shape?.[1] || 0}
                    healthScore={readinessReport?.overall_score ?? summary?.health?.score ?? 0}
                    healthGrade={
                      readinessReport?.grade ??
                      (readinessReport?.overall_score !== undefined
                        ? readinessReport.overall_score >= 85
                          ? "A"
                          : readinessReport.overall_score >= 70
                          ? "B"
                          : readinessReport.overall_score >= 50
                          ? "C"
                          : readinessReport.overall_score >= 35
                          ? "D"
                          : "F"
                        : summary?.health?.grade ?? "B")
                    }
                    paradigm={learningParadigm?.recommended_paradigm ?? null}
                    targetColumn={targetColumn || null}
                    recommendedTarget={learningParadigm?.recommended_target || null}
                    isTargetConfirmed={isTargetUserConfirmed}
                    hasSplit={Boolean(mlSplitResult)}
                    operationsCount={auditLog.length}
                    onConfirmTarget={handleConfirmTarget}
                    onExploreDiagnostics={() => navigateToTab("diagnostics")}
                    onOpenPipeline={() => navigateToTab("pipeline_builder")}
                  />
                </div>
              </div>

              {/* Quick Paradigm & Architecture Telemetry */}
              {learningParadigm && (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 backdrop-blur-md">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                      Paradigme Détecté
                    </div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className="text-base font-bold text-cyan-300">
                        {learningParadigm.recommended_paradigm.includes("SUPERVISED") ? "Supervisé" : "Non-Supervisé"}
                      </span>
                      <span className="rounded bg-cyan-950 px-2 py-0.5 text-[10px] font-mono text-cyan-400 border border-cyan-800">
                        {learningParadigm.recommended_subtask.replace("_", " ")}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">
                      Confiance : {(learningParadigm.confidence * 100).toFixed(0)}% • Algorithme déterministe
                    </p>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 backdrop-blur-md">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                      Cible Recommandée (y)
                    </div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className="text-base font-bold text-indigo-300">
                        {learningParadigm.recommended_target || "Aucune (Clustering)"}
                      </span>
                      {learningParadigm.candidate_targets?.[0] && (
                        <span className="rounded bg-indigo-950 px-2 py-0.5 text-[10px] font-mono text-indigo-400 border border-indigo-800">
                          Score {Math.round(learningParadigm.candidate_targets[0].target_score <= 1.0 ? learningParadigm.candidate_targets[0].target_score * 100 : learningParadigm.candidate_targets[0].target_score)}/100
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400 truncate">
                      {learningParadigm.rationale || "Paradigme non-supervisé sans target explicite"}
                    </p>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 backdrop-blur-md">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                      Gouvernance & Audit TP
                    </div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className="text-base font-bold text-emerald-300">
                        {auditLog.length} Actions Traçables
                      </span>
                      <span className="rounded bg-emerald-950 px-2 py-0.5 text-[10px] font-mono text-emerald-400 border border-emerald-800">
                        Excel 6-Sheets
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">
                      Conforme 100% exigences académiques & reproductibilité scikit-learn
                    </p>
                  </div>
                </div>
              )}

              {/* Live Dataset Table Preview */}
              {previewRows.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-xl backdrop-blur-xl space-y-3">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-sm font-bold text-white flex items-center gap-2">
                        <Eye className="h-4 w-4 text-cyan-400" />
                        <span>Aperçu Dynamique du Dataset</span>
                        <span className="text-xs font-mono font-normal text-slate-400">
                          ({shape?.[0]} lignes × {shape?.[1]} colonnes)
                        </span>
                      </h3>
                    </div>
                    <span className="text-[11px] text-slate-400 font-mono">15 premières lignes affichées</span>
                  </div>

                  <div className="overflow-x-auto rounded-lg border border-slate-800">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead className="bg-slate-950/80 border-b border-slate-800 text-slate-300">
                        <tr>
                          {columns.map((col) => (
                            <th key={col} className="px-3 py-2 font-semibold whitespace-nowrap">
                              <div className="flex flex-col">
                                <span className="text-slate-200">{col}</span>
                                <span className="text-[10px] font-mono font-normal text-slate-500">
                                  {dtypes[col] || "object"}
                                </span>
                              </div>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 bg-slate-900/40 text-slate-300">
                        {previewRows.slice(0, 10).map((row, idx) => (
                          <tr key={idx} className="hover:bg-slate-800/40 transition font-mono text-[11px]">
                            {columns.map((col) => {
                              const val = row[col];
                              const isNull = val === null || val === undefined;
                              return (
                                <td key={col} className="px-3 py-1.5 whitespace-nowrap">
                                  {isNull ? (
                                    <span className="rounded bg-rose-950/60 px-1 py-0.5 text-[10px] text-rose-400">
                                      NaN
                                    </span>
                                  ) : typeof val === "number" ? (
                                    <span className="text-cyan-300">{Number.isInteger(val) ? val : val.toFixed(4)}</span>
                                  ) : (
                                    <span className="text-slate-300">{String(val)}</span>
                                  )}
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
            </div>
          )}

          {/* TAB 1: UPLOAD */}
          {activeTab === "upload" && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 shadow-sm text-center">
                <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-tr from-cyan-500 to-blue-600 text-white mb-4 shadow-lg shadow-cyan-500/20">
                  <Upload className="h-7 w-7" />
                </div>
                <h2 className="text-xl font-bold text-white">
                  Importez votre Dataset Tabulaire
                </h2>
                <p className="mt-1 text-sm text-slate-500 max-w-lg mx-auto">
                  Prend en charge les formats <strong>CSV</strong> (détection séparateur & encodage), <strong>Excel (.xlsx, .xls)</strong> et <strong>JSON / JSONL</strong>.
                </p>

                <div className="mt-6 flex flex-wrap items-center justify-center gap-4">
                  <label className="relative cursor-pointer rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-cyan-500/25 hover:brightness-110 transition">
                    <span>Sélectionner un fichier</span>
                    <input
                      type="file"
                      className="sr-only"
                      accept=".csv,.xlsx,.xls,.json,.jsonl,.ndjson,.txt"
                      onChange={handleFileUpload}
                      disabled={loading}
                    />
                  </label>

                  <button
                    onClick={handleLoadSampleFraud}
                    disabled={loading}
                    className="flex items-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-950/40 px-5 py-3 text-sm font-semibold text-indigo-300 hover:bg-indigo-900/50 hover:border-indigo-400 transition shadow-md"
                  >
                    <Sparkles className="h-4 w-4 text-indigo-400" />
                    <span>Charger le Dataset de Référence (Fraude Bancaire 500 × 14)</span>
                  </button>
                </div>
                {loading && <p className="mt-3 text-xs text-cyan-400 font-medium">Analyse et chargement du fichier en cours...</p>}
              </div>

              {/* Data Preview Table */}
              {sessionId && previewRows.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-200">
                      Aperçu des Données Brutes ({shape?.[0]} lignes × {shape?.[1]} colonnes)
                    </h3>
                    <span className="text-xs text-slate-400">15 premières lignes</span>
                  </div>
                  <div className="overflow-x-auto rounded-lg border border-slate-800">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead className="bg-slate-800/60 border-b border-slate-800 text-slate-400">
                        <tr>
                          {columns.map((col) => (
                            <th key={col} className="px-3 py-2.5 font-semibold whitespace-nowrap">
                              <div>{col}</div>
                              <span className="text-[10px] text-slate-400 font-normal">{dtypes[col]}</span>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
                        {previewRows.map((row, idx) => (
                          <tr key={idx} className="hover:bg-slate-800/40">
                            {columns.map((col) => (
                              <td key={col} className="px-3 py-2 whitespace-nowrap text-slate-300">
                                {row[col] !== "" && row[col] !== null ? String(row[col]) : <span className="text-rose-400 italic font-sans text-[10px]">NaN</span>}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 2: GLOBAL DASHBOARD */}
          {activeTab === "dashboard" && summary && (
            <div className="space-y-6">
              {/* Health Score & Key Metrics */}
              <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                {/* Health Score Card */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm flex items-center gap-4">
                  <div
                    className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl font-bold text-xl text-white shadow-md ${summary.health.score >= 75
                        ? "bg-emerald-600 shadow-emerald-500/20"
                        : summary.health.score >= 50
                          ? "bg-amber-500 shadow-amber-500/20"
                          : "bg-rose-600 shadow-rose-500/20"
                      }`}
                  >
                    {summary.health.grade}
                  </div>
                  <div>
                    <span className="text-xs font-medium text-slate-400">Qualité des Données (Santé)</span>
                    <h3 className="text-2xl font-bold text-white">{summary.health.score}/100</h3>
                    <span className="text-[11px] text-slate-400">Hygiène Brute Globale</span>
                  </div>
                </div>

                {/* Rows & Columns */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm">
                  <span className="text-xs font-medium text-slate-500">Volumétrie</span>
                  <h3 className="text-2xl font-bold text-white">{summary.rows}</h3>
                  <span className="text-xs text-slate-500">{summary.columns} colonnes ({summary.memory_kb} KB)</span>
                </div>

                {/* Missing Rate */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm">
                  <span className="text-xs font-medium text-slate-500">Complétude Globale</span>
                  <h3 className="text-2xl font-bold text-cyan-400">{summary.global_completeness_pct}%</h3>
                  <span className="text-xs text-slate-500">{summary.total_missing_cells} cellules manquantes</span>
                </div>

                {/* Duplicate Rows */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm">
                  <span className="text-xs font-medium text-slate-500">Lignes Dupliquées</span>
                  <h3 className="text-2xl font-bold text-white">{summary.duplicate_rows}</h3>
                  <span className="text-xs text-slate-500">{summary.health.duplicates_pct}% du total</span>
                </div>
              </div>

              {/* Semantic Types Breakdown */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                <h3 className="text-sm font-semibold text-slate-200">
                  Répartition Sémantique des Variables
                </h3>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                  {Object.entries(summary.type_breakdown).map(([typeKey, count]) => (
                    <div key={typeKey} className="rounded-lg border border-slate-800/60 bg-slate-800/50 p-3 text-center">
                      <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">
                        {typeKey.replace(/_/g, " ")}
                      </span>
                      <span className="text-lg font-bold text-cyan-400">{count}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Educational alert */}
              <PedagogicalAlert
                title="Pourquoi évaluer le Score de Qualité des Données ?"
                concept="Hygiène Intrinsèque & Diagnostic Initial"
                explanation="Ce score (0-100) quantifie la propreté intrinsèque de la table brute avant tout modèle ML. Les pénalités ciblent les valeurs manquantes, les doublons, les features constantes sans variance et les valeurs aberrantes extrêmes."
                recommendationTip="Un score supérieur à 80/100 indique des données saines. En dessous de 60/100, une phase de nettoyage rigoureuse (imputation, filtrage) est indispensable."
              />
            </div>
          )}

          {/* TAB 3: ADVANCED SCIENTIFIC FEATURE ANALYSIS STUDIO */}
          {activeTab === "features" && sessionId && (
            <div className="space-y-6">
              {/* Type Override Toolbar */}
              {selectedFeature && classifications[selectedFeature] && (
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-slate-400">Modifier le type sémantique de '{selectedFeature}' :</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-xs font-mono text-cyan-300 border border-slate-700">
                      {classifications[selectedFeature]?.semantic_type}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <select
                      value={classifications[selectedFeature]?.semantic_type || ""}
                      onChange={(e) => handleTypeOverride(selectedFeature, e.target.value)}
                      className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-semibold text-cyan-300 focus:border-cyan-500 focus:outline-none"
                    >
                      <option value="NUMERICAL_CONTINUOUS">Numérique Continue</option>
                      <option value="NUMERICAL_DISCRETE">Numérique Discrète</option>
                      <option value="CATEGORICAL_NOMINAL">Catégorielle Nominale</option>
                      <option value="CATEGORICAL_ORDINAL">Catégorielle Ordinale</option>
                      <option value="BINARY">Binaire</option>
                      <option value="BOOLEAN">Booléenne</option>
                      <option value="DATETIME">Date / Heure</option>
                      <option value="IDENTIFIER">Identifiant / Clé</option>
                      <option value="TEXT_FREE">Texte Libre</option>
                      <option value="CONSTANT">Constante</option>
                    </select>
                  </div>
                </div>
              )}

              <AdvancedFeatureAnalysisStudio
                sessionId={sessionId}
                columns={columns}
                targetColumn={targetColumn || learningParadigm?.recommended_target || null}
                onNavigateToTab={(tabId) => navigateToTab(tabId)}
              />
            </div>
          )}

          {/* TAB 4: QUALITY ISSUES */}
          {activeTab === "quality" && (
            <div className="space-y-5">
              {/* Header & Filtres de Sévérité */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 backdrop-blur">
                <div>
                  <h3 className="text-base font-bold text-white flex items-center gap-2">
                    <AlertTriangle className="h-5 w-5 text-amber-400" />
                    <span>Détection Avancée des Problèmes de Qualité</span>
                  </h3>
                  <p className="text-xs text-slate-400 mt-1">
                    {qualityIssues.length} anomalie(s) identifiée(s) par niveau de sévérité scientifique et impact prédictif.
                  </p>
                </div>

                {/* Filtres par sévérité */}
                <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-950/80 p-1 text-xs">
                  <button
                    onClick={() => setQualitySeverityFilter("ALL")}
                    className={`rounded-lg px-3 py-1 font-semibold transition ${
                      qualitySeverityFilter === "ALL"
                        ? "bg-slate-800 text-white shadow-sm"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Toutes ({qualityIssues.length})
                  </button>
                  <button
                    onClick={() => setQualitySeverityFilter("CRITICAL")}
                    className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                      qualitySeverityFilter === "CRITICAL"
                        ? "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                        : "text-slate-400 hover:text-rose-300"
                    }`}
                  >
                    Critiques ({qualityIssues.filter((i) => i.severity === "CRITICAL").length})
                  </button>
                  <button
                    onClick={() => setQualitySeverityFilter("WARNING")}
                    className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                      qualitySeverityFilter === "WARNING"
                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                        : "text-slate-400 hover:text-amber-300"
                    }`}
                  >
                    Avertissements ({qualityIssues.filter((i) => i.severity === "WARNING").length})
                  </button>
                  <button
                    onClick={() => setQualitySeverityFilter("INFO")}
                    className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                      qualitySeverityFilter === "INFO"
                        ? "bg-blue-500/20 text-blue-300 border border-blue-500/40"
                        : "text-slate-400 hover:text-blue-300"
                    }`}
                  >
                    Informations ({qualityIssues.filter((i) => i.severity === "INFO").length})
                  </button>
                </div>
              </div>

              {/* Liste des anomalies traduites */}
              {qualityIssues.filter((i) => qualitySeverityFilter === "ALL" || i.severity === qualitySeverityFilter).length === 0 ? (
                <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-8 text-center text-emerald-300 font-medium">
                  {qualityIssues.length === 0
                    ? "🎉 Aucune anomalie critique détectée ! Vos données sont en excellent état."
                    : "Aucune anomalie ne correspond au filtre de sévérité sélectionné."}
                </div>
              ) : (
                <div className="space-y-3.5">
                  {qualityIssues
                    .filter((i) => qualitySeverityFilter === "ALL" || i.severity === qualitySeverityFilter)
                    .map((issue) => {
                      const sev = translateQualitySeverity(issue.severity);
                      const translatedTitle = translateQualityTitle(issue.title);
                      const translatedCategory = translateQualityCategory(issue.category);
                      const translatedDesc = translateQualityDescription(issue.description);
                      const translatedAction = translateQualityAction(issue.suggested_action);

                      return (
                        <div
                          key={issue.id}
                          className={`rounded-2xl border p-5 shadow-sm transition bg-slate-900/60 ${
                            issue.severity === "CRITICAL"
                              ? "border-rose-500/30 bg-rose-950/10 hover:border-rose-500/50"
                              : issue.severity === "WARNING"
                              ? "border-amber-500/30 bg-amber-950/10 hover:border-amber-500/50"
                              : "border-blue-500/30 bg-blue-950/10 hover:border-blue-500/50"
                          }`}
                        >
                          <div className="flex items-start gap-3.5">
                            <div
                              className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl shadow-sm ${sev.iconClass}`}
                            >
                              <AlertTriangle className="h-4 w-4" />
                            </div>

                            <div className="flex-1 space-y-2 min-w-0">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex flex-wrap items-center gap-2">
                                  <h4 className="font-bold text-sm text-white">
                                    {translatedTitle}
                                  </h4>
                                  <span className="rounded-md px-2 py-0.5 text-[10px] font-bold font-mono uppercase bg-slate-800 text-slate-300 border border-slate-700">
                                    {translatedCategory}
                                  </span>
                                </div>
                                <span className={`rounded-md px-2 py-0.5 text-[10px] font-bold font-mono border ${sev.badgeClass}`}>
                                  {sev.label}
                                </span>
                              </div>

                              <p className="text-xs text-slate-300 leading-relaxed">
                                {translatedDesc}
                              </p>

                              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pt-1 text-xs border-t border-slate-800/80">
                                {issue.column && (
                                  <div className="text-[11px] text-slate-400">
                                    <span>Variable(s) : </span>
                                    <span className="font-mono font-semibold text-slate-200">{issue.column}</span>
                                  </div>
                                )}
                                {issue.affected_count !== undefined && issue.affected_count > 0 && (
                                  <div className="text-[11px] text-slate-400">
                                    <span>Impact : </span>
                                    <span className="font-mono font-semibold text-cyan-300">
                                      {issue.affected_count} valeur(s) ({issue.affected_pct}%)
                                    </span>
                                  </div>
                                )}
                                <div className="text-[11px] text-slate-400">
                                  <span>Action recommandée : </span>
                                  <strong className="text-cyan-400 font-mono">{translatedAction}</strong>
                                </div>
                              </div>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                </div>
              )}
            </div>
          )}

          {/* TAB 5: RECOMMENDATIONS ENGINE */}
          {activeTab === "recommendations" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-white">
                  Moteur de Recommandations Statistiques Explicables
                </h3>
                <p className="text-xs text-slate-500">
                  Chaque proposition est justifiée par les propriétés mathématiques et distributionnelles de la variable.
                </p>
              </div>

              <div className="space-y-4">
                {columns.map((col) => {
                  const rec = recommendations[col];
                  if (!rec) return null;

                  return (
                    <div key={col} className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-4">
                      <div className="flex items-center justify-between border-b border-slate-800/60 pb-3">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-white text-sm">{col}</span>
                          <span className="rounded bg-blue-950/30 px-2 py-0.5 text-[11px] font-semibold text-blue-400">
                            {rec.semantic_type}
                          </span>
                        </div>
                        <span className="text-xs text-slate-400">
                          NaN : {rec.missing_pct}%
                        </span>
                      </div>

                      {/* Missing Imputation Recommendation */}
                      {rec.cleaning_recommendation && (
                        <div className="rounded-lg border border-slate-800/60 bg-slate-800/50 p-3 space-y-2">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                            <Sparkles className="h-4 w-4 text-amber-500" />
                            <span>Imputation Recommandée : {rec.cleaning_recommendation.title}</span>
                          </div>
                          <p className="text-xs text-slate-400 leading-relaxed">
                            {rec.cleaning_recommendation.rationale}
                          </p>
                        </div>
                      )}

                      {/* Outlier Recommendation */}
                      {rec.outlier_recommendation && (
                        <div className="rounded-lg border border-slate-800/60 bg-slate-800/50 p-3 space-y-2">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                            <Sliders className="h-4 w-4 text-blue-500" />
                            <span>Traitement Outliers : {rec.outlier_recommendation.title}</span>
                          </div>
                          <p className="text-xs text-slate-400 leading-relaxed">
                            {rec.outlier_recommendation.rationale}
                          </p>
                        </div>
                      )}

                      {/* Scaling / Encoding Recommendation */}
                      {rec.transformation_recommendation && (
                        <div className="rounded-lg border border-slate-800/60 bg-slate-800/50 p-3 space-y-2">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                            <BrainCircuit className="h-4 w-4 text-indigo-500" />
                            <span>Transformation / Encodage : {rec.transformation_recommendation.title}</span>
                          </div>
                          <p className="text-xs text-slate-400 leading-relaxed">
                            {rec.transformation_recommendation.rationale}
                          </p>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* TAB 6: DATA CLEANING */}
          {activeTab === "cleaning" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-white">Module Interactif de Nettoyage</h3>
                <p className="text-xs text-slate-500">
                  Appliquez les opérations atomiques de nettoyage avec historique et annulation possible.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* 1. Remove Duplicates */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Trash2 className="h-4 w-4 text-rose-500" />
                    <h4 className="font-semibold text-sm text-slate-200">1. Suppression des Doublons</h4>
                  </div>
                  <p className="text-xs text-slate-500">
                    Détecte et supprime les lignes strictement identiques dans le dataset.
                  </p>
                  <button
                    onClick={handleDropDuplicates}
                    className="w-full rounded-lg bg-slate-800 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-900 transition shadow-sm"
                  >
                    Supprimer les doublons ({summary?.duplicate_rows || 0} lignes)
                  </button>
                </div>

                {/* 2. Drop Columns */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Filter className="h-4 w-4 text-amber-500" />
                    <h4 className="font-semibold text-sm text-slate-200">2. Suppression de Colonnes</h4>
                  </div>
                  <div className="max-h-32 overflow-y-auto space-y-1 border border-slate-800/60 rounded-lg p-2 bg-slate-800/40">
                    {columns.map((c) => (
                      <label key={c} className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={selectedColsToDrop.includes(c)}
                          onChange={(e) => {
                            if (e.target.checked) setSelectedColsToDrop([...selectedColsToDrop, c]);
                            else setSelectedColsToDrop(selectedColsToDrop.filter((x) => x !== c));
                          }}
                          className="rounded text-cyan-400"
                        />
                        <span className="truncate">{c}</span>
                      </label>
                    ))}
                  </div>
                  <button
                    onClick={handleDropColumns}
                    disabled={selectedColsToDrop.length === 0}
                    className="w-full rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-700 transition disabled:opacity-40"
                  >
                    Supprimer {selectedColsToDrop.length} colonne(s)
                  </button>
                </div>

                {/* 3. Univariate Imputation */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-blue-500" />
                    <h4 className="font-semibold text-sm text-slate-200">3. Imputation Univariée</h4>
                  </div>
                  <div className="space-y-2">
                    <select
                      value={imputeTargetCol}
                      onChange={(e) => setImputeTargetCol(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300"
                    >
                      <option value="">Sélectionner une colonne...</option>
                      {columns.map((c) => (
                        <option key={c} value={c}>{c} ({colProfiles[c]?.missing_count || 0} NaN)</option>
                      ))}
                    </select>

                    <select
                      value={imputeStrategy}
                      onChange={(e) => setImputeStrategy(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300 font-medium"
                    >
                      <option value="MEAN">Moyenne (Mean)</option>
                      <option value="MEDIAN">Médiane (Robuste aux outliers)</option>
                      <option value="MODE">Mode (Plus fréquent)</option>
                      <option value="CONSTANT">Valeur fixe personnalisée</option>
                      <option value="EXPLICIT_CATEGORY">Catégorie explicite ('Inconnu')</option>
                      <option value="FORWARD_FILL">Propagation avant (Forward Fill - ffill)</option>
                      <option value="BACKWARD_FILL">Propagation arrière (Backward Fill - bfill)</option>
                    </select>

                    {imputeStrategy === "CONSTANT" && (
                      <input
                        type="text"
                        placeholder="Valeur constante (ex: 0 ou -999)"
                        value={imputeCustomVal}
                        onChange={(e) => setImputeCustomVal(e.target.value)}
                        className="w-full rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
                      />
                    )}

                    <button
                      onClick={handleImpute}
                      disabled={!imputeTargetCol}
                      className="w-full rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white hover:brightness-110 transition disabled:opacity-40"
                    >
                      Appliquer l'imputation
                    </button>
                  </div>
                </div>

                {/* 4. Multivariate KNN & MICE Imputation */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <BrainCircuit className="h-4 w-4 text-indigo-400" />
                    <h4 className="font-semibold text-sm text-slate-200">4. Imputation Multivariée (KNN & MICE)</h4>
                  </div>
                  <p className="text-xs text-slate-400">
                    Estime les valeurs manquantes via scikit-learn : k plus proches voisins ou régression itérative (MICE Chained Equations).
                  </p>
                  <div className="space-y-2">
                    <div className="max-h-24 overflow-y-auto space-y-1 border border-slate-800/60 rounded-lg p-2 bg-slate-800/40">
                      {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                        <label key={c} className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={knnCols.includes(c)}
                            onChange={(e) => {
                              if (e.target.checked) setKnnCols([...knnCols, c]);
                              else setKnnCols(knnCols.filter((x) => x !== c));
                            }}
                            className="rounded text-indigo-500"
                          />
                          <span className="truncate">{c}</span>
                        </label>
                      ))}
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-slate-400">Nombre de voisins (k) :</span>
                      <input
                        type="number"
                        min="1"
                        max="20"
                        value={knnNeighbors}
                        onChange={(e) => setKnnNeighbors(parseInt(e.target.value) || 5)}
                        className="w-16 rounded-md border border-slate-700 bg-slate-800/60 px-2 py-1 text-xs text-center font-bold text-white"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-2 pt-1">
                      <button
                        onClick={handleKNNImpute}
                        disabled={knnCols.length === 0}
                        className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 transition disabled:opacity-40"
                      >
                        Exécuter KNN ({knnCols.length})
                      </button>
                      <button
                        onClick={handleIterativeImpute}
                        disabled={knnCols.length === 0}
                        className="rounded-lg bg-gradient-to-r from-purple-600 to-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:brightness-110 transition disabled:opacity-40"
                      >
                        MICE Itératif ({knnCols.length})
                      </button>
                    </div>
                  </div>
                </div>

                {/* 5. Outlier Treatment */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3 md:col-span-2">
                  <div className="flex items-center gap-2">
                    <Sliders className="h-4 w-4 text-blue-500" />
                    <h4 className="font-semibold text-sm text-slate-200">5. Traitement des Valeurs Aberrantes (Outliers)</h4>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <select
                      value={outlierCol}
                      onChange={(e) => setOutlierCol(e.target.value)}
                      className="rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300"
                    >
                      <option value="">Sélectionner une variable numérique...</option>
                      {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>

                    <select
                      value={outlierMethod}
                      onChange={(e) => setOutlierMethod(e.target.value)}
                      className="rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300"
                    >
                      <option value="IQR">Méthode IQR 1.5x (Interquartile)</option>
                      <option value="Z_SCORE">Méthode Z-Score (|z| &gt; 3.0)</option>
                    </select>

                    <select
                      value={outlierAction}
                      onChange={(e) => setOutlierAction(e.target.value)}
                      className="rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300 font-semibold"
                    >
                      <option value="WINSORIZE">Winsoriser (Écrêter aux bornes sans perte de ligne)</option>
                      <option value="FILTER">Filtrer (Supprimer les lignes contenant des outliers)</option>
                      <option value="FLAG">Marquer (Créer colonne binaire 'is_outlier')</option>
                    </select>
                  </div>

                  <button
                    onClick={handleOutliersAction}
                    disabled={!outlierCol}
                    className="w-full rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white hover:brightness-110 transition disabled:opacity-40"
                  >
                    Appliquer le traitement des outliers sur '{outlierCol || "..."}'
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* TAB 7: TRANSFORMATIONS & FEATURE ENGINEERING */}
          {activeTab === "transform" && (
            <div className="space-y-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
                <div>
                  <h3 className="text-base font-bold text-white flex items-center gap-2">
                    <Sliders className="h-5 w-5 text-cyan-400" />
                    Transformations & Feature Engineering
                  </h3>
                  <p className="text-xs text-slate-400">
                    Normalisation des échelles, symétrisation des distributions et encodage catégoriel avancé.
                  </p>
                </div>

                {/* Sub-navigation Categories inside Transformations & Scalers */}
                <div className="flex items-center gap-1.5 rounded-2xl border border-slate-800 bg-slate-900/90 p-1.5 shadow-inner">
                  <button
                    onClick={() => setTransformSubTab("scalers")}
                    className={`flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all ${
                      transformSubTab === "scalers"
                        ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm"
                        : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
                    }`}
                  >
                    <Sliders className="h-3.5 w-3.5" />
                    <span>Scalers & Normalisations</span>
                  </button>
                  <button
                    onClick={() => setTransformSubTab("encoding")}
                    className={`flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all ${
                      transformSubTab === "encoding"
                        ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm"
                        : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
                    }`}
                  >
                    <Binary className="h-3.5 w-3.5" />
                    <span>Encoding Studio</span>
                    <span className="rounded bg-cyan-500/20 px-1.5 py-0.2 text-[9px] font-mono font-bold text-cyan-300 border border-cyan-500/30">
                      9 Méthodes
                    </span>
                  </button>
                </div>
              </div>

              {/* Sub-section 1: Scalers & Classic Transformations */}
              {transformSubTab === "scalers" && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-in fade-in duration-200">
                  {/* 1. Scalers */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                    <h4 className="font-semibold text-sm text-slate-200">1. Normalisation / Mise à l'échelle</h4>
                    <div className="max-h-28 overflow-y-auto space-y-1 border border-slate-800/60 rounded-lg p-2 bg-slate-800/40">
                      {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                        <label key={c} className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={scaleCols.includes(c)}
                            onChange={(e) => {
                              if (e.target.checked) setScaleCols([...scaleCols, c]);
                              else setScaleCols(scaleCols.filter((x) => x !== c));
                            }}
                            className="rounded text-cyan-400"
                          />
                          <span className="truncate">{c}</span>
                        </label>
                      ))}
                    </div>
                    <select
                      value={scaleMethod}
                      onChange={(e) => setScaleMethod(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300 font-medium"
                    >
                      <option value="STANDARD">StandardScaler (Moyenne 0, Écart-Type 1)</option>
                      <option value="MINMAX">MinMaxScaler (Intervalle [0, 1])</option>
                      <option value="ROBUST">RobustScaler (Centrage Médiane, Échelle IQR)</option>
                    </select>
                    <button
                      onClick={handleScale}
                      disabled={scaleCols.length === 0}
                      className="w-full rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white hover:brightness-110 transition disabled:opacity-40"
                    >
                      Appliquer le scaler ({scaleCols.length} colonnes)
                    </button>
                  </div>

                  {/* 2. log1p Transform */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                    <h4 className="font-semibold text-sm text-slate-200">2. Transformation log(1 + x)</h4>
                    <p className="text-xs text-slate-500">
                      Symétrise les distributions étalées vers la droite avec valeurs positives (&ge; 0).
                    </p>
                    <div className="max-h-28 overflow-y-auto space-y-1 border border-slate-800/60 rounded-lg p-2 bg-slate-800/40">
                      {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                        <label key={c} className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={log1pCols.includes(c)}
                            onChange={(e) => {
                              if (e.target.checked) setLog1pCols([...log1pCols, c]);
                              else setLog1pCols(log1pCols.filter((x) => x !== c));
                            }}
                            className="rounded text-cyan-400"
                          />
                          <span className="truncate">{c}</span>
                        </label>
                      ))}
                    </div>
                    <button
                      onClick={handleLog1p}
                      disabled={log1pCols.length === 0}
                      className="w-full rounded-lg bg-slate-800 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-900 transition disabled:opacity-40"
                    >
                      Appliquer log1p
                    </button>
                  </div>

                  {/* 3. One-Hot Encoding */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                    <div className="flex items-center justify-between">
                      <h4 className="font-semibold text-sm text-slate-200">3. One-Hot Encoding (Rapide)</h4>
                      <button
                        onClick={() => setTransformSubTab("encoding")}
                        className="text-[11px] text-cyan-400 hover:text-cyan-300 font-semibold transition"
                      >
                        Studio 9 méthodes →
                      </button>
                    </div>
                    <div className="max-h-28 overflow-y-auto space-y-1 border border-slate-800/60 rounded-lg p-2 bg-slate-800/40">
                      {columns.filter((c) => !colProfiles[c]?.numerical_stats).map((c) => (
                        <label key={c} className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={oheCols.includes(c)}
                            onChange={(e) => {
                              if (e.target.checked) setOheCols([...oheCols, c]);
                              else setOheCols(oheCols.filter((x) => x !== c));
                            }}
                            className="rounded text-cyan-400"
                          />
                          <span className="truncate">{c}</span>
                        </label>
                      ))}
                    </div>
                    <label className="flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={oheDropFirst}
                        onChange={(e) => setOheDropFirst(e.target.checked)}
                        className="rounded text-cyan-400"
                      />
                      <span>drop_first = True (Évite la colinéarité pour modèles linéaires)</span>
                    </label>
                    <button
                      onClick={handleOneHot}
                      disabled={oheCols.length === 0}
                      className="w-full rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white hover:brightness-110 transition disabled:opacity-40"
                    >
                      Générer les colonnes One-Hot
                    </button>
                  </div>

                  {/* 4. Ordinal Encoding & Datetime */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                    <div className="flex items-center justify-between">
                      <h4 className="font-semibold text-sm text-slate-200">4. Ordinal Encoding & Datetime</h4>
                      <button
                        onClick={() => setTransformSubTab("encoding")}
                        className="text-[11px] text-cyan-400 hover:text-cyan-300 font-semibold transition"
                      >
                        Studio 9 méthodes →
                      </button>
                    </div>
                    <div className="space-y-3">
                      <div className="space-y-1">
                        <span className="text-[11px] font-semibold text-slate-500">Ordinal Encoding :</span>
                        <div className="flex gap-2">
                          <select
                            value={ordinalCol}
                            onChange={(e) => setOrdinalCol(e.target.value)}
                            className="flex-1 rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300"
                          >
                            <option value="">Sélectionner une variable...</option>
                            {columns.filter((c) => !colProfiles[c]?.numerical_stats).map((c) => (
                              <option key={c} value={c}>{c}</option>
                            ))}
                          </select>
                          <button
                            onClick={handleOrdinal}
                            disabled={!ordinalCol}
                            className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-900 disabled:opacity-40"
                          >
                            Encoder
                          </button>
                        </div>
                      </div>

                      <div className="space-y-1 pt-2 border-t border-slate-800/60">
                        <span className="text-[11px] font-semibold text-slate-500">Extraction Temporelle (Dates) :</span>
                        <div className="flex gap-2">
                          <select
                            value={datetimeCol}
                            onChange={(e) => setDatetimeCol(e.target.value)}
                            className="flex-1 rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-xs text-slate-300"
                          >
                            <option value="">Sélectionner une colonne date...</option>
                            {columns.map((c) => (
                              <option key={c} value={c}>{c}</option>
                            ))}
                          </select>
                          <button
                            onClick={handleDatetime}
                            disabled={!datetimeCol}
                            className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-40"
                          >
                            Extraire
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Sub-section 2: Full 9-Method Encoding Studio */}
              {transformSubTab === "encoding" && sessionId && (
                <div className="animate-in fade-in duration-200">
                  <EncodingStudioLab
                    sessionId={sessionId}
                    columns={columns}
                    targetColumn={targetColumn || null}
                    onRefreshSession={() => refreshAll(sessionId)}
                    showNotification={showNotification}
                  />
                </div>
              )}
            </div>
          )}

          {/* TAB 8: ML PREPARATION */}
          {activeTab === "mlprep" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-white">
                  Préparation Supervisée au Machine Learning (Zero Data Leakage)
                </h3>
                <p className="text-xs text-slate-500">
                  Isole la variable cible $y$, déduit le type de tâche (Classification / Régression) et sépare le jeu de données avec stratification.
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 shadow-sm space-y-4 max-w-2xl">
                <div>
                  <label className="text-xs font-semibold text-slate-300 block mb-1">
                    Variable Cible (Target $y$) :
                  </label>
                  <select
                    value={targetColumn}
                    onChange={(e) => setTargetColumn(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-2 text-sm text-slate-200 font-semibold shadow-sm focus:border-blue-500"
                  >
                    <option value="">Sélectionner la cible...</option>
                    {columns.map((c) => (
                      <option key={c} value={c}>{c} ({colProfiles[c]?.unique_count} classes/valeurs)</option>
                    ))}
                  </select>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="text-xs font-semibold text-slate-300 block mb-1">
                      Proportion de Test (Test Size) : {Math.round(testSize * 100)}%
                    </label>
                    <input
                      type="range"
                      min="0.1"
                      max="0.4"
                      step="0.05"
                      value={testSize}
                      onChange={(e) => setTestSize(parseFloat(e.target.value))}
                      className="w-full cursor-pointer"
                    />
                  </div>

                  <div className="flex items-center pt-4">
                    <label className="flex items-center gap-2 text-xs font-medium text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={stratify}
                        onChange={(e) => setStratify(e.target.checked)}
                        className="rounded text-cyan-400"
                      />
                      <span>Stratification (Préserve la proportion des classes)</span>
                    </label>
                  </div>
                </div>

                <button
                  onClick={handleMLSplit}
                  disabled={!targetColumn || loading}
                  className="w-full rounded-xl bg-blue-600 py-3 text-sm font-semibold text-white shadow-md shadow-blue-500/20 hover:bg-blue-700 transition disabled:opacity-40"
                >
                  Générer le Split Train / Test
                </button>

                {mlSplitResult && (
                  <div className="mt-4 rounded-xl border border-emerald-500/30 bg-emerald-950/30/50 p-4 space-y-2">
                    <div className="flex items-center gap-2 text-emerald-300 font-semibold text-sm">
                      <Check className="h-4 w-4" />
                      <span>Séparation $X$ / $y$ prête !</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs text-slate-300 font-mono">
                      <div>X_train : {mlSplitResult.shapes.X_train[0]} × {mlSplitResult.shapes.X_train[1]}</div>
                      <div>X_test : {mlSplitResult.shapes.X_test[0]} × {mlSplitResult.shapes.X_test[1]}</div>
                      <div>y_train : {mlSplitResult.shapes.y_train[0]} éch.</div>
                      <div>y_test : {mlSplitResult.shapes.y_test[0]} éch.</div>
                    </div>
                  </div>
                )}
              </div>

              <PedagogicalAlert
                title="Pourquoi la Prévention de la Fuite de Données (Data Leakage) est Capitale ?"
                concept="Étanchéité Train / Test & Généralisation"
                explanation="La fuite de données (data leakage) survient lorsqu'une information issue du jeu de test (comme la moyenne ou les bornes de normalisation) est utilisée lors de l'entraînement. Dans DataPrep Studio, la cible est rigoureusement isolée et les paramètres sont appris exclusivement sur le Train set."
                recommendationTip="Une fois le split validé, vous pouvez télécharger les 4 fichiers sous forme d'archive ZIP dans l'onglet Export."
              />
            </div>
          )}

          {/* TAB 9: DATA BALANCING LAB */}
          {activeTab === "balancing" && sessionId && (
            <BalancingLab
              sessionId={sessionId}
              onRefreshSession={() => refreshAll(sessionId)}
              onNavigateToMLSplit={() => navigateToTab("mlprep")}
              showNotification={showNotification}
            />
          )}

          {/* TAB 10: BEFORE / AFTER */}
          {activeTab === "beforeafter" && beforeAfter && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-white">Comparateur Avant / Après</h3>
                <p className="text-xs text-slate-500">
                  Mesure exacte de l'impact des transformations sur la taille et la qualité du dataset.
                </p>
              </div>

              {auditLog.length === 0 && (
                <div className="rounded-2xl border border-cyan-500/20 bg-slate-900/60 p-4 flex items-center gap-3 text-xs text-slate-300">
                  <Info className="h-5 w-5 text-cyan-400 shrink-0" />
                  <span>
                    <strong className="text-cyan-300">État Initial Post-Import :</strong> Aucune transformation n'a encore été appliquée. Les métriques Avant et Après sont actuellement identiques. Appliquez une opération (imputation, winsorisation, encodage) pour observer les deltas en temps réel.
                  </span>
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm text-center">
                  <span className="text-xs font-semibold text-slate-500">Lignes</span>
                  <div className="flex items-center justify-center gap-2 mt-2">
                    <span className="text-xl font-bold text-slate-400 line-through">{beforeAfter.raw.rows}</span>
                    <span className="text-2xl font-bold text-white">&rarr; {beforeAfter.current.rows}</span>
                  </div>
                  <span className="text-xs text-slate-500 mt-1 block">
                    {beforeAfter.delta.rows_diff >= 0 ? `+${beforeAfter.delta.rows_diff}` : beforeAfter.delta.rows_diff} lignes
                  </span>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm text-center">
                  <span className="text-xs font-semibold text-slate-500">Valeurs Manquantes</span>
                  <div className="flex items-center justify-center gap-2 mt-2">
                    <span className="text-xl font-bold text-rose-400 line-through">{beforeAfter.raw.missing_cells}</span>
                    <span className="text-2xl font-bold text-emerald-600">&rarr; {beforeAfter.current.missing_cells}</span>
                  </div>
                  <span className="text-xs text-emerald-400 font-medium mt-1 block">
                    {beforeAfter.delta.missing_diff} cellules NaN
                  </span>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm text-center">
                  <span className="text-xs font-semibold text-slate-500">Colonnes</span>
                  <div className="flex items-center justify-center gap-2 mt-2">
                    <span className="text-xl font-bold text-slate-400">{beforeAfter.raw.columns}</span>
                    <span className="text-2xl font-bold text-cyan-400">&rarr; {beforeAfter.current.columns}</span>
                  </div>
                  <span className="text-xs text-slate-500 mt-1 block">
                    {beforeAfter.delta.columns_diff >= 0 ? `+${beforeAfter.delta.columns_diff}` : beforeAfter.delta.columns_diff} features
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* TAB 10: AUDIT LOG */}
          {activeTab === "audit" && (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-white">Journal d'Audit Chronologique</h3>
                  <p className="text-xs text-slate-500">
                    Traçabilité exhaustive et reproductibilité de toutes les opérations de préparation.
                  </p>
                </div>
              </div>

              {auditLog.length === 0 ? (
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center text-slate-500 text-xs">
                  Aucune transformation appliquée pour l'instant.
                </div>
              ) : (
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 shadow-sm overflow-hidden">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead className="bg-slate-800/60 border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="px-4 py-3 font-semibold">#</th>
                        <th className="px-4 py-3 font-semibold">Horodatage</th>
                        <th className="px-4 py-3 font-semibold">Opération</th>
                        <th className="px-4 py-3 font-semibold">Colonne(s)</th>
                        <th className="px-4 py-3 font-semibold">Description</th>
                        <th className="px-4 py-3 font-semibold">Dimensions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {auditLog.map((entry, idx) => (
                        <tr key={entry.id || idx} className="hover:bg-slate-800/50/60 font-mono text-[11px]">
                          <td className="px-4 py-2.5 font-bold text-slate-400 font-sans">{idx + 1}</td>
                          <td className="px-4 py-2.5 text-slate-500 font-sans">{entry.timestamp}</td>
                          <td className="px-4 py-2.5 font-bold text-blue-400">
                            <span className="rounded bg-blue-950/30 px-2 py-0.5 border border-blue-500/20">
                              {entry.operation}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 text-slate-200 font-sans">
                            {entry.columns?.length ? entry.columns.join(", ") : "Global"}
                          </td>
                          <td className="px-4 py-2.5 text-slate-300 font-sans">{entry.description}</td>
                          <td className="px-4 py-2.5 text-slate-500">
                            {entry.rows_before}×{entry.cols_before} &rarr; {entry.rows_after}×{entry.cols_after}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* TAB 11: VALIDATION ML-READY */}
          {activeTab === "validation" && validation && (
            <div className="space-y-6">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-white">Check-up de Validation Finale</h3>
                  <p className="text-xs text-slate-500">
                    Matrice de conformité pour vérifier que le dataset est 100% prêt pour scikit-learn / TensorFlow / PyTorch.
                  </p>
                </div>
                <div
                  className={`rounded-xl px-4 py-2 font-bold text-sm ${validation.is_ml_ready
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                      : "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                    }`}
                >
                  {validation.overall_status === "READY" ? "✓ DATASET PRÊT POUR LE ML" : "⚠ ACTIONS REQUISES"}
                </div>
              </div>

              <div className="space-y-3">
                {validation.checks.map((c) => (
                  <div
                    key={c.id}
                    className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 shadow-sm flex items-start justify-between gap-4"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-sm text-white">{c.name}</span>
                        <span
                          className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase font-mono ${c.status === "PASS"
                              ? "bg-emerald-500/20 text-emerald-300"
                              : c.status === "WARNING"
                                ? "bg-amber-500/20 text-amber-300"
                                : "bg-rose-500/20 text-rose-300"
                            }`}
                        >
                          {c.status}
                        </span>
                      </div>
                      <p className="text-xs text-slate-400">{c.message}</p>
                      <span className="text-[11px] text-slate-400 italic">{c.details}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* TAB 12: EXPORT & REPORTS */}
          {activeTab === "export" && sessionId && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-white">Moteur d'Export & Rapports Professionnels</h3>
                <p className="text-xs text-slate-500">
                  Téléchargez le dataset préparé dans le format de votre choix et obtenez le rapport complet d'ingénierie.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                {/* CSV */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-200">Dataset Nettoyé (CSV)</h4>
                  <p className="text-xs text-slate-500">Fichier CSV universel encodé en UTF-8.</p>
                  <a
                    href={api.getExportUrl(sessionId, "csv")}
                    download
                    className="block w-full text-center rounded-lg bg-blue-600 py-2.5 text-xs font-semibold text-white hover:bg-blue-700 transition"
                  >
                    Télécharger CSV
                  </a>
                </div>

                {/* Excel Audit Report (Academic TP & Professional Governance) */}
                <div className="rounded-xl border-2 border-emerald-500/50 bg-emerald-950/30 p-5 shadow-sm space-y-3 relative">
                  <span className="absolute -top-2.5 right-4 bg-emerald-600 text-white text-[10px] font-bold px-2 py-0.5 rounded-full shadow-sm">
                    Recommandé TP
                  </span>
                  <h4 className="font-semibold text-sm text-emerald-300">Rapport d'Audit Excel (6 Feuilles)</h4>
                  <p className="text-xs text-emerald-300/80">
                    Traçabilité complète: Résumé, Dictionnaire (13 cols), Diagnostics, Log d'audit, Validation ML & Dataset.
                  </p>
                  <a
                    href={api.getExportUrl(sessionId, "audit-excel")}
                    download
                    className="block w-full text-center rounded-lg bg-emerald-600 py-2.5 text-xs font-semibold text-white hover:bg-emerald-700 transition shadow-sm"
                  >
                    Télécharger le Rapport d’Audit Excel
                  </a>
                </div>

                {/* Excel */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-200">Dataset Nettoyé (Excel)</h4>
                  <p className="text-xs text-slate-500">Classeur .xlsx prêt pour tableurs et BI.</p>
                  <a
                    href={api.getExportUrl(sessionId, "excel")}
                    download
                    className="block w-full text-center rounded-lg bg-slate-700 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 transition"
                  >
                    Télécharger Excel (.xlsx)
                  </a>
                </div>

                {/* JSON */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-200">Dataset Nettoyé (JSON)</h4>
                  <p className="text-xs text-slate-500">Orientation records pour APIs REST ou MongoDB.</p>
                  <a
                    href={api.getExportUrl(sessionId, "json")}
                    download
                    className="block w-full text-center rounded-lg bg-slate-800 py-2.5 text-xs font-semibold text-white hover:bg-slate-900 transition"
                  >
                    Télécharger JSON
                  </a>
                </div>

                {/* ML Split ZIP */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-200">Archive ML Split (ZIP)</h4>
                  <p className="text-xs text-slate-500">Contient X_train, X_test, y_train, y_test séparés.</p>
                  <a
                    href={api.getExportUrl(sessionId, "ml-split-zip")}
                    download
                    className="block w-full text-center rounded-lg bg-indigo-600 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 transition"
                  >
                    Télécharger Archive ZIP
                  </a>
                </div>

                {/* HTML Report */}
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-200">Rapport Complet (HTML)</h4>
                  <p className="text-xs text-slate-500">Rapport interactif avec tableaux et styles intégrés.</p>
                  <a
                    href={api.getExportUrl(sessionId, "report/html")}
                    download
                    className="block w-full text-center rounded-lg bg-slate-800 border border-slate-700 py-2.5 text-xs font-semibold text-slate-300 hover:bg-slate-200 transition"
                  >
                    Télécharger Rapport HTML
                  </a>
                </div>

                {/* PDF Report */}
                <div className="rounded-xl border border-blue-500/30 bg-blue-950/30 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-blue-300">Rapport Exécutif (PDF)</h4>
                  <p className="text-xs text-blue-400/80">Document officiel généré par ReportLab avec traçabilité complète.</p>
                  <a
                    href={api.getExportUrl(sessionId, "report/pdf")}
                    download
                    className="block w-full text-center rounded-lg bg-blue-600 py-2.5 text-xs font-semibold text-white hover:bg-blue-700 transition shadow-md shadow-blue-500/25"
                  >
                    Télécharger Rapport PDF
                  </a>
                </div>
              </div>
            </div>
          )}

          {/* TAB: LEARNING PARADIGM LAB */}
          {activeTab === "paradigm" && sessionId && (
            <LearningParadigmLab
              sessionId={sessionId}
              onRefreshSession={() => refreshAll(sessionId)}
              onNavigateToTab={(tabId) => navigateToTab(tabId)}
              showNotification={showNotification}
            />
          )}

          {/* TAB: INTELLIGENCE DIAGNOSTICS LAB */}
          {activeTab === "diagnostics" && sessionId && (
            <IntelligenceDiagnosticsLab
              sessionId={sessionId}
              onNavigateToTab={(tabId) => navigateToTab(tabId)}
            />
          )}

          {/* TAB: FEATURE STUDIO & SELECTION */}
          {activeTab === "feature_studio" && sessionId && (
            <FeatureStudioLab
              sessionId={sessionId}
              columns={columns}
              targetColumn={targetColumn || null}
              onRefreshSession={() => refreshAll(sessionId)}
              showNotification={showNotification}
            />
          )}

          {/* TAB: WHAT-IF EXPERIMENT LAB */}
          {activeTab === "what_if" && sessionId && (
            <WhatIfExperimentLab sessionId={sessionId} columns={columns} dtypes={dtypes} />
          )}

          {/* TAB: SMART PIPELINE BUILDER */}
          {activeTab === "pipeline_builder" && sessionId && (
            <PipelineBuilderLab sessionId={sessionId} />
          )}

          {/* TAB: VERSION TRACKER & SNAPSHOTS */}
          {activeTab === "versions" && sessionId && (
            <VersionTrackerLab
              sessionId={sessionId}
              onRefreshSession={() => refreshAll(sessionId)}
              showNotification={showNotification}
            />
          )}

          {/* TAB: DATA LEAKAGE GUARDIAN */}
          {activeTab === "leakage" && sessionId && (
            <LeakageGuardianLab sessionId={sessionId} />
          )}

          {/* TAB: AI DATA SCIENTIST COPILOT */}
          {activeTab === "copilot" && sessionId && (
            <CopilotLab sessionId={sessionId} />
          )}
        </main>
      </div>
    </div>
  );
}
