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
} from "lucide-react";
import { Navbar } from "./components/Navbar";
import { BalancingLab } from "./components/BalancingLab";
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
} from "./types";

export default function App() {
  // Session State
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [filename, setFilename] = useState<string | null>(null);
  const [shape, setShape] = useState<number[] | null>(null);
  const [rawShape, setRawShape] = useState<number[] | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [dtypes, setDtypes] = useState<Record<string, string>>({});
  const [activeTab, setActiveTab] = useState<string>("upload");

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
  const [scaleCols, setScaleCols] = useState<string[]>([]);
  const [scaleMethod, setScaleMethod] = useState<string>("STANDARD");
  const [log1pCols, setLog1pCols] = useState<string[]>([]);
  const [oheCols, setOheCols] = useState<string[]>([]);
  const [oheDropFirst, setOheDropFirst] = useState<boolean>(false);
  const [ordinalCol, setOrdinalCol] = useState<string>("");
  const [datetimeCol, setDatetimeCol] = useState<string>("");

  // ML Prep Form States
  const [targetColumn, setTargetColumn] = useState<string>("");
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
        api.getDatasetPreview(sid, 12),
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
      await refreshAll(res.session_id);
      setActiveTab("dashboard");
      showNotification("success", `Dataset '${res.filename}' importé avec succès !`);
    } catch (err: any) {
      showNotification("error", `Erreur d'import : ${err.message}`);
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

  // Navigation Items
  const navItems = [
    { id: "upload", label: "1. Import Universel", icon: Upload },
    { id: "dashboard", label: "2. Profilage Global", icon: BarChart3, disabled: !sessionId },
    { id: "features", label: "3. Analyse des Features", icon: Layers, disabled: !sessionId },
    { id: "quality", label: "4. Qualité & Anomalies", icon: AlertTriangle, disabled: !sessionId },
    { id: "recommendations", label: "5. Recommandations", icon: Lightbulb, disabled: !sessionId },
    { id: "cleaning", label: "6. Nettoyage (Cleaning)", icon: Sparkles, disabled: !sessionId },
    { id: "transform", label: "7. Transformations & Scalers", icon: Sliders, disabled: !sessionId },
    { id: "mlprep", label: "8. Préparation ML (X/y)", icon: BrainCircuit, disabled: !sessionId },
    { id: "balancing", label: "9. Data Balancing Lab", icon: Scale, disabled: !sessionId },
    { id: "beforeafter", label: "10. Avant / Après", icon: TrendingUp, disabled: !sessionId },
    { id: "audit", label: "11. Journal d'Audit", icon: History, disabled: !sessionId },
    { id: "validation", label: "12. Validation ML-Ready", icon: CheckCircle2, disabled: !sessionId },
    { id: "export", label: "13. Export & Rapports", icon: FileDown, disabled: !sessionId },
  ];

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col font-sans">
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
          className={`fixed bottom-6 right-6 z-50 flex items-center gap-2 rounded-xl px-4 py-3 text-sm font-medium shadow-xl transition-all ${
            notification.type === "success"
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
        {/* Sidebar Navigation */}
        <aside className="w-64 border-r border-slate-200 bg-white p-3 flex flex-col justify-between shrink-0">
          <nav className="space-y-1">
            <div className="px-3 py-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Workflow de Préparation
            </div>
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => !item.disabled && setActiveTab(item.id)}
                  disabled={item.disabled}
                  className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-xs font-medium transition ${
                    isActive
                      ? "bg-blue-50 text-blue-700 font-semibold shadow-sm"
                      : item.disabled
                      ? "cursor-not-allowed text-slate-300"
                      : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                  }`}
                >
                  <Icon className={`h-4 w-4 ${isActive ? "text-blue-600" : "text-slate-400"}`} />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Quick Info card in sidebar */}
          {summary && (
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-[11px] space-y-1.5">
              <div className="flex justify-between text-slate-500">
                <span>Complétude :</span>
                <span className="font-semibold text-slate-800">{summary.global_completeness_pct}%</span>
              </div>
              <div className="flex justify-between text-slate-500">
                <span>Doublons :</span>
                <span className="font-semibold text-slate-800">{summary.duplicate_rows}</span>
              </div>
              <div className="flex justify-between text-slate-500">
                <span>Transformations :</span>
                <span className="font-semibold text-blue-600">{auditLog.length}</span>
              </div>
            </div>
          )}
        </aside>

        {/* Content Area */}
        <main className="flex-1 overflow-y-auto p-6 max-w-7xl mx-auto w-full">
          {/* TAB 1: UPLOAD */}
          {activeTab === "upload" && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-slate-200 bg-white p-8 shadow-sm text-center">
                <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-blue-50 text-blue-600 mb-4 shadow-sm">
                  <Upload className="h-7 w-7" />
                </div>
                <h2 className="text-xl font-bold text-slate-900">
                  Importez votre Dataset Tabulaire
                </h2>
                <p className="mt-1 text-sm text-slate-500 max-w-lg mx-auto">
                  Prend en charge les formats <strong>CSV</strong> (détection séparateur & encodage), <strong>Excel (.xlsx, .xls)</strong> et <strong>JSON / JSONL</strong>.
                </p>

                <div className="mt-6 flex justify-center">
                  <label className="relative cursor-pointer rounded-xl bg-blue-600 px-6 py-3 text-sm font-semibold text-white shadow-md shadow-blue-500/25 hover:bg-blue-700 transition">
                    <span>Sélectionner un fichier</span>
                    <input
                      type="file"
                      className="sr-only"
                      accept=".csv,.xlsx,.xls,.json,.jsonl,.ndjson,.txt"
                      onChange={handleFileUpload}
                      disabled={loading}
                    />
                  </label>
                </div>
                {loading && <p className="mt-3 text-xs text-blue-600 font-medium">Analyse et chargement du fichier en cours...</p>}
              </div>

              {/* Data Preview Table */}
              {sessionId && previewRows.length > 0 && (
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-800">
                      Aperçu des Données Brutes ({shape?.[0]} lignes × {shape?.[1]} colonnes)
                    </h3>
                    <span className="text-xs text-slate-400">15 premières lignes</span>
                  </div>
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                        <tr>
                          {columns.map((col) => (
                            <th key={col} className="px-3 py-2.5 font-semibold whitespace-nowrap">
                              <div>{col}</div>
                              <span className="text-[10px] text-slate-400 font-normal">{dtypes[col]}</span>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                        {previewRows.map((row, idx) => (
                          <tr key={idx} className="hover:bg-slate-50/80">
                            {columns.map((col) => (
                              <td key={col} className="px-3 py-2 whitespace-nowrap text-slate-700">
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm flex items-center gap-4">
                  <div
                    className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl font-bold text-xl text-white shadow-md ${
                      summary.health.score >= 75
                        ? "bg-emerald-600 shadow-emerald-500/20"
                        : summary.health.score >= 50
                        ? "bg-amber-500 shadow-amber-500/20"
                        : "bg-rose-600 shadow-rose-500/20"
                    }`}
                  >
                    {summary.health.grade}
                  </div>
                  <div>
                    <span className="text-xs font-medium text-slate-500">Score de Santé</span>
                    <h3 className="text-2xl font-bold text-slate-900">{summary.health.score}/100</h3>
                    <span className="text-[11px] text-slate-400">Qualité Globale</span>
                  </div>
                </div>

                {/* Rows & Columns */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <span className="text-xs font-medium text-slate-500">Volumétrie</span>
                  <h3 className="text-2xl font-bold text-slate-900">{summary.rows}</h3>
                  <span className="text-xs text-slate-500">{summary.columns} colonnes ({summary.memory_kb} KB)</span>
                </div>

                {/* Missing Rate */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <span className="text-xs font-medium text-slate-500">Complétude Globale</span>
                  <h3 className="text-2xl font-bold text-blue-600">{summary.global_completeness_pct}%</h3>
                  <span className="text-xs text-slate-500">{summary.total_missing_cells} cellules manquantes</span>
                </div>

                {/* Duplicate Rows */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <span className="text-xs font-medium text-slate-500">Lignes Dupliquées</span>
                  <h3 className="text-2xl font-bold text-slate-900">{summary.duplicate_rows}</h3>
                  <span className="text-xs text-slate-500">{summary.health.duplicates_pct}% du total</span>
                </div>
              </div>

              {/* Semantic Types Breakdown */}
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                <h3 className="text-sm font-semibold text-slate-800">
                  Répartition Sémantique des Variables
                </h3>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                  {Object.entries(summary.type_breakdown).map(([typeKey, count]) => (
                    <div key={typeKey} className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-center">
                      <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">
                        {typeKey.replace(/_/g, " ")}
                      </span>
                      <span className="text-lg font-bold text-blue-600">{count}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Educational alert */}
              <PedagogicalAlert
                title="Pourquoi évaluer le Score de Santé ?"
                concept="Diagnostic Initial & Taux d'Information"
                explanation="Le score de santé (0-100) quantifie la propreté brute des données avant tout modèle ML. Les pénalités ciblent les valeurs manquantes, les doublons, les features constantes sans variance et les valeurs aberrantes extrêmes."
                recommendationTip="Un score supérieur à 80/100 indique des données robustes. En dessous de 60/100, une phase de nettoyage rigoureuse (imputation, filtrage) est indispensable."
              />
            </div>
          )}

          {/* TAB 3: FEATURE ANALYSIS & VISUALIZATIONS */}
          {activeTab === "features" && (
            <div className="space-y-6">
              {/* Feature selector */}
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-600 mr-2">Sélectionner une variable :</span>
                {columns.map((col) => {
                  const isSelected = selectedFeature === col;
                  const stype = classifications[col]?.semantic_type || "";
                  return (
                    <button
                      key={col}
                      onClick={() => setSelectedFeature(col)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-medium transition flex items-center gap-1.5 ${
                        isSelected
                          ? "bg-blue-600 text-white shadow-sm"
                          : "bg-white border border-slate-200 text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      <span>{col}</span>
                      <span className={`text-[10px] px-1 py-0.2 rounded font-mono ${isSelected ? "bg-blue-700 text-blue-100" : "bg-slate-100 text-slate-500"}`}>
                        {stype.split("_")[0]}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Feature Details */}
              {selectedFeature && colProfiles[selectedFeature] && (
                <div className="space-y-6">
                  {/* Header card with Type Override selector */}
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <div className="flex items-center gap-2">
                        <h3 className="text-lg font-bold text-slate-900">{selectedFeature}</h3>
                        <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-mono text-slate-600">
                          {colProfiles[selectedFeature].dtype}
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 mt-0.5">
                        {classifications[selectedFeature]?.rationale}
                      </p>
                    </div>

                    {/* Semantic Type Override Dropdown */}
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-slate-500 font-medium">Type Sémantique :</span>
                      <select
                        value={classifications[selectedFeature]?.semantic_type || ""}
                        onChange={(e) => handleTypeOverride(selectedFeature, e.target.value)}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-blue-700 shadow-sm focus:border-blue-500 focus:outline-none"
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

                  {/* Numerical Feature Charts & Metrics */}
                  {colProfiles[selectedFeature].numerical_stats ? (
                    <div className="space-y-4">
                      {/* Metric cards */}
                      <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3">
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Moyenne</span>
                          <div className="text-base font-bold text-slate-800">
                            {colProfiles[selectedFeature].numerical_stats?.mean}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Médiane</span>
                          <div className="text-base font-bold text-blue-600">
                            {colProfiles[selectedFeature].numerical_stats?.median}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Écart-Type (std)</span>
                          <div className="text-base font-bold text-slate-800">
                            {colProfiles[selectedFeature].numerical_stats?.std}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">IQR (Q3 - Q1)</span>
                          <div className="text-base font-bold text-slate-800">
                            {colProfiles[selectedFeature].numerical_stats?.iqr}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Skewness (Asymétrie)</span>
                          <div className={`text-base font-bold ${
                            Math.abs(colProfiles[selectedFeature].numerical_stats?.skewness || 0) > 1.0 ? "text-amber-600" : "text-emerald-600"
                          }`}>
                            {colProfiles[selectedFeature].numerical_stats?.skewness}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Outliers (IQR)</span>
                          <div className="text-base font-bold text-rose-600">
                            {colProfiles[selectedFeature].numerical_stats?.iqr_outliers_count}
                          </div>
                        </div>
                      </div>

                      {/* Interactive Visualizations */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <HistogramChart
                          data={colProfiles[selectedFeature].histogram || []}
                          columnName={selectedFeature}
                        />
                        {colProfiles[selectedFeature].boxplot && (
                          <BoxplotChart
                            stats={colProfiles[selectedFeature].boxplot!}
                            columnName={selectedFeature}
                          />
                        )}
                      </div>

                      {/* Educational Alert */}
                      <PedagogicalAlert
                        title="Comprendre l'Asymétrie (Skewness) & l'Écart Interquartile (IQR)"
                        concept="Distribution Statistique & Robuste vs Non-Robuste"
                        explanation="La moyenne et l'écart-type sont fortement altérés par les valeurs aberrantes. Quand la distribution est asymétrique (|skewness| > 1), la médiane et l'IQR (Q75 - Q25) fournissent un résumé statistique beaucoup plus fidèle et résistant."
                        mathFormula="\text{Skewness} = \frac{E[(X - \mu)^3]}{\sigma^3} \quad | \quad \text{IQR} = Q_3 - Q_1"
                        recommendationTip="Si skewness > 1 et valeurs positives, appliquez une transformation log1p ou un RobustScaler dans l'onglet Transformations."
                      />
                    </div>
                  ) : (
                    /* Categorical Feature Bar Chart */
                    <div className="space-y-4">
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Valeurs Uniques</span>
                          <div className="text-base font-bold text-slate-800">{colProfiles[selectedFeature].unique_count}</div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Valeurs Manquantes</span>
                          <div className="text-base font-bold text-slate-800">{colProfiles[selectedFeature].missing_count} ({colProfiles[selectedFeature].missing_pct}%)</div>
                        </div>
                        <div className="rounded-lg border border-slate-200 bg-white p-3 text-center">
                          <span className="text-[10px] text-slate-400 font-semibold uppercase">Modalité la plus fréquente</span>
                          <div className="text-base font-bold text-blue-600 truncate">{colProfiles[selectedFeature].most_frequent || "N/A"}</div>
                        </div>
                      </div>

                      {colProfiles[selectedFeature].categorical_distribution && (
                        <CategoricalBarsChart
                          data={colProfiles[selectedFeature].categorical_distribution!}
                          columnName={selectedFeature}
                        />
                      )}
                    </div>
                  )}

                  {/* Correlation Heatmap */}
                  {correlations && correlations.columns?.length > 1 && (
                    <div className="mt-8 pt-4 border-t border-slate-200">
                      <CorrelationHeatmap correlations={correlations} />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* TAB 4: QUALITY ISSUES */}
          {activeTab === "quality" && (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    Détection Avancée des Problèmes de Qualité
                  </h3>
                  <p className="text-xs text-slate-500">
                    {qualityIssues.length} anomalie(s) identifiée(s) par sévérité.
                  </p>
                </div>
              </div>

              {qualityIssues.length === 0 ? (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-8 text-center text-emerald-800 font-medium">
                  🎉 Aucune anomalie critique détectée ! Vos données sont en excellent état.
                </div>
              ) : (
                <div className="space-y-3">
                  {qualityIssues.map((issue) => (
                    <div
                      key={issue.id}
                      className={`rounded-xl border p-4 shadow-sm flex items-start justify-between gap-4 transition bg-white ${
                        issue.severity === "CRITICAL"
                          ? "border-rose-200 bg-rose-50/20"
                          : issue.severity === "WARNING"
                          ? "border-amber-200 bg-amber-50/20"
                          : "border-blue-200 bg-blue-50/20"
                      }`}
                    >
                      <div className="flex items-start gap-3">
                        <div
                          className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${
                            issue.severity === "CRITICAL"
                              ? "bg-rose-600 text-white"
                              : issue.severity === "WARNING"
                              ? "bg-amber-500 text-white"
                              : "bg-blue-600 text-white"
                          }`}
                        >
                          <AlertTriangle className="h-4 w-4" />
                        </div>
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="font-bold text-sm text-slate-900">{issue.title}</span>
                            <span className="rounded px-1.5 py-0.5 text-[10px] font-bold font-mono uppercase bg-slate-100 text-slate-600">
                              {issue.category}
                            </span>
                          </div>
                          <p className="text-xs text-slate-600 mt-1">{issue.description}</p>
                          <div className="mt-2 text-[11px] text-slate-500">
                            Action suggérée : <strong className="text-blue-700">{issue.suggested_action}</strong>
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* TAB 5: RECOMMENDATIONS ENGINE */}
          {activeTab === "recommendations" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-slate-900">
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
                    <div key={col} className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
                      <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-slate-900 text-sm">{col}</span>
                          <span className="rounded bg-blue-50 px-2 py-0.5 text-[11px] font-semibold text-blue-700">
                            {rec.semantic_type}
                          </span>
                        </div>
                        <span className="text-xs text-slate-400">
                          NaN : {rec.missing_pct}%
                        </span>
                      </div>

                      {/* Missing Imputation Recommendation */}
                      {rec.cleaning_recommendation && (
                        <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3 space-y-2">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
                            <Sparkles className="h-4 w-4 text-amber-500" />
                            <span>Imputation Recommandée : {rec.cleaning_recommendation.title}</span>
                          </div>
                          <p className="text-xs text-slate-600 leading-relaxed">
                            {rec.cleaning_recommendation.rationale}
                          </p>
                        </div>
                      )}

                      {/* Outlier Recommendation */}
                      {rec.outlier_recommendation && (
                        <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3 space-y-2">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
                            <Sliders className="h-4 w-4 text-blue-500" />
                            <span>Traitement Outliers : {rec.outlier_recommendation.title}</span>
                          </div>
                          <p className="text-xs text-slate-600 leading-relaxed">
                            {rec.outlier_recommendation.rationale}
                          </p>
                        </div>
                      )}

                      {/* Scaling / Encoding Recommendation */}
                      {rec.transformation_recommendation && (
                        <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3 space-y-2">
                          <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
                            <BrainCircuit className="h-4 w-4 text-indigo-500" />
                            <span>Transformation / Encodage : {rec.transformation_recommendation.title}</span>
                          </div>
                          <p className="text-xs text-slate-600 leading-relaxed">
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
                <h3 className="text-base font-bold text-slate-900">Module Interactif de Nettoyage</h3>
                <p className="text-xs text-slate-500">
                  Appliquez les opérations atomiques de nettoyage avec historique et annulation possible.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* 1. Remove Duplicates */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Trash2 className="h-4 w-4 text-rose-500" />
                    <h4 className="font-semibold text-sm text-slate-800">1. Suppression des Doublons</h4>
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Filter className="h-4 w-4 text-amber-500" />
                    <h4 className="font-semibold text-sm text-slate-800">2. Suppression de Colonnes</h4>
                  </div>
                  <div className="max-h-32 overflow-y-auto space-y-1 border border-slate-100 rounded-lg p-2 bg-slate-50/50">
                    {columns.map((c) => (
                      <label key={c} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={selectedColsToDrop.includes(c)}
                          onChange={(e) => {
                            if (e.target.checked) setSelectedColsToDrop([...selectedColsToDrop, c]);
                            else setSelectedColsToDrop(selectedColsToDrop.filter((x) => x !== c));
                          }}
                          className="rounded text-blue-600"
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-blue-500" />
                    <h4 className="font-semibold text-sm text-slate-800">3. Imputation Univariée</h4>
                  </div>
                  <div className="space-y-2">
                    <select
                      value={imputeTargetCol}
                      onChange={(e) => setImputeTargetCol(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700"
                    >
                      <option value="">Sélectionner une colonne...</option>
                      {columns.map((c) => (
                        <option key={c} value={c}>{c} ({colProfiles[c]?.missing_count || 0} NaN)</option>
                      ))}
                    </select>

                    <select
                      value={imputeStrategy}
                      onChange={(e) => setImputeStrategy(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700 font-medium"
                    >
                      <option value="MEAN">Moyenne (Mean)</option>
                      <option value="MEDIAN">Médiane (Robuste aux outliers)</option>
                      <option value="MODE">Mode (Plus fréquent)</option>
                      <option value="CONSTANT">Valeur fixe personnalisée</option>
                      <option value="EXPLICIT_CATEGORY">Catégorie explicite ('Inconnu')</option>
                    </select>

                    {imputeStrategy === "CONSTANT" && (
                      <input
                        type="text"
                        placeholder="Valeur constante (ex: 0 ou -999)"
                        value={imputeCustomVal}
                        onChange={(e) => setImputeCustomVal(e.target.value)}
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-700"
                      />
                    )}

                    <button
                      onClick={handleImpute}
                      disabled={!imputeTargetCol}
                      className="w-full rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition disabled:opacity-40"
                    >
                      Appliquer l'imputation
                    </button>
                  </div>
                </div>

                {/* 4. Multivariate KNN Imputation */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <BrainCircuit className="h-4 w-4 text-indigo-500" />
                    <h4 className="font-semibold text-sm text-slate-800">4. Imputation Avancée KNN</h4>
                  </div>
                  <p className="text-xs text-slate-500">
                    Estime les valeurs manquantes en trouvant les k voisins les plus proches dans l'espace des features.
                  </p>
                  <div className="space-y-2">
                    <div className="max-h-24 overflow-y-auto space-y-1 border border-slate-100 rounded-lg p-2 bg-slate-50/50">
                      {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                        <label key={c} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={knnCols.includes(c)}
                            onChange={(e) => {
                              if (e.target.checked) setKnnCols([...knnCols, c]);
                              else setKnnCols(knnCols.filter((x) => x !== c));
                            }}
                            className="rounded text-indigo-600"
                          />
                          <span className="truncate">{c}</span>
                        </label>
                      ))}
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-slate-500">Nombre de voisins (k) :</span>
                      <input
                        type="number"
                        min="1"
                        max="20"
                        value={knnNeighbors}
                        onChange={(e) => setKnnNeighbors(parseInt(e.target.value) || 5)}
                        className="w-16 rounded-md border border-slate-300 px-2 py-1 text-xs text-center font-bold"
                      />
                    </div>
                    <button
                      onClick={handleKNNImpute}
                      disabled={knnCols.length === 0}
                      className="w-full rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 transition disabled:opacity-40"
                    >
                      Exécuter KNN Imputer ({knnCols.length} colonnes)
                    </button>
                  </div>
                </div>

                {/* 5. Outlier Treatment */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3 md:col-span-2">
                  <div className="flex items-center gap-2">
                    <Sliders className="h-4 w-4 text-blue-500" />
                    <h4 className="font-semibold text-sm text-slate-800">5. Traitement des Valeurs Aberrantes (Outliers)</h4>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <select
                      value={outlierCol}
                      onChange={(e) => setOutlierCol(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700"
                    >
                      <option value="">Sélectionner une variable numérique...</option>
                      {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>

                    <select
                      value={outlierMethod}
                      onChange={(e) => setOutlierMethod(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700"
                    >
                      <option value="IQR">Méthode IQR 1.5x (Interquartile)</option>
                      <option value="Z_SCORE">Méthode Z-Score (|z| &gt; 3.0)</option>
                    </select>

                    <select
                      value={outlierAction}
                      onChange={(e) => setOutlierAction(e.target.value)}
                      className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700 font-semibold"
                    >
                      <option value="WINSORIZE">Winsoriser (Écrêter aux bornes sans perte de ligne)</option>
                      <option value="FILTER">Filtrer (Supprimer les lignes contenant des outliers)</option>
                      <option value="FLAG">Marquer (Créer colonne binaire 'is_outlier')</option>
                    </select>
                  </div>

                  <button
                    onClick={handleOutliersAction}
                    disabled={!outlierCol}
                    className="w-full rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition disabled:opacity-40"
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
              <div>
                <h3 className="text-base font-bold text-slate-900">Transformations & Feature Engineering</h3>
                <p className="text-xs text-slate-500">
                  Normalisation, encodage et extraction temporelle pour rendre le dataset prêt pour les algorithmes ML.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* 1. Scalers */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">1. Normalisation / Mise à l'échelle</h4>
                  <div className="max-h-28 overflow-y-auto space-y-1 border border-slate-100 rounded-lg p-2 bg-slate-50/50">
                    {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                      <label key={c} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={scaleCols.includes(c)}
                          onChange={(e) => {
                            if (e.target.checked) setScaleCols([...scaleCols, c]);
                            else setScaleCols(scaleCols.filter((x) => x !== c));
                          }}
                          className="rounded text-blue-600"
                        />
                        <span className="truncate">{c}</span>
                      </label>
                    ))}
                  </div>
                  <select
                    value={scaleMethod}
                    onChange={(e) => setScaleMethod(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700 font-medium"
                  >
                    <option value="STANDARD">StandardScaler (Moyenne 0, Écart-Type 1)</option>
                    <option value="MINMAX">MinMaxScaler (Intervalle [0, 1])</option>
                    <option value="ROBUST">RobustScaler (Centrage Médiane, Échelle IQR)</option>
                  </select>
                  <button
                    onClick={handleScale}
                    disabled={scaleCols.length === 0}
                    className="w-full rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition disabled:opacity-40"
                  >
                    Appliquer le scaler ({scaleCols.length} colonnes)
                  </button>
                </div>

                {/* 2. log1p Transform */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">2. Transformation log(1 + x)</h4>
                  <p className="text-xs text-slate-500">
                    Symétrise les distributions étalées vers la droite avec valeurs positives (&ge; 0).
                  </p>
                  <div className="max-h-28 overflow-y-auto space-y-1 border border-slate-100 rounded-lg p-2 bg-slate-50/50">
                    {columns.filter((c) => colProfiles[c]?.numerical_stats).map((c) => (
                      <label key={c} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={log1pCols.includes(c)}
                          onChange={(e) => {
                            if (e.target.checked) setLog1pCols([...log1pCols, c]);
                            else setLog1pCols(log1pCols.filter((x) => x !== c));
                          }}
                          className="rounded text-blue-600"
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">3. One-Hot Encoding</h4>
                  <div className="max-h-28 overflow-y-auto space-y-1 border border-slate-100 rounded-lg p-2 bg-slate-50/50">
                    {columns.filter((c) => !colProfiles[c]?.numerical_stats).map((c) => (
                      <label key={c} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={oheCols.includes(c)}
                          onChange={(e) => {
                            if (e.target.checked) setOheCols([...oheCols, c]);
                            else setOheCols(oheCols.filter((x) => x !== c));
                          }}
                          className="rounded text-blue-600"
                        />
                        <span className="truncate">{c}</span>
                      </label>
                    ))}
                  </div>
                  <label className="flex items-center gap-2 text-xs text-slate-600 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={oheDropFirst}
                      onChange={(e) => setOheDropFirst(e.target.checked)}
                      className="rounded text-blue-600"
                    />
                    <span>drop_first = True (Évite la colinéarité pour modèles linéaires)</span>
                  </label>
                  <button
                    onClick={handleOneHot}
                    disabled={oheCols.length === 0}
                    className="w-full rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition disabled:opacity-40"
                  >
                    Générer les colonnes One-Hot
                  </button>
                </div>

                {/* 4. Ordinal Encoding & Datetime */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">4. Ordinal Encoding & Datetime</h4>
                  <div className="space-y-3">
                    <div className="space-y-1">
                      <span className="text-[11px] font-semibold text-slate-500">Ordinal Encoding :</span>
                      <div className="flex gap-2">
                        <select
                          value={ordinalCol}
                          onChange={(e) => setOrdinalCol(e.target.value)}
                          className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700"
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

                    <div className="space-y-1 pt-2 border-t border-slate-100">
                      <span className="text-[11px] font-semibold text-slate-500">Extraction Temporelle (Dates) :</span>
                      <div className="flex gap-2">
                        <select
                          value={datetimeCol}
                          onChange={(e) => setDatetimeCol(e.target.value)}
                          className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-700"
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
            </div>
          )}

          {/* TAB 8: ML PREPARATION */}
          {activeTab === "mlprep" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Préparation Supervisée au Machine Learning (Zero Data Leakage)
                </h3>
                <p className="text-xs text-slate-500">
                  Isole la variable cible $y$, déduit le type de tâche (Classification / Régression) et sépare le jeu de données avec stratification.
                </p>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4 max-w-2xl">
                <div>
                  <label className="text-xs font-semibold text-slate-700 block mb-1">
                    Variable Cible (Target $y$) :
                  </label>
                  <select
                    value={targetColumn}
                    onChange={(e) => setTargetColumn(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 font-semibold shadow-sm focus:border-blue-500"
                  >
                    <option value="">Sélectionner la cible...</option>
                    {columns.map((c) => (
                      <option key={c} value={c}>{c} ({colProfiles[c]?.unique_count} classes/valeurs)</option>
                    ))}
                  </select>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="text-xs font-semibold text-slate-700 block mb-1">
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
                    <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={stratify}
                        onChange={(e) => setStratify(e.target.checked)}
                        className="rounded text-blue-600"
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
                  <div className="mt-4 rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 space-y-2">
                    <div className="flex items-center gap-2 text-emerald-800 font-semibold text-sm">
                      <Check className="h-4 w-4" />
                      <span>Séparation $X$ / $y$ prête !</span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs text-slate-700 font-mono">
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
              onNavigateToMLSplit={() => setActiveTab("mlprep")}
              showNotification={showNotification}
            />
          )}

          {/* TAB 10: BEFORE / AFTER */}
          {activeTab === "beforeafter" && beforeAfter && (
            <div className="space-y-6">
              <div>
                <h3 className="text-base font-bold text-slate-900">Comparateur Avant / Après</h3>
                <p className="text-xs text-slate-500">
                  Mesure exacte de l'impact des transformations sur la taille et la qualité du dataset.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm text-center">
                  <span className="text-xs font-semibold text-slate-500">Lignes</span>
                  <div className="flex items-center justify-center gap-2 mt-2">
                    <span className="text-xl font-bold text-slate-400 line-through">{beforeAfter.raw.rows}</span>
                    <span className="text-2xl font-bold text-slate-900">&rarr; {beforeAfter.current.rows}</span>
                  </div>
                  <span className="text-xs text-slate-500 mt-1 block">
                    {beforeAfter.delta.rows_diff >= 0 ? `+${beforeAfter.delta.rows_diff}` : beforeAfter.delta.rows_diff} lignes
                  </span>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm text-center">
                  <span className="text-xs font-semibold text-slate-500">Valeurs Manquantes</span>
                  <div className="flex items-center justify-center gap-2 mt-2">
                    <span className="text-xl font-bold text-rose-400 line-through">{beforeAfter.raw.missing_cells}</span>
                    <span className="text-2xl font-bold text-emerald-600">&rarr; {beforeAfter.current.missing_cells}</span>
                  </div>
                  <span className="text-xs text-emerald-700 font-medium mt-1 block">
                    {beforeAfter.delta.missing_diff} cellules NaN
                  </span>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm text-center">
                  <span className="text-xs font-semibold text-slate-500">Colonnes</span>
                  <div className="flex items-center justify-center gap-2 mt-2">
                    <span className="text-xl font-bold text-slate-400">{beforeAfter.raw.columns}</span>
                    <span className="text-2xl font-bold text-blue-600">&rarr; {beforeAfter.current.columns}</span>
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
                  <h3 className="text-base font-bold text-slate-900">Journal d'Audit Chronologique</h3>
                  <p className="text-xs text-slate-500">
                    Traçabilité exhaustive et reproductibilité de toutes les opérations de préparation.
                  </p>
                </div>
              </div>

              {auditLog.length === 0 ? (
                <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-slate-500 text-xs">
                  Aucune transformation appliquée pour l'instant.
                </div>
              ) : (
                <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <tr>
                        <th className="px-4 py-3 font-semibold">#</th>
                        <th className="px-4 py-3 font-semibold">Horodatage</th>
                        <th className="px-4 py-3 font-semibold">Opération</th>
                        <th className="px-4 py-3 font-semibold">Colonne(s)</th>
                        <th className="px-4 py-3 font-semibold">Description</th>
                        <th className="px-4 py-3 font-semibold">Dimensions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {auditLog.map((entry, idx) => (
                        <tr key={entry.id || idx} className="hover:bg-slate-50/60 font-mono text-[11px]">
                          <td className="px-4 py-2.5 font-bold text-slate-400 font-sans">{idx + 1}</td>
                          <td className="px-4 py-2.5 text-slate-500 font-sans">{entry.timestamp}</td>
                          <td className="px-4 py-2.5 font-bold text-blue-700">
                            <span className="rounded bg-blue-50 px-2 py-0.5 border border-blue-100">
                              {entry.operation}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 text-slate-800 font-sans">
                            {entry.columns?.length ? entry.columns.join(", ") : "Global"}
                          </td>
                          <td className="px-4 py-2.5 text-slate-700 font-sans">{entry.description}</td>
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
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-slate-900">Check-up de Validation Finale</h3>
                  <p className="text-xs text-slate-500">
                    Matrice de conformité pour vérifier que le dataset est 100% prêt pour scikit-learn / TensorFlow / PyTorch.
                  </p>
                </div>
                <div
                  className={`rounded-xl px-4 py-2 font-bold text-sm ${
                    validation.is_ml_ready
                      ? "bg-emerald-100 text-emerald-800 border border-emerald-300"
                      : "bg-rose-100 text-rose-800 border border-rose-300"
                  }`}
                >
                  {validation.overall_status === "READY" ? "✓ DATASET PRÊT POUR LE ML" : "⚠ ACTIONS REQUISES"}
                </div>
              </div>

              <div className="space-y-3">
                {validation.checks.map((c) => (
                  <div
                    key={c.id}
                    className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm flex items-start justify-between gap-4"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-sm text-slate-900">{c.name}</span>
                        <span
                          className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase font-mono ${
                            c.status === "PASS"
                              ? "bg-emerald-100 text-emerald-800"
                              : c.status === "WARNING"
                              ? "bg-amber-100 text-amber-800"
                              : "bg-rose-100 text-rose-800"
                          }`}
                        >
                          {c.status}
                        </span>
                      </div>
                      <p className="text-xs text-slate-600">{c.message}</p>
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
                <h3 className="text-base font-bold text-slate-900">Moteur d'Export & Rapports Professionnels</h3>
                <p className="text-xs text-slate-500">
                  Téléchargez le dataset préparé dans le format de votre choix et obtenez le rapport complet d'ingénierie.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                {/* CSV */}
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">Dataset Nettoyé (CSV)</h4>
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
                <div className="rounded-xl border-2 border-emerald-400 bg-emerald-50/60 p-5 shadow-sm space-y-3 relative">
                  <span className="absolute -top-2.5 right-4 bg-emerald-600 text-white text-[10px] font-bold px-2 py-0.5 rounded-full shadow-sm">
                    Recommandé TP
                  </span>
                  <h4 className="font-semibold text-sm text-emerald-950">Rapport d'Audit Excel (6 Feuilles)</h4>
                  <p className="text-xs text-emerald-800/80">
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">Dataset Nettoyé (Excel)</h4>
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">Dataset Nettoyé (JSON)</h4>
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">Archive ML Split (ZIP)</h4>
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
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-slate-800">Rapport Complet (HTML)</h4>
                  <p className="text-xs text-slate-500">Rapport interactif avec tableaux et styles intégrés.</p>
                  <a
                    href={api.getExportUrl(sessionId, "report/html")}
                    download
                    className="block w-full text-center rounded-lg bg-slate-100 border border-slate-300 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-200 transition"
                  >
                    Télécharger Rapport HTML
                  </a>
                </div>

                {/* PDF Report */}
                <div className="rounded-xl border border-blue-200 bg-blue-50/40 p-5 shadow-sm space-y-3">
                  <h4 className="font-semibold text-sm text-blue-900">Rapport Exécutif (PDF)</h4>
                  <p className="text-xs text-blue-700/80">Document officiel généré par ReportLab avec traçabilité complète.</p>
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
        </main>
      </div>
    </div>
  );
}
