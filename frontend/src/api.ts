import {
  DatasetSummary,
  ColumnProfile,
  QualityIssue,
  FeatureRecommendation,
  TransformationEntry,
  ValidationReport,
  BalancingStatus,
  BalancingPreview,
  BalancingResult,
  LearningParadigmAnalysis,
  DataReadinessReport,
  SynthesizedDiagnosis,
  LeakageAudit,
  PipelineRecommendation,
  FeatureImportanceItem,
  ImputationExperimentReport,
  ScalerExperimentReport,
  DatasetVersionItem,
  CopilotResponse,
} from "./types";

const BASE_URL = "/api/v1";

export async function uploadDataset(file: File): Promise<{
  session_id: string;
  filename: string;
  columns: string[];
  shape: number[];
  dtypes: Record<string, string>;
}> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${BASE_URL}/datasets/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function loadSampleBankingFraud(): Promise<{
  session_id: string;
  filename: string;
  columns: string[];
  shape: number[];
  dtypes: Record<string, string>;
}> {
  const res = await fetch(`${BASE_URL}/datasets/sample/banking-fraud`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to load sample dataset" }));
    throw new Error(err.detail || "Failed to load sample dataset");
  }
  return res.json();
}

export async function getDatasetPreview(sessionId: string, nRows = 15) {
  const res = await fetch(`${BASE_URL}/datasets/${sessionId}/preview?n_rows=${nRows}`);
  if (!res.ok) throw new Error("Failed to fetch preview");
  return res.json();
}

export async function resetDataset(sessionId: string) {
  const res = await fetch(`${BASE_URL}/datasets/${sessionId}/reset`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to reset dataset");
  return res.json();
}

export async function getDatasetProfile(sessionId: string): Promise<{
  summary: DatasetSummary;
  classifications: Record<string, { semantic_type: string; confidence: number; rationale: string }>;
  columns: Record<string, ColumnProfile>;
  correlations: {
    columns: string[];
    pearson: { index: string[]; columns: string[]; data: number[][] };
    spearman: { index: string[]; columns: string[]; data: number[][] };
  };
}> {
  const res = await fetch(`${BASE_URL}/profiling/${sessionId}`);
  if (!res.ok) throw new Error("Failed to fetch profile");
  return res.json();
}

export async function getQualityIssues(sessionId: string): Promise<{
  summary: { total_issues: number; critical_count: number; warning_count: number; info_count: number };
  issues: QualityIssue[];
}> {
  const res = await fetch(`${BASE_URL}/profiling/${sessionId}/quality-issues`);
  if (!res.ok) throw new Error("Failed to fetch quality issues");
  return res.json();
}

export async function overrideSemanticType(sessionId: string, column: string, semanticType: string) {
  const res = await fetch(`${BASE_URL}/profiling/${sessionId}/override-type`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, semantic_type: semanticType }),
  });
  if (!res.ok) throw new Error("Failed to override type");
  return res.json();
}

export async function getRecommendations(sessionId: string): Promise<{
  session_id: string;
  recommendations: Record<string, FeatureRecommendation>;
}> {
  const res = await fetch(`${BASE_URL}/recommendations/${sessionId}`);
  if (!res.ok) throw new Error("Failed to fetch recommendations");
  return res.json();
}

export async function dropDuplicates(sessionId: string, subset?: string[], keep = "first") {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/drop-duplicates`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ subset, keep }),
  });
  if (!res.ok) throw new Error("Failed to drop duplicates");
  return res.json();
}

export async function dropColumns(sessionId: string, columns: string[]) {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/drop-columns`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns }),
  });
  if (!res.ok) throw new Error("Failed to drop columns");
  return res.json();
}

export async function dropRowsNa(sessionId: string, columns?: string[], threshold?: number) {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/drop-rows-na`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, threshold_na_count: threshold }),
  });
  if (!res.ok) throw new Error("Failed to drop rows with NA");
  return res.json();
}

export async function imputeColumn(sessionId: string, column: string, strategy: string, fillValue?: any) {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/impute`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, strategy, fill_value: fillValue }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Imputation failed" }));
    throw new Error(err.detail || "Imputation failed");
  }
  return res.json();
}

export async function imputeKnn(sessionId: string, columns: string[], nNeighbors = 5, weights = "uniform") {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/impute-knn`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, n_neighbors: nNeighbors, weights }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "KNN Imputation failed" }));
    throw new Error(err.detail || "KNN Imputation failed");
  }
  return res.json();
}

export async function imputeIterative(sessionId: string, columns: string[], maxIter = 10, randomState = 42) {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/impute-iterative`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, max_iter: maxIter, random_state: randomState }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Iterative Imputation failed" }));
    throw new Error(err.detail || "Iterative Imputation failed");
  }
  return res.json();
}

export async function handleOutliers(
  sessionId: string,
  column: string,
  method = "IQR",
  action = "WINSORIZE",
  multiplier = 1.5,
  zThreshold = 3.0,
  customLower?: number,
  customUpper?: number
) {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/outliers`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      column,
      method,
      action,
      multiplier,
      z_threshold: zThreshold,
      custom_lower: customLower,
      custom_upper: customUpper,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Outlier handling failed" }));
    throw new Error(err.detail || "Outlier handling failed");
  }
  return res.json();
}

export async function scaleFeatures(sessionId: string, columns: string[], method = "STANDARD") {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/scale`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, method }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Scaling failed" }));
    throw new Error(err.detail || "Scaling failed");
  }
  return res.json();
}

export async function transformLog1p(sessionId: string, columns: string[]) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/log1p`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "log1p failed" }));
    throw new Error(err.detail || "log1p failed");
  }
  return res.json();
}

export async function oneHotEncode(sessionId: string, columns: string[], dropFirst = false) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/one-hot-encode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, drop_first: dropFirst }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "One-Hot Encoding failed" }));
    throw new Error(err.detail || "One-Hot Encoding failed");
  }
  return res.json();
}

export async function ordinalEncode(sessionId: string, column: string, categoriesOrder?: string[]) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/ordinal-encode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, categories_order: categoriesOrder }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Ordinal Encoding failed" }));
    throw new Error(err.detail || "Ordinal Encoding failed");
  }
  return res.json();
}

export async function extractDatetime(
  sessionId: string,
  column: string,
  features: string[],
  dropOriginal = false
) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/extract-datetime`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, features, drop_original: dropOriginal }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Datetime extraction failed" }));
    throw new Error(err.detail || "Datetime extraction failed");
  }
  return res.json();
}

export async function suggestProblemType(sessionId: string, targetColumn: string) {
  const res = await fetch(
    `${BASE_URL}/ml-prep/${sessionId}/suggest-problem-type?target_column=${encodeURIComponent(targetColumn)}`
  );
  if (!res.ok) throw new Error("Failed to suggest problem type");
  return res.json();
}

export async function prepareMlSplit(
  sessionId: string,
  targetColumn: string,
  testSize = 0.2,
  stratify = true,
  randomState = 42
) {
  const res = await fetch(`${BASE_URL}/ml-prep/${sessionId}/split`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target_column: targetColumn,
      test_size: testSize,
      stratify,
      random_state: randomState,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "ML split failed" }));
    throw new Error(err.detail || "ML split failed");
  }
  return res.json();
}

export async function getValidationChecklist(sessionId: string, targetColumn?: string): Promise<ValidationReport> {
  const q = targetColumn ? `?target_column=${encodeURIComponent(targetColumn)}` : "";
  const res = await fetch(`${BASE_URL}/ml-prep/${sessionId}/validation-checklist${q}`);
  if (!res.ok) throw new Error("Failed to fetch validation checklist");
  return res.json();
}

export async function getAuditTrail(sessionId: string): Promise<{
  total_operations: number;
  can_undo: boolean;
  can_redo: boolean;
  audit_log: TransformationEntry[];
}> {
  const res = await fetch(`${BASE_URL}/history/${sessionId}/audit-trail`);
  if (!res.ok) throw new Error("Failed to fetch audit trail");
  return res.json();
}

export async function undoTransformation(sessionId: string) {
  const res = await fetch(`${BASE_URL}/history/${sessionId}/undo`, { method: "POST" });
  if (!res.ok) throw new Error("Undo failed");
  return res.json();
}

export async function redoTransformation(sessionId: string) {
  const res = await fetch(`${BASE_URL}/history/${sessionId}/redo`, { method: "POST" });
  if (!res.ok) throw new Error("Redo failed");
  return res.json();
}

export async function getBeforeAfter(sessionId: string) {
  const res = await fetch(`${BASE_URL}/history/${sessionId}/before-after`);
  if (!res.ok) throw new Error("Failed to fetch comparison");
  return res.json();
}

export function getExportUrl(
  sessionId: string,
  format: "csv" | "excel" | "audit-excel" | "json" | "ml-split-zip" | "report/html" | "report/pdf"
) {
  return `${BASE_URL}/export/${sessionId}/${format}`;
}

// -------------------------------------------------------------
// Data Balancing Lab API Endpoints
// -------------------------------------------------------------

export async function getBalancingStatus(sessionId: string): Promise<BalancingStatus> {
  const res = await fetch(`${BASE_URL}/balancing/${sessionId}/status`);
  if (!res.ok) throw new Error("Impossible de récupérer le statut de rééquilibrage");
  return res.json();
}

export async function previewBalancing(
  sessionId: string,
  method: "ROS" | "RUS" | "SMOTE" | "SMOTENC",
  samplingStrategy = 1.0,
  kNeighbors = 5,
  categoricalFeatures?: string[]
): Promise<BalancingPreview> {
  const res = await fetch(`${BASE_URL}/balancing/${sessionId}/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      method,
      sampling_strategy: samplingStrategy,
      k_neighbors: kNeighbors,
      categorical_features: categoricalFeatures,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de la prévisualisation" }));
    throw new Error(err.detail || "Échec de la prévisualisation");
  }
  return res.json();
}

export async function applyBalancing(
  sessionId: string,
  method: "ROS" | "RUS" | "SMOTE" | "SMOTENC",
  samplingStrategy = 1.0,
  kNeighbors = 5,
  randomState = 42,
  categoricalFeatures?: string[]
): Promise<BalancingResult> {
  const res = await fetch(`${BASE_URL}/balancing/${sessionId}/apply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      method,
      sampling_strategy: samplingStrategy,
      k_neighbors: kNeighbors,
      random_state: randomState,
      categorical_features: categoricalFeatures,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec du rééquilibrage" }));
    throw new Error(err.detail || "Échec du rééquilibrage");
  }
  return res.json();
}

// -------------------------------------------------------------
// Learning Paradigm Intelligence API
// -------------------------------------------------------------

export async function getLearningParadigm(sessionId: string): Promise<{
  analysis: LearningParadigmAnalysis;
  session_state: Record<string, any>;
}> {
  const res = await fetch(`${BASE_URL}/paradigm/${sessionId}/analyze`);
  if (!res.ok) throw new Error("Impossible d'analyser le paradigme d'apprentissage.");
  return res.json();
}

export async function setLearningParadigm(
  sessionId: string,
  paradigm: string,
  subtask?: string,
  targetColumn?: string | null
): Promise<any> {
  const res = await fetch(`${BASE_URL}/paradigm/${sessionId}/set`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      paradigm,
      subtask,
      target_column: targetColumn,
      user_confirmed: true,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de configuration du paradigme" }));
    throw new Error(err.detail || "Échec de configuration du paradigme");
  }
  return res.json();
}

// -------------------------------------------------------------
// Data Readiness Score & Intelligence API
// -------------------------------------------------------------

export async function getDataReadiness(sessionId: string): Promise<{
  current: DataReadinessReport;
  initial_raw_score: number;
  delta: number;
}> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/readiness-score`);
  if (!res.ok) throw new Error("Impossible de calculer le Data Readiness Score.");
  return res.json();
}

export async function getSynthesizedDiagnostics(sessionId: string): Promise<{
  total_diagnoses: number;
  diagnoses: SynthesizedDiagnosis[];
}> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/diagnostics`);
  if (!res.ok) throw new Error("Impossible de récupérer les diagnostics de synthèse.");
  return res.json();
}

export async function getLeakageAudit(sessionId: string): Promise<LeakageAudit> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/leakage-audit`);
  if (!res.ok) throw new Error("Impossible d'exécuter l'audit de fuite de données.");
  return res.json();
}

export async function getPipelineRecommendations(sessionId: string): Promise<PipelineRecommendation> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/pipeline-recommendations`);
  if (!res.ok) throw new Error("Impossible de générer le pipeline recommandé.");
  return res.json();
}

export async function getPipelineCode(sessionId: string): Promise<{ filename: string; code: string }> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/pipeline-code`);
  if (!res.ok) throw new Error("Impossible de générer le code Python.");
  return res.json();
}

export async function getImputationExperiment(sessionId: string, column: string): Promise<ImputationExperimentReport> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/experiments/imputation?column=${encodeURIComponent(column)}`);
  if (!res.ok) throw new Error("Échec de l'expérimentation d'imputation.");
  return res.json();
}

export async function getScalerExperiment(sessionId: string, column: string): Promise<ScalerExperimentReport> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/experiments/scalers?column=${encodeURIComponent(column)}`);
  if (!res.ok) throw new Error("Échec de l'expérimentation des scalers.");
  return res.json();
}

export async function askCopilot(sessionId: string, prompt: string): Promise<CopilotResponse> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/copilot/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) throw new Error("Le Copilot IA n'a pas pu traiter la demande.");
  return res.json();
}

export async function getDatasetVersions(sessionId: string): Promise<{
  versions: DatasetVersionItem[];
  total_versions: number;
}> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/versions`);
  if (!res.ok) throw new Error("Impossible de récupérer l'historique des versions.");
  return res.json();
}

export async function createCheckpointVersion(sessionId: string, label: string): Promise<any> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/versions/create`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label }),
  });
  if (!res.ok) throw new Error("Échec de création du checkpoint.");
  return res.json();
}

export async function restoreCheckpointVersion(sessionId: string, version: string): Promise<any> {
  const res = await fetch(`${BASE_URL}/intelligence/${sessionId}/versions/restore`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ version }),
  });
  if (!res.ok) throw new Error("Échec de la restauration de version.");
  return res.json();
}

// -------------------------------------------------------------
// Feature Selection & Advanced Transformations API
// -------------------------------------------------------------

export async function getFeatureImportance(sessionId: string): Promise<{
  features: FeatureImportanceItem[];
  target_column: string | null;
  total_evaluated: number;
}> {
  const res = await fetch(`${BASE_URL}/features/${sessionId}/importance`);
  if (!res.ok) throw new Error("Impossible d'évaluer l'importance des features.");
  return res.json();
}

export async function applyVarianceThreshold(sessionId: string, threshold = 0.01) {
  const res = await fetch(`${BASE_URL}/features/${sessionId}/variance-threshold`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold }),
  });
  if (!res.ok) throw new Error("Échec du filtre de variance.");
  return res.json();
}

export async function applyCorrelationFilter(sessionId: string, threshold = 0.90) {
  const res = await fetch(`${BASE_URL}/features/${sessionId}/correlation-filter`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold }),
  });
  if (!res.ok) throw new Error("Échec du filtre de corrélation.");
  return res.json();
}

export async function applyTopKSelection(sessionId: string, kTop = 10) {
  const res = await fetch(`${BASE_URL}/features/${sessionId}/top-k-selection`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ k_top: kTop }),
  });
  if (!res.ok) throw new Error("Échec de la sélection Top-K.");
  return res.json();
}

export async function powerTransform(sessionId: string, columns: string[], method = "YEO_JOHNSON") {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/power-transform`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, method }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de transformation de puissance" }));
    throw new Error(err.detail || "Échec de transformation de puissance");
  }
  return res.json();
}

export async function frequencyEncode(sessionId: string, columns: string[]) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/frequency-encode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns }),
  });
  if (!res.ok) throw new Error("Échec de l'encodage par fréquence.");
  return res.json();
}

export async function createMathFeature(sessionId: string, colA: string, colB: string, operation = "RATIO", customName?: string) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/math-feature`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ col_a: colA, col_b: colB, operation, custom_name: customName }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de création de la feature mathématique" }));
    throw new Error(err.detail || "Échec de création de la feature mathématique");
  }
  return res.json();
}

export async function binFeature(sessionId: string, column: string, nBins = 5, strategy = "QUANTILE", customName?: string) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/bin-feature`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, n_bins: nBins, strategy, custom_name: customName }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de discrétisation" }));
    throw new Error(err.detail || "Échec de discrétisation");
  }
  return res.json();
}

export async function cleanTextColumns(sessionId: string, columns: string[], stripWhitespace = true, lowercase = false, replaceEmptyWithNa = true) {
  const res = await fetch(`${BASE_URL}/clean/${sessionId}/clean-text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      columns,
      strip_whitespace: stripWhitespace,
      lowercase,
      replace_empty_with_na: replaceEmptyWithNa,
    }),
  });
  if (!res.ok) throw new Error("Échec du nettoyage textuel.");
  return res.json();
}

// -------------------------------------------------------------
// Advanced Scientific Feature Analysis API
// -------------------------------------------------------------

export async function getUnivariateAnalysis(sessionId: string, column: string): Promise<any> {
  const res = await fetch(`${BASE_URL}/analysis/${sessionId}/univariate/${encodeURIComponent(column)}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'analyse univariée." }));
    throw new Error(err.detail || "Échec de l'analyse univariée.");
  }
  return res.json();
}

export async function getBivariateAnalysis(sessionId: string, colA: string, colB: string): Promise<any> {
  const params = new URLSearchParams({ col_a: colA, col_b: colB });
  const res = await fetch(`${BASE_URL}/analysis/${sessionId}/bivariate?${params.toString()}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'analyse bivariée." }));
    throw new Error(err.detail || "Échec de l'analyse bivariée.");
  }
  return res.json();
}

export async function getMultivariateAnalysis(sessionId: string, method = "PEARSON"): Promise<any> {
  const params = new URLSearchParams({ method });
  const res = await fetch(`${BASE_URL}/analysis/${sessionId}/multivariate?${params.toString()}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'analyse multivariée." }));
    throw new Error(err.detail || "Échec de l'analyse multivariée.");
  }
  return res.json();
}

export async function getFeatureImportanceAnalysis(sessionId: string): Promise<any> {
  const res = await fetch(`${BASE_URL}/analysis/${sessionId}/importance`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'évaluation d'importance." }));
    throw new Error(err.detail || "Échec de l'évaluation d'importance.");
  }
  return res.json();
}

// -------------------------------------------------------------
// Cyclical, Target & Polynomial Feature Engineering API
// -------------------------------------------------------------

export async function cyclicalEncode(sessionId: string, column: string, period: number, dropOriginal = false) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/cyclical-encode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, period, drop_original: dropOriginal }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'encodage cyclique." }));
    throw new Error(err.detail || "Échec de l'encodage cyclique.");
  }
  return res.json();
}

export async function targetEncode(sessionId: string, column: string, targetColumn?: string, nSplits = 5, smoothing = 10.0) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/target-encode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, target_column: targetColumn, n_splits: nSplits, smoothing }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec du Target Encoding." }));
    throw new Error(err.detail || "Échec du Target Encoding.");
  }
  return res.json();
}

export async function polynomialFeatures(sessionId: string, columns: string[], degree = 2, interactionOnly = false) {
  const res = await fetch(`${BASE_URL}/transform/${sessionId}/polynomial-features`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ columns, degree, interaction_only: interactionOnly }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de génération polynomiale." }));
    throw new Error(err.detail || "Échec de génération polynomiale.");
  }
  return res.json();
}

// ==========================================
// ENCODING STUDIO API CLIENT
// ==========================================

export async function getEncodingAnalysis(sessionId: string, column?: string) {
  const url = column
    ? `${BASE_URL}/encoding/${sessionId}/analyze?column=${encodeURIComponent(column)}`
    : `${BASE_URL}/encoding/${sessionId}/analyze`;
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'analyse d'encodage." }));
    throw new Error(err.detail || "Échec de l'analyse d'encodage.");
  }
  return res.json();
}

export async function previewEncoding(
  sessionId: string,
  column: string,
  method: string,
  params: Record<string, any>
) {
  const res = await fetch(`${BASE_URL}/encoding/${sessionId}/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, method, params }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de la prévisualisation de l'encodage." }));
    throw new Error(err.detail || "Échec de la prévisualisation de l'encodage.");
  }
  return res.json();
}

export async function applyEncoding(
  sessionId: string,
  column: string,
  method: string,
  params: Record<string, any>,
  columns?: string[]
) {
  const res = await fetch(`${BASE_URL}/encoding/${sessionId}/apply`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ column, method, params, columns }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Échec de l'application de l'encodage." }));
    throw new Error(err.detail || "Échec de l'application de l'encodage.");
  }
  return res.json();
}

