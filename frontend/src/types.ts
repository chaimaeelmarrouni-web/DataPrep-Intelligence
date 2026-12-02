export interface DatasetMetadata {
  format: string;
  filename: string;
  encoding?: string;
  delimiter?: string;
  sheet_name?: string;
  available_sheets?: string[];
  rows: number;
  columns: number;
}

export interface DatasetSummary {
  rows: number;
  columns: number;
  memory_kb: number;
  total_missing_cells: number;
  total_cells: number;
  global_completeness_pct: number;
  duplicate_rows: number;
  health: {
    score: number;
    grade: string;
    penalties: Array<{ factor: string; penalty: number; details: string }>;
    missing_pct: number;
    duplicates_count: number;
    duplicates_pct: number;
  };
  type_breakdown: Record<string, number>;
}

export interface ColumnNumericalStats {
  mean: number | null;
  std: number | null;
  median: number | null;
  min: number | null;
  max: number | null;
  q25: number | null;
  q75: number | null;
  iqr: number | null;
  skewness: number | null;
  kurtosis: number | null;
  zero_count: number;
  zero_pct: number;
  iqr_outliers_count: number;
  iqr_lower_bound: number;
  iqr_upper_bound: number;
  z_score_outliers_count: number;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  semantic_type: string;
  total_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  unique_pct: number;
  numerical_stats?: ColumnNumericalStats;
  histogram?: Array<{ bin_start: number; bin_end: number; count: number }>;
  boxplot?: {
    min: number;
    q25: number;
    median: number;
    q75: number;
    max: number;
    lower_fence: number;
    upper_fence: number;
  };
  categorical_distribution?: Array<{ value: string; count: number; pct: number }>;
  most_frequent?: string;
}

export interface QualityIssue {
  id: string;
  severity: "CRITICAL" | "WARNING" | "INFO";
  category: string;
  column: string | null;
  title: string;
  description: string;
  affected_count: number;
  affected_pct: number;
  suggested_action: string;
}

export interface FeatureRecommendation {
  column: string;
  semantic_type: string;
  missing_pct: number;
  cleaning_recommendation?: {
    action: string;
    method: string;
    title: string;
    rationale: string;
    alternatives: Array<{ method: string; title: string; pros?: string; cons?: string }>;
  };
  outlier_recommendation?: {
    action: string;
    method: string;
    title: string;
    rationale: string;
    alternatives: Array<{ method: string; title: string; pros?: string; cons?: string }>;
  };
  transformation_recommendation?: {
    action: string;
    method: string;
    title: string;
    rationale: string;
    alternatives: Array<{ method: string; title: string; pros?: string; cons?: string }>;
  };
}

export interface TransformationEntry {
  id: string;
  timestamp: string;
  operation: string;
  columns: string[];
  parameters: Record<string, any>;
  description: string;
  rows_before: number;
  cols_before: number;
  rows_after: number;
  cols_after: number;
}

export interface ValidationCheck {
  id: string;
  name: string;
  status: "PASS" | "WARNING" | "FAIL";
  message: string;
  details: string;
}

export interface ValidationReport {
  is_ml_ready: boolean;
  overall_status: "READY" | "NOT_READY";
  total_checks: number;
  passed_checks: number;
  warning_checks: number;
  failed_checks: number;
  checks: ValidationCheck[];
}

export interface ClassDistribution {
  counts: Record<string, number>;
  percentages: Record<string, number>;
  total_samples: number;
  n_classes: number;
  majority_class: string | null;
  majority_count: number;
  minority_class: string | null;
  minority_count: number;
  imbalance_ratio: number;
  is_imbalanced: boolean;
  has_missing?: boolean;
  nan_count?: number;
}

export interface BalancingStatus {
  has_split: boolean;
  has_pipeline: boolean;
  target_column: string | null;
  problem_type: string | null;
  distribution: ClassDistribution | null;
  ready_for_smote: boolean;
  smote_blocking_reasons: string[];
  categorical_columns?: string[];
  ready_for_smotenc?: boolean;
  smotenc_blocking_reasons?: string[];
  is_already_resampled: boolean;
  resampled_method: string | null;
}

export interface BalancingPreview {
  method: "ROS" | "RUS" | "SMOTE" | "SMOTENC";
  sampling_strategy: number;
  initial_distribution: ClassDistribution;
  simulated_distribution: ClassDistribution;
  samples_delta: Record<string, number>;
  net_change: number;
  can_apply: boolean;
  reason?: string | null;
}

export interface BalancingResult {
  message: string;
  method: "ROS" | "RUS" | "SMOTE" | "SMOTENC";
  used_transformed_train?: boolean;
  train_shape_before: [number, number];
  train_shape_after: [number, number];
  test_shape: [number, number];
  dist_before: ClassDistribution;
  dist_after: ClassDistribution;
  leakage_prevented: boolean;
  details: {
    synthetic_samples?: Record<string, number> | number;
    samples_added?: Record<string, number>;
    samples_removed?: Record<string, number>;
    scaling_advisory?: string | null;
    k_neighbors_effective?: number;
    k_neighbors_requested?: number;
    random_state?: number;
    categorical_features?: string[];
  };
}

// -------------------------------------------------------------
// Master Data Science SaaS Extended Types
// -------------------------------------------------------------

export interface TargetCandidateEvidence {
  factor: string;
  weight: number;
  detail: string;
}

export interface CandidateTarget {
  column: string;
  target_score: number;
  suggested_subtask: string;
  suggested_paradigm: string;
  unique_count: number;
  missing_pct: number;
  dtype: string;
  evidence: TargetCandidateEvidence[];
}

export interface LearningParadigmAnalysis {
  recommended_paradigm: "SUPERVISED_CLASSIFICATION" | "SUPERVISED_REGRESSION" | "UNSUPERVISED";
  recommended_subtask: string;
  recommended_target: string | null;
  confidence: number;
  rationale: string;
  is_unsupervised_recommended: boolean;
  candidate_targets: CandidateTarget[];
  active_target: string | null;
  active_paradigm: string | null;
  total_features: number;
}

export interface ReadinessComponent {
  name: string;
  score: number;
  max_score: number;
  percentage: number;
}

export interface ReadinessDeduction {
  component: string;
  penalty: number;
  reason: string;
  formula: string;
}

export interface DataReadinessReport {
  overall_score: number;
  grade: string;
  status_label: string;
  formula: string;
  components: {
    completeness: ReadinessComponent;
    uniqueness: ReadinessComponent;
    distribution: ReadinessComponent;
    feature_quality: ReadinessComponent;
    type_consistency: ReadinessComponent;
    paradigm_readiness: ReadinessComponent;
  };
  total_deductions: number;
  deductions: ReadinessDeduction[];
  prescriptive_actions: string[];
}

export interface SynthesizedDiagnosis {
  axis_number?: number;
  id: string;
  title?: string;
  category: string;
  severity: "CRITICAL" | "WARNING" | "INFO" | "CONFORME";
  feature: string;
  problem: string;
  numerical_evidence: string;
  reasoning: string;
  proposed_solution: string;
  scientific_justification: string;
  expected_impact: string;
  limitations: string;
  alternatives: Array<{ method: string; tradeoff: string }>;
  action_tab?: string;
}

export interface LeakageFinding {
  category: string;
  severity: "CRITICAL" | "WARNING";
  feature: string;
  evidence: string;
  risk_explanation: string;
  action: string;
}

export interface LeakageCheckItem {
  name: string;
  status: "SAFE" | "WARNING" | "CRITICAL" | "NOT_VERIFIABLE" | "NOT_APPLICABLE";
  evidence: string;
  action: string;
}

export interface LeakageAudit {
  overall_status: string;
  badge_color: "emerald" | "amber" | "rose";
  has_split?: boolean;
  has_pipeline?: boolean;
  has_resampling?: boolean;
  critical_count: number;
  warning_count: number;
  not_verifiable_count?: number;
  checks?: Record<string, LeakageCheckItem>;
  findings: LeakageFinding[];
  architecture_checks: {
    split_integrity: string;
    resampling_isolation: string;
    pipeline_isolation: string;
    target_isolated: boolean;
  };
  summary_recommendation: string;
}

export interface PipelineStep {
  step_id: string;
  stage: string;
  title: string;
  description: string;
  action: string;
  enabled: boolean;
  parameters: Record<string, any>;
  justification: string;
}

export interface PipelineRecommendation {
  total_steps: number;
  steps: PipelineStep[];
  target_column: string | null;
  paradigm: string | null;
}

export interface FeatureImportanceItem {
  feature: string;
  dtype: string;
  variance: number;
  unique_count: number;
  is_near_constant: boolean;
  target_correlation: number | null;
  mutual_info_score: number | null;
  relative_importance_pct?: number;
  recommendation: string;
  rationale: string;
}

export interface ImputationBenchmarkItem {
  strategy: string;
  imputed_value: string | number;
  new_mean: number;
  new_std: number;
  new_skew: number;
  variance_reduction_pct: number;
  latency_ms: number;
  pros: string;
  cons: string;
}

export interface ImputationExperimentReport {
  feature: string;
  missing_count: number;
  original_stats: { mean: number; std: number; skew: number };
  benchmarks: ImputationBenchmarkItem[];
  recommendation: string;
}

export interface ScalerBenchmarkItem {
  scaler: string;
  description: string;
  min: number;
  max: number;
  mean: number;
  std: number;
  skew: number;
  latency_ms: number;
}

export interface ScalerExperimentReport {
  feature: string;
  original_min: number;
  original_max: number;
  original_skew: number;
  benchmarks: ScalerBenchmarkItem[];
}

export interface DatasetVersionItem {
  version: string;
  label: string;
  timestamp: string;
  rows: number;
  cols: number;
  operations_count: number;
}

export interface CopilotResponse {
  query: string;
  response: string;
  provider: string;
  privacy_guarantee: string;
  context_summary: {
    rows: number;
    columns: number;
    paradigm: string;
    target: string | null;
    health_score: number | string;
  };
}

export interface UnivariateAnalysisResult {
  column: string;
  dtype: string;
  variable_type: "NUMERICAL" | "CATEGORICAL" | "BINARY" | "DATETIME";
  total_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  unique_pct: number;
  numerical_analysis?: {
    mean: number;
    std: number;
    variance: number;
    median: number;
    min: number;
    max: number;
    q25: number;
    q75: number;
    iqr: number;
    skewness: number;
    kurtosis: number;
    skewness_diagnostic: string;
    tukey_outliers_count: number;
    tukey_outliers_pct: number;
    z_score_outliers_count: number;
    z_score_outliers_pct: number;
    histogram: Array<{ bin_start: number; bin_end: number; count: number }>;
    kde: Array<{ x: number; density: number }>;
    boxplot: {
      min: number;
      q25: number;
      median: number;
      q75: number;
      max: number;
      lower_fence: number;
      upper_fence: number;
      iqr: number;
    };
  };
  categorical_analysis?: {
    categories: Array<{ category: string; count: number; pct: number; cumulative_pct: number }>;
    mode: string | null;
    mode_count: number;
    shannon_entropy: number;
    normalized_diversity: number;
    has_rare_categories: boolean;
  };
}

export interface BivariateAnalysisResult {
  col_a: string;
  col_b: string;
  is_target_relation: boolean;
  valid_samples: number;
  type_combination: string;
  metric_type: string;
  pearson?: { r: number; p_value: number; is_significant_5pct: boolean };
  spearman?: { rho: number; p_value: number; is_significant_5pct: boolean };
  trendline?: { slope: number; intercept: number; r_squared: number };
  scatter_sample?: Array<{ x: number; y: number }>;
  cramers_v?: number;
  chi2?: { statistic: number; p_value: number; dof: number; is_significant_5pct: boolean };
  anova?: { f_statistic: number; p_value: number; eta_squared: number; variance_explained_pct: number };
  grouped_stats?: Array<{ category: string; count: number; mean: number; median: number; std: number; q25: number; q75: number }>;
  scientific_interpretation?: string;
}

export interface MultivariateAnalysisResult {
  numeric_columns: string[];
  correlation_matrix?: {
    method: string;
    columns: string[];
    values: number[][];
  };
  vif_analysis?: Array<{
    feature: string;
    vif: number;
    r_squared_with_others: number;
    status: "SAIN" | "MODÉRÉ" | "CRITIQUE";
  }>;
  pca?: {
    n_components: number;
    scree_plot: Array<{ component: string; explained_variance: number; cumulative_variance: number }>;
    variance_pc1_pct: number;
    variance_pc2_pct: number;
    total_variance_2d_pct: number;
    projection_2d: Array<{ pc1: number; pc2: number; target?: string }>;
    loadings: Array<{ feature: string; pc1_loading: number; pc2_loading: number }>;
  };
}

export interface FeatureImportanceAnalysisResult {
  mode: "SUPERVISED" | "UNSUPERVISED";
  target_column: string | null;
  problem_type: string | null;
  features: Array<{
    feature: string;
    variance: number;
    mutual_info?: number;
    relative_importance_pct?: number;
    f_statistic?: number;
    f_pvalue?: number;
    chi2_statistic?: number | null;
    target_correlation?: number | null;
    status: string;
    unique_count?: number;
    missing_pct?: number;
  }>;
}

// ==========================================
// ENCODING STUDIO INTERFACES
// ==========================================

export type EncodingMethodType =
  | "ONE_HOT"
  | "ORDINAL"
  | "BINARY"
  | "FREQUENCY"
  | "TARGET"
  | "HASHING"
  | "RARE_LABEL"
  | "LEAVE_ONE_OUT"
  | "LABEL";

export interface EncodingMethodAssessment {
  title: string;
  status: "RECOMMENDED" | "ACCEPTABLE" | "NOT_RECOMMENDED" | "FORBIDDEN";
  generated_columns_estimate: number;
  reason: string;
}

export interface EncodingRecommendation {
  column: string;
  n_unique: number;
  cardinality_ratio: number;
  has_target: boolean;
  is_target_column: boolean;
  rare_categories_count_2pct: number;
  rare_categories_count_5pct: number;
  rare_ratio_2pct: number;
  top_categories: Record<string, number>;
  recommended_method: EncodingMethodType;
  recommendation_rationale: string;
  methods_assessment: Record<EncodingMethodType, EncodingMethodAssessment>;
}

export interface EncodingAnalysisResponse {
  categorical_columns: string[];
  target_column: string | null;
  problem_type: string | null;
  analysis: Record<string, EncodingRecommendation>;
}

export interface EncodingPreviewResponse {
  method: string;
  column: string;
  meta: Record<string, any>;
  n_columns_before: number;
  n_columns_after: number;
  delta_columns: number;
  new_columns_generated: string[];
  preview_before: Record<string, any>[];
  preview_after: Record<string, any>[];
  sample_rows_count: number;
}

