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
  is_already_resampled: boolean;
  resampled_method: string | null;
}

export interface BalancingPreview {
  method: "ROS" | "RUS" | "SMOTE";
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
  method: "ROS" | "RUS" | "SMOTE";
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
  };
}
