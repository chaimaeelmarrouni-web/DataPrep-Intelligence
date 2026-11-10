"""Statistical Profiling Engine for datasets and features."""
import math
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from app.core.semantic_classifier import SemanticClassifier, SemanticType

class ProfilingEngine:
    """Computes comprehensive dataset metrics, column statistics, distributions, and correlations."""

    @classmethod
    def calculate_health_score(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculates a global Data Health Score from 0 to 100 based on:
        - Missing value proportion
        - Duplicate rows proportion
        - Constant or near-constant columns
        - Outliers prevalence
        """
        if df.empty:
            return {"score": 0, "grade": "F", "penalties": []}

        n_rows, n_cols = df.shape
        penalties = []
        score = 100.0

        # 1. Missing values penalty (up to -35 points)
        total_cells = n_rows * n_cols
        total_missing = int(df.isna().sum().sum())
        missing_pct = (total_missing / total_cells) if total_cells > 0 else 0
        missing_penalty = min(35.0, missing_pct * 100.0)
        if missing_penalty > 0:
            penalties.append({
                "factor": "Missing Values",
                "penalty": round(missing_penalty, 1),
                "details": f"{total_missing} missing values ({missing_pct*100:.1f}% of total cells)"
            })
        score -= missing_penalty

        # 2. Duplicate rows penalty (up to -20 points)
        dup_count = int(df.duplicated().sum())
        dup_pct = (dup_count / n_rows) if n_rows > 0 else 0
        dup_penalty = min(20.0, dup_pct * 80.0)
        if dup_penalty > 0:
            penalties.append({
                "factor": "Duplicate Rows",
                "penalty": round(dup_penalty, 1),
                "details": f"{dup_count} duplicate rows ({dup_pct*100:.1f}%)"
            })
        score -= dup_penalty

        # 3. Constant columns penalty (-10 points per constant column)
        constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
        if constant_cols:
            const_penalty = min(25.0, len(constant_cols) * 8.0)
            penalties.append({
                "factor": "Constant Columns",
                "penalty": round(const_penalty, 1),
                "details": f"{len(constant_cols)} uninformative constant column(s): {constant_cols[:3]}"
            })
            score -= const_penalty

        # 4. Outliers penalty in numerical columns (up to -15 points)
        num_cols = df.select_dtypes(include=[np.number]).columns
        outlier_counts = 0
        for col in num_cols:
            s = df[col].dropna()
            if len(s) > 10:
                q25, q75 = s.quantile(0.25), s.quantile(0.75)
                iqr = q75 - q25
                if iqr > 0:
                    outliers = s[(s < q25 - 1.5 * iqr) | (s > q75 + 1.5 * iqr)]
                    outlier_counts += len(outliers)
        
        if num_cols.size > 0 and n_rows > 0:
            outlier_rate = outlier_counts / (len(num_cols) * n_rows)
            outlier_penalty = min(15.0, outlier_rate * 120.0)
            if outlier_penalty > 0:
                penalties.append({
                    "factor": "Outliers (IQR 1.5x)",
                    "penalty": round(outlier_penalty, 1),
                    "details": f"{outlier_counts} potential outlier values detected across numerical features"
                })
                score -= outlier_penalty

        final_score = max(0, min(100, round(score, 1)))
        
        if final_score >= 85:
            grade = "A"
        elif final_score >= 70:
            grade = "B"
        elif final_score >= 50:
            grade = "C"
        elif final_score >= 35:
            grade = "D"
        else:
            grade = "F"

        return {
            "score": final_score,
            "grade": grade,
            "penalties": penalties,
            "missing_pct": round(missing_pct * 100, 2),
            "duplicates_count": dup_count,
            "duplicates_pct": round(dup_pct * 100, 2)
        }

    @classmethod
    def profile_column(cls, series: pd.Series, col_name: str, semantic_type: str) -> Dict[str, Any]:
        """Calculates deep descriptive statistics, distribution data, and chart points for one column."""
        n_total = len(series)
        n_missing = int(series.isna().sum())
        missing_pct = round((n_missing / n_total) * 100, 2) if n_total > 0 else 0
        clean_s = series.dropna()
        n_clean = len(clean_s)
        n_unique = int(clean_s.nunique())
        unique_pct = round((n_unique / n_clean) * 100, 2) if n_clean > 0 else 0

        profile: Dict[str, Any] = {
            "name": col_name,
            "dtype": str(series.dtype),
            "semantic_type": semantic_type,
            "total_count": n_total,
            "missing_count": n_missing,
            "missing_pct": missing_pct,
            "unique_count": n_unique,
            "unique_pct": unique_pct,
        }

        # Numerical statistics
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            if n_clean > 0:
                mean_val = float(clean_s.mean())
                std_val = float(clean_s.std(ddof=1)) if n_clean > 1 else 0.0
                median_val = float(clean_s.median())
                min_val = float(clean_s.min())
                max_val = float(clean_s.max())
                q25_val = float(clean_s.quantile(0.25))
                q75_val = float(clean_s.quantile(0.75))
                iqr_val = float(q75_val - q25_val)
                zero_count = int((clean_s == 0).sum())
                zero_pct = round((zero_count / n_clean) * 100, 2)

                # Skewness & Kurtosis (Fisher)
                skew_val = float(stats.skew(clean_s, bias=False)) if n_clean > 2 else 0.0
                kurt_val = float(stats.kurtosis(clean_s, bias=False)) if n_clean > 3 else 0.0

                # Outlier detection bounds
                lower_iqr = q25_val - 1.5 * iqr_val
                upper_iqr = q75_val + 1.5 * iqr_val
                iqr_outliers = int(((clean_s < lower_iqr) | (clean_s > upper_iqr)).sum())

                # Z-score outliers (>3)
                if std_val > 0:
                    z_scores = np.abs((clean_s - mean_val) / std_val)
                    z_outliers = int((z_scores > 3.0).sum())
                else:
                    z_outliers = 0

                profile["numerical_stats"] = {
                    "mean": round(mean_val, 4) if not math.isnan(mean_val) else None,
                    "std": round(std_val, 4) if not math.isnan(std_val) else None,
                    "median": round(median_val, 4) if not math.isnan(median_val) else None,
                    "min": round(min_val, 4) if not math.isnan(min_val) else None,
                    "max": round(max_val, 4) if not math.isnan(max_val) else None,
                    "q25": round(q25_val, 4) if not math.isnan(q25_val) else None,
                    "q75": round(q75_val, 4) if not math.isnan(q75_val) else None,
                    "iqr": round(iqr_val, 4) if not math.isnan(iqr_val) else None,
                    "skewness": round(skew_val, 4) if not math.isnan(skew_val) else None,
                    "kurtosis": round(kurt_val, 4) if not math.isnan(kurt_val) else None,
                    "zero_count": zero_count,
                    "zero_pct": zero_pct,
                    "iqr_outliers_count": iqr_outliers,
                    "iqr_lower_bound": round(lower_iqr, 4),
                    "iqr_upper_bound": round(upper_iqr, 4),
                    "z_score_outliers_count": z_outliers,
                }

                # Histogram distribution (20 bins)
                try:
                    counts, bin_edges = np.histogram(clean_s, bins=min(20, max(5, n_unique)))
                    histogram_data = []
                    for i in range(len(counts)):
                        histogram_data.append({
                            "bin_start": round(float(bin_edges[i]), 3),
                            "bin_end": round(float(bin_edges[i+1]), 3),
                            "count": int(counts[i])
                        })
                    profile["histogram"] = histogram_data
                except Exception:
                    profile["histogram"] = []

                # Boxplot points
                profile["boxplot"] = {
                    "min": round(min_val, 4),
                    "q25": round(q25_val, 4),
                    "median": round(median_val, 4),
                    "q75": round(q75_val, 4),
                    "max": round(max_val, 4),
                    "lower_fence": round(max(min_val, lower_iqr), 4),
                    "upper_fence": round(min(max_val, upper_iqr), 4)
                }

        # Categorical / String / Boolean distribution
        if not pd.api.types.is_numeric_dtype(series) or semantic_type in [
            SemanticType.CATEGORICAL_NOMINAL.value,
            SemanticType.CATEGORICAL_ORDINAL.value,
            SemanticType.BINARY.value,
            SemanticType.BOOLEAN.value
        ]:
            val_counts = clean_s.astype(str).value_counts()
            top_levels = []
            for val, cnt in val_counts.head(15).items():
                top_levels.append({
                    "value": str(val),
                    "count": int(cnt),
                    "pct": round((int(cnt) / n_clean) * 100, 2) if n_clean > 0 else 0
                })
            profile["categorical_distribution"] = top_levels
            profile["most_frequent"] = str(val_counts.index[0]) if not val_counts.empty else None

        return profile

    @classmethod
    def calculate_correlations(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates Pearson and Spearman correlation matrices for numeric features."""
        num_df = df.select_dtypes(include=[np.number]).dropna(how='all')
        if num_df.shape[1] < 2:
            return {"columns": [], "pearson": [], "spearman": []}

        # Limit to 30 numeric columns to prevent matrix bloat
        target_cols = list(num_df.columns[:30])
        sub_df = num_df[target_cols]

        try:
            pearson_corr = sub_df.corr(method='pearson').fillna(0).round(3)
            spearman_corr = sub_df.corr(method='spearman').fillna(0).round(3)
            
            return {
                "columns": target_cols,
                "pearson": pearson_corr.to_dict(orient='split'),
                "spearman": spearman_corr.to_dict(orient='split')
            }
        except Exception:
            return {"columns": target_cols, "pearson": {}, "spearman": {}}

    @classmethod
    def generate_full_profile(cls, df: pd.DataFrame, overrides: Dict[str, str] = None) -> Dict[str, Any]:
        """Generates comprehensive dataset and column-by-column profile."""
        classifications = SemanticClassifier.classify_dataset(df, overrides)
        health = cls.calculate_health_score(df)
        
        column_profiles = {}
        for col in df.columns:
            stype = classifications[col]["semantic_type"]
            column_profiles[col] = cls.profile_column(df[col], col, stype)

        # Semantic type breakdown
        type_counts: Dict[str, int] = {}
        for col, info in classifications.items():
            t = info["semantic_type"]
            type_counts[t] = type_counts.get(t, 0) + 1

        correlations = cls.calculate_correlations(df)

        return {
            "summary": {
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "memory_kb": round(float(df.memory_usage(deep=True).sum() / 1024), 2),
                "total_missing_cells": int(df.isna().sum().sum()),
                "total_cells": int(df.shape[0] * df.shape[1]),
                "global_completeness_pct": round(float((1 - (df.isna().sum().sum() / (df.shape[0] * df.shape[1]))) * 100), 2) if df.size > 0 else 0,
                "duplicate_rows": int(df.duplicated().sum()),
                "health": health,
                "type_breakdown": type_counts,
            },
            "classifications": classifications,
            "columns": column_profiles,
            "correlations": correlations,
        }
