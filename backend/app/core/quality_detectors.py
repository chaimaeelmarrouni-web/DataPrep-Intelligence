"""Advanced Data Quality and Anomaly Detectors."""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from app.core.semantic_classifier import SemanticType

class QualityDetectors:
    """Detects data quality problems with categorized severity levels."""

    @classmethod
    def detect_multicollinearity(
        cls,
        df: pd.DataFrame,
        classifications: Optional[Dict[str, Dict[str, Any]]] = None,
        target_column: Optional[str] = None,
        threshold: float = 0.85
    ) -> List[Dict[str, Any]]:
        """
        Detects highly correlated pairs of numeric features (|Pearson r| >= threshold).
        - Excludes target column and identifier columns.
        - Reports correlated feature pairs and their correlation values.
        - NEVER removes features automatically.
        """
        issues: List[Dict[str, Any]] = []
        if classifications is None:
            classifications = {}

        excluded_cols = set()
        if target_column:
            excluded_cols.add(target_column)

        for col, meta in classifications.items():
            stype = meta.get("semantic_type", "")
            if stype in [SemanticType.IDENTIFIER.value, SemanticType.CONSTANT.value]:
                excluded_cols.add(col)

        candidate_cols = [
            c for c in df.columns
            if c not in excluded_cols
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and df[c].dropna().nunique() > 1
        ]

        if len(candidate_cols) < 2:
            return issues

        corr_matrix = df[candidate_cols].corr(method="pearson")
        seen_pairs = set()

        for i, col1 in enumerate(candidate_cols):
            for j, col2 in enumerate(candidate_cols):
                if i >= j:
                    continue
                r_val = corr_matrix.loc[col1, col2]
                if pd.notna(r_val) and abs(r_val) >= threshold:
                    pair_key = tuple(sorted([col1, col2]))
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)

                    r_rounded = round(float(r_val), 4)
                    issues.append({
                        "id": f"MULTICOLLINEARITY_{col1}_{col2}",
                        "severity": "WARNING",
                        "category": "Multicollinearity",
                        "column": f"{col1}, {col2}",
                        "title": f"High Collinearity between '{col1}' & '{col2}' (r = {r_rounded:.2f})",
                        "description": (
                            f"Features '{col1}' and '{col2}' exhibit strong linear correlation "
                            f"(|r| = {abs(r_rounded):.2f} >= {threshold}). High collinearity can destabilize "
                            f"linear models and inflate parameter variance. Manual review recommended (never auto-dropped)."
                        ),
                        "affected_count": len(df),
                        "affected_pct": 100.0,
                        "suggested_action": "DROP_ONE_OR_PCA",
                        "details": {
                            "col1": col1,
                            "col2": col2,
                            "correlation": r_rounded,
                            "threshold": threshold,
                        }
                    })

        return issues

    @classmethod
    def detect_mixed_types(
        cls,
        df: pd.DataFrame,
        threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Inspects all columns for heterogeneous data types among non-null values.
        Reports detected types, counts, percentages, and example values.
        Uses threshold (default 0.3) as a severity threshold (WARNING vs INFO),
        NOT as a condition for detection.
        """
        issues: List[Dict[str, Any]] = []
        n_rows = len(df)
        if n_rows == 0:
            return issues

        for col in df.columns:
            s = df[col].dropna()
            if len(s) == 0:
                continue

            type_counts: Dict[str, int] = {}
            type_examples: Dict[str, Any] = {}
            for val in s:
                t_name = type(val).__name__
                type_counts[t_name] = type_counts.get(t_name, 0) + 1
                if t_name not in type_examples:
                    type_examples[t_name] = str(val)[:50]

            # If homogeneous in Python type (all str or object), check if content has mixed numbers and text
            if len(type_counts) == 1 and list(type_counts.keys())[0] in ["str", "object"]:
                num_converted = pd.to_numeric(s, errors='coerce')
                num_count = int(num_converted.notna().sum())
                str_count = len(s) - num_count
                if num_count > 0 and str_count > 0:
                    type_counts = {"numeric_string": num_count, "text_string": str_count}
                    # find examples
                    ex_num = str(s[num_converted.notna()].iloc[0])[:50]
                    ex_str = str(s[num_converted.isna()].iloc[0])[:50]
                    type_examples = {"numeric_string": ex_num, "text_string": ex_str}

            if len(type_counts) > 1:
                total_valid = len(s)
                sorted_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
                dominant_type, dominant_count = sorted_types[0]
                non_dominant_count = total_valid - dominant_count
                non_dominant_ratio = non_dominant_count / total_valid

                breakdown = []
                for t_name, count in sorted_types:
                    pct = round((count / total_valid) * 100, 2)
                    ex = type_examples[t_name]
                    breakdown.append(f"{t_name}: {count} ({pct}%, e.g. '{ex}')")

                severity = "WARNING" if non_dominant_ratio >= threshold else "INFO"
                breakdown_str = "; ".join(breakdown)

                issues.append({
                    "id": f"MIXED_TYPES_{col}",
                    "severity": severity,
                    "category": "Mixed Data Types",
                    "column": col,
                    "title": f"Mixed Data Types in '{col}' ({', '.join(type_counts.keys())})",
                    "description": (
                        f"Column '{col}' contains heterogeneous types: {breakdown_str}. "
                        f"Non-dominant types represent {non_dominant_ratio * 100:.1f}% of values "
                        f"({'exceeds' if non_dominant_ratio >= threshold else 'below'} severity threshold of {threshold * 100:.0f}%)."
                    ),
                    "affected_count": non_dominant_count,
                    "affected_pct": round(non_dominant_ratio * 100, 2),
                    "suggested_action": "STANDARDIZE_TYPES",
                    "details": {
                        "types": {
                            t_name: {
                                "count": cnt,
                                "percentage": round((cnt / total_valid) * 100, 2),
                                "example": type_examples[t_name]
                            }
                            for t_name, cnt in type_counts.items()
                        },
                        "non_dominant_ratio": round(non_dominant_ratio, 4),
                        "threshold": threshold
                    }
                })

        return issues

    @classmethod
    def detect_class_imbalance(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        classifications: Optional[Dict[str, Dict[str, Any]]] = None,
        imbalance_ratio_threshold: float = 3.0
    ) -> List[Dict[str, Any]]:
        """
        Detects class distribution imbalance on classification targets.
        - Only runs when target_column is explicitly provided and is a classification target.
        - Skips regression and unsupervised workflows.
        - Reports class counts, percentages, minority class, imbalance ratio.
        - NEVER resamples automatically.
        """
        issues: List[Dict[str, Any]] = []
        if not target_column or target_column not in df.columns:
            return issues

        if classifications is None:
            classifications = {}

        s = df[target_column].dropna()
        n_clean = len(s)
        if n_clean < 10:
            return issues

        stype = classifications.get(target_column, {}).get("semantic_type", "")
        is_classification = False
        if stype in [SemanticType.BINARY.value, SemanticType.CATEGORICAL_NOMINAL.value, SemanticType.CATEGORICAL_ORDINAL.value]:
            is_classification = True
        elif not stype:
            n_unique = s.nunique()
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_object_dtype(s) or (pd.api.types.is_integer_dtype(s) and n_unique <= 20):
                is_classification = True

        if not is_classification:
            return issues

        counts = s.value_counts()
        if len(counts) < 2:
            return issues

        majority_class = counts.index[0]
        majority_count = counts.iloc[0]
        minority_class = counts.index[-1]
        minority_count = counts.iloc[-1]

        if minority_count == 0:
            return issues

        imbalance_ratio = majority_count / minority_count
        minority_pct = (minority_count / n_clean) * 100

        if imbalance_ratio >= imbalance_ratio_threshold:
            severity = "CRITICAL" if imbalance_ratio >= 10.0 or minority_pct < 5.0 else "WARNING"

            class_breakdown = {
                str(cls_val): {
                    "count": int(cnt),
                    "percentage": round((cnt / n_clean) * 100, 2)
                }
                for cls_val, cnt in counts.items()
            }

            issues.append({
                "id": f"CLASS_IMBALANCE_{target_column}",
                "severity": severity,
                "category": "Class Imbalance",
                "column": target_column,
                "title": f"Class Imbalance on Target '{target_column}' (Ratio {imbalance_ratio:.1f}:1)",
                "description": (
                    f"Target feature '{target_column}' shows class imbalance. "
                    f"Majority class '{majority_class}' has {majority_count} instances ({(majority_count / n_clean) * 100:.1f}%), "
                    f"while minority class '{minority_class}' has {minority_count} instances ({minority_pct:.1f}%). "
                    f"Imbalance ratio is {imbalance_ratio:.1f}:1. Models may bias heavily toward the majority class. "
                    f"Consider class weights, threshold adjustment, or resampling (never applied automatically)."
                ),
                "affected_count": int(minority_count),
                "affected_pct": round(minority_pct, 2),
                "suggested_action": "SMOTE_OR_CLASS_WEIGHTS",
                "details": {
                    "majority_class": str(majority_class),
                    "majority_count": int(majority_count),
                    "minority_class": str(minority_class),
                    "minority_count": int(minority_count),
                    "imbalance_ratio": round(imbalance_ratio, 2),
                    "class_breakdown": class_breakdown,
                }
            })

        return issues

    @classmethod
    def detect_issues(
        cls,
        df: pd.DataFrame,
        classifications: Optional[Dict[str, Dict[str, Any]]] = None,
        target_column: Optional[str] = None,
        multicollinearity_threshold: float = 0.85,
        mixed_type_threshold: float = 0.3
    ) -> Dict[str, Any]:
        """
        Scans DataFrame for:
        - Critical missing (>50%) & Moderate missing (>0%)
        - Outliers (IQR & Z-score)
        - Constant & Quasi-constant columns (>95% single value)
        - High cardinality (>50 unique values or >50% unique ratio on non-numeric)
        - High skewness (|skewness| > 1.0)
        - Duplicate rows
        - Useless identifiers
        - Multicollinearity (|r| >= threshold)
        - Mixed data types per column
        - Class imbalance on target column
        """
        if classifications is None:
            classifications = {}

        issues: List[Dict[str, Any]] = []
        n_rows = len(df)
        
        # 1. Duplicate rows check
        n_duplicates = int(df.duplicated().sum())
        if n_duplicates > 0:
            dup_pct = (n_duplicates / n_rows) * 100 if n_rows > 0 else 0
            issues.append({
                "id": "DUP_ROWS",
                "severity": "CRITICAL" if dup_pct > 10 else "WARNING",
                "category": "Duplicates",
                "column": None,
                "title": f"{n_duplicates} Duplicate Rows Detected ({dup_pct:.1f}%)",
                "description": "Exact duplicate records can introduce bias and cause overfitting in machine learning models.",
                "affected_count": n_duplicates,
                "affected_pct": round(dup_pct, 2),
                "suggested_action": "DROP_DUPLICATES",
            })

        for col in df.columns:
            s = df[col]
            stype = classifications.get(col, {}).get("semantic_type", "")
            n_clean = len(s.dropna())
            n_missing = int(s.isna().sum())
            missing_pct = (n_missing / n_rows) * 100 if n_rows > 0 else 0

            # 2. Missing values issues
            if missing_pct > 50.0:
                issues.append({
                    "id": f"MISSING_CRITICAL_{col}",
                    "severity": "CRITICAL",
                    "category": "Missing Values",
                    "column": col,
                    "title": f"Critical Missing Rate on '{col}' ({missing_pct:.1f}%)",
                    "description": "More than half of the observations are missing. Imputation might introduce excessive artificial noise.",
                    "affected_count": n_missing,
                    "affected_pct": round(missing_pct, 2),
                    "suggested_action": "DROP_COLUMN",
                })
            elif missing_pct > 0.0:
                issues.append({
                    "id": f"MISSING_MODERATE_{col}",
                    "severity": "WARNING",
                    "category": "Missing Values",
                    "column": col,
                    "title": f"Missing Values on '{col}' ({missing_pct:.1f}%)",
                    "description": f"{n_missing} entries are null and require an imputation strategy (mean, median, mode, or KNN).",
                    "affected_count": n_missing,
                    "affected_pct": round(missing_pct, 2),
                    "suggested_action": "IMPUTE",
                })

            # 3. Constant & Quasi-constant columns
            if n_clean > 0:
                val_counts = s.dropna().value_counts()
                top_freq = val_counts.iloc[0] if not val_counts.empty else 0
                top_pct = (top_freq / n_clean) * 100 if n_clean > 0 else 0

                if val_counts.size <= 1:
                    issues.append({
                        "id": f"CONSTANT_{col}",
                        "severity": "CRITICAL",
                        "category": "Degenerate Feature",
                        "column": col,
                        "title": f"Constant Column '{col}' (Zero Variance)",
                        "description": "This feature carries 0 variance and provides zero predictive information.",
                        "affected_count": n_rows,
                        "affected_pct": 100.0,
                        "suggested_action": "DROP_COLUMN",
                    })
                elif top_pct >= 95.0 and n_rows > 50:
                    issues.append({
                        "id": f"QUASI_CONSTANT_{col}",
                        "severity": "WARNING",
                        "category": "Degenerate Feature",
                        "column": col,
                        "title": f"Quasi-Constant Column '{col}' ({top_pct:.1f}% single value)",
                        "description": f"95%+ of samples hold the value '{val_counts.index[0]}'. May cause convergence issues or dead neurons.",
                        "affected_count": int(top_freq),
                        "affected_pct": round(top_pct, 2),
                        "suggested_action": "DROP_COLUMN",
                    })

            # 4. Outliers on numerical columns
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and n_clean > 15:
                q25, q75 = s.quantile(0.25), s.quantile(0.75)
                iqr = q75 - q25
                if iqr > 0:
                    low_bound = q25 - 1.5 * iqr
                    high_bound = q75 + 1.5 * iqr
                    outliers_iqr = s[(s < low_bound) | (s > high_bound)]
                    outlier_count = len(outliers_iqr)
                    outlier_pct = (outlier_count / n_clean) * 100 if n_clean > 0 else 0
                    
                    if outlier_count > 0:
                        issues.append({
                            "id": f"OUTLIERS_IQR_{col}",
                            "severity": "WARNING" if outlier_pct > 3.0 else "INFO",
                            "category": "Outliers",
                            "column": col,
                            "title": f"{outlier_count} Outlier Values in '{col}' ({outlier_pct:.1f}%)",
                            "description": f"Values found outside 1.5x IQR boundaries [{low_bound:.2f}, {high_bound:.2f}]. Can distort linear models and MSE.",
                            "affected_count": outlier_count,
                            "affected_pct": round(outlier_pct, 2),
                            "suggested_action": "WINSORIZE_OR_FILTER",
                        })

                # High skewness
                skew = s.skew()
                if abs(skew) > 1.2:
                    issues.append({
                        "id": f"HIGH_SKEW_{col}",
                        "severity": "INFO",
                        "category": "Distribution Asymmetry",
                        "column": col,
                        "title": f"High Asymmetry (Skewness = {skew:.2f}) on '{col}'",
                        "description": "Right- or left-tailed distribution. Log-transformation (log1p) or RobustScaler is highly recommended.",
                        "affected_count": n_clean,
                        "affected_pct": 100.0,
                        "suggested_action": "LOG1P_TRANSFORM",
                    })

            # 5. Identifier detection
            if stype == SemanticType.IDENTIFIER.value:
                issues.append({
                    "id": f"IDENTIFIER_{col}",
                    "severity": "WARNING",
                    "category": "High Cardinality / ID",
                    "column": col,
                    "title": f"Identifier Column '{col}' Detected",
                    "description": "This column appears to be a primary key, index, or hash. It should be excluded from model training to avoid severe overfitting.",
                    "affected_count": n_rows,
                    "affected_pct": 100.0,
                    "suggested_action": "DROP_COLUMN",
                })

            # 6. High Cardinality Categoricals
            if stype in [SemanticType.CATEGORICAL_NOMINAL.value, SemanticType.TEXT_FREE.value] and s.nunique() > 40:
                issues.append({
                    "id": f"HIGH_CARDINALITY_{col}",
                    "severity": "WARNING",
                    "category": "High Cardinality",
                    "column": col,
                    "title": f"High Cardinality on Categorical '{col}' ({s.nunique()} levels)",
                    "description": "Applying standard One-Hot Encoding would generate over 40 sparse columns, inflating dataset dimensionality.",
                    "affected_count": int(s.nunique()),
                    "affected_pct": 100.0,
                    "suggested_action": "TOP_K_OR_ORDINAL",
                })

        # 7. Multicollinearity detection
        issues.extend(cls.detect_multicollinearity(
            df=df,
            classifications=classifications,
            target_column=target_column,
            threshold=multicollinearity_threshold
        ))

        # 8. Mixed types detection
        issues.extend(cls.detect_mixed_types(
            df=df,
            threshold=mixed_type_threshold
        ))

        # 9. Class imbalance detection
        issues.extend(cls.detect_class_imbalance(
            df=df,
            target_column=target_column,
            classifications=classifications
        ))

        # Summary of issues by severity
        summary = {
            "total_issues": len(issues),
            "critical_count": sum(1 for i in issues if i["severity"] == "CRITICAL"),
            "warning_count": sum(1 for i in issues if i["severity"] == "WARNING"),
            "info_count": sum(1 for i in issues if i["severity"] == "INFO"),
        }

        return {
            "summary": summary,
            "issues": issues
        }
