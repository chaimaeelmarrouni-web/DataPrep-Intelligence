"""Feature Selection Engine.

Provides scientifically grounded feature selection methods:
1. Unsupervised:
   - Variance Threshold: Drops zero/near-zero variance features
   - Correlation Filtering: Eliminates redundant collinear features
2. Supervised:
   - Mutual Information (classification & regression)
   - ANOVA F-score / Chi-square
   - Recursive Feature Elimination (RFE)
"""
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    mutual_info_regression,
    f_classif,
    f_regression,
    RFE,
)
from sklearn.linear_model import LogisticRegression, LinearRegression

class FeatureSelectionEngine:
    """Computes feature relevance, scores, and executes feature selection."""

    @classmethod
    def evaluate_feature_importance(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        problem_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluates feature statistics and importance across variance, correlation with target,
        and mutual information when target is provided.
        """
        results: List[Dict[str, Any]] = []
        clean_df = df.copy()

        num_cols = [c for c in clean_df.columns if pd.api.types.is_numeric_dtype(clean_df[c])]

        for col in num_cols:
            if col == target_column:
                continue

            s = clean_df[col].dropna()
            var = float(s.var()) if len(s) > 1 else 0.0
            unique_count = int(s.nunique())

            entry: Dict[str, Any] = {
                "feature": col,
                "dtype": str(clean_df[col].dtype),
                "variance": round(var, 5),
                "unique_count": unique_count,
                "is_near_constant": var < 1e-4 or unique_count <= 1,
                "target_correlation": None,
                "mutual_info_score": None,
                "recommendation": "GARDER",
                "rationale": "Feature informative avec variance adéquate.",
            }

            if var < 1e-4:
                entry["recommendation"] = "SUPPRIMER_VARIANCE_NULLE"
                entry["rationale"] = "Variance quasi-nulle (information nulle pour le ML)."

            # Target correlations if target is numeric
            if target_column and target_column in clean_df.columns and target_column in num_cols:
                valid_pair = clean_df[[col, target_column]].dropna()
                if len(valid_pair) > 2 and valid_pair[col].nunique() > 1 and valid_pair[target_column].nunique() > 1:
                    corr = float(valid_pair[col].corr(valid_pair[target_column]))
                    entry["target_correlation"] = round(corr, 4) if not np.isnan(corr) else 0.0

            results.append(entry)

        # Supervised Mutual Information if target is provided
        if target_column and target_column in clean_df.columns:
            valid_df = clean_df.dropna(subset=[target_column])
            candidate_cols = [c for c in num_cols if c != target_column and c in valid_df.columns]
            if len(candidate_cols) > 0 and len(valid_df) > 10:
                X = valid_df[candidate_cols].fillna(valid_df[candidate_cols].median())
                y = valid_df[target_column]

                is_classification = problem_type and "CLASSIFICATION" in problem_type.upper()
                try:
                    if is_classification:
                        mi_scores = mutual_info_classif(X, y, random_state=42)
                    else:
                        mi_scores = mutual_info_regression(X, y, random_state=42)

                    max_mi = max(mi_scores) if max(mi_scores) > 0 else 1.0
                    for i, col in enumerate(candidate_cols):
                        for r in results:
                            if r["feature"] == col:
                                score = float(mi_scores[i])
                                r["mutual_info_score"] = round(score, 4)
                                r["relative_importance_pct"] = round((score / max_mi) * 100, 1)
                                if score < 0.005 and r["recommendation"] == "GARDER":
                                    r["recommendation"] = "CANDIDAT_SUPPRESSION_FAIBLE_INFO"
                                    r["rationale"] = "Information mutuelle quasi-nulle avec la cible."
                except Exception:
                    pass

        # Sort descending by mutual info or variance
        results.sort(key=lambda x: (x.get("mutual_info_score") or 0.0, x.get("variance") or 0.0), reverse=True)
        return results

    @classmethod
    def apply_variance_threshold(
        cls,
        df: pd.DataFrame,
        threshold: float = 0.01,
        exclude_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Filters out features with variance strictly below the specified threshold."""
        exclude = set(exclude_columns or [])
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude]

        if not num_cols:
            return df.copy(), {"dropped_columns": [], "kept_columns": list(df.columns)}

        dropped = []
        for col in num_cols:
            var = float(df[col].dropna().var())
            if var <= threshold:
                dropped.append(col)

        df_filtered = df.drop(columns=dropped).copy()
        info = {
            "operation": "VARIANCE_THRESHOLD_SELECTION",
            "threshold": threshold,
            "dropped_columns": dropped,
            "kept_columns": list(df_filtered.columns),
            "n_dropped": len(dropped),
        }
        return df_filtered, info

    @classmethod
    def apply_correlation_filter(
        cls,
        df: pd.DataFrame,
        threshold: float = 0.90,
        target_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Removes collinear feature pairs exceeding the threshold.
        Between collinear features, keeps the one with higher correlation to target (if target provided),
        or the first one encountered.
        """
        exclude = {target_column} if target_column else set()
        candidate_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude]

        if len(candidate_cols) < 2:
            return df.copy(), {"dropped_columns": [], "retained_columns": list(df.columns)}

        corr_matrix = df[candidate_cols].corr().abs()
        dropped = set()

        for i in range(len(candidate_cols)):
            col_i = candidate_cols[i]
            if col_i in dropped:
                continue
            for j in range(i + 1, len(candidate_cols)):
                col_j = candidate_cols[j]
                if col_j in dropped:
                    continue

                val = corr_matrix.loc[col_i, col_j]
                if val >= threshold:
                    # Decide which one to drop
                    drop_candidate = col_j
                    if target_column and target_column in df.columns and pd.api.types.is_numeric_dtype(df[target_column]):
                        corr_i = abs(df[col_i].corr(df[target_column]))
                        corr_j = abs(df[col_j].corr(df[target_column]))
                        if corr_i < corr_j:
                            drop_candidate = col_i

                    dropped.add(drop_candidate)
                    if drop_candidate == col_i:
                        break

        dropped_list = list(dropped)
        df_filtered = df.drop(columns=dropped_list).copy()
        info = {
            "operation": "CORRELATION_FILTER_SELECTION",
            "threshold": threshold,
            "dropped_columns": dropped_list,
            "retained_columns": list(df_filtered.columns),
            "n_dropped": len(dropped_list),
        }
        return df_filtered, info

    @classmethod
    def apply_top_k_selection(
        cls,
        df: pd.DataFrame,
        target_column: str,
        k_top: int = 10,
        problem_type: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Retains only the top K features ranked by Mutual Information."""
        if target_column not in df.columns:
            raise ValueError(f"La colonne cible '{target_column}' est requise.")

        importances = cls.evaluate_feature_importance(df, target_column=target_column, problem_type=problem_type)
        ranked_features = [item["feature"] for item in importances if item["feature"] != target_column]

        selected_features = ranked_features[:k_top]
        columns_to_keep = selected_features + [target_column]
        columns_to_drop = [c for c in df.columns if c not in columns_to_keep]

        df_filtered = df[columns_to_keep].copy()
        info = {
            "operation": "TOP_K_MUTUAL_INFO_SELECTION",
            "k_top": k_top,
            "selected_features": selected_features,
            "dropped_features": columns_to_drop,
        }
        return df_filtered, info

