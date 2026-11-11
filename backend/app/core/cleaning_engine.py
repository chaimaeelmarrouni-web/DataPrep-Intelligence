"""Interactive Data Cleaning Engine."""
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
try:
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
except ImportError:
    IterativeImputer = None

class CleaningEngine:
    """Executes atomic data cleaning transformations."""

    @classmethod
    def drop_duplicates(
        cls,
        df: pd.DataFrame,
        subset: Optional[List[str]] = None,
        keep: str = "first"
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Removes duplicate rows based on all or a subset of columns."""
        n_before = len(df)
        df_cleaned = df.drop_duplicates(subset=subset, keep=keep).copy()
        n_dropped = n_before - len(df_cleaned)
        
        info = {
            "operation": "DROP_DUPLICATES",
            "dropped_count": n_dropped,
            "rows_before": n_before,
            "rows_after": len(df_cleaned),
            "subset": subset or "ALL"
        }
        return df_cleaned, info

    @classmethod
    def drop_columns(
        cls,
        df: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Drops specified columns from the dataset."""
        existing = [c for c in columns if c in df.columns]
        df_cleaned = df.drop(columns=existing).copy()
        info = {
            "operation": "DROP_COLUMNS",
            "dropped_columns": existing,
            "cols_before": len(df.columns),
            "cols_after": len(df_cleaned.columns),
        }
        return df_cleaned, info

    @classmethod
    def drop_rows_with_na(
        cls,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        threshold_na_count: Optional[int] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Drops rows with missing values either across columns or beyond a count threshold."""
        n_before = len(df)
        if threshold_na_count is not None:
            # Drop rows with more than threshold NaNs
            thresh = df.shape[1] - threshold_na_count
            df_cleaned = df.dropna(thresh=max(1, thresh)).copy()
        elif columns:
            df_cleaned = df.dropna(subset=columns).copy()
        else:
            df_cleaned = df.dropna().copy()

        n_dropped = n_before - len(df_cleaned)
        info = {
            "operation": "DROP_ROWS_NA",
            "dropped_count": n_dropped,
            "rows_before": n_before,
            "rows_after": len(df_cleaned),
        }
        return df_cleaned, info

    @classmethod
    def impute_column(
        cls,
        df: pd.DataFrame,
        column: str,
        strategy: str,
        fill_value: Optional[Any] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Univariate missing value imputation.
        Strategies: 'MEAN', 'MEDIAN', 'MODE', 'CONSTANT', 'EXPLICIT_CATEGORY'
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        df_cleaned = df.copy()
        s = df_cleaned[column]
        n_missing = int(s.isna().sum())

        if n_missing == 0:
            return df_cleaned, {"operation": "IMPUTE", "column": column, "imputed_count": 0, "strategy": strategy, "fill_value": "N/A"}

        computed_fill = None

        if strategy == "MEAN":
            if not pd.api.types.is_numeric_dtype(s):
                raise ValueError(f"Cannot compute mean on non-numeric column '{column}'.")
            computed_fill = float(s.mean())
            df_cleaned[column] = s.fillna(computed_fill)

        elif strategy == "MEDIAN":
            if not pd.api.types.is_numeric_dtype(s):
                raise ValueError(f"Cannot compute median on non-numeric column '{column}'.")
            computed_fill = float(s.median())
            df_cleaned[column] = s.fillna(computed_fill)

        elif strategy == "MODE":
            mode_s = s.mode()
            if mode_s.empty:
                computed_fill = fill_value or 0
            else:
                computed_fill = mode_s.iloc[0]
            df_cleaned[column] = s.fillna(computed_fill)

        elif strategy in ["CONSTANT", "EXPLICIT_CATEGORY"]:
            computed_fill = fill_value if fill_value is not None else ("Inconnu" if strategy == "EXPLICIT_CATEGORY" else 0)
            df_cleaned[column] = s.fillna(computed_fill)

        elif strategy in ["FORWARD_FILL", "FFILL"]:
            df_cleaned[column] = s.ffill().bfill()
            computed_fill = "Propagation avant (ffill)"

        elif strategy in ["BACKWARD_FILL", "BFILL"]:
            df_cleaned[column] = s.bfill().ffill()
            computed_fill = "Propagation arrière (bfill)"

        else:
            raise ValueError(f"Unknown univariate imputation strategy '{strategy}'.")

        info = {
            "operation": "IMPUTE",
            "column": column,
            "strategy": strategy,
            "imputed_count": n_missing,
            "fill_value": str(computed_fill),
        }
        return df_cleaned, info

    @classmethod
    def impute_knn(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        n_neighbors: int = 5,
        weights: str = "uniform"
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Multivariate KNN Imputation on numerical columns using scikit-learn."""
        target_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not target_cols:
            raise ValueError("KNN imputation requires at least one numerical column.")

        df_cleaned = df.copy()
        sub_data = df_cleaned[target_cols].values

        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)
        imputed_array = imputer.fit_transform(sub_data)

        for i, col in enumerate(target_cols):
            df_cleaned[col] = imputed_array[:, i]

        info = {
            "operation": "KNN_IMPUTE",
            "columns": target_cols,
            "n_neighbors": n_neighbors,
            "weights": weights,
        }
        return df_cleaned, info

    @classmethod
    def impute_iterative(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        max_iter: int = 10,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Multivariate Iterative Imputation (MICE / chained equations) on numerical features."""
        target_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not target_cols:
            raise ValueError("L'imputation itérative (MICE) requiert au moins une colonne numérique.")

        if IterativeImputer is None:
            raise RuntimeError("IterativeImputer n'est pas disponible dans votre environnement scikit-learn.")

        df_cleaned = df.copy()
        sub_data = df_cleaned[target_cols].values

        imputer = IterativeImputer(max_iter=max_iter, random_state=random_state)
        imputed_array = imputer.fit_transform(sub_data)

        for i, col in enumerate(target_cols):
            df_cleaned[col] = imputed_array[:, i]

        info = {
            "operation": "ITERATIVE_IMPUTE",
            "columns": target_cols,
            "max_iter": max_iter,
            "method": "MICE_BAYESIAN_RIDGE",
        }
        return df_cleaned, info

    @classmethod
    def handle_outliers(
        cls,
        df: pd.DataFrame,
        column: str,
        method: str = "IQR",  # 'IQR' or 'Z_SCORE' or 'CUSTOM'
        action: str = "WINSORIZE",  # 'WINSORIZE', 'FILTER', 'FLAG', 'KEEP'
        multiplier: float = 1.5,
        z_threshold: float = 3.0,
        custom_lower: Optional[float] = None,
        custom_upper: Optional[float] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Handles outliers on numerical feature with IQR, Z-Score, or custom boundaries."""
        if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Outlier handling requires a numerical column, got '{column}'.")

        df_cleaned = df.copy()
        s = df_cleaned[column]
        clean_s = s.dropna()

        # Determine bounds
        if method == "IQR":
            q25 = clean_s.quantile(0.25)
            q75 = clean_s.quantile(0.75)
            iqr = q75 - q25
            lower_bound = float(q25 - multiplier * iqr)
            upper_bound = float(q75 + multiplier * iqr)
        elif method == "Z_SCORE":
            mean = float(clean_s.mean())
            std = float(clean_s.std(ddof=1)) if len(clean_s) > 1 else 1.0
            lower_bound = mean - z_threshold * std
            upper_bound = mean + z_threshold * std
        elif method == "CUSTOM":
            lower_bound = custom_lower if custom_lower is not None else float(clean_s.min())
            upper_bound = custom_upper if custom_upper is not None else float(clean_s.max())
        else:
            raise ValueError(f"Unknown outlier detection method '{method}'.")

        outlier_mask = (s < lower_bound) | (s > upper_bound)
        outlier_count = int(outlier_mask.sum())

        rows_before = len(df_cleaned)

        if action == "KEEP":
            pass
        elif action == "FLAG":
            flag_col = f"is_outlier_{column}"
            df_cleaned[flag_col] = outlier_mask.astype(int)
        elif action == "FILTER":
            df_cleaned = df_cleaned[~outlier_mask].copy()
        elif action == "WINSORIZE":
            df_cleaned[column] = s.clip(lower=lower_bound, upper=upper_bound)
        else:
            raise ValueError(f"Unknown outlier action '{action}'.")

        info = {
            "operation": "HANDLE_OUTLIERS",
            "column": column,
            "method": method,
            "action": action,
            "lower_bound": round(lower_bound, 4),
            "upper_bound": round(upper_bound, 4),
            "outliers_count": outlier_count,
            "rows_before": rows_before,
            "rows_after": len(df_cleaned),
        }
        return df_cleaned, info

    @classmethod
    def clean_text_columns(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        strip_whitespace: bool = True,
        lowercase: bool = False,
        replace_empty_with_na: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Standardizes text/categorical columns by stripping whitespace and normalizing case."""
        df_cleaned = df.copy()
        target_cols = [c for c in columns if c in df.columns]

        modified_cells = 0
        for col in target_cols:
            if df_cleaned[col].dtype == object or pd.api.types.is_string_dtype(df_cleaned[col]):
                s = df_cleaned[col].astype(str)
                orig_s = s.copy()
                if strip_whitespace:
                    s = s.str.strip()
                if lowercase:
                    s = s.str.lower()
                if replace_empty_with_na:
                    s = s.replace({"": np.nan, "nan": np.nan, "none": np.nan, "null": np.nan})
                df_cleaned[col] = s
                modified_cells += int((orig_s != s).sum())

        info = {
            "operation": "TEXT_CLEANING",
            "columns": target_cols,
            "strip_whitespace": strip_whitespace,
            "lowercase": lowercase,
            "replace_empty_with_na": replace_empty_with_na,
            "modified_cells": modified_cells,
        }
        return df_cleaned, info
