"""Feature Transformation and Engineering Engine.

Provides mathematically rigorous transformations:
- Scalers: StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, Normalizer, QuantileTransformer
- Power Transformers: Yeo-Johnson, Box-Cox (with strict positive domain validation)
- Skewness correction: log1p, sqrt
- Categorical encodings: One-Hot, Ordinal, Frequency
- Feature Engineering: Ratios, Products, Sums, Differences, Binning (Equal width / Quantiles)
- Temporal extraction: Date & time parts
"""
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    Normalizer,
    QuantileTransformer,
    PowerTransformer,
    OrdinalEncoder,
)

class TransformationEngine:
    """Applies scaling, power corrections, encodings, and feature engineering."""

    @classmethod
    def scale_features(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        method: str = "STANDARD"  # 'STANDARD', 'MINMAX', 'ROBUST', 'MAXABS', 'NORMALIZER', 'QUANTILE_UNIFORM', 'QUANTILE_NORMAL'
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Scales numerical features using standard or advanced scalers."""
        target_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not target_cols:
            raise ValueError("La mise à l'échelle requiert au moins une colonne numérique.")

        df_transformed = df.copy()
        method_upper = method.upper()

        if method_upper == "STANDARD":
            scaler = StandardScaler()
        elif method_upper == "MINMAX":
            scaler = MinMaxScaler()
        elif method_upper == "ROBUST":
            scaler = RobustScaler()
        elif method_upper == "MAXABS":
            scaler = MaxAbsScaler()
        elif method_upper == "NORMALIZER":
            scaler = Normalizer()
        elif method_upper == "QUANTILE_UNIFORM":
            scaler = QuantileTransformer(output_distribution="uniform", random_state=42)
        elif method_upper == "QUANTILE_NORMAL":
            scaler = QuantileTransformer(output_distribution="normal", random_state=42)
        else:
            raise ValueError(f"Méthode de scaling inconnue : '{method}'.")

        scaled_vals = scaler.fit_transform(df_transformed[target_cols].fillna(0))
        for i, col in enumerate(target_cols):
            df_transformed[col] = scaled_vals[:, i]

        info = {
            "operation": f"SCALE_{method_upper}",
            "method": method_upper,
            "columns": target_cols,
        }
        return df_transformed, info

    @classmethod
    def power_transform(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        method: str = "YEO_JOHNSON"  # 'YEO_JOHNSON', 'BOX_COX', 'SQRT'
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Applies power transformations to stabilize variance and make data more Gaussian.
        - Yeo-Johnson: supports positive, zero, and negative values.
        - Box-Cox: requires strictly positive values (x > 0).
        - SQRT: requires non-negative values (x >= 0).
        """
        target_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not target_cols:
            raise ValueError("La transformation de puissance requiert des colonnes numériques.")

        df_transformed = df.copy()
        method_upper = method.upper()

        if method_upper == "SQRT":
            for col in target_cols:
                s = df_transformed[col]
                if (s.dropna() < 0).any():
                    min_val = s.min()
                    raise ValueError(f"La colonne '{col}' contient des valeurs négatives (min={min_val}). La racine carrée requiert des valeurs >= 0.")
                df_transformed[col] = np.sqrt(s)
            return df_transformed, {"operation": "SQRT_TRANSFORM", "columns": target_cols, "method": "SQRT"}

        elif method_upper == "BOX_COX":
            for col in target_cols:
                s = df_transformed[col].dropna()
                if (s <= 0).any():
                    min_val = s.min()
                    raise ValueError(
                        f"La colonne '{col}' contient des valeurs non-strictement positives (min={min_val}). "
                        f"Box-Cox requiert x > 0. Utilisez Yeo-Johnson pour gérer les valeurs nulles ou négatives."
                    )
            pt = PowerTransformer(method="box-cox", standardize=True)
            transformed_vals = pt.fit_transform(df_transformed[target_cols].fillna(df_transformed[target_cols].median()))
            for i, col in enumerate(target_cols):
                df_transformed[col] = transformed_vals[:, i]
            return df_transformed, {"operation": "BOX_COX_TRANSFORM", "columns": target_cols, "method": "BOX_COX"}

        elif method_upper in ["YEO_JOHNSON", "YEO-JOHNSON"]:
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            transformed_vals = pt.fit_transform(df_transformed[target_cols].fillna(df_transformed[target_cols].median()))
            for i, col in enumerate(target_cols):
                df_transformed[col] = transformed_vals[:, i]
            return df_transformed, {"operation": "YEO_JOHNSON_TRANSFORM", "columns": target_cols, "method": "YEO_JOHNSON"}

        else:
            raise ValueError(f"Méthode de transformation de puissance inconnue : '{method}'.")

    @classmethod
    def transform_log1p(
        cls,
        df: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Applies log(1 + x) transformation to right-skewed positive features."""
        target_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not target_cols:
            raise ValueError("log1p transformation requires numerical columns.")

        df_transformed = df.copy()
        for col in target_cols:
            s = df_transformed[col]
            if (s.dropna() < 0).any():
                raise ValueError(f"Column '{col}' contains negative values. log1p requires values >= 0.")
            df_transformed[col] = np.log1p(s)

        info = {
            "operation": "LOG1P_TRANSFORM",
            "columns": target_cols,
        }
        return df_transformed, info

    @classmethod
    def one_hot_encode(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        drop_first: bool = False,
        prefix_sep: str = "_"
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Performs One-Hot Encoding on categorical columns."""
        target_cols = [c for c in columns if c in df.columns]
        if not target_cols:
            raise ValueError("One-Hot Encoding requires valid categorical columns.")

        df_transformed = pd.get_dummies(
            df,
            columns=target_cols,
            drop_first=drop_first,
            prefix_sep=prefix_sep,
            dtype=int
        )

        new_columns = [c for c in df_transformed.columns if c not in df.columns]
        info = {
            "operation": "ONE_HOT_ENCODE",
            "encoded_columns": target_cols,
            "new_columns_generated": new_columns,
            "drop_first": drop_first,
            "cols_before": len(df.columns),
            "cols_after": len(df_transformed.columns),
        }
        return df_transformed, info

    @classmethod
    def ordinal_encode(
        cls,
        df: pd.DataFrame,
        column: str,
        categories_order: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Encodes an ordinal categorical feature based on user ranking or default frequency/alphabetical order."""
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        df_transformed = df.copy()
        s = df_transformed[column].astype(str)

        if categories_order:
            mapping = {val: idx for idx, val in enumerate(categories_order)}
            df_transformed[column] = s.map(lambda v: mapping.get(v, -1))
        else:
            encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            encoded = encoder.fit_transform(s.values.reshape(-1, 1))
            df_transformed[column] = encoded.flatten()

        info = {
            "operation": "ORDINAL_ENCODE",
            "column": column,
            "categories_order": categories_order or "AUTO",
        }
        return df_transformed, info

    @classmethod
    def frequency_encode(
        cls,
        df: pd.DataFrame,
        columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Encodes high-cardinality categorical features by their relative frequency in the dataset."""
        target_cols = [c for c in columns if c in df.columns]
        if not target_cols:
            raise ValueError("Frequency encoding requires valid columns.")

        df_transformed = df.copy()
        new_cols = []
        for col in target_cols:
            freq = df_transformed[col].value_counts(normalize=True).to_dict()
            new_col_name = f"{col}_freq"
            df_transformed[new_col_name] = df_transformed[col].map(freq).fillna(0.0)
            new_cols.append(new_col_name)

        info = {
            "operation": "FREQUENCY_ENCODE",
            "source_columns": target_cols,
            "generated_columns": new_cols,
        }
        return df_transformed, info

    @classmethod
    def create_math_feature(
        cls,
        df: pd.DataFrame,
        col_a: str,
        col_b: str,
        operation: str = "RATIO",  # 'RATIO', 'PRODUCT', 'SUM', 'DIFFERENCE', 'LOG_RATIO'
        custom_name: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Creates a new mathematical interaction or ratio feature between two numerical columns.
        Prevents division by zero by adding safe epsilon (1e-6).
        """
        if col_a not in df.columns or col_b not in df.columns:
            raise ValueError(f"Les colonnes '{col_a}' et '{col_b}' doivent exister dans le dataset.")

        if not pd.api.types.is_numeric_dtype(df[col_a]) or not pd.api.types.is_numeric_dtype(df[col_b]):
            raise ValueError("Les deux colonnes doivent être numériques pour créer une feature mathématique.")

        df_transformed = df.copy()
        op_upper = operation.upper()
        s_a = df_transformed[col_a].astype(float)
        s_b = df_transformed[col_b].astype(float)

        if op_upper == "RATIO":
            name = custom_name or f"{col_a}_ratio_{col_b}"
            df_transformed[name] = s_a / (s_b.replace(0, np.nan).fillna(1e-6))
        elif op_upper == "PRODUCT":
            name = custom_name or f"{col_a}_x_{col_b}"
            df_transformed[name] = s_a * s_b
        elif op_upper == "SUM":
            name = custom_name or f"{col_a}_plus_{col_b}"
            df_transformed[name] = s_a + s_b
        elif op_upper == "DIFFERENCE":
            name = custom_name or f"{col_a}_minus_{col_b}"
            df_transformed[name] = s_a - s_b
        elif op_upper == "LOG_RATIO":
            name = custom_name or f"log_{col_a}_over_{col_b}"
            ratio = (np.abs(s_a) + 1e-5) / (np.abs(s_b) + 1e-5)
            df_transformed[name] = np.log(ratio)
        else:
            raise ValueError(f"Opération mathématique inconnue : '{operation}'.")

        info = {
            "operation": f"MATH_FEATURE_{op_upper}",
            "col_a": col_a,
            "col_b": col_b,
            "created_column": name,
            "math_op": op_upper,
        }
        return df_transformed, info

    @classmethod
    def bin_feature(
        cls,
        df: pd.DataFrame,
        column: str,
        n_bins: int = 5,
        strategy: str = "QUANTILE",  # 'QUANTILE', 'EQUAL_WIDTH'
        custom_name: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Discretizes a continuous numeric feature into bins (quantiles or equal width)."""
        if column not in df.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas.")

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Le binning requiert une colonne numérique.")

        df_transformed = df.copy()
        s = df_transformed[column].dropna()
        new_col = custom_name or f"{column}_bin_{n_bins}"

        if strategy.upper() == "QUANTILE":
            binned = pd.qcut(s, q=n_bins, labels=False, duplicates="drop")
        else:
            binned = pd.cut(s, bins=n_bins, labels=False)

        df_transformed[new_col] = binned.astype("Int64")

        info = {
            "operation": "BIN_FEATURE",
            "source_column": column,
            "created_column": new_col,
            "n_bins": n_bins,
            "strategy": strategy.upper(),
        }
        return df_transformed, info

    @classmethod
    def extract_datetime_features(
        cls,
        df: pd.DataFrame,
        column: str,
        features: Optional[List[str]] = None,
        drop_original: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Extracts sub-features from a date/datetime column."""
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        features = features or ['year', 'month', 'day', 'dayofweek', 'is_weekend']
        df_transformed = df.copy()

        dt_series = pd.to_datetime(df_transformed[column], errors='coerce')
        created_cols = []

        if 'year' in features:
            col_name = f"{column}_year"
            df_transformed[col_name] = dt_series.dt.year
            created_cols.append(col_name)

        if 'month' in features:
            col_name = f"{column}_month"
            df_transformed[col_name] = dt_series.dt.month
            created_cols.append(col_name)

        if 'day' in features:
            col_name = f"{column}_day"
            df_transformed[col_name] = dt_series.dt.day
            created_cols.append(col_name)

        if 'dayofweek' in features:
            col_name = f"{column}_dayofweek"
            df_transformed[col_name] = dt_series.dt.dayofweek
            created_cols.append(col_name)

        if 'is_weekend' in features:
            col_name = f"{column}_is_weekend"
            df_transformed[col_name] = (dt_series.dt.dayofweek >= 5).astype(int)
            created_cols.append(col_name)

        if 'hour' in features:
            col_name = f"{column}_hour"
            df_transformed[col_name] = dt_series.dt.hour
            created_cols.append(col_name)

        if drop_original:
            df_transformed.drop(columns=[column], inplace=True)

        info = {
            "operation": "EXTRACT_DATETIME",
            "source_column": column,
            "created_columns": created_cols,
            "drop_original": drop_original,
        }
        return df_transformed, info

    @classmethod
    def cyclical_encode(
        cls,
        df: pd.DataFrame,
        column: str,
        period: float,
        drop_original: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Encodes periodic/cyclical variables into sine and cosine coordinates."""
        if column not in df.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas.")

        if period <= 0:
            raise ValueError("La période doit être strictement positive.")

        df_transformed = df.copy()
        s = pd.to_numeric(df_transformed[column], errors='coerce').fillna(0.0)

        sin_col = f"{column}_sin"
        cos_col = f"{column}_cos"

        df_transformed[sin_col] = np.sin(2 * np.pi * s / period)
        df_transformed[cos_col] = np.cos(2 * np.pi * s / period)

        if drop_original:
            df_transformed.drop(columns=[column], inplace=True)

        info = {
            "operation": "CYCLICAL_ENCODE",
            "source_column": column,
            "period": period,
            "created_columns": [sin_col, cos_col],
            "drop_original": drop_original,
        }
        return df_transformed, info

    @classmethod
    def target_encode_kfold(
        cls,
        df: pd.DataFrame,
        column: str,
        target_column: str,
        n_splits: int = 5,
        smoothing: float = 10.0
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Applies out-of-fold target encoding with m-estimate smoothing.
        Prevents direct target leakage by calculating out-of-fold conditional target expectations.
        Formula: S_c = (n_c * mean_c + m * global_mean) / (n_c + m)
        """
        if column not in df.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas.")

        if target_column not in df.columns:
            raise ValueError(f"La colonne cible '{target_column}' n'existe pas.")

        df_transformed = df.copy()
        y = pd.to_numeric(df_transformed[target_column], errors='coerce')
        if y.isna().all():
            raise ValueError("La variable cible doit contenir des valeurs numériques exploitables.")

        global_mean = float(y.mean())
        new_col = f"{column}_target_encoded"
        df_transformed[new_col] = global_mean

        # K-Fold Out-of-Fold computation
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for train_idx, val_idx in kf.split(df_transformed):
            train_sub = df_transformed.iloc[train_idx]
            val_sub = df_transformed.iloc[val_idx]

            # Compute category stats on train partition of fold
            stats = train_sub.groupby(column)[target_column].agg(['count', 'mean'])
            smoothed = (stats['count'] * stats['mean'] + smoothing * global_mean) / (stats['count'] + smoothing)
            mapping = smoothed.to_dict()

            df_transformed.iloc[val_idx, df_transformed.columns.get_loc(new_col)] = (
                val_sub[column].map(mapping).fillna(global_mean)
            )

        info = {
            "operation": "TARGET_ENCODE_KFOLD",
            "source_column": column,
            "target_column": target_column,
            "created_column": new_col,
            "n_splits": n_splits,
            "smoothing": smoothing,
            "leakage_protection": "Out-of-fold K-Fold CV",
        }
        return df_transformed, info

    @classmethod
    def create_polynomial_features(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        degree: int = 2,
        interaction_only: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generates degree-2 polynomial and interaction features with safeguard against feature explosion.
        Maximum 5 columns permitted simultaneously.
        """
        valid_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if len(valid_cols) < 1:
            raise ValueError("Au moins une variable numérique est requise pour les features polynomiales.")

        if len(valid_cols) > 5:
            raise ValueError("Pour prévenir l'explosion combinatoire, sélectionnez au maximum 5 variables pour les features polynomiales.")

        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)

        sub_df = df[valid_cols].fillna(df[valid_cols].median())
        poly_vals = poly.fit_transform(sub_df)
        feature_names = poly.get_feature_names_out(valid_cols)

        df_transformed = df.copy()
        new_cols = []
        for i, name in enumerate(feature_names):
            clean_name = name.replace(" ", "_x_").replace("^2", "_sq")
            if clean_name not in df_transformed.columns:
                df_transformed[clean_name] = poly_vals[:, i]
                new_cols.append(clean_name)

        info = {
            "operation": "POLYNOMIAL_FEATURES",
            "source_columns": valid_cols,
            "degree": degree,
            "interaction_only": interaction_only,
            "created_columns": new_cols,
            "n_new_features": len(new_cols),
        }
        return df_transformed, info
