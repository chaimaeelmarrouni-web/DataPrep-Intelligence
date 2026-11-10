"""Feature Transformation and Engineering Engine."""
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OrdinalEncoder

class TransformationEngine:
    """Applies scaling, distribution corrections, categorical encoding, and datetime extraction."""

    @classmethod
    def scale_features(
        cls,
        df: pd.DataFrame,
        columns: List[str],
        method: str = "STANDARD"  # 'STANDARD', 'MINMAX', 'ROBUST'
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Scales numerical features using StandardScaler, MinMaxScaler, or RobustScaler."""
        target_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not target_cols:
            raise ValueError("Scaling requires at least one numerical column.")

        df_transformed = df.copy()

        if method == "STANDARD":
            scaler = StandardScaler()
        elif method == "MINMAX":
            scaler = MinMaxScaler()
        elif method == "ROBUST":
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method '{method}'.")

        scaled_vals = scaler.fit_transform(df_transformed[target_cols].fillna(0))
        for i, col in enumerate(target_cols):
            df_transformed[col] = scaled_vals[:, i]

        info = {
            "operation": "SCALE",
            "method": method,
            "columns": target_cols,
        }
        return df_transformed, info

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
            # Map unknown values to len(categories_order)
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
    def extract_datetime_features(
        cls,
        df: pd.DataFrame,
        column: str,
        features: Optional[List[str]] = None,
        drop_original: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Extracts sub-features from a date/datetime column:
        features: ['year', 'month', 'day', 'dayofweek', 'is_weekend', 'hour']
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        features = features or ['year', 'month', 'day', 'dayofweek', 'is_weekend']
        df_transformed = df.copy()

        # Parse datetime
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
