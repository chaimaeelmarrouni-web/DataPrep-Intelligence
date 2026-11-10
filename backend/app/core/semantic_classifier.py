"""Semantic variable classification engine."""
import re
from enum import Enum
from typing import Dict, List, Any
import pandas as pd
import numpy as np

class SemanticType(str, Enum):
    NUMERICAL_CONTINUOUS = "NUMERICAL_CONTINUOUS"
    NUMERICAL_DISCRETE = "NUMERICAL_DISCRETE"
    CATEGORICAL_NOMINAL = "CATEGORICAL_NOMINAL"
    CATEGORICAL_ORDINAL = "CATEGORICAL_ORDINAL"
    BINARY = "BINARY"
    BOOLEAN = "BOOLEAN"
    DATETIME = "DATETIME"
    IDENTIFIER = "IDENTIFIER"
    TEXT_FREE = "TEXT_FREE"
    CONSTANT = "CONSTANT"

class SemanticClassifier:
    """Classifies DataFrame columns into domain-aware semantic types."""

    ID_KEYWORDS = {'id', 'uuid', 'guid', 'key', 'index', 'code', 'matricule', 'num', 'identifier'}
    ORDINAL_KEYWORDS = {
        'grade', 'level', 'tier', 'rank', 'rating', 'stage',
        'low', 'medium', 'high', 'poor', 'fair', 'good', 'excellent',
        'classe', 'niveau', 'priorite', 'priority'
    }

    @classmethod
    def classify_column(cls, series: pd.Series, col_name: str) -> Dict[str, Any]:
        """Classifies a single Series and returns its type and rationale."""
        clean_s = series.dropna()
        n_total = len(series)
        n_clean = len(clean_s)

        # 1. Constant check
        if n_clean <= 1 or clean_s.nunique() <= 1:
            return {
                "semantic_type": SemanticType.CONSTANT.value,
                "confidence": 1.0,
                "rationale": "All values are identical or column is completely empty."
            }

        n_unique = clean_s.nunique()
        unique_ratio = n_unique / n_clean if n_clean > 0 else 0

        # 2. Boolean check
        if pd.api.types.is_bool_dtype(series):
            return {
                "semantic_type": SemanticType.BOOLEAN.value,
                "confidence": 1.0,
                "rationale": "Native boolean dtype with True/False values."
            }

        # 3. Binary check (2 unique values)
        if n_unique == 2:
            return {
                "semantic_type": SemanticType.BINARY.value,
                "confidence": 0.95,
                "rationale": f"Exactly 2 distinct values found: {list(clean_s.unique())}."
            }

        # 4. Datetime check
        if pd.api.types.is_datetime64_any_dtype(series):
            return {
                "semantic_type": SemanticType.DATETIME.value,
                "confidence": 1.0,
                "rationale": "Native pandas datetime dtype."
            }
        
        # Try parsing strings as date
        if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            sample = clean_s.astype(str).head(50)
            date_patterns = [
                r'^\d{4}-\d{2}-\d{2}',
                r'^\d{2}/\d{2}/\d{4}',
                r'^\d{4}/\d{2}/\d{2}',
                r'^\d{2}-\d{2}-\d{4}'
            ]
            matches = sum(any(re.match(p, val.strip()) for p in date_patterns) for val in sample)
            if matches / len(sample) > 0.8:
                return {
                    "semantic_type": SemanticType.DATETIME.value,
                    "confidence": 0.85,
                    "rationale": "Consistent date format detected in string values."
                }

        # 5. Identifier check
        name_lower = str(col_name).lower()
        has_id_keyword = any(kw in name_lower.split('_') or kw in name_lower.split() for kw in cls.ID_KEYWORDS)
        if not pd.api.types.is_float_dtype(series):
            if unique_ratio > 0.95 and n_clean > 20 and (has_id_keyword or not pd.api.types.is_numeric_dtype(series)):
                return {
                    "semantic_type": SemanticType.IDENTIFIER.value,
                    "confidence": 0.9,
                    "rationale": f"High uniqueness ({unique_ratio*100:.1f}%) and ID naming pattern."
                }

        # 6. Numerical classification
        if pd.api.types.is_numeric_dtype(series):
            # Check if discrete or continuous
            is_integer = pd.api.types.is_integer_dtype(series) or (
                pd.api.types.is_float_dtype(series) and (clean_s % 1 == 0).all()
            )
            if is_integer and n_unique <= 15:
                return {
                    "semantic_type": SemanticType.NUMERICAL_DISCRETE.value,
                    "confidence": 0.85,
                    "rationale": f"Integer values with low cardinality ({n_unique} unique values)."
                }
            return {
                "semantic_type": SemanticType.NUMERICAL_CONTINUOUS.value,
                "confidence": 0.9,
                "rationale": f"Quantitative numerical distribution with {n_unique} distinct values."
            }

        # 7. Text or Categorical
        # Free text vs categorical
        avg_len = clean_s.astype(str).str.len().mean() if n_clean > 0 else 0
        if avg_len > 60 and unique_ratio > 0.8:
            return {
                "semantic_type": SemanticType.TEXT_FREE.value,
                "confidence": 0.85,
                "rationale": f"Long text entries (average {avg_len:.1f} characters) with high variance."
            }

        # Check for potential ordinal keywords
        if any(kw in name_lower for kw in cls.ORDINAL_KEYWORDS):
            return {
                "semantic_type": SemanticType.CATEGORICAL_ORDINAL.value,
                "confidence": 0.75,
                "rationale": "Categorical feature with column name indicating an intrinsic ordering/ranking."
            }

        return {
            "semantic_type": SemanticType.CATEGORICAL_NOMINAL.value,
            "confidence": 0.85,
            "rationale": f"Categorical qualitative variable with {n_unique} distinct levels."
        }

    @classmethod
    def classify_dataset(cls, df: pd.DataFrame, overrides: Dict[str, str] = None) -> Dict[str, Dict[str, Any]]:
        """Classifies all columns in a dataset, respecting manual user overrides."""
        overrides = overrides or {}
        classifications = {}
        for col in df.columns:
            if col in overrides:
                classifications[col] = {
                    "semantic_type": overrides[col],
                    "confidence": 1.0,
                    "rationale": "Manually specified by the user."
                }
            else:
                classifications[col] = cls.classify_column(df[col], col)
        return classifications
