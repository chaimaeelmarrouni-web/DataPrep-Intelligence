"""Pydantic schemas for API requests."""
from typing import List, Optional, Any, Dict, Literal
from pydantic import BaseModel, Field

class OverrideSemanticTypeRequest(BaseModel):
    column: str
    semantic_type: str

class DropDuplicatesRequest(BaseModel):
    subset: Optional[List[str]] = None
    keep: str = "first"

class DropColumnsRequest(BaseModel):
    columns: List[str]

class DropRowsNaRequest(BaseModel):
    columns: Optional[List[str]] = None
    threshold_na_count: Optional[int] = None

class ImputeColumnRequest(BaseModel):
    column: str
    strategy: str  # 'MEAN', 'MEDIAN', 'MODE', 'CONSTANT', 'EXPLICIT_CATEGORY'
    fill_value: Optional[Any] = None

class KNNImputeRequest(BaseModel):
    columns: List[str]
    n_neighbors: int = 5
    weights: str = "uniform"

class IterativeImputeRequest(BaseModel):
    columns: List[str]
    max_iter: int = 10
    random_state: int = 42

class HandleOutliersRequest(BaseModel):
    column: str
    method: str = "IQR"  # 'IQR', 'Z_SCORE', 'CUSTOM'
    action: str = "WINSORIZE"  # 'WINSORIZE', 'FILTER', 'FLAG', 'KEEP'
    multiplier: float = 1.5
    z_threshold: float = 3.0
    custom_lower: Optional[float] = None
    custom_upper: Optional[float] = None

class TextCleanRequest(BaseModel):
    columns: List[str]
    strip_whitespace: bool = True
    lowercase: bool = False
    remove_accents: bool = False
    replace_empty_with_na: bool = True

class ScaleFeaturesRequest(BaseModel):
    columns: List[str]
    method: str = "STANDARD"  # 'STANDARD', 'MINMAX', 'ROBUST', 'MAXABS', 'NORMALIZER', 'QUANTILE_UNIFORM', 'QUANTILE_NORMAL'

class PowerTransformRequest(BaseModel):
    columns: List[str]
    method: str = "YEO_JOHNSON"  # 'YEO_JOHNSON', 'BOX_COX', 'SQRT'

class Log1pTransformRequest(BaseModel):
    columns: List[str]

class OneHotEncodeRequest(BaseModel):
    columns: List[str]
    drop_first: bool = False
    prefix_sep: str = "_"

class OrdinalEncodeRequest(BaseModel):
    column: str
    categories_order: Optional[List[str]] = None

class FrequencyEncodeRequest(BaseModel):
    columns: List[str]

class MathFeatureRequest(BaseModel):
    col_a: str
    col_b: str
    operation: str = "RATIO"  # 'RATIO', 'PRODUCT', 'SUM', 'DIFFERENCE', 'LOG_RATIO'
    custom_name: Optional[str] = None

class BinFeatureRequest(BaseModel):
    column: str
    n_bins: int = Field(default=5, ge=2, le=50)
    strategy: str = "QUANTILE"  # 'QUANTILE', 'EQUAL_WIDTH'
    custom_name: Optional[str] = None

class CyclicalEncodeRequest(BaseModel):
    column: str
    period: float = Field(..., gt=0, description="Période du cycle (ex: 12 pour mois, 24 pour heures, 7 pour jours)")
    drop_original: bool = False

class TargetEncodeRequest(BaseModel):
    column: str
    target_column: Optional[str] = None
    n_splits: int = Field(default=5, ge=2, le=10)
    smoothing: float = Field(default=10.0, ge=0.0)

class PolynomialFeaturesRequest(BaseModel):
    columns: List[str]
    degree: int = Field(default=2, ge=2, le=3)
    interaction_only: bool = False

class ExtractDatetimeRequest(BaseModel):
    column: str
    features: Optional[List[str]] = Field(default=["year", "month", "day", "dayofweek", "is_weekend"])
    drop_original: bool = False

class MLSplitRequest(BaseModel):
    target_column: str
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True

class DataBalancingRequest(BaseModel):
    method: Literal["ROS", "RUS", "SMOTE", "SMOTENC"]
    sampling_strategy: float = Field(default=1.0, ge=0.1, le=1.0)
    k_neighbors: int = Field(default=5, ge=1, le=50)
    random_state: int = 42
    categorical_features: Optional[List[str]] = None

class BalancingPreviewRequest(BaseModel):
    method: Literal["ROS", "RUS", "SMOTE", "SMOTENC"]
    sampling_strategy: float = Field(default=1.0, ge=0.1, le=1.0)
    k_neighbors: int = Field(default=5, ge=1, le=50)
    categorical_features: Optional[List[str]] = None

class EncodingPreviewRequest(BaseModel):
    column: str
    method: str
    params: Dict[str, Any] = Field(default_factory=dict)

class EncodingApplyRequest(BaseModel):
    column: str
    method: str
    params: Dict[str, Any] = Field(default_factory=dict)
    columns: Optional[List[str]] = None

