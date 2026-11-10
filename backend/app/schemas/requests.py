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

class HandleOutliersRequest(BaseModel):
    column: str
    method: str = "IQR"  # 'IQR', 'Z_SCORE', 'CUSTOM'
    action: str = "WINSORIZE"  # 'WINSORIZE', 'FILTER', 'FLAG', 'KEEP'
    multiplier: float = 1.5
    z_threshold: float = 3.0
    custom_lower: Optional[float] = None
    custom_upper: Optional[float] = None

class ScaleFeaturesRequest(BaseModel):
    columns: List[str]
    method: str = "STANDARD"  # 'STANDARD', 'MINMAX', 'ROBUST'

class Log1pTransformRequest(BaseModel):
    columns: List[str]

class OneHotEncodeRequest(BaseModel):
    columns: List[str]
    drop_first: bool = False
    prefix_sep: str = "_"

class OrdinalEncodeRequest(BaseModel):
    column: str
    categories_order: Optional[List[str]] = None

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
    method: Literal["ROS", "RUS", "SMOTE"]
    sampling_strategy: float = Field(default=1.0, ge=0.1, le=1.0)
    k_neighbors: int = Field(default=5, ge=1, le=50)
    random_state: int = 42

class BalancingPreviewRequest(BaseModel):
    method: Literal["ROS", "RUS", "SMOTE"]
    sampling_strategy: float = Field(default=1.0, ge=0.1, le=1.0)
    k_neighbors: int = Field(default=5, ge=1, le=50)
