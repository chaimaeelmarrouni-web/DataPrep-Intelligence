"""API routes for Feature Selection and Importance Analysis."""
from typing import List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.session_manager import session_manager
from app.core.feature_selection_engine import FeatureSelectionEngine

router = APIRouter(prefix="/features", tags=["Feature Selection & Importance"])

class VarianceThresholdRequest(BaseModel):
    threshold: float = Field(default=0.01, ge=0.0)

class CorrelationFilterRequest(BaseModel):
    threshold: float = Field(default=0.90, ge=0.5, le=1.0)

class TopKSelectionRequest(BaseModel):
    k_top: int = Field(default=10, ge=1)

@router.get("/{session_id}/importance")
async def get_feature_importance(session_id: str):
    """Computes comprehensive feature metrics: variance, uniqueness, and mutual information with target."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    problem_type = session.ml_meta.get("problem_type")
    importances = FeatureSelectionEngine.evaluate_feature_importance(
        df=session.df_current,
        target_column=session.target_column,
        problem_type=problem_type
    )
    return {
        "features": importances,
        "target_column": session.target_column,
        "total_evaluated": len(importances),
    }

@router.post("/{session_id}/variance-threshold")
async def apply_variance_threshold(session_id: str, payload: VarianceThresholdRequest):
    """Applies variance threshold filter, removing low-variance features."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    new_df, info = FeatureSelectionEngine.apply_variance_threshold(
        df=session.df_current,
        threshold=payload.threshold,
        exclude_columns=[session.target_column] if session.target_column else []
    )

    if info["n_dropped"] > 0:
        session.commit_transformation(
            new_df=new_df,
            operation="VARIANCE_THRESHOLD_SELECTION",
            columns=info["dropped_columns"],
            parameters={"threshold": payload.threshold},
            description=f"Suppression de {info['n_dropped']} variable(s) à variance <= {payload.threshold} : {', '.join(info['dropped_columns'])}."
        )

    return {
        "message": f"{info['n_dropped']} colonne(s) à faible variance supprimée(s).",
        "dropped_columns": info["dropped_columns"],
        "kept_columns": info["kept_columns"],
        "shape": list(new_df.shape),
    }

@router.post("/{session_id}/correlation-filter")
async def apply_correlation_filter(session_id: str, payload: CorrelationFilterRequest):
    """Filters out highly collinear feature pairs exceeding the threshold."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    new_df, info = FeatureSelectionEngine.apply_correlation_filter(
        df=session.df_current,
        threshold=payload.threshold,
        target_column=session.target_column
    )

    if info["n_dropped"] > 0:
        session.commit_transformation(
            new_df=new_df,
            operation="CORRELATION_FILTER_SELECTION",
            columns=info["dropped_columns"],
            parameters={"threshold": payload.threshold},
            description=f"Suppression de {info['n_dropped']} variable(s) colinéaires (|r| >= {payload.threshold}) : {', '.join(info['dropped_columns'])}."
        )

    return {
        "message": f"{info['n_dropped']} colonne(s) colinéaire(s) supprimée(s).",
        "dropped_columns": info["dropped_columns"],
        "retained_columns": info["retained_columns"],
        "shape": list(new_df.shape),
    }

@router.post("/{session_id}/top-k-selection")
async def apply_top_k_selection(session_id: str, payload: TopKSelectionRequest):
    """Selects top K features based on Mutual Information."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    if not session.target_column:
        raise HTTPException(status_code=400, detail="Une variable cible (target) est requise pour la sélection Top-K supervisée.")

    problem_type = session.ml_meta.get("problem_type")
    new_df, info = FeatureSelectionEngine.apply_top_k_selection(
        df=session.df_current,
        target_column=session.target_column,
        k_top=payload.k_top,
        problem_type=problem_type
    )

    session.commit_transformation(
        new_df=new_df,
        operation="TOP_K_MUTUAL_INFO_SELECTION",
        columns=info["dropped_features"],
        parameters={"k_top": payload.k_top},
        description=f"Sélection des Top-{payload.k_top} features informatives (suppression de {len(info['dropped_features'])} features)."
    )

    return {
        "message": f"Top-{payload.k_top} features conservées.",
        "selected_features": info["selected_features"],
        "dropped_features": info["dropped_features"],
        "shape": list(new_df.shape),
    }

