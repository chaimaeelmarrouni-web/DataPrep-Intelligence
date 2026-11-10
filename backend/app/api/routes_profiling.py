"""Profiling and statistical analysis routes."""
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager
from app.core.profiling_engine import ProfilingEngine
from app.core.quality_detectors import QualityDetectors
from app.schemas.requests import OverrideSemanticTypeRequest

router = APIRouter(prefix="/profiling", tags=["Profiling"])

@router.get("/{session_id}")
async def get_dataset_profile(session_id: str):
    """Retrieves full profiling data, column statistics, health score, and correlations."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    profile = ProfilingEngine.generate_full_profile(
        session.df_current,
        overrides=session.semantic_overrides
    )
    return profile

@router.get("/{session_id}/quality-issues")
async def get_quality_issues(session_id: str):
    """Detects quality issues across all features (missing values, outliers, constant cols, skewness)."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    classifications = session_manager.get_session(session_id).semantic_overrides
    full_profile = ProfilingEngine.generate_full_profile(session.df_current, overrides=classifications)
    
    issues = QualityDetectors.detect_issues(
        session.df_current,
        full_profile["classifications"],
        target_column=session.target_column
    )
    return issues

@router.get("/{session_id}/feature/{column_name}")
async def get_feature_profile(session_id: str, column_name: str):
    """Retrieves detailed statistical distribution and charts for a single feature."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if column_name not in session.df_current.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column_name}' not found.")

    stype = session.semantic_overrides.get(column_name)
    if not stype:
        classif = ProfilingEngine.generate_full_profile(session.df_current)
        stype = classif["classifications"][column_name]["semantic_type"]

    col_profile = ProfilingEngine.profile_column(session.df_current[column_name], column_name, stype)
    return col_profile

@router.post("/{session_id}/override-type")
async def override_semantic_type(session_id: str, payload: OverrideSemanticTypeRequest):
    """Overrides the semantic classification of a column."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if payload.column not in session.df_current.columns:
        raise HTTPException(status_code=404, detail=f"Column '{payload.column}' not found.")

    session.semantic_overrides[payload.column] = payload.semantic_type
    return {
        "message": f"Column '{payload.column}' semantic type set to '{payload.semantic_type}'.",
        "overrides": session.semantic_overrides,
    }
