"""Recommendation engine routes."""
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager
from app.core.semantic_classifier import SemanticClassifier
from app.core.recommendation_engine import RecommendationEngine

router = APIRouter(prefix="/recommendations", tags=["Recommendations"])

@router.get("/{session_id}")
async def get_all_recommendations(session_id: str):
    """Retrieves smart statistical preprocessing recommendations for every column."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    classifications = SemanticClassifier.classify_dataset(
        session.df_current,
        overrides=session.semantic_overrides
    )
    recs = RecommendationEngine.generate_all_recommendations(
        session.df_current,
        classifications
    )
    return {
        "session_id": session_id,
        "recommendations": recs
    }

@router.get("/{session_id}/feature/{column_name}")
async def get_column_recommendation(session_id: str, column_name: str):
    """Retrieves smart recommendations for a specific column."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if column_name not in session.df_current.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column_name}' not found.")

    stype = session.semantic_overrides.get(column_name)
    if not stype:
        info = SemanticClassifier.classify_column(session.df_current[column_name], column_name)
        stype = info["semantic_type"]

    rec = RecommendationEngine.recommend_for_column(
        session.df_current[column_name],
        column_name,
        stype,
        len(session.df_current)
    )
    return rec
