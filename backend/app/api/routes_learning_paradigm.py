"""API routes for Learning Paradigm Intelligence.

Detects Supervised (Classification/Regression) vs Unsupervised,
ranks candidate targets with granular explainable evidence,
and allows user confirmation or override.
"""
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.session_manager import session_manager
from app.core.semantic_classifier import SemanticClassifier
from app.core.learning_paradigm_engine import (
    LearningParadigmEngine,
    LearningParadigm,
    SubTask,
)

router = APIRouter(prefix="/paradigm", tags=["Learning Paradigm Intelligence"])

class SetParadigmRequest(BaseModel):
    paradigm: str = Field(description="SUPERVISED_CLASSIFICATION, SUPERVISED_REGRESSION, or UNSUPERVISED")
    subtask: Optional[str] = Field(default=None, description="Subtask (e.g. BINARY_CLASSIFICATION, CLUSTERING)")
    target_column: Optional[str] = Field(default=None, description="Selected target column (null for unsupervised)")
    user_confirmed: bool = Field(default=True)

@router.get("/{session_id}/analyze")
async def analyze_learning_paradigm(session_id: str):
    """Performs deep learning paradigm analysis and candidate target ranking."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    # Get semantic classifications if not cached
    classifications = SemanticClassifier.classify_dataset(session.df_current)

    analysis = LearningParadigmEngine.analyze_dataset(
        df=session.df_current,
        classifications=classifications,
        user_target=session.target_column,
        user_paradigm=session.learning_paradigm.get("paradigm")
    )

    # If session doesn't have confirmed paradigm yet, initialize with recommended
    if not session.learning_paradigm.get("user_confirmed"):
        session.learning_paradigm = {
            "paradigm": analysis["recommended_paradigm"],
            "subtask": analysis["recommended_subtask"],
            "target_column": analysis["recommended_target"],
            "confidence": analysis["confidence"],
            "user_confirmed": False,
        }
        if analysis["recommended_target"] and not session.target_column:
            session.target_column = analysis["recommended_target"]

    return {
        "analysis": analysis,
        "session_state": session.learning_paradigm,
    }

@router.post("/{session_id}/set")
async def set_learning_paradigm(session_id: str, payload: SetParadigmRequest):
    """Sets or overrides the learning paradigm and target column."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    if payload.target_column and payload.target_column not in session.df_current.columns:
        raise HTTPException(
            status_code=400,
            detail=f"La colonne cible '{payload.target_column}' n'existe pas dans le dataset."
        )

    # In unsupervised mode, clear target column
    effective_target = payload.target_column if payload.paradigm != LearningParadigm.UNSUPERVISED.value else None

    session.target_column = effective_target
    session.learning_paradigm = {
        "paradigm": payload.paradigm,
        "subtask": payload.subtask,
        "target_column": effective_target,
        "user_confirmed": payload.user_confirmed,
    }

    # Synchronize with ml_meta
    session.ml_meta["problem_type"] = payload.subtask or payload.paradigm

    session.log_event(
        operation="SET_LEARNING_PARADIGM",
        columns=[effective_target] if effective_target else [],
        parameters={
            "paradigm": payload.paradigm,
            "subtask": payload.subtask,
            "target_column": effective_target,
        },
        description=(
            f"Paradigme d'apprentissage défini : {payload.paradigm} "
            f"({payload.subtask or 'N/A'}) - Cible : {effective_target or 'Aucune (Non-supervisé)'}."
        ),
        status="EXÉCUTÉ"
    )

    return {
        "message": "Paradigme d'apprentissage configuré avec succès.",
        "paradigm": payload.paradigm,
        "subtask": payload.subtask,
        "target_column": effective_target,
    }

