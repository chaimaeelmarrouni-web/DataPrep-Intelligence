"""FastAPI Route Handlers for Advanced Scientific Feature Analysis."""
from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from app.core.session_manager import session_manager
from app.core.advanced_feature_analysis_engine import AdvancedFeatureAnalysisEngine

router = APIRouter(prefix="/analysis", tags=["Advanced Feature Analysis"])


@router.get("/{session_id}/univariate/{column_name}")
async def get_univariate_analysis(session_id: str, column_name: str):
    """Computes comprehensive univariate distribution analysis with KDE, Boxplot, and skewness."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if column_name not in session.df_current.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column_name}' not found.")

    try:
        res = AdvancedFeatureAnalysisEngine.univariate_analysis(session.df_current, column_name)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur d'analyse univariée : {str(e)}")


@router.get("/{session_id}/bivariate")
async def get_bivariate_analysis(
    session_id: str,
    col_a: str = Query(..., description="Première variable"),
    col_b: str = Query(..., description="Seconde variable"),
):
    """Computes appropriate bivariate statistical relations (Pearson, Spearman, ANOVA η², Cramér's V)."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        res = AdvancedFeatureAnalysisEngine.bivariate_analysis(
            session.df_current,
            col_a=col_a,
            col_b=col_b,
            target_column=session.target_column,
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur d'analyse bivariée : {str(e)}")


@router.get("/{session_id}/multivariate")
async def get_multivariate_analysis(
    session_id: str,
    method: str = Query("PEARSON", description="PEARSON ou SPEARMAN"),
):
    """Computes multivariate correlation matrix, VIF multicollinearity, and PCA 2D projection."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        res = AdvancedFeatureAnalysisEngine.multivariate_analysis(
            session.df_current,
            method=method,
            target_column=session.target_column,
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur d'analyse multivariée : {str(e)}")


@router.get("/{session_id}/importance")
async def get_feature_importance_analysis(session_id: str):
    """Computes supervised (MI, ANOVA, Chi2) or unsupervised feature importance."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        res = AdvancedFeatureAnalysisEngine.feature_importance_analysis(
            session.df_current,
            target_column=session.target_column,
            problem_type=session.problem_type,
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur d'évaluation d'importance : {str(e)}")

