"""API routes for DataPrep Intelligence, Readiness Score, Leakage Guardian, Pipeline Builder, What-If Experiments, and Copilot."""
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from app.core.session_manager import session_manager
from app.core.data_readiness_engine import DataReadinessEngine
from app.core.intelligence_engine import IntelligenceEngine
from app.core.leakage_guardian_engine import LeakageGuardianEngine
from app.core.pipeline_builder_engine import PipelineBuilderEngine
from app.core.experiment_lab_engine import ExperimentLabEngine
from app.core.copilot_engine import CopilotEngine
from app.core.profiling_engine import ProfilingEngine
from app.core.quality_detectors import QualityDetectors

router = APIRouter(prefix="/intelligence", tags=["Data Intelligence & Automation"])

class CopilotQueryRequest(BaseModel):
    prompt: str = Field(min_length=2)

class CreateCheckpointRequest(BaseModel):
    label: str = Field(min_length=2, max_length=100)

class RestoreCheckpointRequest(BaseModel):
    version: str

# -------------------------------------------------------------
# 1. Data Readiness Score
# -------------------------------------------------------------
@router.get("/{session_id}/readiness-score")
async def get_data_readiness_score(session_id: str):
    """Computes transparent 0–100 Data Readiness Score (DRS) with formula breakdown."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    current_report = DataReadinessEngine.calculate_readiness_score(
        df=session.df_current,
        target_column=session.target_column,
        recommended_target=session.learning_paradigm.get("recommended_target"),
        learning_paradigm=session.learning_paradigm.get("paradigm")
    )

    # Initial raw report for delta
    raw_report = DataReadinessEngine.calculate_readiness_score(
        df=session.df_raw,
        target_column=session.target_column,
        recommended_target=session.learning_paradigm.get("recommended_target"),
        learning_paradigm=session.learning_paradigm.get("paradigm")
    )

    return {
        "current": current_report,
        "initial_raw_score": raw_report["overall_score"],
        "delta": current_report["overall_score"] - raw_report["overall_score"],
    }

# -------------------------------------------------------------
# 2. Synthesized 8-Part Diagnoses
# -------------------------------------------------------------
@router.get("/{session_id}/diagnostics")
async def get_synthesized_diagnostics(session_id: str):
    """Produces deep, explainable diagnoses adhering to the strict 8-part contract."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    issues = QualityDetectors.detect_issues(session.df_current)
    diagnoses = IntelligenceEngine.synthesize_diagnostics(
        df=session.df_current,
        target_column=session.target_column,
        learning_paradigm=session.learning_paradigm.get("paradigm"),
        quality_issues=issues.get("issues", [])
    )
    return {
        "total_diagnoses": len(diagnoses),
        "diagnoses": diagnoses,
    }

# -------------------------------------------------------------
# 3. Data Leakage Guardian Audit
# -------------------------------------------------------------
@router.get("/{session_id}/leakage-audit")
async def get_leakage_audit(session_id: str):
    """Scans dataset, splits, and transformations for potential data leakage."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    audit = LeakageGuardianEngine.audit_leakage_risks(
        df=session.df_current,
        target_column=session.target_column,
        recommended_target=session.learning_paradigm.get("recommended_target"),
        ml_split_data=session.ml_split_data,
        ml_meta=session.ml_meta,
        audit_log=session.audit_log
    )
    return audit

# -------------------------------------------------------------
# 4. Pipeline Builder & Python Code Generation
# -------------------------------------------------------------
@router.get("/{session_id}/pipeline-recommendations")
async def get_pipeline_recommendations(session_id: str):
    """Recommends an ordered, customizable data preparation pipeline."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    problem_type = session.ml_meta.get("problem_type")
    steps = PipelineBuilderEngine.recommend_pipeline(
        df=session.df_current,
        target_column=session.target_column,
        learning_paradigm=session.learning_paradigm.get("paradigm"),
        problem_type=problem_type
    )
    return {
        "total_steps": len(steps),
        "steps": steps,
        "target_column": session.target_column,
        "paradigm": session.learning_paradigm.get("paradigm"),
    }

@router.get("/{session_id}/pipeline-code")
async def get_pipeline_code(session_id: str):
    """Exports reproducible Scikit-Learn Python script."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    problem_type = session.ml_meta.get("problem_type")
    steps = PipelineBuilderEngine.recommend_pipeline(
        df=session.df_current,
        target_column=session.target_column,
        learning_paradigm=session.learning_paradigm.get("paradigm"),
        problem_type=problem_type
    )
    script_content = PipelineBuilderEngine.generate_python_code(
        dataset_name=session.filename,
        steps=steps,
        target_column=session.target_column
    )
    return {
        "filename": f"{session.filename.rsplit('.', 1)[0]}_pipeline.py",
        "code": script_content,
    }

# -------------------------------------------------------------
# 5. What-If Experiment Lab
# -------------------------------------------------------------
@router.get("/{session_id}/experiments/imputation")
async def experiment_imputation(session_id: str, column: str = Query(...)):
    """Empirical side-by-side comparison of Mean, Median, and KNN imputation on the specified column."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    try:
        report = ExperimentLabEngine.compare_imputation_strategies(session.df_current, column)
        return report
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/{session_id}/experiments/scalers")
async def experiment_scalers(session_id: str, column: str = Query(...)):
    """Empirical side-by-side comparison of StandardScaler, MinMaxScaler, RobustScaler, and QuantileTransformer."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    try:
        report = ExperimentLabEngine.compare_scalers(session.df_current, column)
        return report
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# -------------------------------------------------------------
# 6. AI Data Scientist Copilot
# -------------------------------------------------------------
@router.post("/{session_id}/copilot/ask")
async def ask_copilot(session_id: str, payload: CopilotQueryRequest):
    """Processes user query with hybrid deterministic/LLM Copilot using privacy-safe metadata."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    health = ProfilingEngine.calculate_health_score(session.df_current)
    issues = QualityDetectors.detect_issues(session.df_current)

    response = CopilotEngine.query_copilot(
        user_prompt=payload.prompt,
        dataset_meta={"shape": list(session.df_current.shape), "columns": list(session.df_current.columns)},
        learning_paradigm=session.learning_paradigm,
        health_score=health,
        quality_issues=issues.get("issues", []),
        audit_trail=[e.to_dict() for e in session.audit_log],
    )
    return response

# -------------------------------------------------------------
# 7. Experiment Tracker & Dataset Versions
# -------------------------------------------------------------
@router.get("/{session_id}/versions")
async def get_dataset_versions(session_id: str):
    """Returns list of all saved checkpoint versions for this session."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    return {
        "versions": session.get_version_history(),
        "total_versions": len(session.dataset_versions),
    }

@router.post("/{session_id}/versions/create")
async def create_checkpoint_version(session_id: str, payload: CreateCheckpointRequest):
    """Creates a new version snapshot of the active dataset."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    checkpoint = session.create_checkpoint(payload.label)
    return {
        "message": f"Version {checkpoint['version']} créée avec succès.",
        "checkpoint": checkpoint,
    }

@router.post("/{session_id}/versions/restore")
async def restore_checkpoint_version(session_id: str, payload: RestoreCheckpointRequest):
    """Rolls back the active dataset to a specified version."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session non trouvée.")

    ok = session.restore_checkpoint(payload.version)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Version '{payload.version}' introuvable.")

    return {
        "message": f"Dataset restauré avec succès vers la version {payload.version}.",
        "shape": list(session.df_current.shape),
    }

