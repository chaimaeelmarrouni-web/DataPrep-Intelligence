import pandas as pd
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager
from app.core.ml_prep_engine import MLPrepEngine
from app.core.validation_engine import ValidationEngine
from app.schemas.requests import MLSplitRequest

router = APIRouter(prefix="/ml-prep", tags=["ML Preparation"])

@router.get("/{session_id}/suggest-problem-type")
async def suggest_problem_type(session_id: str, target_column: str):
    """Infers problem type (Binary / Multiclass Classification or Regression) for target."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if target_column not in session.df_current.columns:
        raise HTTPException(status_code=404, detail=f"Target column '{target_column}' not found.")

    res = MLPrepEngine.suggest_problem_type(session.df_current[target_column])
    return res

@router.post("/{session_id}/split")
async def prepare_ml_split(session_id: str, payload: MLSplitRequest):
    """Splits current dataset into X_train, X_test, y_train, y_test with stratification."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        split_res = MLPrepEngine.prepare_split(
            session.df_current,
            target_column=payload.target_column,
            test_size=payload.test_size,
            random_state=payload.random_state,
            stratify=payload.stratify
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Save split datasets in session
    session.target_column = payload.target_column
    session.ml_split_data = split_res["datasets"]
    session.ml_meta = {
        "problem_type": split_res["problem_type"],
        "test_size": split_res["test_size"],
        "random_state": split_res["random_state"],
        "stratified": split_res["stratified"],
        "shapes": split_res["shapes"],
    }

    return {
        "message": "Train/Test split prepared successfully.",
        "target_column": payload.target_column,
        "problem_type": split_res["problem_type"],
        "stratified": split_res["stratified"],
        "shapes": split_res["shapes"],
        "dropped_target_na": split_res["dropped_target_na"],
    }

@router.get("/{session_id}/validation-checklist")
async def get_validation_checklist(session_id: str, target_column: str = None):
    """Evaluates whether the current dataset is 100% ready for supervised ML algorithms."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    tgt = target_column or session.target_column
    checklist = ValidationEngine.validate_ml_readiness(session.df_current, target_column=tgt)
    return checklist

@router.post("/{session_id}/build-pipeline")
async def build_pipeline(session_id: str):
    """Builds a leakage-safe ColumnTransformer pipeline fit strictly on X_train and transforms X_test."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if not session.ml_split_data or "X_train" not in session.ml_split_data:
        raise HTTPException(status_code=400, detail="Train/Test split must be generated before building the pipeline.")

    X_train = session.ml_split_data["X_train"]
    X_test = session.ml_split_data["X_test"]

    preprocessor, X_train_tr = MLPrepEngine.build_leakage_safe_preprocessor(X_train)
    # Apply fitted pipeline to test data (transform only, no fit)
    X_test_arr = preprocessor.transform(X_test)
    X_test_tr = pd.DataFrame(X_test_arr, columns=X_train_tr.columns, index=X_test.index)

    session.ml_split_data["X_train_transformed"] = X_train_tr
    session.ml_split_data["X_test_transformed"] = X_test_tr

    return {
        "message": "Leakage-safe ColumnTransformer pipeline successfully built and fitted strictly on X_train.",
        "n_features_out": X_train_tr.shape[1],
        "feature_names": list(X_train_tr.columns),
        "X_train_shape": list(X_train_tr.shape),
        "X_test_shape": list(X_test_tr.shape),
    }
