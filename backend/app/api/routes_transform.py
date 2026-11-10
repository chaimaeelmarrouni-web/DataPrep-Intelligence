"""Feature Transformation routes: Scaling, log1p, encoding, datetime."""
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager
from app.core.transformation_engine import TransformationEngine
from app.schemas.requests import (
    ScaleFeaturesRequest,
    Log1pTransformRequest,
    OneHotEncodeRequest,
    OrdinalEncodeRequest,
    ExtractDatetimeRequest,
)

router = APIRouter(prefix="/transform", tags=["Transformations"])

@router.post("/{session_id}/scale")
async def scale_features(session_id: str, payload: ScaleFeaturesRequest):
    """Scales numerical features using StandardScaler, MinMaxScaler, or RobustScaler."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.scale_features(
            session.df_current,
            columns=payload.columns,
            method=payload.method
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Mise à l'échelle ({payload.method}Scaler) sur les variables : {', '.join(info['columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation=f"SCALE_{payload.method}",
        columns=info["columns"],
        parameters={"method": payload.method},
        description=desc
    )
    return {"message": "Scaling applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/log1p")
async def transform_log1p(session_id: str, payload: Log1pTransformRequest):
    """Applies log(1 + x) transformation to right-skewed positive features."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.transform_log1p(
            session.df_current,
            columns=payload.columns
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Transformation log1p appliquée sur : {', '.join(info['columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation="LOG1P",
        columns=info["columns"],
        parameters={},
        description=desc
    )
    return {"message": "log1p applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/one-hot-encode")
async def one_hot_encode(session_id: str, payload: OneHotEncodeRequest):
    """Performs One-Hot Encoding on categorical features."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.one_hot_encode(
            session.df_current,
            columns=payload.columns,
            drop_first=payload.drop_first,
            prefix_sep=payload.prefix_sep
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"One-Hot Encoding sur {', '.join(info['encoded_columns'])} ({len(info['new_columns_generated'])} nouvelles colonnes binaires générées)."
    session.commit_transformation(
        new_df=new_df,
        operation="ONE_HOT_ENCODE",
        columns=info["encoded_columns"],
        parameters={"drop_first": payload.drop_first},
        description=desc
    )
    return {"message": "One-Hot Encoding applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/ordinal-encode")
async def ordinal_encode(session_id: str, payload: OrdinalEncodeRequest):
    """Encodes ordinal categorical feature based on ranking order."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.ordinal_encode(
            session.df_current,
            column=payload.column,
            categories_order=payload.categories_order
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Ordinal Encoding sur '{payload.column}'."
    session.commit_transformation(
        new_df=new_df,
        operation="ORDINAL_ENCODE",
        columns=[payload.column],
        parameters={"order": payload.categories_order},
        description=desc
    )
    return {"message": "Ordinal Encoding applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/extract-datetime")
async def extract_datetime(session_id: str, payload: ExtractDatetimeRequest):
    """Extracts date/time features from datetime column."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.extract_datetime_features(
            session.df_current,
            column=payload.column,
            features=payload.features,
            drop_original=payload.drop_original
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Extraction temporelle sur '{payload.column}' ({', '.join(info['created_columns'])})."
    session.commit_transformation(
        new_df=new_df,
        operation="EXTRACT_DATETIME",
        columns=[payload.column],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Datetime features extracted.", "details": info, "shape": list(new_df.shape)}
