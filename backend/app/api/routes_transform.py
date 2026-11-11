"""Feature Transformation routes: Scaling, log1p, encoding, datetime."""
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager
from app.core.transformation_engine import TransformationEngine
from app.schemas.requests import (
    ScaleFeaturesRequest,
    PowerTransformRequest,
    Log1pTransformRequest,
    OneHotEncodeRequest,
    OrdinalEncodeRequest,
    FrequencyEncodeRequest,
    MathFeatureRequest,
    BinFeatureRequest,
    ExtractDatetimeRequest,
    CyclicalEncodeRequest,
    TargetEncodeRequest,
    PolynomialFeaturesRequest,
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

@router.post("/{session_id}/power-transform")
async def power_transform(session_id: str, payload: PowerTransformRequest):
    """Applies power transformation (Yeo-Johnson, Box-Cox, SQRT)."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.power_transform(
            session.df_current,
            columns=payload.columns,
            method=payload.method
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Transformation de puissance ({payload.method}) sur : {', '.join(info['columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation=f"POWER_{payload.method}",
        columns=info["columns"],
        parameters={"method": payload.method},
        description=desc
    )
    return {"message": "Power transform applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/frequency-encode")
async def frequency_encode(session_id: str, payload: FrequencyEncodeRequest):
    """Applies frequency encoding to categorical columns."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.frequency_encode(
            session.df_current,
            columns=payload.columns
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Frequency encoding sur {', '.join(info['source_columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation="FREQUENCY_ENCODE",
        columns=info["source_columns"],
        parameters={},
        description=desc
    )
    return {"message": "Frequency encoding applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/math-feature")
async def create_math_feature(session_id: str, payload: MathFeatureRequest):
    """Creates a new mathematical interaction or ratio feature."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.create_math_feature(
            session.df_current,
            col_a=payload.col_a,
            col_b=payload.col_b,
            operation=payload.operation,
            custom_name=payload.custom_name
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Création de la feature '{info['created_column']}' ({payload.operation} entre '{payload.col_a}' et '{payload.col_b}')."
    session.commit_transformation(
        new_df=new_df,
        operation=info["operation"],
        columns=[payload.col_a, payload.col_b],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Math feature created.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/bin-feature")
async def bin_feature(session_id: str, payload: BinFeatureRequest):
    """Discretizes a numerical feature into categorical/ordinal bins."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.bin_feature(
            session.df_current,
            column=payload.column,
            n_bins=payload.n_bins,
            strategy=payload.strategy,
            custom_name=payload.custom_name
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Discrétisation (binning {payload.strategy}, {payload.n_bins} classes) sur '{payload.column}' -> '{info['created_column']}'."
    session.commit_transformation(
        new_df=new_df,
        operation="BIN_FEATURE",
        columns=[payload.column],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Feature binned.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/cyclical-encode")
async def cyclical_encode(session_id: str, payload: CyclicalEncodeRequest):
    """Encodes a periodic/cyclical feature into sine and cosine coordinates."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.cyclical_encode(
            session.df_current,
            column=payload.column,
            period=payload.period,
            drop_original=payload.drop_original
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Encodage cyclique sin/cos sur '{payload.column}' (période={payload.period}) -> {', '.join(info['created_columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation="CYCLICAL_ENCODE",
        columns=[payload.column],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Cyclical encoding applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/target-encode")
async def target_encode(session_id: str, payload: TargetEncodeRequest):
    """Applies out-of-fold target encoding with k-fold cross-fitting to prevent data leakage."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    target_col = payload.target_column or session.target_column
    if not target_col:
        raise HTTPException(
            status_code=400,
            detail="Une variable cible doit être spécifiée pour le Target Encoding."
        )

    try:
        new_df, info = TransformationEngine.target_encode_kfold(
            session.df_current,
            column=payload.column,
            target_column=target_col,
            n_splits=payload.n_splits,
            smoothing=payload.smoothing
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Target Encoding out-of-fold sur '{payload.column}' avec cible '{target_col}' (K-Fold={payload.n_splits}, lissage={payload.smoothing})."
    session.commit_transformation(
        new_df=new_df,
        operation="TARGET_ENCODE_KFOLD",
        columns=[payload.column],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Target encoding applied without leakage.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/polynomial-features")
async def polynomial_features(session_id: str, payload: PolynomialFeaturesRequest):
    """Generates degree-2 polynomial and interaction features with combinatorial protection."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = TransformationEngine.create_polynomial_features(
            session.df_current,
            columns=payload.columns,
            degree=payload.degree,
            interaction_only=payload.interaction_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Création de {info['n_new_features']} features polynomiales (degré {payload.degree}) sur : {', '.join(payload.columns)}."
    session.commit_transformation(
        new_df=new_df,
        operation="POLYNOMIAL_FEATURES",
        columns=payload.columns,
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Polynomial features created.", "details": info, "shape": list(new_df.shape)}
