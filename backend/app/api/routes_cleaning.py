"""Data Cleaning routes: Duplicates, missing values (univariate & KNN), and outliers."""
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager
from app.core.cleaning_engine import CleaningEngine
from app.schemas.requests import (
    DropDuplicatesRequest,
    DropColumnsRequest,
    DropRowsNaRequest,
    ImputeColumnRequest,
    KNNImputeRequest,
    IterativeImputeRequest,
    HandleOutliersRequest,
    TextCleanRequest,
)

router = APIRouter(prefix="/clean", tags=["Cleaning"])

@router.post("/{session_id}/drop-duplicates")
async def drop_duplicates(session_id: str, payload: DropDuplicatesRequest):
    """Removes duplicate rows from the dataset."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    new_df, info = CleaningEngine.drop_duplicates(session.df_current, subset=payload.subset, keep=payload.keep)
    session.commit_transformation(
        new_df=new_df,
        operation="DROP_DUPLICATES",
        columns=payload.subset or [],
        parameters={"keep": payload.keep},
        description=f"Suppression de {info['dropped_count']} lignes dupliquées."
    )
    return {"message": "Duplicates successfully dropped.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/drop-columns")
async def drop_columns(session_id: str, payload: DropColumnsRequest):
    """Drops specified columns."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    new_df, info = CleaningEngine.drop_columns(session.df_current, payload.columns)
    session.commit_transformation(
        new_df=new_df,
        operation="DROP_COLUMNS",
        columns=info["dropped_columns"],
        parameters={},
        description=f"Suppression des colonnes : {', '.join(info['dropped_columns'])}."
    )
    return {"message": "Columns dropped.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/drop-rows-na")
async def drop_rows_na(session_id: str, payload: DropRowsNaRequest):
    """Drops rows containing missing values."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    new_df, info = CleaningEngine.drop_rows_with_na(
        session.df_current,
        columns=payload.columns,
        threshold_na_count=payload.threshold_na_count
    )
    session.commit_transformation(
        new_df=new_df,
        operation="DROP_ROWS_NA",
        columns=payload.columns or [],
        parameters={"threshold": payload.threshold_na_count},
        description=f"Suppression de {info['dropped_count']} lignes avec valeurs manquantes."
    )
    return {"message": "Rows with NaN dropped.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/impute")
async def impute_column(session_id: str, payload: ImputeColumnRequest):
    """Performs univariate imputation on a single feature (Mean, Median, Mode, Constant)."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = CleaningEngine.impute_column(
            session.df_current,
            column=payload.column,
            strategy=payload.strategy,
            fill_value=payload.fill_value
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Imputation ({payload.strategy}) sur '{payload.column}' ({info['imputed_count']} valeurs imputées avec {info['fill_value']})."
    session.commit_transformation(
        new_df=new_df,
        operation=f"IMPUTE_{payload.strategy}",
        columns=[payload.column],
        parameters={"strategy": payload.strategy, "fill_value": info.get("fill_value")},
        description=desc
    )
    return {"message": "Imputation applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/impute-knn")
async def impute_knn(session_id: str, payload: KNNImputeRequest):
    """Performs multivariate KNN imputation on numerical features."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = CleaningEngine.impute_knn(
            session.df_current,
            columns=payload.columns,
            n_neighbors=payload.n_neighbors,
            weights=payload.weights
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"KNN Imputation (k={payload.n_neighbors}) sur les variables {', '.join(info['columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation="KNN_IMPUTE",
        columns=info["columns"],
        parameters={"n_neighbors": payload.n_neighbors, "weights": payload.weights},
        description=desc
    )
    return {"message": "KNN Imputation applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/impute-iterative")
async def impute_iterative(session_id: str, payload: IterativeImputeRequest):
    """Performs multivariate iterative imputation (MICE) on numerical features."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = CleaningEngine.impute_iterative(
            session.df_current,
            columns=payload.columns,
            max_iter=payload.max_iter,
            random_state=payload.random_state
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Imputation Itérative MICE ({payload.max_iter} itérations) sur les variables {', '.join(info['columns'])}."
    session.commit_transformation(
        new_df=new_df,
        operation="ITERATIVE_IMPUTE",
        columns=info["columns"],
        parameters={"max_iter": payload.max_iter, "random_state": payload.random_state},
        description=desc
    )
    return {"message": "Iterative MICE Imputation applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/outliers")
async def handle_outliers(session_id: str, payload: HandleOutliersRequest):
    """Treats outliers using Winsorization, Filtering, Flagging, or Keeping."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    try:
        new_df, info = CleaningEngine.handle_outliers(
            session.df_current,
            column=payload.column,
            method=payload.method,
            action=payload.action,
            multiplier=payload.multiplier,
            z_threshold=payload.z_threshold,
            custom_lower=payload.custom_lower,
            custom_upper=payload.custom_upper
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    desc = f"Traitement des outliers sur '{payload.column}' ({payload.action} via {payload.method}, {info['outliers_count']} anomalies traitées)."
    session.commit_transformation(
        new_df=new_df,
        operation=f"OUTLIER_{payload.action}",
        columns=[payload.column],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Outliers treatment applied.", "details": info, "shape": list(new_df.shape)}

@router.post("/{session_id}/clean-text")
async def clean_text_columns(session_id: str, payload: TextCleanRequest):
    """Cleans and standardizes text columns (whitespace stripping, lowercasing, empty to NA)."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    new_df, info = CleaningEngine.clean_text_columns(
        session.df_current,
        columns=payload.columns,
        strip_whitespace=payload.strip_whitespace,
        lowercase=payload.lowercase,
        replace_empty_with_na=payload.replace_empty_with_na
    )
    desc = f"Nettoyage textuel sur {', '.join(info['columns'])} ({info['modified_cells']} cellules normalisées)."
    session.commit_transformation(
        new_df=new_df,
        operation="TEXT_CLEANING",
        columns=info["columns"],
        parameters=payload.model_dump(),
        description=desc
    )
    return {"message": "Text cleaning applied.", "details": info, "shape": list(new_df.shape)}
