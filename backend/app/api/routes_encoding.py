"""Encoding Studio API Routes.

Endpoints for intelligent categorical encoding recommendation, preview, and zero-leakage transformation.
"""
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, HTTPException, Query
import pandas as pd

from app.core.session_manager import session_manager
from app.core.encoding_engine import EncodingEngine
from app.schemas.requests import EncodingPreviewRequest, EncodingApplyRequest

router = APIRouter(prefix="/encoding", tags=["Encoding Studio"])


@router.get("/{session_id}/analyze")
async def analyze_encoding(
    session_id: str,
    column: Optional[str] = Query(None, description="Colonne spécifique à analyser. Si omis, analyse toutes les colonnes catégorielles.")
):
    """Analyzes categorical features and provides smart, pedagogically explained encoding recommendations."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    df = session.df_current
    target_col = session.target_column or session.learning_paradigm.get("target_column")
    problem_type = session.learning_paradigm.get("subtask")

    # Detect categorical / non-numeric columns
    cat_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 10
    ]

    analysis_results: Dict[str, Any] = {}

    if column:
        if column not in df.columns:
            raise HTTPException(status_code=400, detail=f"La colonne '{column}' n'existe pas dans le dataset.")
        analysis_results[column] = EncodingEngine.recommend_encoding(
            df=df,
            column=column,
            target_column=target_col,
            problem_type=problem_type
        )
    else:
        for c in cat_cols:
            analysis_results[c] = EncodingEngine.recommend_encoding(
                df=df,
                column=c,
                target_column=target_col,
                problem_type=problem_type
            )

    return {
        "categorical_columns": cat_cols,
        "target_column": target_col,
        "problem_type": problem_type,
        "analysis": analysis_results
    }


@router.post("/{session_id}/preview")
async def preview_encoding(session_id: str, payload: EncodingPreviewRequest):
    """Generates a non-destructive Before / After live preview of the chosen encoding."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    df = session.df_current
    if payload.column not in df.columns:
        raise HTTPException(status_code=400, detail=f"La colonne '{payload.column}' n'existe pas.")

    target_col = payload.params.get("target_column") or session.target_column or session.learning_paradigm.get("target_column")

    try:
        preview_res = EncodingEngine.preview_encoding(
            df=df,
            column=payload.column,
            method=payload.method,
            params=payload.params,
            target_column=target_col,
            n_preview_rows=6
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur lors de la prévisualisation de l'encodage : {str(e)}")

    return preview_res


@router.post("/{session_id}/apply")
async def apply_encoding(session_id: str, payload: EncodingApplyRequest):
    """
    Applies the selected encoding method with strict ML security guarantees:
    - Zero data leakage on Train/Test if active split exists.
    - Transform on Test without refitting.
    - Deterministic unknown categories handling.
    - Complete audit trail logging.
    """
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    df_current = session.df_current
    col = payload.column
    method = payload.method.upper()
    params = payload.params or {}

    if col not in df_current.columns and not payload.columns:
        raise HTTPException(status_code=400, detail=f"La colonne '{col}' n'existe pas dans le dataset.")

    target_col = params.get("target_column") or session.target_column or session.learning_paradigm.get("target_column")

    try:
        if method == "ONE_HOT":
            cols_to_encode = payload.columns or [col]
            drop_first = params.get("drop_first", False)
            prefix_sep = params.get("prefix_sep", "_")
            new_df, _, meta = EncodingEngine.fit_transform_one_hot(
                df_train=df_current,
                columns=cols_to_encode,
                drop_first=drop_first,
                prefix_sep=prefix_sep
            )
            desc = f"One-Hot Encoding sur {', '.join(cols_to_encode)} (+{meta['n_new_columns']} colonnes binaires générées)."

        elif method == "ORDINAL":
            order = params.get("categories_order", None)
            new_df, _, meta = EncodingEngine.fit_transform_ordinal(
                df_train=df_current,
                column=col,
                categories_order=order
            )
            desc = f"Ordinal Encoding sur '{col}' ({meta['n_categories']} modalités ordonnées)."

        elif method == "BINARY":
            drop_orig = params.get("drop_original", True)
            new_df, _, meta = EncodingEngine.fit_transform_binary(
                df_train=df_current,
                column=col,
                drop_original=drop_orig
            )
            desc = f"Binary Encoding sur '{col}' ({meta['n_categories']} modalités compressées en {meta['n_bits']} colonnes binaires)."

        elif method == "FREQUENCY":
            cols_to_encode = payload.columns or [col]
            normalize = params.get("normalize", True)
            drop_orig = params.get("drop_original", False)
            new_df, _, meta = EncodingEngine.fit_transform_frequency(
                df_train=df_current,
                columns=cols_to_encode,
                normalize=normalize,
                drop_original=drop_orig
            )
            desc = f"Frequency Encoding sur {', '.join(cols_to_encode)} ({'fréquence relative' if normalize else 'comptage brut'})."

        elif method == "TARGET":
            if not target_col:
                raise ValueError("Une variable cible (Target) doit être spécifiée pour le Target Encoding.")
            n_splits = int(params.get("n_splits", 5))
            smoothing = float(params.get("smoothing", 10.0))
            drop_orig = params.get("drop_original", False)
            new_df, _, meta = EncodingEngine.fit_transform_target(
                df_train=df_current,
                column=col,
                target_column=target_col,
                n_splits=n_splits,
                smoothing=smoothing,
                drop_original=drop_orig
            )
            desc = f"Target Encoding out-of-fold sur '{col}' (Cible : '{target_col}', K-Fold={n_splits}, lissage={smoothing})."

        elif method == "HASHING":
            n_feats = int(params.get("n_features", 8))
            alt_sign = bool(params.get("alternate_sign", True))
            drop_orig = bool(params.get("drop_original", True))
            new_df, _, meta = EncodingEngine.fit_transform_hashing(
                df_train=df_current,
                column=col,
                n_features=n_feats,
                alternate_sign=alt_sign,
                drop_original=drop_orig
            )
            desc = f"Feature Hashing sur '{col}' ({n_feats} buckets modulo N, signe alterné={alt_sign})."

        elif method == "RARE_LABEL":
            mode = params.get("mode", "frequency")
            thresh = float(params.get("threshold", 0.02))
            top_k = int(params.get("top_k", 10))
            rare_label = params.get("rare_label", "Rare")
            new_df, _, meta = EncodingEngine.fit_transform_rare_label(
                df_train=df_current,
                column=col,
                mode=mode,
                threshold=thresh,
                top_k=top_k,
                rare_label=rare_label
            )
            desc = f"Rare Label Encoding sur '{col}' ({meta['frequent_categories_count']} modalités fréquentes conservées, {meta['rare_observations_train']} observations groupées en '{rare_label}')."

        elif method == "LEAVE_ONE_OUT":
            if not target_col:
                raise ValueError("Une variable cible (Target) doit être spécifiée pour le Leave-One-Out Encoding.")
            noise = float(params.get("noise_level", 0.02))
            smoothing = float(params.get("smoothing", 1.0))
            drop_orig = bool(params.get("drop_original", False))
            new_df, _, meta = EncodingEngine.fit_transform_leave_one_out(
                df_train=df_current,
                column=col,
                target_column=target_col,
                noise_level=noise,
                smoothing=smoothing,
                drop_original=drop_orig
            )
            desc = f"Leave-One-Out Encoding sur '{col}' (Cible : '{target_col}', bruit gaussien={noise}, lissage={smoothing})."

        elif method == "LABEL":
            is_tgt = bool(params.get("is_target", False))
            drop_orig = bool(params.get("drop_original", True))
            new_df, _, meta = EncodingEngine.fit_transform_label(
                df_train=df_current,
                column=col,
                is_target=is_tgt,
                drop_original=drop_orig
            )
            desc = (
                f"Label Encoding de la Target '{col}' ({meta['n_classes']} classes normalisées [0, C-1])."
                if is_tgt else
                f"Label Encoding de la variable '{col}' ({meta['n_classes']} classes converties en entiers)."
            )
        else:
            raise ValueError(f"Méthode d'encodage '{method}' non reconnue.")

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Commit transformation to session
    session.commit_transformation(
        new_df=new_df,
        operation=f"ENCODING_{method}",
        columns=meta.get("source_columns", [col]),
        parameters=params,
        description=desc
    )

    return {
        "message": f"Encodage {method} appliqué avec succès.",
        "details": meta,
        "shape": list(new_df.shape),
        "columns": list(new_df.columns)
    }
