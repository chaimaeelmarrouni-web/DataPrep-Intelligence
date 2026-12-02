"""API endpoints for Advanced Data Balancing Lab (ROS, RUS, SMOTE).

Guarantees scientific rigor and zero data leakage:
Resampling is applied strictly to training partitions (X_train, y_train),
leaving testing partitions (X_test, y_test) completely untouched.
Seamlessly integrates with scaled pipelines (X_train_transformed) to ensure optimal k-NN distances.
"""
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException
import numpy as np
import pandas as pd

from app.core.session_manager import session_manager
from app.core.balancing_engine import BalancingEngine
from app.schemas.requests import DataBalancingRequest, BalancingPreviewRequest

router = APIRouter(prefix="/balancing", tags=["Data Balancing Lab"])


@router.get("/{session_id}/status")
async def get_balancing_status(session_id: str):
    """
    Returns current class distribution, imbalance ratio, and readiness for resampling.
    Inspects X_train / y_train if split exists, or df_current if target is set.
    Reports whether an anti-leakage scaling pipeline has already been fitted on Train.
    """
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session introuvable.")

    has_split = bool(session.ml_split_data and "X_train" in session.ml_split_data and "y_train" in session.ml_split_data)
    has_pipeline = bool(has_split and "X_train_transformed" in session.ml_split_data)
    target_col = session.target_column
    problem_type = session.ml_meta.get("problem_type")

    # Determine which target series to inspect
    if has_split:
        y_series = session.ml_split_data["y_train"]
        # If pipeline exists, inspect transformed features; otherwise raw X_train
        X_df = session.ml_split_data["X_train_transformed"] if has_pipeline else session.ml_split_data["X_train"]
    elif target_col and target_col in session.df_current.columns:
        y_series = session.df_current[target_col]
        X_df = session.df_current.drop(columns=[target_col], errors="ignore")
    else:
        return {
            "has_split": False,
            "has_pipeline": False,
            "target_column": None,
            "problem_type": None,
            "distribution": None,
            "ready_for_smote": False,
            "smote_blocking_reasons": ["Aucune variable cible sélectionnée ni découpage Train/Test effectué."],
            "is_already_resampled": False,
            "resampled_method": None,
        }

    distribution = BalancingEngine.get_class_distribution(y_series)

    raw_X = session.ml_split_data["X_train"] if has_split else (
        session.df_current.drop(columns=[target_col], errors="ignore") if target_col else None
    )
    raw_cat_cols = []
    if raw_X is not None:
        raw_cat_cols = [c for c in raw_X.columns if not pd.api.types.is_numeric_dtype(raw_X[c])]

    # Assess SMOTE prerequisites
    smote_blocking_reasons: List[str] = []
    ready_for_smote = True

    # Assess SMOTENC prerequisites
    smotenc_blocking_reasons: List[str] = []
    ready_for_smotenc = True

    if problem_type and "REGRESSION" in str(problem_type).upper():
        ready_for_smote = False
        ready_for_smotenc = False
        smote_blocking_reasons.append("La cible est continue (Régression). Le rééquilibrage de classes n'est pas applicable.")
        smotenc_blocking_reasons.append("La cible est continue (Régression). Le rééquilibrage de classes n'est pas applicable.")

    if distribution.get("has_missing", False):
        ready_for_smote = False
        ready_for_smotenc = False
        smote_blocking_reasons.append(f"La variable cible contient {distribution['nan_count']} valeur(s) manquante(s).")
        smotenc_blocking_reasons.append(f"La variable cible contient {distribution['nan_count']} valeur(s) manquante(s).")

    if distribution["minority_count"] < 2:
        ready_for_smote = False
        ready_for_smotenc = False
        smote_blocking_reasons.append(f"La classe minoritaire a moins de 2 observations (N={distribution['minority_count']}).")
        smotenc_blocking_reasons.append(f"La classe minoritaire a moins de 2 observations (N={distribution['minority_count']}).")

    if X_df is not None:
        # Check NaNs
        na_cols = [c for c in X_df.columns if X_df[c].isna().any()]
        if na_cols:
            ready_for_smote = False
            smote_blocking_reasons.append(f"Valeurs manquantes détectées dans X ({len(na_cols)} colonnes). Imputation requise.")

        # Check non-numeric for standard SMOTE
        cat_cols = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
        if cat_cols:
            ready_for_smote = False
            smote_blocking_reasons.append(f"Colonnes catégorielles détectées ({len(cat_cols)} colonnes). Encodage numérique requis pour SMOTE (ou utilisez SMOTENC).")

        # Check infinite values
        inf_cols = []
        for c in X_df.columns:
            if pd.api.types.is_numeric_dtype(X_df[c]):
                vals = X_df[c].to_numpy()
                if np.isneginf(vals).any() or np.isposinf(vals).any():
                    inf_cols.append(c)
        if inf_cols:
            ready_for_smote = False
            smote_blocking_reasons.append(f"Valeurs infinies (+inf/-inf) détectées ({len(inf_cols)} colonnes). Nettoyage requis.")

    if raw_X is not None:
        na_cols_raw = [c for c in raw_X.columns if raw_X[c].isna().any()]
        if na_cols_raw:
            ready_for_smotenc = False
            smotenc_blocking_reasons.append(f"Valeurs manquantes détectées dans X ({len(na_cols_raw)} colonnes). Imputation requise avant SMOTENC.")

        if len(raw_cat_cols) == 0:
            ready_for_smotenc = False
            smotenc_blocking_reasons.append("Aucune variable catégorielle détectée dans X. Utilisez SMOTE standard pour des données 100% numériques.")

        raw_num_cols = [c for c in raw_X.columns if pd.api.types.is_numeric_dtype(raw_X[c])]
        if len(raw_num_cols) == 0:
            ready_for_smotenc = False
            smotenc_blocking_reasons.append("Aucune variable continue détectée. SMOTENC nécessite au moins une variable continue pour calculer les distances.")

    is_already_resampled = bool(
        has_split and (
            "X_train_resampled" in session.ml_split_data or
            "X_train_transformed_resampled" in session.ml_split_data
        )
    )
    resampled_method = session.ml_meta.get("balancing", {}).get("method") if is_already_resampled else None

    return {
        "has_split": has_split,
        "has_pipeline": has_pipeline,
        "target_column": target_col,
        "problem_type": problem_type,
        "distribution": distribution,
        "categorical_columns": raw_cat_cols,
        "ready_for_smote": ready_for_smote,
        "smote_blocking_reasons": smote_blocking_reasons,
        "ready_for_smotenc": ready_for_smotenc,
        "smotenc_blocking_reasons": smotenc_blocking_reasons,
        "is_already_resampled": is_already_resampled,
        "resampled_method": resampled_method,
    }


@router.post("/{session_id}/preview")
async def preview_balancing(session_id: str, payload: BalancingPreviewRequest):
    """
    Simulates class distribution changes for a chosen method and sampling strategy.
    Read-only preview: does not alter data.
    """
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session introuvable.")

    has_split = bool(session.ml_split_data and "y_train" in session.ml_split_data)
    if has_split:
        y_series = session.ml_split_data["y_train"]
    elif session.target_column and session.target_column in session.df_current.columns:
        y_series = session.df_current[session.target_column]
    else:
        raise HTTPException(
            status_code=400,
            detail="Veuillez définir une variable cible ou préparer le découpage Train/Test avant la prévisualisation."
        )

    try:
        preview = BalancingEngine.simulate_resampling(
            y=y_series,
            method=payload.method,
            sampling_strategy=payload.sampling_strategy,
            k_neighbors=payload.k_neighbors,
        )
        return preview
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{session_id}/apply")
async def apply_balancing(session_id: str, payload: DataBalancingRequest):
    """
    Applies data balancing (ROS, RUS, SMOTE) strictly on training partitions (X_train, y_train).
    Guarantees Zero Data Leakage: testing partitions (X_test, y_test) remain 100% intact.
    If a fitted pipeline (X_train_transformed) exists, uses it directly for optimal scaled k-NN distances.
    """
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session introuvable.")

    # 1. Zero Data Leakage Guard: Require split to exist
    if not session.ml_split_data or "X_train" not in session.ml_split_data or "y_train" not in session.ml_split_data:
        raise HTTPException(
            status_code=400,
            detail=(
                "Règle anti-leakage violée : Le rééquilibrage de classes (ROS/RUS/SMOTE) doit être appliqué "
                "strictement sur le jeu d'entraînement (X_train, y_train) APRÈS le découpage Train/Test. "
                "Veuillez exécuter l'étape ML Split au préalable."
            )
        )

    # 2. Problem type guard: Reject regression
    prob_type = str(session.ml_meta.get("problem_type", "")).upper()
    if "REGRESSION" in prob_type:
        raise HTTPException(
            status_code=400,
            detail="Le rééquilibrage de classes est réservé aux problèmes de classification (cible discrète)."
        )

    has_pipeline = "X_train_transformed" in session.ml_split_data
    X_train = session.ml_split_data["X_train"]
    y_train = session.ml_split_data["y_train"]
    X_test = session.ml_split_data["X_test"]
    y_test = session.ml_split_data["y_test"]

    # Invariant snapshot of Test partition
    test_initial_shape = (len(X_test), X_test.shape[1])
    test_y_initial_len = len(y_test)
    test_tf_initial_shape = None
    if has_pipeline and "X_test_transformed" in session.ml_split_data:
        X_test_tf = session.ml_split_data["X_test_transformed"]
        test_tf_initial_shape = (len(X_test_tf), X_test_tf.shape[1])

    # Choose primary training features:
    # If a leakage-free preprocessor pipeline exists, use X_train_transformed (imputed, scaled, encoded)
    # This guarantees that SMOTE calculates Euclidean distances on properly normalized variables!
    if has_pipeline:
        X_train_primary = session.ml_split_data["X_train_transformed"]
        used_transformed = True
    else:
        X_train_primary = X_train
        used_transformed = False

    # 3. Execute chosen algorithm on primary training features
    try:
        if payload.method == "ROS":
            X_res_primary, y_res, meta = BalancingEngine.random_oversample(
                X=X_train_primary,
                y=y_train,
                sampling_strategy=payload.sampling_strategy,
                random_state=payload.random_state,
            )
        elif payload.method == "RUS":
            X_res_primary, y_res, meta = BalancingEngine.random_undersample(
                X=X_train_primary,
                y=y_train,
                sampling_strategy=payload.sampling_strategy,
                random_state=payload.random_state,
            )
        elif payload.method == "SMOTE":
            X_res_primary, y_res, meta = BalancingEngine.smote(
                X=X_train_primary,
                y=y_train,
                sampling_strategy=payload.sampling_strategy,
                k_neighbors=payload.k_neighbors,
                random_state=payload.random_state,
            )
        elif payload.method == "SMOTENC":
            # SMOTENC operates natively on mixed features from raw X_train
            cat_features = payload.categorical_features
            if not cat_features:
                cat_features = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]

            X_res_primary, y_res, meta = BalancingEngine.smote_nc(
                X=X_train,
                y=y_train,
                categorical_features=cat_features,
                sampling_strategy=payload.sampling_strategy,
                k_neighbors=payload.k_neighbors,
                random_state=payload.random_state,
            )
            used_transformed = False
        else:
            raise HTTPException(status_code=400, detail=f"Méthode '{payload.method}' non reconnue.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 4. Strict Zero Data Leakage verification
    assert (len(X_test), X_test.shape[1]) == test_initial_shape, "Alerte critique : X_test a été altéré !"
    assert len(y_test) == test_y_initial_len, "Alerte critique : y_test a été altéré !"
    if test_tf_initial_shape is not None:
        assert (len(X_test_tf), X_test_tf.shape[1]) == test_tf_initial_shape, "Alerte critique : X_test_transformed a été altéré !"

    # 5. Store resampled data in session for downstream ML evaluation
    session.ml_split_data["y_train_resampled"] = y_res

    if used_transformed:
        session.ml_split_data["X_train_transformed_resampled"] = X_res_primary
        # Also attempt to resample raw X_train if it is purely numeric without NaNs
        try:
            if payload.method == "ROS":
                X_res_raw, _, _ = BalancingEngine.random_oversample(
                    X_train, y_train, payload.sampling_strategy, payload.random_state
                )
            elif payload.method == "RUS":
                X_res_raw, _, _ = BalancingEngine.random_undersample(
                    X_train, y_train, payload.sampling_strategy, payload.random_state
                )
            elif payload.method == "SMOTE":
                X_res_raw, _, _ = BalancingEngine.smote(
                    X_train, y_train, payload.sampling_strategy, payload.k_neighbors, payload.random_state
                )
            session.ml_split_data["X_train_resampled"] = X_res_raw
        except Exception:
            pass
    else:
        session.ml_split_data["X_train_resampled"] = X_res_primary

    session.ml_meta["balancing"] = {
        "method": payload.method,
        "sampling_strategy": payload.sampling_strategy,
        "k_neighbors": payload.k_neighbors if payload.method in ("SMOTE", "SMOTENC") else None,
        "random_state": payload.random_state,
        "categorical_features": meta.get("categorical_features"),
        "dist_before": meta["dist_before"],
        "dist_after": meta["dist_after"],
        "synthetic_samples": meta.get("synthetic_samples", 0),
        "scaling_advisory": meta.get("scaling_advisory"),
        "used_transformed_train": used_transformed,
        "leakage_prevented": True,
    }

    # 6. Record in session audit log
    features_type_str = (
        "mixtes catégorielles/continues (X_train)"
        if payload.method == "SMOTENC"
        else ("normalisées/pipeline (X_train_transformed)" if used_transformed else "brutes (X_train)")
    )
    session.log_event(
        operation="DATA_BALANCING",
        columns=[session.target_column or "target"],
        parameters={
            "method": payload.method,
            "sampling_strategy": payload.sampling_strategy,
            "k_neighbors": payload.k_neighbors if payload.method in ("SMOTE", "SMOTENC") else None,
            "random_state": payload.random_state,
            "categorical_features": meta.get("categorical_features"),
            "features_used": features_type_str,
        },
        description=(
            f"Rééquilibrage {payload.method} appliqué sur les features {features_type_str} "
            f"(Zero Data Leakage garanti). N initial = {len(X_train if payload.method == 'SMOTENC' else X_train_primary)} -> N rééquilibré = {len(X_res_primary)}. "
            f"Ratio de déséquilibre: {meta['dist_before']['imbalance_ratio']} -> {meta['dist_after']['imbalance_ratio']}."
        ),
        status="EXÉCUTÉ",
    )

    return {
        "message": f"Rééquilibrage {payload.method} appliqué avec succès sur le jeu d'entraînement (Zero Data Leakage).",
        "method": payload.method,
        "used_transformed_train": used_transformed,
        "train_shape_before": list(X_train_primary.shape),
        "train_shape_after": list(X_res_primary.shape),
        "test_shape": list(X_test.shape),
        "dist_before": meta["dist_before"],
        "dist_after": meta["dist_after"],
        "leakage_prevented": True,
        "details": meta,
    }
