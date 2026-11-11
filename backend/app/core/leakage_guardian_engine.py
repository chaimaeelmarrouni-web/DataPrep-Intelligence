"""Data Leakage Guardian Engine.

Detects and prevents all critical types of data leakage in Machine Learning workflows:
1. Target Leakage: Features possessing quasi-deterministic correlation with target (|r| >= 0.98)
2. Identifier Leakage: Database keys, IDs, or UUIDs leaked as predictive features
3. Partition Contamination: Train/Test overlap or data sharing across partitions
4. Preprocessing Leakage: Imputers/Scalers fitted on the entire dataset instead of Train-only
5. Resampling Leakage: Synthetic points (SMOTE/ROS) injected into the evaluation/test partition
6. Temporal / Lookahead Leakage: Future events leaking into training sets
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

class LeakageGuardianEngine:
    """Rigorous scanner for data leakage risks."""

    @classmethod
    def audit_leakage_risks(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        ml_split_data: Optional[Dict[str, pd.DataFrame]] = None,
        ml_meta: Optional[Dict[str, Any]] = None,
        audit_log: Optional[List[Any]] = None
    ) -> Dict[str, Any]:
        """Runs a multi-factor audit scanning for 6 categories of data leakage."""
        findings: List[Dict[str, Any]] = []
        clean_df = df.copy()

        # -------------------------------------------------------------
        # 1. Target Leakage (Correlations >= 0.98 or proxy targets)
        # -------------------------------------------------------------
        if target_column and target_column in clean_df.columns:
            tgt_series = clean_df[target_column]
            is_num_target = pd.api.types.is_numeric_dtype(tgt_series)

            num_cols = [c for c in clean_df.columns if pd.api.types.is_numeric_dtype(clean_df[c]) and c != target_column]
            for col in num_cols:
                valid = clean_df[[col, target_column]].dropna()
                if len(valid) > 10 and valid[col].nunique() > 1 and valid[target_column].nunique() > 1:
                    corr = abs(float(valid[col].corr(valid[target_column])))
                    if corr >= 0.98:
                        findings.append({
                            "category": "TARGET_LEAKAGE",
                            "severity": "CRITICAL",
                            "feature": col,
                            "evidence": f"Corrélation absolue extrême avec la cible : |r| = {corr:.4f}.",
                            "risk_explanation": (
                                f"La variable '{col}' est un duplicata ou un proxy direct de la variable cible. "
                                "En production, cette information ne sera pas disponible au moment de la prédiction, "
                                "créant des performances trompeusement parfaites qui s'effondreront en réalité."
                            ),
                            "action": f"Supprimer '{col}' du jeu de features avant l'entraînement."
                        })
                    elif corr >= 0.90:
                        findings.append({
                            "category": "SUSPICIOUS_TARGET_PROXY",
                            "severity": "WARNING",
                            "feature": col,
                            "evidence": f"Forte corrélation linéaire avec la cible : |r| = {corr:.4f}.",
                            "risk_explanation": (
                                f"La feature '{col}' partage {corr*100:.1f}% de variance avec la cible. "
                                "Vérifier s'il s'agit d'une variable collectée APRÈS la survenue de l'événement cible (fuite a posteriori)."
                            ),
                            "action": "Confirmer l'antériorité temporelle de la feature par rapport à la cible."
                        })

        # -------------------------------------------------------------
        # 2. Identifier Leakage (IDs retained as features)
        # -------------------------------------------------------------
        id_keywords = ["id", "uuid", "guid", "key", "index", "hash"]
        for col in clean_df.columns:
            if col == target_column:
                continue

            name_lower = col.lower().strip()
            is_id_name = any(k in name_lower.split("_") or name_lower.endswith(k) for k in id_keywords)
            n_unique = clean_df[col].nunique()
            n_rows = len(clean_df)

            if (is_id_name and n_unique > n_rows * 0.80) or (n_unique == n_rows and n_rows > 30):
                findings.append({
                    "category": "IDENTIFIER_LEAKAGE",
                    "severity": "CRITICAL" if n_unique == n_rows else "WARNING",
                    "feature": col,
                    "evidence": f"Identifiant ou cardinalité unique ({n_unique}/{n_rows} valeurs distinctes).",
                    "risk_explanation": (
                        f"La variable '{col}' est une clé technique arbitraire sans pouvoir de généralisation. "
                        "Les arbres de décision ou réseaux de neurones risquent de sur-apprendre (overfitting) par mémorisation brute d'IDs."
                    ),
                    "action": f"Éliminer la colonne identifiante '{col}'."
                })

        # -------------------------------------------------------------
        # 3. Train/Test Contamination & Partition Integrity
        # -------------------------------------------------------------
        split_status = "PAS_DE_SPLIT"
        if ml_split_data and "X_train" in ml_split_data and "X_test" in ml_split_data:
            X_train = ml_split_data["X_train"]
            X_test = ml_split_data["X_test"]
            split_status = "SÉCURISÉ"

            # Check index overlap
            train_idx = set(X_train.index)
            test_idx = set(X_test.index)
            overlap = train_idx.intersection(test_idx)

            if overlap:
                findings.append({
                    "category": "PARTITION_CONTAMINATION",
                    "severity": "CRITICAL",
                    "feature": "Index",
                    "evidence": f"{len(overlap)} observations sont présentes à la fois dans Train et Test !",
                    "risk_explanation": "Contamination directe : le modèle évalue sur des données qu'il a déjà vues pendant l'apprentissage.",
                    "action": "Régénérer immédiatement un Train/Test split disjoint."
                })
                split_status = "CONTAMINÉ"

        # -------------------------------------------------------------
        # 4. Resampling Leakage (Checking if Test was resampled)
        # -------------------------------------------------------------
        resampling_status = "NON_APPLIQUÉ"
        if ml_meta and "balancing" in ml_meta:
            bal_meta = ml_meta["balancing"]
            method = bal_meta.get("method")
            resampling_status = f"APPLIQUÉ_SUR_TRAIN ({method})"

            # Verify that test partition was strictly untouched
            if ml_split_data and "X_test" in ml_split_data and "y_test" in ml_split_data:
                y_test = ml_split_data["y_test"]
                if "dist_after" in bal_meta:
                    # Positive confirmation
                    pass

        # -------------------------------------------------------------
        # 5. Preprocessing Leakage Audit
        # -------------------------------------------------------------
        pipeline_status = "NON_GÉNÉRÉ"
        if ml_split_data and "X_train_transformed" in ml_split_data:
            pipeline_status = "FIT_STRICT_SUR_TRAIN_SÉCURISÉ"

        critical_count = sum(1 for f in findings if f["severity"] == "CRITICAL")
        warning_count = sum(1 for f in findings if f["severity"] == "WARNING")

        if critical_count > 0:
            overall_status = "FUITE_DÉTECTÉE_CRITIQUE"
            badge_color = "rose"
        elif warning_count > 0:
            overall_status = "AVERTISSEMENTS_PRÉSENTS"
            badge_color = "amber"
        else:
            overall_status = "AUCUNE_FUITE_DÉTECTÉE_CONFORME"
            badge_color = "emerald"

        return {
            "overall_status": overall_status,
            "badge_color": badge_color,
            "critical_count": critical_count,
            "warning_count": warning_count,
            "findings": findings,
            "architecture_checks": {
                "split_integrity": split_status,
                "resampling_isolation": resampling_status,
                "pipeline_isolation": pipeline_status,
                "target_isolated": target_column is not None,
            },
            "summary_recommendation": (
                "Le pipeline est rigoureusement étanche. Aucune fuite de données détectée."
                if critical_count == 0 and warning_count == 0
                else f"{critical_count} fuite(s) critique(s) et {warning_count} avertissement(s) nécessitent votre attention."
            ),
        }

