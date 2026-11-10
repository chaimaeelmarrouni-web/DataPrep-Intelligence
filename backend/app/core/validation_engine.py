"""Final ML Validation Checklist Engine."""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

class ValidationEngine:
    """Performs rigorous post-transformation validation for supervised ML readiness."""

    @classmethod
    def validate_ml_readiness(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Runs comprehensive checks on the dataset:
        1. No remaining missing values
        2. All feature columns are numeric
        3. No constant / zero-variance features
        4. Target column presence and integrity
        5. Minimum sample count check
        """
        checks: List[Dict[str, Any]] = []
        is_ready = True

        features_df = df.drop(columns=[target_column]) if (target_column and target_column in df.columns) else df

        # Check 1: Missing values in features
        n_missing_features = int(features_df.isna().sum().sum())
        if n_missing_features == 0:
            checks.append({
                "id": "CHECK_NAN_FEATURES",
                "name": "Valeurs Manquantes dans les Features (X)",
                "status": "PASS",
                "message": "Aucune valeur manquante détectée dans les variables explicatives.",
                "details": "0 NaN"
            })
        else:
            is_ready = False
            missing_cols = [c for c in features_df.columns if features_df[c].isna().any()]
            checks.append({
                "id": "CHECK_NAN_FEATURES",
                "name": "Valeurs Manquantes dans les Features (X)",
                "status": "FAIL",
                "message": f"{n_missing_features} valeurs manquantes détectées dans {len(missing_cols)} colonne(s). Les algorithmes scikit-learn échoueront.",
                "details": f"Colonnes affectées : {missing_cols[:5]}"
            })

        # Check 2: Non-numeric columns in features
        non_numeric_cols = list(features_df.select_dtypes(exclude=[np.number, bool]).columns)
        if not non_numeric_cols:
            checks.append({
                "id": "CHECK_NUMERIC_FEATURES",
                "name": "Encodage Numérique des Features",
                "status": "PASS",
                "message": "100% des colonnes de features sont numériques ou booléennes.",
                "details": f"{len(features_df.columns)} colonnes prêtes pour le calcul matriciel"
            })
        else:
            is_ready = False
            checks.append({
                "id": "CHECK_NUMERIC_FEATURES",
                "name": "Encodage Numérique des Features",
                "status": "FAIL",
                "message": f"{len(non_numeric_cols)} colonne(s) non-numériques restantes. Un encodage (One-Hot ou Ordinal) est nécessaire.",
                "details": f"Colonnes non converties : {non_numeric_cols[:5]}"
            })

        # Check 3: Constant columns
        constant_cols = [c for c in features_df.columns if features_df[c].nunique(dropna=False) <= 1]
        if not constant_cols:
            checks.append({
                "id": "CHECK_CONSTANT_COLS",
                "name": "Variance des Variables",
                "status": "PASS",
                "message": "Aucune colonne constante (variance nulle) détectée.",
                "details": "Toutes les variables apportent une variabilité"
            })
        else:
            checks.append({
                "id": "CHECK_CONSTANT_COLS",
                "name": "Variance des Variables",
                "status": "WARNING",
                "message": f"{len(constant_cols)} colonne(s) avec variance nulle détectée(s). Recommandé de les supprimer.",
                "details": f"Colonnes constantes : {constant_cols[:5]}"
            })

        # Check 4: Target variable check (if designated)
        if target_column:
            if target_column not in df.columns:
                is_ready = False
                checks.append({
                    "id": "CHECK_TARGET",
                    "name": "Variable Cible (Target)",
                    "status": "FAIL",
                    "message": f"La variable cible désignée '{target_column}' est absente du dataset.",
                    "details": "Cible introuvable"
                })
            else:
                target_s = df[target_column]
                target_na = int(target_s.isna().sum())
                if target_na > 0:
                    is_ready = False
                    checks.append({
                        "id": "CHECK_TARGET",
                        "name": "Intégrité de la Cible (Target)",
                        "status": "FAIL",
                        "message": f"La cible '{target_column}' contient {target_na} valeurs manquantes.",
                        "details": "La cible ne doit contenir aucun NaN pour l'entraînement"
                    })
                else:
                    checks.append({
                        "id": "CHECK_TARGET",
                        "name": "Intégrité de la Cible (Target)",
                        "status": "PASS",
                        "message": f"Cible '{target_column}' valide sans valeur manquante ({target_s.nunique()} valeurs distinctes).",
                        "details": "Cible prête"
                    })

        # Check 5: Sufficient observations
        n_rows = len(df)
        if n_rows < 30:
            checks.append({
                "id": "CHECK_VOLUME",
                "name": "Volumétrie des Données",
                "status": "WARNING",
                "message": f"Dataset de petite taille ({n_rows} lignes). Risque de variance d'échantillonnage élevée.",
                "details": f"{n_rows} observations"
            })
        else:
            checks.append({
                "id": "CHECK_VOLUME",
                "name": "Volumétrie des Données",
                "status": "PASS",
                "message": f"Volumétrie adéquate ({n_rows} observations, {len(features_df.columns)} features).",
                "details": f"Ratio lignes/colonnes : {round(n_rows / max(1, len(features_df.columns)), 1)}"
            })

        return {
            "is_ml_ready": is_ready,
            "overall_status": "READY" if is_ready else "NOT_READY",
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c["status"] == "PASS"),
            "warning_checks": sum(1 for c in checks if c["status"] == "WARNING"),
            "failed_checks": sum(1 for c in checks if c["status"] == "FAIL"),
            "checks": checks
        }
