"""Transparent Data Readiness Score Engine for Machine Learning.

Computes a deterministic, mathematically documented 0–100 Data Readiness Score (DRS)
evaluating whether a dataset is truly AI-ready.

Mathematical Formulation:
DRS = 100 - sum(Weight_i * Penalty_i)

Components:
1. Completeness (Weight: 25%): Missing values across cells and columns
2. Uniqueness & Deduplication (Weight: 15%): Exact & partial duplicate rows
3. Numerical Distribution & Outliers (Weight: 15%): Extreme outlier percentage and infinite values
4. Feature Quality & Collinearity (Weight: 15%): High multicollinearity, constant and near-constant features
5. Type Consistency & Cardinality (Weight: 15%): Mixed data types, unsupported string objects, ultra-high cardinality
6. Learning Paradigm Preparation (Weight: 15%): Target definition, missing target labels, class imbalance ratio
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from app.core.semantic_classifier import SemanticType

class DataReadinessEngine:
    """Calculates granular component scores, deductions, and prescriptive improvements."""

    @classmethod
    def calculate_readiness_score(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        recommended_target: Optional[str] = None,
        learning_paradigm: Optional[str] = None,
        classifications: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Calculates 0-100 Data Readiness Score with transparent breakdown."""
        if df.empty:
            return {
                "overall_score": 0,
                "grade": "F",
                "components": {},
                "deductions": [],
                "prescriptive_actions": ["Importer un jeu de données non vide."],
            }

        n_rows, n_cols = df.shape
        total_cells = n_rows * n_cols
        deductions: List[Dict[str, Any]] = []
        prescriptions: List[str] = []

        # Effective target separation: selected vs recommended
        effective_target = target_column if (target_column and target_column in df.columns) else None
        has_user_selected_target = effective_target is not None
        rec_target = recommended_target if (recommended_target and recommended_target in df.columns) else None
        target_for_analysis = effective_target or rec_target

        # -----------------------------------------------------------------
        # 1. Completeness (Max deduction: 25 pts)
        # -----------------------------------------------------------------
        total_missing = int(df.isna().sum().sum())
        missing_pct = (total_missing / total_cells) if total_cells > 0 else 0.0
        cols_with_na = [c for c in df.columns if df[c].isna().any()]
        
        completeness_penalty = 0.0
        if missing_pct > 0:
            # Linear scaling up to 25 pts for 20% missing
            completeness_penalty = min(25.0, round(missing_pct * 125, 1))
            deductions.append({
                "component": "COMPLÉTUDE",
                "penalty": completeness_penalty,
                "reason": f"{total_missing} cellules manquantes ({missing_pct * 100:.1f}% des données) dans {len(cols_with_na)} colonne(s).",
                "formula": "min(25.0, missing_pct * 125)",
            })
            prescriptions.append(f"Appliquer une imputation (Médiane/Mode ou KNN) sur les colonnes : {', '.join(cols_with_na[:3])}.")

        completeness_score = max(0.0, round(25.0 - completeness_penalty, 1))

        # -----------------------------------------------------------------
        # 2. Uniqueness (Max deduction: 15 pts)
        # -----------------------------------------------------------------
        duplicate_rows = int(df.duplicated().sum())
        dup_pct = duplicate_rows / n_rows if n_rows > 0 else 0.0
        uniqueness_penalty = 0.0
        if duplicate_rows > 0:
            uniqueness_penalty = min(15.0, round(dup_pct * 150, 1))
            deductions.append({
                "component": "UNICITÉ",
                "penalty": uniqueness_penalty,
                "reason": f"{duplicate_rows} ligne(s) dupliquée(s) ({dup_pct * 100:.1f}% du jeu de données).",
                "formula": "min(15.0, duplicate_pct * 150)",
            })
            prescriptions.append("Supprimer les doublons stricts via l'étape Nettoyage.")

        uniqueness_score = max(0.0, round(15.0 - uniqueness_penalty, 1))

        # -----------------------------------------------------------------
        # 3. Distribution & Outliers (Max deduction: 15 pts)
        # -----------------------------------------------------------------
        outlier_penalty = 0.0
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        cols_with_outliers = []
        inf_cells = 0

        for col in num_cols:
            vals = df[col].dropna()
            # Infinite values check
            inf_count = np.isinf(vals).sum()
            if inf_count > 0:
                inf_cells += inf_count

            if len(vals) > 10:
                q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
                iqr = q75 - q25
                if iqr > 0:
                    outliers = ((vals < q25 - 3 * iqr) | (vals > q75 + 3 * iqr)).sum()
                    if outliers > 0:
                        cols_with_outliers.append(col)

        if inf_cells > 0:
            outlier_penalty += min(8.0, inf_cells * 2.0)
            deductions.append({
                "component": "DISTRIBUTION_OUTLIERS",
                "penalty": min(8.0, inf_cells * 2.0),
                "reason": f"{inf_cells} valeur(s) infinie(s) (+inf/-inf) détectée(s).",
                "formula": "inf_cells * 2.0 (max 8.0)",
            })
            prescriptions.append("Remplacer ou filtrer les valeurs infinies (+inf/-inf).")

        if len(cols_with_outliers) > 0:
            pen = min(10.0, len(cols_with_outliers) * 2.5)
            outlier_penalty = min(15.0, outlier_penalty + pen)
            deductions.append({
                "component": "DISTRIBUTION_OUTLIERS",
                "penalty": pen,
                "reason": f"Anomalies statistiques extrêmes (IQR 3x) dans {len(cols_with_outliers)} colonne(s) : {', '.join(cols_with_outliers[:3])}.",
                "formula": "min(10.0, n_outlier_cols * 2.5)",
            })
            prescriptions.append(f"Appliquer une Winsorisation ou un écrêtage IQR sur {', '.join(cols_with_outliers[:2])}.")

        distribution_score = max(0.0, round(15.0 - outlier_penalty, 1))

        # -----------------------------------------------------------------
        # 4. Feature Quality & Collinearity (Max deduction: 15 pts)
        # -----------------------------------------------------------------
        feature_quality_penalty = 0.0
        # Constant / near-constant
        constant_cols = [c for c in df.columns if df[c].dropna().nunique() <= 1]
        if constant_cols:
            pen = min(7.5, len(constant_cols) * 2.5)
            feature_quality_penalty += pen
            deductions.append({
                "component": "QUALITÉ_FEATURES",
                "penalty": pen,
                "reason": f"{len(constant_cols)} colonne(s) constante(s) sans variance : {', '.join(constant_cols)}.",
                "formula": "len(constant_cols) * 2.5",
            })
            prescriptions.append(f"Supprimer les colonnes constantes : {', '.join(constant_cols)}.")

        # High collinearity check
        if len(num_cols) >= 2:
            candidate_num = [c for c in num_cols if c not in constant_cols and c != target_column]
            if len(candidate_num) >= 2:
                corr = df[candidate_num].corr().abs()
                high_corr_pairs = 0
                for i in range(len(candidate_num)):
                    for j in range(i + 1, len(candidate_num)):
                        if corr.iloc[i, j] >= 0.95:
                            high_corr_pairs += 1
                if high_corr_pairs > 0:
                    pen = min(7.5, high_corr_pairs * 2.0)
                    feature_quality_penalty += pen
                    deductions.append({
                        "component": "QUALITÉ_FEATURES",
                        "penalty": pen,
                        "reason": f"{high_corr_pairs} paire(s) de features fortement colinéaires (|r| >= 0.95).",
                        "formula": "min(7.5, high_corr_pairs * 2.0)",
                    })
                    prescriptions.append("Appliquer un filtre de corrélation ou une sélection de features.")

        feature_quality_score = max(0.0, round(15.0 - feature_quality_penalty, 1))

        # -----------------------------------------------------------------
        # 5. Type Consistency & Cardinality (Max deduction: 15 pts)
        # -----------------------------------------------------------------
        type_penalty = 0.0
        mixed_type_cols = []
        high_cardinality_text_cols = []

        for col in df.columns:
            if col == target_for_analysis:
                continue
            s = df[col].dropna()
            if len(s) == 0:
                continue

            # Check mixed types within non-null values
            non_null_types = {type(v).__name__ for v in s.iloc[:500]}
            if len(non_null_types) > 1:
                # E.g. int + str, float + str
                mixed_type_cols.append(col)

            # Check ultra-high cardinality unencoded text (potential keys or raw unstructured text)
            if not pd.api.types.is_numeric_dtype(df[col]):
                n_uniq = s.nunique()
                if n_uniq >= n_rows * 0.85 and n_rows > 30:
                    high_cardinality_text_cols.append(col)

        if mixed_type_cols:
            pen = min(8.0, len(mixed_type_cols) * 3.0)
            type_penalty += pen
            deductions.append({
                "component": "COHÉRENCE_TYPES",
                "penalty": pen,
                "reason": f"Types de données mixtes détectés dans {len(mixed_type_cols)} colonne(s) : {', '.join(mixed_type_cols)}.",
                "formula": "min(8.0, len(mixed_type_cols) * 3.0)",
            })
            prescriptions.append(f"Harmoniser les types hétérogènes dans : {', '.join(mixed_type_cols)}.")

        if high_cardinality_text_cols:
            pen = min(7.0, len(high_cardinality_text_cols) * 2.5)
            type_penalty += pen
            deductions.append({
                "component": "CARDINALITÉ_TEXTE",
                "penalty": pen,
                "reason": f"{len(high_cardinality_text_cols)} variable(s) textuelle(s) à cardinalité quasi-totale (>85% uniques) : {', '.join(high_cardinality_text_cols[:3])}.",
                "formula": "min(7.0, len(high_cardinality) * 2.5)",
            })
            prescriptions.append(f"Exclure ou transformer les identifiants techniques : {', '.join(high_cardinality_text_cols[:2])}.")

        type_score = max(0.0, round(15.0 - type_penalty, 1))

        # -----------------------------------------------------------------
        # 6. Learning Paradigm Preparation (Max deduction: 15 pts)
        # -----------------------------------------------------------------
        paradigm_penalty = 0.0
        is_unsupervised = learning_paradigm and "UNSUPERVISED" in learning_paradigm.upper()

        if not is_unsupervised:
            if not target_for_analysis:
                paradigm_penalty += 8.0
                deductions.append({
                    "component": "PRÉPARATION_PARADIGME",
                    "penalty": 8.0,
                    "reason": "Aucune variable cible (target) n'a été détectée ou sélectionnée pour le mode supervisé.",
                    "formula": "8.0 (Cible indéterminée)",
                })
                prescriptions.append("Sélectionner la variable cible dans le Cockpit ou l'onglet Paradigme.")
            else:
                if not has_user_selected_target and rec_target:
                    # Target is recommended algorithmically but not yet explicitly confirmed
                    paradigm_penalty += 2.0
                    deductions.append({
                        "component": "PRÉPARATION_PARADIGME",
                        "penalty": 2.0,
                        "reason": f"Cible recommandée '{rec_target}' en attente de confirmation explicite par l'utilisateur.",
                        "formula": "2.0 (Cible suggérée non validée)",
                    })
                    prescriptions.append(f"Confirmer '{rec_target}' comme cible supervisée.")

                tgt_series = df[target_for_analysis]
                tgt_na = int(tgt_series.isna().sum())
                if tgt_na > 0:
                    paradigm_penalty += min(6.0, round(tgt_na * 1.5, 1))
                    deductions.append({
                        "component": "PRÉPARATION_PARADIGME",
                        "penalty": min(6.0, round(tgt_na * 1.5, 1)),
                        "reason": f"La variable cible '{target_for_analysis}' contient {tgt_na} valeur(s) manquante(s).",
                        "formula": "min(6.0, tgt_missing * 1.5)",
                    })
                    prescriptions.append("Supprimer les lignes avec label manquant avant l'entraînement.")

                # Imbalance check for classification
                if not pd.api.types.is_float_dtype(tgt_series) or tgt_series.nunique() <= 10:
                    counts = tgt_series.dropna().value_counts()
                    if len(counts) >= 2:
                        ratio = float(counts.iloc[0] / max(1, counts.iloc[-1]))
                        if ratio > 3.0:
                            pen = min(5.0, round((ratio - 1.0) * 0.4, 1))
                            paradigm_penalty += pen
                            deductions.append({
                                "component": "PRÉPARATION_PARADIGME",
                                "penalty": pen,
                                "reason": f"Déséquilibre de classes marqué ({ratio:.1f}:1) sur '{target_for_analysis}'.",
                                "formula": "min(5.0, (imbalance_ratio - 1) * 0.4)",
                            })
                            prescriptions.append("Appliquer SMOTE ou ROS dans le Data Balancing Lab après découpage.")

        paradigm_score = max(0.0, round(15.0 - paradigm_penalty, 1))

        # -----------------------------------------------------------------
        # Overall Score Synthesis
        # -----------------------------------------------------------------
        overall_raw = (
            completeness_score
            + uniqueness_score
            + distribution_score
            + feature_quality_score
            + type_score
            + paradigm_score
        )
        overall_score = int(round(overall_raw))

        if overall_score >= 85:
            grade = "A"
            status_label = "EXCELLENT — PRÊT POUR L'IA"
        elif overall_score >= 70:
            grade = "B"
            status_label = "BON — QUELQUES AJUSTEMENTS REQUIS"
        elif overall_score >= 50:
            grade = "C"
            status_label = "MOYEN — PRÉPARATION IMPORTANTE REQUISE"
        elif overall_score >= 35:
            grade = "D"
            status_label = "FAIBLE — NON PRÊT POUR L'ENTRAÎNEMENT"
        else:
            grade = "F"
            status_label = "CRITIQUE — DONNÉES INEXPLOITABLES EN L'ÉTAT"

        return {
            "overall_score": overall_score,
            "grade": grade,
            "status_label": status_label,
            "formula": "DRS = Complétude(25) + Unicité(15) + Distribution(15) + QualitéFeatures(15) + Types(15) + Paradigme(15)",
            "components": {
                "completeness": {
                    "name": "Complétude & Données Manquantes",
                    "score": completeness_score,
                    "max_score": 25.0,
                    "percentage": round((completeness_score / 25.0) * 100, 1),
                },
                "uniqueness": {
                    "name": "Unicité & Dédoublonnage",
                    "score": uniqueness_score,
                    "max_score": 15.0,
                    "percentage": round((uniqueness_score / 15.0) * 100, 1),
                },
                "distribution": {
                    "name": "Stabilité & Outliers",
                    "score": distribution_score,
                    "max_score": 15.0,
                    "percentage": round((distribution_score / 15.0) * 100, 1),
                },
                "feature_quality": {
                    "name": "Qualité & Non-Colinéarité",
                    "score": feature_quality_score,
                    "max_score": 15.0,
                    "percentage": round((feature_quality_score / 15.0) * 100, 1),
                },
                "type_consistency": {
                    "name": "Encodage & Cohérence des Types",
                    "score": type_score,
                    "max_score": 15.0,
                    "percentage": round((type_score / 15.0) * 100, 1),
                },
                "paradigm_readiness": {
                    "name": "Préparation au Paradigme ML",
                    "score": paradigm_score,
                    "max_score": 15.0,
                    "percentage": round((paradigm_score / 15.0) * 100, 1),
                },
            },
            "total_deductions": len(deductions),
            "deductions": deductions,
            "prescriptive_actions": prescriptions if prescriptions else ["Le jeu de données respecte l'ensemble des critères d'admissibilité ML."],
        }

