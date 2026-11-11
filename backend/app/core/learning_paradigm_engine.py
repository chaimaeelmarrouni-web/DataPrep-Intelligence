"""Learning Paradigm Intelligence Engine.

Automatically determines whether a dataset is best suited for:
1. Supervised Learning:
   - Binary Classification
   - Multiclass Classification
   - Regression
2. Unsupervised Learning:
   - Clustering
   - Dimensionality Reduction
   - Anomaly Detection

Ranks candidate target columns using an explainable, multi-factor scoring methodology:
- Name heuristics (weight 0.25)
- Column position (weight 0.15)
- Non-identifier penalty/reward (weight 0.25)
- Cardinality & distribution suitability (weight 0.25)
- Missingness penalty (weight 0.10)
"""
from enum import Enum
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from app.core.semantic_classifier import SemanticType

class LearningParadigm(str, Enum):
    SUPERVISED_CLASSIFICATION = "SUPERVISED_CLASSIFICATION"
    SUPERVISED_REGRESSION = "SUPERVISED_REGRESSION"
    UNSUPERVISED = "UNSUPERVISED"

class SubTask(str, Enum):
    BINARY_CLASSIFICATION = "BINARY_CLASSIFICATION"
    MULTICLASS_CLASSIFICATION = "MULTICLASS_CLASSIFICATION"
    REGRESSION = "REGRESSION"
    CLUSTERING = "CLUSTERING"
    DIMENSIONALITY_REDUCTION = "DIMENSIONALITY_REDUCTION"
    ANOMALY_DETECTION = "ANOMALY_DETECTION"

# Common semantic clues in feature names
CLASSIFICATION_KEYWORDS = [
    "target", "label", "class", "outcome", "status", "churn", "fraud", "default",
    "is_", "has_", "flag", "result", "category", "risk", "survived", "decision", "approved"
]

REGRESSION_KEYWORDS = [
    "price", "cost", "salary", "revenue", "amount", "sales", "fare", "score",
    "rating", "value", "rate", "distance", "time", "duration", "total", "weight", "age"
]

IDENTIFIER_KEYWORDS = [
    "id", "uuid", "guid", "code", "index", "hash", "key", "number", "ssn", "isbn"
]

class LearningParadigmEngine:
    """Intelligent analyzer for learning paradigm and candidate target ranking."""

    @classmethod
    def score_candidate_target(
        cls,
        col_name: str,
        series: pd.Series,
        col_idx: int,
        total_cols: int,
        semantic_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """Calculates an explainable target score [0.0 - 1.0] with granular evidence breakdown."""
        name_lower = col_name.lower().strip()
        n_rows = len(series)
        clean = series.dropna()
        n_valid = len(clean)
        n_unique = clean.nunique() if n_valid > 0 else 0
        missing_pct = (n_rows - n_valid) / n_rows if n_rows > 0 else 1.0

        evidence: List[Dict[str, Any]] = []
        score = 0.0

        # 1. Identifier check (Hard penalty)
        is_id_by_name = any(k in name_lower.split("_") or name_lower.endswith(k) for k in IDENTIFIER_KEYWORDS)
        is_float_continuous = pd.api.types.is_float_dtype(clean) and (clean % 1 != 0).any()
        is_unique_id = (n_unique >= n_rows * 0.95 and n_rows > 30 and not is_float_continuous) or semantic_type == SemanticType.IDENTIFIER.value
        if is_id_by_name or is_unique_id:
            evidence.append({
                "factor": "IDENTIFIER_PENALTY",
                "weight": -0.50,
                "detail": f"Identifiant ou cardinalité quasi-unique ({n_unique}/{n_rows})."
            })
            score -= 0.50
        else:
            evidence.append({
                "factor": "NON_IDENTIFIER",
                "weight": +0.20,
                "detail": "Variable non-identifiante adaptée comme cible."
            })
            score += 0.20

        # 2. Name Heuristics
        matched_class_kw = [k for k in CLASSIFICATION_KEYWORDS if k in name_lower]
        matched_reg_kw = [k for k in REGRESSION_KEYWORDS if k in name_lower]

        if matched_class_kw:
            evidence.append({
                "factor": "NAME_CLASSIFICATION_HINT",
                "weight": +0.30,
                "detail": f"Nom évocateur de classification ('{matched_class_kw[0]}')."
            })
            score += 0.30
        elif matched_reg_kw:
            evidence.append({
                "factor": "NAME_REGRESSION_HINT",
                "weight": +0.30,
                "detail": f"Nom évocateur de régression ('{matched_reg_kw[0]}')."
            })
            score += 0.30

        # 3. Position Heuristic (Last column convention in ML datasets)
        if col_idx == total_cols - 1 and total_cols > 1:
            evidence.append({
                "factor": "POSITION_CONVENTION",
                "weight": +0.20,
                "detail": "Dernière colonne du jeu de données (convention fréquente ML)."
            })
            score += 0.20
        elif col_idx == 0 and total_cols > 1:
            evidence.append({
                "factor": "FIRST_COLUMN_POSITION",
                "weight": +0.05,
                "detail": "Première colonne du tableau."
            })
            score += 0.05

        # 4. Cardinality & Distribution suitability
        is_numeric = pd.api.types.is_numeric_dtype(clean) and not pd.api.types.is_bool_dtype(clean)
        inferred_subtask = SubTask.BINARY_CLASSIFICATION

        if n_unique == 2:
            score += 0.25
            inferred_subtask = SubTask.BINARY_CLASSIFICATION
            evidence.append({
                "factor": "BINARY_DISTRIBUTION",
                "weight": +0.25,
                "detail": f"Distribution binaire stricte ({n_unique} classes distinctes)."
            })
        elif not is_numeric and 2 < n_unique <= 20:
            score += 0.20
            inferred_subtask = SubTask.MULTICLASS_CLASSIFICATION
            evidence.append({
                "factor": "MULTICLASS_CATEGORICAL",
                "weight": +0.20,
                "detail": f"Variable catégorielle discrète avec {n_unique} classes."
            })
        elif is_numeric:
            if 2 < n_unique <= 10 and (clean % 1 == 0).all():
                score += 0.15
                inferred_subtask = SubTask.MULTICLASS_CLASSIFICATION
                evidence.append({
                    "factor": "DISCRETE_NUMERIC_CLASSES",
                    "weight": +0.15,
                    "detail": f"Variable numérique entière avec {n_unique} niveaux discrets."
                })
            elif n_unique > 15:
                score += 0.20
                inferred_subtask = SubTask.REGRESSION
                evidence.append({
                    "factor": "CONTINUOUS_NUMERIC_SPREAD",
                    "weight": +0.20,
                    "detail": f"Distribution quantitative continue avec {n_unique} valeurs uniques."
                })

        # 5. Missingness penalty
        if missing_pct > 0.40:
            penalty = -0.30
            evidence.append({
                "factor": "HIGH_MISSINGNESS_PENALTY",
                "weight": penalty,
                "detail": f"Taux élevé de valeurs manquantes ({missing_pct * 100:.1f}%)."
            })
            score += penalty
        elif missing_pct == 0:
            evidence.append({
                "factor": "ZERO_MISSING_BONUS",
                "weight": +0.05,
                "detail": "Aucune valeur manquante."
            })
            score += 0.05

        final_score = max(0.0, min(1.0, round(score, 3)))

        return {
            "column": col_name,
            "target_score": final_score,
            "suggested_subtask": inferred_subtask.value,
            "suggested_paradigm": (
                LearningParadigm.SUPERVISED_REGRESSION.value
                if inferred_subtask == SubTask.REGRESSION
                else LearningParadigm.SUPERVISED_CLASSIFICATION.value
            ),
            "unique_count": n_unique,
            "missing_pct": round(missing_pct * 100, 2),
            "dtype": str(series.dtype),
            "evidence": evidence,
        }

    @classmethod
    def analyze_dataset(
        cls,
        df: pd.DataFrame,
        classifications: Optional[Dict[str, Dict[str, Any]]] = None,
        user_target: Optional[str] = None,
        user_paradigm: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Full dataset diagnosis for learning paradigm:
        - Ranks all candidate target columns
        - Recommends best paradigm (Supervised vs Unsupervised)
        - Highlights ambiguities and explains rationale
        """
        if df.empty:
            return {
                "recommended_paradigm": LearningParadigm.UNSUPERVISED.value,
                "recommended_subtask": SubTask.CLUSTERING.value,
                "recommended_target": None,
                "confidence": 0.0,
                "candidate_targets": [],
                "rationale": "Le jeu de données est vide.",
                "is_unsupervised_recommended": True,
            }

        total_cols = len(df.columns)
        candidate_scores: List[Dict[str, Any]] = []

        for idx, col in enumerate(df.columns):
            stype = classifications.get(col, {}).get("semantic_type") if classifications else None
            score_data = cls.score_candidate_target(
                col_name=col,
                series=df[col],
                col_idx=idx,
                total_cols=total_cols,
                semantic_type=stype
            )
            candidate_scores.append(score_data)

        # Sort candidate targets descending by score
        candidate_scores.sort(key=lambda x: x["target_score"], reverse=True)

        best_candidate = candidate_scores[0] if candidate_scores else None
        best_score = best_candidate["target_score"] if best_candidate else 0.0

        # Target selection logic
        effective_target = user_target if user_target and user_target in df.columns else None
        if not effective_target and best_candidate and best_score >= 0.45:
            effective_target = best_candidate["column"]

        # Paradigm deduction
        if user_paradigm:
            effective_paradigm = user_paradigm
            effective_subtask = (
                best_candidate["suggested_subtask"]
                if best_candidate and user_paradigm != LearningParadigm.UNSUPERVISED.value
                else SubTask.CLUSTERING.value
            )
        elif effective_target:
            matched_cand = next((c for c in candidate_scores if c["column"] == effective_target), best_candidate)
            effective_paradigm = matched_cand["suggested_paradigm"]
            effective_subtask = matched_cand["suggested_subtask"]
        else:
            effective_paradigm = LearningParadigm.UNSUPERVISED.value
            effective_subtask = SubTask.CLUSTERING.value

        is_unsupervised = effective_paradigm == LearningParadigm.UNSUPERVISED.value

        # Rationale formulation
        if is_unsupervised:
            rationale = (
                "Aucune variable cible évidente n'a été détectée (score maximum < 0.45) "
                "ou mode non-supervisé explicitement sélectionné. "
                "Le pipeline s'oriente vers le clustering (K-Means, DBSCAN) ou la réduction de dimension (PCA)."
            )
            confidence = 0.85
        elif effective_subtask == SubTask.BINARY_CLASSIFICATION.value:
            rationale = (
                f"La variable cible '{effective_target}' présente 2 modalités distinctes. "
                "Problème identifié comme Classification Binaire (modèles Logistique, SVM, Random Forest, métriques ROC-AUC/F1)."
            )
            confidence = min(0.98, best_score + 0.15)
        elif effective_subtask == SubTask.MULTICLASS_CLASSIFICATION.value:
            rationale = (
                f"La variable cible '{effective_target}' possède plusieurs classes distinctes. "
                "Problème identifié comme Classification Multiclasse (Stratification recommandée, métriques macro-F1/LogLoss)."
            )
            confidence = min(0.95, best_score + 0.10)
        else:
            rationale = (
                f"La variable cible '{effective_target}' est continue et quantitative. "
                "Problème identifié comme Régression supervisée (métriques RMSE, MAE, R², aucun rééquilibrage de classes requis)."
            )
            confidence = min(0.95, best_score + 0.10)

        return {
            "recommended_paradigm": effective_paradigm,
            "recommended_subtask": effective_subtask,
            "recommended_target": effective_target,
            "confidence": round(confidence, 2),
            "rationale": rationale,
            "is_unsupervised_recommended": is_unsupervised,
            "candidate_targets": candidate_scores,
            "active_target": effective_target,
            "active_paradigm": effective_paradigm,
            "total_features": total_cols,
        }

