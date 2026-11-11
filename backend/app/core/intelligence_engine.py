"""DataPrep Intelligence Engine — Central Diagnostic Synthesizer.

Synthesizes data profiling, learning paradigm, quality issues, feature statistics,
and ML preparation constraints into 8-part structured recommendations:
1. Problem: Identifies the root issue
2. Numerical Evidence: Empirical metrics computed on the dataset
3. Reasoning: Logical deduction based on data science principles
4. Proposed Solution: Exact transformation or method to execute
5. Scientific Justification: Academic/statistical rationale for the defense
6. Expected Impact: Quantifiable improvements (variance, skew, completeness)
7. Limitations: Boundary conditions and trade-offs
8. Alternatives: Secondary viable approaches with pros/cons
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

class IntelligenceEngine:
    """Produces comprehensive, 8-part explainable recommendations."""

    @classmethod
    def synthesize_diagnostics(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        learning_paradigm: Optional[str] = None,
        quality_issues: Optional[List[Dict[str, Any]]] = None,
        classifications: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """Generates deep, explainable diagnoses adhering to the strict 8-part contract."""
        diagnoses: List[Dict[str, Any]] = []
        n_rows, n_cols = df.shape

        # -------------------------------------------------------------
        # Diagnostic 1: Missing Values
        # -------------------------------------------------------------
        missing_s = df.isna().sum()
        cols_with_na = [c for c in df.columns if missing_s[c] > 0]
        if cols_with_na:
            tot_na = int(missing_s.sum())
            pct_na = round((tot_na / (n_rows * n_cols)) * 100, 2)
            first_col = cols_with_na[0]
            col_na_cnt = int(missing_s[first_col])
            col_na_pct = round((col_na_cnt / n_rows) * 100, 2)

            is_numeric = pd.api.types.is_numeric_dtype(df[first_col])
            proposed_method = "Imputation par la Médiane" if is_numeric else "Imputation par le Mode"

            diagnoses.append({
                "id": "DIAG_MISSING_DATA",
                "category": "COMPLÉTUDE",
                "severity": "CRITICAL" if pct_na > 15 else "WARNING",
                "feature": first_col,
                "problem": f"Valeurs manquantes présentes dans {len(cols_with_na)} variable(s), notamment '{first_col}'.",
                "numerical_evidence": f"{col_na_cnt} cellules manquantes ({col_na_pct}%) dans '{first_col}', total dataset : {tot_na} ({pct_na}%).",
                "reasoning": (
                    "La majorité des estimateurs statistiques et modèles de Machine Learning supervisés "
                    "(SVM, Régressions, Réseaux de neurones) ne tolèrent pas les valeurs NaN et lèvent une exception à l'entraînement."
                ),
                "proposed_solution": f"{proposed_method} sur la variable '{first_col}'.",
                "scientific_justification": (
                    "Pour une variable numérique, la médiane minimise la perte absolue (L1 loss) et reste insensible "
                    "aux valeurs aberrantes, évitant ainsi le déplacement artificiel du centre de gravité de la distribution."
                ),
                "expected_impact": f"Restauration de 100% de complétude sur '{first_col}' sans perte de lignes.",
                "limitations": "Réduit artificiellement la variance empirique de la variable.",
                "alternatives": [
                    {"method": "KNN Imputation (k=5)", "tradeoff": "Préserve les corrélations multivariées mais complexité O(N²)."},
                    {"method": "Suppression des lignes (Drop rows)", "tradeoff": "Évite toute estimation mais réduit l'échantillon d'apprentissage."}
                ]
            })

        # -------------------------------------------------------------
        # Diagnostic 2: Outliers and Skewness
        # -------------------------------------------------------------
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target_column]
        for col in num_cols:
            vals = df[col].dropna()
            if len(vals) > 20:
                skew = float(vals.skew())
                q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
                iqr = q75 - q25
                outliers = int(((vals < q25 - 1.5 * iqr) | (vals > q75 + 1.5 * iqr)).sum())

                if outliers > 0 and (outliers / len(vals)) > 0.03:
                    out_pct = round((outliers / len(vals)) * 100, 2)
                    diagnoses.append({
                        "id": f"DIAG_OUTLIER_{col}",
                        "category": "STABILITÉ_DISTRIBUTION",
                        "severity": "WARNING",
                        "feature": col,
                        "problem": f"Présence significative de valeurs atypiques (outliers) dans '{col}'.",
                        "numerical_evidence": f"{outliers} observations atypiques identifiées ({out_pct}%), Skewness = {skew:.2f}, IQR = {iqr:.2f}.",
                        "reasoning": (
                            f"L'asymétrie prononcée et les valeurs extrêmes tirent la moyenne empirique et déforment "
                            "les estimateurs basés sur les moindres carrés ordinaires (OLS) ou les distances euclidiennes."
                        ),
                        "proposed_solution": f"Winsorisation IQR (1.5x) ou transformation de puissance Yeo-Johnson.",
                        "scientific_justification": (
                            "La Winsorisation remplace les valeurs au-delà des clôtures de Tukey par les bornes Q25 - 1.5*IQR "
                            "et Q75 + 1.5*IQR, limitant l'influence des queues de distribution sans détruire d'échantillons."
                        ),
                        "expected_impact": f"Réduction de l'asymétrie de {skew:.2f} vers une plage acceptable [-1, 1] et variance stabilisée.",
                        "limitations": "Modifie la valeur exacte des observations extrêmes.",
                        "alternatives": [
                            {"method": "RobustScaler", "tradeoff": "Normalise par la médiane et l'IQR sans altérer les valeurs brutes."},
                            {"method": "Log1p transform", "tradeoff": "Efficace uniquement si toutes les valeurs sont strictement positives."}
                        ]
                    })
                    break  # Keep first representative outlier issue

        # -------------------------------------------------------------
        # Diagnostic 3: Class Imbalance
        # -------------------------------------------------------------
        if target_column and target_column in df.columns:
            tgt = df[target_column].dropna()
            is_classif = (not pd.api.types.is_float_dtype(tgt) or tgt.nunique() <= 10) and tgt.nunique() >= 2
            if is_classif:
                counts = tgt.value_counts()
                ratio = float(counts.iloc[0] / counts.iloc[-1])
                if ratio >= 2.5:
                    diagnoses.append({
                        "id": "DIAG_CLASS_IMBALANCE",
                        "category": "DÉSÉQUILIBRE_CIBLE",
                        "severity": "CRITICAL" if ratio >= 5.0 else "WARNING",
                        "feature": target_column,
                        "problem": f"Déséquilibre sévère entre classes dans la variable cible '{target_column}'.",
                        "numerical_evidence": f"Ratio Majoritaire/Minoritaire de {ratio:.1f}:1. Classe '{counts.index[0]}' : {counts.iloc[0]} obs, Classe '{counts.index[-1]}' : {counts.iloc[-1]} obs.",
                        "reasoning": (
                            "Un modèle entraîné sur un jeu asymétrique optimise la précision globale (Accuracy) "
                            "en prédisant systématiquement la classe majoritaire, causant un rappel (Recall) quasi-nul sur la classe rare d'intérêt."
                        ),
                        "proposed_solution": "Application de SMOTE (k=5, sampling_strategy=1.0) dans le Data Balancing Lab.",
                        "scientific_justification": (
                            "SMOTE génère des exemples minoritaires synthétiques par interpolation k-NN dans l'espace des features "
                            "`x_new = x_i + λ(x_j - x_i)`, évitant le sur-apprentissage propre à la duplication simple (ROS)."
                        ),
                        "expected_impact": f"Équilibre des effectifs à parité (1:1) sur le jeu Train et amélioration de la métrique F1-Score/AUC.",
                        "limitations": "Doit être appliqué STRICTEMENT après le Train/Test split pour éviter toute fuite de données.",
                        "alternatives": [
                            {"method": "Random Under-Sampling (RUS)", "tradeoff": "Rapide mais entraîne une perte d'observations majoritaires."},
                            {"method": "Class Weights (pondération des pertes)", "tradeoff": "Pondère la fonction de coût sans modifier les données."}
                        ]
                    })

        # -------------------------------------------------------------
        # Diagnostic 4: Multicollinearity
        # -------------------------------------------------------------
        if len(num_cols) >= 2:
            corr = df[num_cols].corr().abs()
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    r_val = float(corr.iloc[i, j])
                    if r_val >= 0.90:
                        c_i, c_j = num_cols[i], num_cols[j]
                        diagnoses.append({
                            "id": f"DIAG_COLLINEAR_{c_i}_{c_j}",
                            "category": "COLINÉARITÉ",
                            "severity": "WARNING",
                            "feature": f"{c_i} & {c_j}",
                            "problem": f"Multicolinéarité critique entre '{c_i}' et '{c_j}'.",
                            "numerical_evidence": f"Coefficient de corrélation linéaire de Pearson |r| = {r_val:.4f}.",
                            "reasoning": (
                                "Deux variables fortement colinéaires partagent la même variance prédictive, "
                                "ce qui déstabilise l'inversion de la matrice de covariance (X'X)⁻¹ et gonfle la variance des coefficients (VIF élevé)."
                            ),
                            "proposed_solution": f"Supprimer l'une des deux variables redondantes via le Feature Selection Studio.",
                            "scientific_justification": (
                                "Éliminer la feature la moins corrélée avec la cible améliore l'interprétabilité des coefficients "
                                "sans perdre de pouvoir explicatif global."
                            ),
                            "expected_impact": "Stabilisation des estimateurs et réduction de la dimensionnalité.",
                            "limitations": "Supprime une variable observable du domaine métier.",
                            "alternatives": [
                                {"method": "ACP / PCA", "tradeoff": "Synthétise en composantes principales orthogonales au détriment de l'explicabilité directe."},
                                {"method": "Régularisation Ridge (L2)", "tradeoff": "Pénalise la norme L2 des coefficients pour contrôler la colinéarité."}
                            ]
                        })
                        break
                if len(diagnoses) >= 4:
                    break

        return diagnoses
