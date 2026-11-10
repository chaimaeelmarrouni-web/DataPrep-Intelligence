"""Explainable Statistical Recommendation Engine."""
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from app.core.semantic_classifier import SemanticType

class RecommendationEngine:
    """Provides statistically rigorous, explainable preprocessing recommendations for every feature."""

    @classmethod
    def recommend_for_column(
        cls,
        series: pd.Series,
        col_name: str,
        semantic_type: str,
        n_total_rows: int
    ) -> Dict[str, Any]:
        """Generates tailored recommendations for missing values, outliers, scaling, and encoding."""
        clean_s = series.dropna()
        n_clean = len(clean_s)
        n_missing = int(series.isna().sum())
        missing_pct = (n_missing / n_total_rows) * 100 if n_total_rows > 0 else 0
        n_unique = int(clean_s.nunique())

        rec: Dict[str, Any] = {
            "column": col_name,
            "semantic_type": semantic_type,
            "missing_pct": round(missing_pct, 2),
            "cleaning_recommendation": None,
            "outlier_recommendation": None,
            "transformation_recommendation": None,
        }

        # ------------------------------------------------------------------
        # 1. Missing Values Treatment Recommendation
        # ------------------------------------------------------------------
        if missing_pct == 0:
            rec["cleaning_recommendation"] = {
                "action": "NONE",
                "method": "KEEP",
                "recommended": True,
                "title": "Aucune valeur manquante",
                "rationale": "La colonne est 100% complète. Aucun traitement d'imputation n'est requis.",
                "alternatives": []
            }
        elif missing_pct > 60.0:
            rec["cleaning_recommendation"] = {
                "action": "DROP_COLUMN",
                "method": "DROP_COLUMN",
                "recommended": True,
                "title": f"Suppression de la colonne ({missing_pct:.1f}% de NaN)",
                "rationale": f"Avec plus de 60% de données manquantes ({n_missing}/{n_total_rows}), imputer cette variable introduirait un biais statistique important et un signal artificiel trompeur pour le modèle.",
                "alternatives": [
                    {"method": "IMPUTE_CONSTANT", "title": "Imputer par une valeur sentinelle (-999 ou 'Manquant')", "pros": "Préserve la colonne", "cons": "Risque d'apprentissage de bruit"}
                ]
            }
        else:
            # Under 60% missing: choose optimal imputation
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                skewness = float(clean_s.skew()) if n_clean > 2 else 0.0
                q25, q75 = clean_s.quantile(0.25), clean_s.quantile(0.75)
                has_outliers = (clean_s < q25 - 1.5 * (q75 - q25)).any() or (clean_s > q75 + 1.5 * (q75 - q25)).any()

                if abs(skewness) > 1.0 or has_outliers:
                    rec["cleaning_recommendation"] = {
                        "action": "IMPUTE",
                        "method": "IMPUTE_MEDIAN",
                        "recommended": True,
                        "title": "Imputation par la Médiane",
                        "rationale": f"La distribution présente une asymétrie notable (skewness = {skewness:.2f}) et/ou des valeurs aberrantes. La médiane est un estimateur robuste (Breakdown point de 50%), insensible aux extrêmes, contrairement à la moyenne.",
                        "alternatives": [
                            {"method": "IMPUTE_KNN", "title": "KNN Imputer (K-Plus Proches Voisins)", "pros": "Préserve les corrélations multivariées", "cons": "Coût de calcul plus élevé"},
                            {"method": "IMPUTE_MEAN", "title": "Imputation par la Moyenne", "pros": "Conserve la moyenne globale", "cons": "Sensible aux valeurs aberrantes"},
                            {"method": "DROP_ROWS", "title": "Supprimer les lignes incomplètes", "pros": "Données 100% réelles", "cons": f"Perte de {n_missing} observations"}
                        ]
                    }
                else:
                    rec["cleaning_recommendation"] = {
                        "action": "IMPUTE",
                        "method": "IMPUTE_MEAN",
                        "recommended": True,
                        "title": "Imputation par la Moyenne",
                        "rationale": f"La distribution est symétrique (skewness = {skewness:.2f}) sans valeurs extrêmes dominantes. L'imputation par la moyenne préserve la moyenne de l'échantillon sans déformer l'espérance mathématique.",
                        "alternatives": [
                            {"method": "IMPUTE_MEDIAN", "title": "Imputation par la Médiane", "pros": "Sécurité supplémentaire", "cons": "Légère altération si symétrique"},
                            {"method": "IMPUTE_KNN", "title": "KNN Imputer", "pros": "Exploite les relations entre variables", "cons": "Plus lent à calculer"}
                        ]
                    }
            else:
                # Categorical / string
                rec["cleaning_recommendation"] = {
                    "action": "IMPUTE",
                    "method": "IMPUTE_MODE",
                    "recommended": True,
                    "title": "Imputation par le Mode (Valeur la plus fréquente)",
                    "rationale": f"Pour une variable catégorielle, le mode attribue la classe la plus probable. La valeur la plus courante est '{clean_s.mode().iloc[0] if not clean_s.empty else ''}'.",
                    "alternatives": [
                        {"method": "EXPLICIT_CATEGORY", "title": "Créer une catégorie 'Inconnu' / 'Missing'", "pros": "Permet au modèle d'apprendre que la donnée manquait", "cons": "Ajoute une modalité supplémentaire"},
                        {"method": "DROP_ROWS", "title": "Supprimer les lignes", "pros": "Aucune valeur inférée", "cons": f"Perte de {n_missing} lignes"}
                    ]
                }

        # ------------------------------------------------------------------
        # 2. Outlier Treatment Recommendation (Numericals only)
        # ------------------------------------------------------------------
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) and n_clean > 10:
            q25, q75 = clean_s.quantile(0.25), clean_s.quantile(0.75)
            iqr = q75 - q25
            low_iqr = q25 - 1.5 * iqr
            high_iqr = q75 + 1.5 * iqr
            outlier_mask = (clean_s < low_iqr) | (clean_s > high_iqr)
            n_outliers = int(outlier_mask.sum())
            outlier_pct = (n_outliers / n_clean) * 100 if n_clean > 0 else 0

            if n_outliers == 0:
                rec["outlier_recommendation"] = {
                    "action": "NONE",
                    "method": "KEEP",
                    "title": "Aucune valeur aberrante détectée",
                    "rationale": "Toutes les observations se situent à l'intérieur des clôtures IQR 1.5x.",
                    "alternatives": []
                }
            elif outlier_pct > 8.0:
                # High proportion of outliers -> probably heavy tail, winsorize or robust scale
                rec["outlier_recommendation"] = {
                    "action": "WINSORIZE",
                    "method": "WINSORIZE_IQR",
                    "title": f"Winsorisation (Écrêtage aux bornes IQR) — {n_outliers} valeurs ({outlier_pct:.1f}%)",
                    "rationale": f"Un taux élevé de valeurs extrêmes ({outlier_pct:.1f}%) suggère une distribution à queue lourde. La winsorisation ramène les extrêmes aux percentiles bornes sans perdre de lignes de données.",
                    "alternatives": [
                        {"method": "KEEP_AND_SCALE", "title": "Conserver avec RobustScaler", "pros": "Préserve l'intégralité du signal brut", "cons": "Les extrêmes restent dans la plage"},
                        {"method": "FILTER_ROWS", "title": "Supprimer les lignes avec outliers", "pros": "Nettoyage radical", "cons": f"Perte critique de {n_outliers} lignes"}
                    ]
                }
            else:
                # Moderate outliers
                rec["outlier_recommendation"] = {
                    "action": "WINSORIZE",
                    "method": "WINSORIZE_IQR",
                    "title": f"Winsorisation modérée ({n_outliers} valeurs identifiées)",
                    "rationale": "Écrête les points isolés au-delà de 1.5x l'IQR pour stabiliser l'apprentissage des modèles linéaires et à base de gradients.",
                    "alternatives": [
                        {"method": "FLAG_OUTLIERS", "title": "Ajouter un flag binaire 'is_outlier'", "pros": "Conserve l'information d'anomalie", "cons": "Ajoute une colonne"},
                        {"method": "FILTER_ROWS", "title": "Supprimer les lignes", "pros": "Élimine le bruit", "cons": f"Supprime {n_outliers} observations"}
                    ]
                }

        # ------------------------------------------------------------------
        # 3. Transformation / Scaling / Encoding Recommendation
        # ------------------------------------------------------------------
        if semantic_type == SemanticType.CONSTANT.value:
            rec["transformation_recommendation"] = {
                "action": "DROP_COLUMN",
                "method": "DROP_COLUMN",
                "title": "Suppression recommandée",
                "rationale": "Colonne constante sans variance. N'apporte aucun pouvoir prédictif.",
                "alternatives": []
            }
        elif semantic_type == SemanticType.IDENTIFIER.value:
            rec["transformation_recommendation"] = {
                "action": "DROP_COLUMN",
                "method": "DROP_COLUMN",
                "title": "Exclusion recommandée (Identifiant / Clé)",
                "rationale": "Les identifiants uniques mènent au surapprentissage (overfitting) immédiat si conservés en entrée des modèles.",
                "alternatives": []
            }
        elif semantic_type in [SemanticType.CATEGORICAL_NOMINAL.value, SemanticType.BINARY.value, SemanticType.BOOLEAN.value]:
            if n_unique <= 10:
                rec["transformation_recommendation"] = {
                    "action": "ENCODE",
                    "method": "ONE_HOT_ENCODE",
                    "title": f"One-Hot Encoding ({n_unique} modalités)",
                    "rationale": f"Cardinalité modérée ({n_unique} classes). Le One-Hot Encoding évite d'imposer un ordre arbitraire non fondé entre les catégories nominales.",
                    "alternatives": [
                        {"method": "ORDINAL_ENCODE", "title": "Ordinal Encoding", "pros": "Une seule colonne numérique", "cons": "Introduit une relation d'ordre factice"}
                    ]
                }
            else:
                rec["transformation_recommendation"] = {
                    "action": "ENCODE",
                    "method": "ORDINAL_ENCODE",
                    "title": f"Ordinal Encoding ({n_unique} modalités — Cardinalité Élevée)",
                    "rationale": f"Avec {n_unique} valeurs distinctes, le One-Hot Encoding produirait une matrice trop creuse (curse of dimensionality). L'Ordinal Encoding est plus économe.",
                    "alternatives": [
                        {"method": "TOP_K_OHE", "title": "One-Hot sur le Top-5 + modalité 'Autre'", "pros": "Isole les classes majoritaires", "cons": "Regroupe les classes rares"}
                    ]
                }
        elif semantic_type == SemanticType.CATEGORICAL_ORDINAL.value:
            rec["transformation_recommendation"] = {
                "action": "ENCODE",
                "method": "ORDINAL_ENCODE",
                "title": "Ordinal Encoding avec ordre personnalisé",
                "rationale": "Variable qualitative ordonnée. Encoder selon l'échelle logique (ex. Low=0, Medium=1, High=2) permet de préserver la hiérarchie pour le modèle.",
                "alternatives": [
                    {"method": "ONE_HOT_ENCODE", "title": "One-Hot Encoding", "pros": "Pas d'hypothèse linéaire d'espacement", "cons": "Perd la notion d'ordre"}
                ]
            }
        elif semantic_type == SemanticType.DATETIME.value:
            rec["transformation_recommendation"] = {
                "action": "EXTRACT_DATETIME",
                "method": "EXTRACT_DATETIME",
                "title": "Extraction des Composantes Temporelles",
                "rationale": "Les modèles ML ne traitent pas directement les timestamps. Extraire Année, Mois, Jour, Jour de la semaine, et Heure capture la saisonnalité.",
                "alternatives": [
                    {"method": "DROP_COLUMN", "title": "Supprimer la date", "pros": "Simple", "cons": "Perte de signal temporel"}
                ]
            }
        elif semantic_type in [SemanticType.NUMERICAL_CONTINUOUS.value, SemanticType.NUMERICAL_DISCRETE.value]:
            skewness = float(clean_s.skew()) if n_clean > 2 else 0.0
            min_val = float(clean_s.min()) if n_clean > 0 else 0.0

            if skewness > 1.2 and min_val >= 0:
                rec["transformation_recommendation"] = {
                    "action": "TRANSFORM_AND_SCALE",
                    "method": "LOG1P_AND_STANDARD",
                    "title": f"Transformation log1p + StandardScaler (Asymétrie = {skewness:.2f})",
                    "rationale": f"Distribution fortement étalée vers la droite (skewness positive). La transformation log(1 + x) réduit l'asymétrie, rapproche la distribution d'une gaussienne et stabilise la variance.",
                    "alternatives": [
                        {"method": "ROBUST_SCALER", "title": "RobustScaler direct (Médiane / IQR)", "pros": "Insensible aux queues lourdes", "cons": "Ne symétrise pas la distribution"},
                        {"method": "STANDARD_SCALER", "title": "StandardScaler direct", "pros": "Standardise moyenne 0 et écart-type 1", "cons": "Déformé par les valeurs très élevées"}
                    ]
                }
            elif abs(skewness) > 1.0:
                rec["transformation_recommendation"] = {
                    "action": "SCALE",
                    "method": "ROBUST_SCALER",
                    "title": "RobustScaler (Centrage Médiane, Échelle IQR)",
                    "rationale": f"La distribution présente une asymétrie modérée (skewness = {skewness:.2f}). RobustScaler centre par rapport à la médiane et met à l'échelle selon l'IQR, évitant l'influence des queues de distribution.",
                    "alternatives": [
                        {"method": "STANDARD_SCALER", "title": "StandardScaler", "pros": "Moyenne nulle et variance unitaire", "cons": "Sensible aux valeurs atypiques"},
                        {"method": "MINMAX_SCALER", "title": "MinMaxScaler [0, 1]", "pros": "Idéal pour réseaux de neurones", "cons": "Compressé par les extrêmes"}
                    ]
                }
            else:
                rec["transformation_recommendation"] = {
                    "action": "SCALE",
                    "method": "STANDARD_SCALER",
                    "title": "StandardScaler (Z-Score Normalization)",
                    "rationale": "Distribution relativement symétrique. StandardScaler centre la moyenne à 0 et l'écart-type à 1, optimal pour la majorité des modèles (régression ridge/lasso, SVM, réseaux neuronaux).",
                    "alternatives": [
                        {"method": "MINMAX_SCALER", "title": "MinMaxScaler [0, 1]", "pros": "Borne strictement entre 0 et 1", "cons": "Modifie les distances absolues"},
                        {"method": "ROBUST_SCALER", "title": "RobustScaler", "pros": "Protection contre tout résidu", "cons": "Moyenne non strictement nulle"}
                    ]
                }

        return rec

    @classmethod
    def generate_all_recommendations(
        cls,
        df: pd.DataFrame,
        classifications: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generates the complete set of recommendations for the dataset."""
        n_rows = len(df)
        recs = {}
        for col in df.columns:
            stype = classifications.get(col, {}).get("semantic_type", SemanticType.CATEGORICAL_NOMINAL.value)
            recs[col] = cls.recommend_for_column(df[col], col, stype, n_rows)
        return recs
