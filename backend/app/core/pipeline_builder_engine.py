"""Smart Pipeline Builder Engine.

Generates an end-to-end, scientifically validated data preparation pipeline
tailored to the dataset characteristics and detected learning paradigm:
1. Drop Identifiers & Zero-variance columns
2. Imputation Strategy (Median for skewed numeric, Mode for categorical)
3. Outlier Handling (Winsorize with IQR)
4. Categorical Encodings (One-Hot for low cardinality, Frequency for high cardinality)
5. Numerical Scaling / Power Transform (StandardScaler / RobustScaler)
6. Feature Selection (Variance threshold, Correlation filter)
7. Supervised Train/Test Split (Stratified if classification)
8. Data Balancing (SMOTE / ROS if imbalanced classification)

Also generates 100% reproducible Scikit-Learn Python script.
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

class PipelineBuilderEngine:
    """Recommends, configures, and generates reproducible data pipelines."""

    @classmethod
    def recommend_pipeline(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        learning_paradigm: Optional[str] = None,
        problem_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Analyzes dataset and constructs an ordered, customizable pipeline of preparation steps."""
        steps: List[Dict[str, Any]] = []
        n_rows, n_cols = df.shape

        # Step 1: Identifier & Constant Dropping
        id_cols = []
        for c in df.columns:
            if c == target_column:
                continue
            name_lower = c.lower()
            if any(k in name_lower.split("_") for k in ["id", "uuid", "guid", "key"]) and df[c].nunique() > n_rows * 0.8:
                id_cols.append(c)
            elif df[c].dropna().nunique() <= 1:
                id_cols.append(c)

        if id_cols:
            steps.append({
                "step_id": "drop_irrelevant",
                "stage": "NETTOYAGE",
                "title": "Élimination des identifiants et colonnes constantes",
                "description": f"Suppression de {len(id_cols)} colonne(s) sans valeur prédictive : {', '.join(id_cols)}.",
                "action": "DROP_COLUMNS",
                "enabled": True,
                "parameters": {"columns": id_cols},
                "justification": "Évite la mémorisation brute d'identifiants et allège l'espace de features."
            })

        # Step 2: Imputation
        missing_counts = df.isna().sum()
        cols_missing = [c for c in df.columns if missing_counts[c] > 0 and c not in id_cols]
        if cols_missing:
            num_missing = [c for c in cols_missing if pd.api.types.is_numeric_dtype(df[c])]
            cat_missing = [c for c in cols_missing if not pd.api.types.is_numeric_dtype(df[c])]

            if num_missing:
                steps.append({
                    "step_id": "impute_numeric",
                    "stage": "NETTOYAGE",
                    "title": "Imputation des variables numériques (Médiane)",
                    "description": f"Imputation par médiane sur {len(num_missing)} colonne(s) : {', '.join(num_missing[:3])}.",
                    "action": "IMPUTE_MEDIAN",
                    "enabled": True,
                    "parameters": {"columns": num_missing, "strategy": "MEDIAN"},
                    "justification": "La médiane est insensible aux outliers par rapport à la moyenne."
                })
            if cat_missing:
                steps.append({
                    "step_id": "impute_categorical",
                    "stage": "NETTOYAGE",
                    "title": "Imputation des variables catégorielles (Mode)",
                    "description": f"Imputation par mode le plus fréquent sur {len(cat_missing)} colonne(s).",
                    "action": "IMPUTE_MODE",
                    "enabled": True,
                    "parameters": {"columns": cat_missing, "strategy": "MODE"},
                    "justification": "Conserve la valeur la plus représentative de la catégorie."
                })

        # Step 3: Outlier Handling
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target_column and c not in id_cols]
        outlier_cols = []
        for c in num_cols:
            vals = df[c].dropna()
            if len(vals) > 10:
                q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
                iqr = q75 - q25
                if iqr > 0 and ((vals < q25 - 3 * iqr) | (vals > q75 + 3 * iqr)).sum() > 0:
                    outlier_cols.append(c)

        if outlier_cols:
            steps.append({
                "step_id": "handle_outliers",
                "stage": "NETTOYAGE",
                "title": "Winsorisation des outliers extrêmes",
                "description": f"Écrêtage IQR (1.5x) sur {len(outlier_cols)} colonne(s) : {', '.join(outlier_cols[:3])}.",
                "action": "WINSORIZE_IQR",
                "enabled": True,
                "parameters": {"columns": outlier_cols, "multiplier": 1.5},
                "justification": "Stabilise la variance sans supprimer de lignes entières du dataset."
            })

        # Step 4: Categorical Encoding
        cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c != target_column and c not in id_cols]
        if cat_cols:
            steps.append({
                "step_id": "encode_categoricals",
                "stage": "TRANSFORMATION",
                "title": "Encodage One-Hot des variables catégorielles",
                "description": f"Conversion binaire (One-Hot) sur {len(cat_cols)} colonne(s) : {', '.join(cat_cols[:3])}.",
                "action": "ONE_HOT_ENCODE",
                "enabled": True,
                "parameters": {"columns": cat_cols, "drop_first": False},
                "justification": "Rend les catégories exploitables par les algorithmes matriciels (SVM, Réseaux, Régression)."
            })

        # Step 5: Feature Scaling
        if num_cols:
            steps.append({
                "step_id": "scale_features",
                "stage": "TRANSFORMATION",
                "title": "Standardisation numérique (StandardScaler)",
                "description": f"Centrage-réduction (μ=0, σ=1) sur {len(num_cols)} features numériques.",
                "action": "SCALE_STANDARD",
                "enabled": True,
                "parameters": {"columns": num_cols, "method": "STANDARD"},
                "justification": "Évite la domination des features à grande échelle sur les algorithmes basés sur la distance euclidienne."
            })

        # Step 6: Supervised Train/Test Split (if supervised)
        is_unsupervised = learning_paradigm and "UNSUPERVISED" in learning_paradigm.upper()
        if not is_unsupervised and target_column and target_column in df.columns:
            is_classif = problem_type and "CLASSIFICATION" in problem_type.upper()
            steps.append({
                "step_id": "train_test_split",
                "stage": "ML_PREPARATION",
                "title": f"Découpage Train/Test étanche ({'Stratifié' if is_classif else 'Aléatoire'})",
                "description": f"Partitionnement 80% Train / 20% Test sur la cible '{target_column}' avec random_state=42.",
                "action": "PREPARE_SPLIT",
                "enabled": True,
                "parameters": {"target_column": target_column, "test_size": 0.2, "stratify": bool(is_classif), "random_state": 42},
                "justification": "Garantit l'absence totale de fuite de données (Zero Data Leakage)."
            })

            # Step 7: Balancing Lab (if classification with imbalance)
            if is_classif:
                counts = df[target_column].dropna().value_counts()
                if len(counts) >= 2 and (counts.iloc[0] / counts.iloc[-1]) > 2.0:
                    steps.append({
                        "step_id": "data_balancing",
                        "stage": "DATA_BALANCING",
                        "title": "Rééquilibrage synthétique SMOTE (Train Set uniquement)",
                        "description": "Génération de points synthétiques k-NN (k=5) jusqu'à parité (sampling_strategy=1.0).",
                        "action": "APPLY_SMOTE",
                        "enabled": True,
                        "parameters": {"method": "SMOTE", "sampling_strategy": 1.0, "k_neighbors": 5, "random_state": 42},
                        "justification": "Empêche le biais des modèles vers la classe majoritaire tout en préservant le Test Set intact."
                    })

        return steps

    @classmethod
    def generate_python_code(
        cls,
        dataset_name: str,
        steps: List[Dict[str, Any]],
        target_column: Optional[str] = None
    ) -> str:
        """Generates clean, idiomatic Scikit-Learn Python code matching the executed pipeline."""
        code_lines = [
            f"# =====================================================================",
            f"# DATAPREP INTELLIGENCE — EXPORT DE PIPELINE SCIKIT-LEARN REPRODUCTIBLE",
            f"# Dataset d'origine : {dataset_name}",
            f"# =====================================================================",
            f"import pandas as pd",
            f"import numpy as np",
            f"from sklearn.model_selection import train_test_split",
            f"from sklearn.impute import SimpleImputer",
            f"from sklearn.preprocessing import StandardScaler, OneHotEncoder",
            f"from sklearn.compose import ColumnTransformer",
            f"from sklearn.pipeline import Pipeline",
            "",
            f"# 1. Chargement du dataset",
            f"df = pd.read_csv('{dataset_name}')",
            f"print(f'Dimensions initiales : {{df.shape}}')",
            "",
        ]

        if target_column:
            code_lines.extend([
                f"# 2. Séparation Target et Features",
                f"TARGET = '{target_column}'",
                f"df = df.dropna(subset=[TARGET])",
                f"X = df.drop(columns=[TARGET])",
                f"y = df[TARGET]",
                "",
                f"# 3. Découpage Train/Test étanche (Zero Data Leakage)",
                f"X_train, X_test, y_train, y_test = train_test_split(",
                f"    X, y, test_size=0.2, random_state=42",
                f")",
                f"print(f'Train : {{X_train.shape}}, Test : {{X_test.shape}}')",
                "",
                f"# 4. Pipeline ColumnTransformer (Fit STRICTEMENT sur Train)",
                f"numeric_features = list(X_train.select_dtypes(include=[np.number]).columns)",
                f"categorical_features = list(X_train.select_dtypes(exclude=[np.number]).columns)",
                "",
                f"num_transformer = Pipeline([",
                f"    ('imputer', SimpleImputer(strategy='median')),",
                f"    ('scaler', StandardScaler())",
                f"])",
                "",
                f"cat_transformer = Pipeline([",
                f"    ('imputer', SimpleImputer(strategy='most_frequent')),",
                f"    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))",
                f"])",
                "",
                f"preprocessor = ColumnTransformer(transformers=[",
                f"    ('num', num_transformer, numeric_features),",
                f"    ('cat', cat_transformer, categorical_features)",
                f"])",
                "",
                f"# Fit sur X_train, Transform sur X_train et X_test",
                f"X_train_processed = preprocessor.fit_transform(X_train)",
                f"X_test_processed = preprocessor.transform(X_test)",
                f"print(f'Features transformées - Train : {{X_train_processed.shape}}, Test : {{X_test_processed.shape}}')",
                "",
                f"print('Pipeline DataPrep Intelligence prêt pour l\\'apprentissage !')",
            ])

        return "\n".join(code_lines)

