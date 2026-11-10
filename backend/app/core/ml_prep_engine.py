"""Supervised Machine Learning Preparation and Leak-Free Dataset Splitting."""
from enum import Enum
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class ProblemType(str, Enum):
    BINARY_CLASSIFICATION = "BINARY_CLASSIFICATION"
    MULTICLASS_CLASSIFICATION = "MULTICLASS_CLASSIFICATION"
    REGRESSION = "REGRESSION"

class MLPrepEngine:
    """Prepares features and targets for supervised machine learning."""

    @classmethod
    def suggest_problem_type(cls, target_series: pd.Series) -> Dict[str, Any]:
        """Infers whether the prediction target is regression, binary or multiclass classification."""
        clean_target = target_series.dropna()
        n_unique = clean_target.nunique()

        if pd.api.types.is_numeric_dtype(clean_target) and not pd.api.types.is_bool_dtype(clean_target):
            if n_unique == 2:
                return {
                    "problem_type": ProblemType.BINARY_CLASSIFICATION.value,
                    "confidence": 0.95,
                    "rationale": f"Numeric target has exactly 2 unique values ({list(clean_target.unique())}).",
                    "n_classes": 2,
                }
            elif n_unique > 20 or (pd.api.types.is_float_dtype(clean_target) and (clean_target % 1 != 0).any()):
                return {
                    "problem_type": ProblemType.REGRESSION.value,
                    "confidence": 0.95,
                    "rationale": f"Continuous numeric target with {n_unique} unique quantitative values.",
                    "n_classes": None,
                }
            else:
                return {
                    "problem_type": ProblemType.MULTICLASS_CLASSIFICATION.value,
                    "confidence": 0.85,
                    "rationale": f"Discrete numeric target with {n_unique} distinct classes.",
                    "n_classes": n_unique,
                }
        else:
            if n_unique == 2:
                return {
                    "problem_type": ProblemType.BINARY_CLASSIFICATION.value,
                    "confidence": 0.99,
                    "rationale": f"Categorical/boolean target with 2 classes ({list(clean_target.unique())}).",
                    "n_classes": 2,
                }
            else:
                return {
                    "problem_type": ProblemType.MULTICLASS_CLASSIFICATION.value,
                    "confidence": 0.95,
                    "rationale": f"Categorical target with {n_unique} distinct classes.",
                    "n_classes": n_unique,
                }

    @classmethod
    def prepare_split(
        cls,
        df: pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True
    ) -> Dict[str, Any]:
        """
        Splits dataset into X_train, X_test, y_train, y_test.
        Guarantees that target is separated cleanly without data leakage.
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' is not in the dataset.")

        # Drop any rows where target is NaN (cannot train on missing labels)
        df_valid = df.dropna(subset=[target_column]).copy()
        dropped_target_na = len(df) - len(df_valid)

        X = df_valid.drop(columns=[target_column])
        y = df_valid[target_column]

        problem_info = cls.suggest_problem_type(y)
        stratify_array = None

        if stratify and problem_info["problem_type"] in [
            ProblemType.BINARY_CLASSIFICATION.value,
            ProblemType.MULTICLASS_CLASSIFICATION.value
        ]:
            # Verify each class has at least 2 members for stratification
            class_counts = y.value_counts()
            if (class_counts >= 2).all():
                stratify_array = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_array
        )

        return {
            "target_column": target_column,
            "problem_type": problem_info["problem_type"],
            "test_size": test_size,
            "random_state": random_state,
            "stratified": stratify_array is not None,
            "dropped_target_na": dropped_target_na,
            "shapes": {
                "X_train": list(X_train.shape),
                "X_test": list(X_test.shape),
                "y_train": list(y_train.shape),
                "y_test": list(y_test.shape),
            },
            "datasets": {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
            }
        }

    @classmethod
    def build_leakage_safe_preprocessor(
        cls,
        X_train: pd.DataFrame,
        numeric_strategy: str = "median",
        scaler_type: str = "standard",
        categorical_strategy: str = "most_frequent",
        handle_unknown: str = "ignore"
    ) -> Tuple[Any, pd.DataFrame]:
        """
        Builds a scikit-learn ColumnTransformer Pipeline, fit strictly on X_train.
        Avoids all data leakage by computing statistics (mean, median, scales, categories)
        exclusively on the training partition.
        """
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder

        num_cols = list(X_train.select_dtypes(include=[np.number]).columns)
        cat_cols = list(X_train.select_dtypes(exclude=[np.number]).columns)

        # Select scaler
        if scaler_type.lower() == "robust":
            scaler = RobustScaler()
        elif scaler_type.lower() == "minmax":
            scaler = MinMaxScaler()
        else:
            scaler = StandardScaler()

        transformers = []
        if num_cols:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy=numeric_strategy)),
                ("scaler", scaler)
            ])
            transformers.append(("numeric", num_pipe, num_cols))

        if cat_cols:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy=categorical_strategy)),
                ("encoder", OneHotEncoder(handle_unknown=handle_unknown, sparse_output=False))
            ])
            transformers.append(("categorical", cat_pipe, cat_cols))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        transformed_arr = preprocessor.fit_transform(X_train)

        # Build feature names
        feature_names = []
        if num_cols:
            feature_names.extend(num_cols)
        if cat_cols and hasattr(preprocessor.named_transformers_.get("categorical"), "named_steps"):
            encoder = preprocessor.named_transformers_["categorical"].named_steps.get("encoder")
            if encoder and hasattr(encoder, "get_feature_names_out"):
                cat_names = list(encoder.get_feature_names_out(cat_cols))
                feature_names.extend(cat_names)
            else:
                feature_names.extend([f"cat_{i}" for i in range(transformed_arr.shape[1] - len(num_cols))])

        if len(feature_names) != transformed_arr.shape[1]:
            feature_names = [f"feature_{i}" for i in range(transformed_arr.shape[1])]

        X_train_transformed = pd.DataFrame(transformed_arr, columns=feature_names, index=X_train.index)
        return preprocessor, X_train_transformed
