"""Encoding Studio Engine.

Production-grade, leakage-safe categorical encoding architecture for tabular machine learning.
Supports 9 encoding methodologies:
1. One-Hot Encoding (OHE)
2. Ordinal Encoding
3. Binary Encoding
4. Frequency / Count Encoding
5. Target / Mean Encoding (with K-Fold Cross-Fitting & m-estimate smoothing)
6. Feature Hashing Encoding (Murmur3 / MD5 hash trick with alternate sign)
7. Rare Label Encoding (Frequency threshold & Top-K grouping)
8. Leave-One-Out Encoding (with Gaussian noise & smoothing)
9. Label Encoding (with strict Target vs Feature separation)

Methodological Guarantees:
- Fit exclusively on Train; Transform on Validation/Test without refit.
- Out-of-fold Cross-Fitting for Target and Leave-One-Out to eliminate in-sample target leakage.
- Deterministic handling of unseen/unknown categories on inference/test sets.
- Target is never automatically encoded as a feature.
- Zero hardcoded dataset columns or dimensions.
"""
from typing import Dict, Any, List, Optional, Tuple, Union
import math
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder


class EncodingEngine:
    """Core computational and recommendation engine for categorical encoding."""

    # =========================================================================
    # 1. ONE-HOT ENCODING
    # =========================================================================
    @classmethod
    def fit_transform_one_hot(
        cls,
        df_train: pd.DataFrame,
        columns: List[str],
        df_test: Optional[pd.DataFrame] = None,
        drop_first: bool = False,
        prefix_sep: str = "_",
        handle_unknown: str = "ignore"
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """Fits OHE categories on df_train and transforms both df_train and df_test safely."""
        valid_cols = [c for c in columns if c in df_train.columns]
        if not valid_cols:
            raise ValueError("Aucune colonne valide fournie pour le One-Hot Encoding.")

        # Learn categories on train
        fitted_categories: Dict[str, List[str]] = {}
        for col in valid_cols:
            train_s = df_train[col].astype(str)
            cats = sorted(train_s.unique().tolist())
            if drop_first and len(cats) > 1:
                cats = cats[1:]
            fitted_categories[col] = cats

        def _transform_df(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            for col in valid_cols:
                cats = fitted_categories[col]
                s = df[col].astype(str)
                for cat in cats:
                    new_col_name = f"{col}{prefix_sep}{cat}"
                    df_out[new_col_name] = (s == cat).astype(int)
                df_out.drop(columns=[col], inplace=True)
            return df_out

        train_transformed = _transform_df(df_train)
        test_transformed = _transform_df(df_test) if df_test is not None else None

        new_cols = [c for c in train_transformed.columns if c not in df_train.columns]
        meta = {
            "method": "ONE_HOT",
            "source_columns": valid_cols,
            "new_columns_generated": new_cols,
            "n_new_columns": len(new_cols),
            "drop_first": drop_first,
            "fitted_categories": {k: len(v) for k, v in fitted_categories.items()}
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # 2. ORDINAL ENCODING
    # =========================================================================
    @classmethod
    def fit_transform_ordinal(
        cls,
        df_train: pd.DataFrame,
        column: str,
        df_test: Optional[pd.DataFrame] = None,
        categories_order: Optional[List[str]] = None,
        unknown_value: int = -1
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """Fits ordinal mapping on train and transforms train and test with unknown handling."""
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset.")

        s_train = df_train[column].astype(str)
        if categories_order:
            order = list(categories_order)
        else:
            order = sorted(s_train.unique().tolist())

        mapping = {val: idx for idx, val in enumerate(order)}

        def _apply(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            df_out[column] = df_out[column].astype(str).map(lambda v: mapping.get(v, unknown_value)).astype(int)
            return df_out

        train_transformed = _apply(df_train)
        test_transformed = _apply(df_test) if df_test is not None else None

        meta = {
            "method": "ORDINAL",
            "source_column": column,
            "categories_order": order,
            "unknown_value": unknown_value,
            "n_categories": len(order),
            "new_columns_generated": []
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # 3. BINARY ENCODING
    # =========================================================================
    @classmethod
    def fit_transform_binary(
        cls,
        df_train: pd.DataFrame,
        column: str,
        df_test: Optional[pd.DataFrame] = None,
        drop_original: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Binary Encoding: converts categories to integer indices (1 to K), then to binary digits.
        Produces ceil(log2(K + 1)) binary features.
        Unknown categories in test are mapped to 0 (all bits 0).
        """
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset.")

        unique_cats = sorted(df_train[column].dropna().astype(str).unique().tolist())
        k = len(unique_cats)
        if k == 0:
            raise ValueError(f"La colonne '{column}' ne contient aucune catégorie.")

        # Assign 1 to K for known categories; 0 is reserved for unknown / missing
        cat_to_int = {cat: idx + 1 for idx, cat in enumerate(unique_cats)}
        n_bits = max(1, math.ceil(math.log2(k + 1)))

        new_col_names = [f"{column}_bin_{b}" for b in range(n_bits)]

        def _encode_series(s: pd.Series) -> pd.DataFrame:
            ints = s.astype(str).map(lambda val: cat_to_int.get(val, 0)).values
            # Convert ints to bit array
            bit_matrix = np.zeros((len(ints), n_bits), dtype=int)
            for bit in range(n_bits):
                # bit 0 is the least significant bit, or MSB -> we use standard bit extraction
                bit_matrix[:, bit] = (ints >> (n_bits - 1 - bit)) & 1
            return pd.DataFrame(bit_matrix, columns=new_col_names, index=s.index)

        def _transform_df(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            bits_df = _encode_series(df_out[column])
            if drop_original:
                df_out.drop(columns=[column], inplace=True)
            return pd.concat([df_out, bits_df], axis=1)

        train_transformed = _transform_df(df_train)
        test_transformed = _transform_df(df_test) if df_test is not None else None

        meta = {
            "method": "BINARY",
            "source_column": column,
            "n_categories": k,
            "n_bits": n_bits,
            "new_columns_generated": new_col_names,
            "drop_original": drop_original
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # 4. FREQUENCY / COUNT ENCODING
    # =========================================================================
    @classmethod
    def fit_transform_frequency(
        cls,
        df_train: pd.DataFrame,
        columns: List[str],
        df_test: Optional[pd.DataFrame] = None,
        normalize: bool = True,
        drop_original: bool = False
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """Encodes high-cardinality features by their training relative frequency or count."""
        valid_cols = [c for c in columns if c in df_train.columns]
        if not valid_cols:
            raise ValueError("Aucune colonne valide fournie pour le Frequency Encoding.")

        freq_maps: Dict[str, Dict[str, float]] = {}
        for col in valid_cols:
            s = df_train[col].astype(str)
            val_counts = s.value_counts(normalize=normalize)
            freq_maps[col] = val_counts.to_dict()

        new_cols_generated = []

        def _apply(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            for col in valid_cols:
                mapping = freq_maps[col]
                new_col = f"{col}_freq" if not drop_original else col
                encoded_s = df_out[col].astype(str).map(mapping).fillna(0.0)
                if drop_original:
                    df_out[col] = encoded_s
                else:
                    df_out[new_col] = encoded_s
                    if new_col not in new_cols_generated:
                        new_cols_generated.append(new_col)
            return df_out

        train_transformed = _apply(df_train)
        test_transformed = _apply(df_test) if df_test is not None else None

        meta = {
            "method": "FREQUENCY",
            "source_columns": valid_cols,
            "normalize": normalize,
            "drop_original": drop_original,
            "new_columns_generated": new_cols_generated
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # 5. TARGET / MEAN ENCODING (Out-of-Fold with m-estimate smoothing)
    # =========================================================================
    @classmethod
    def fit_transform_target(
        cls,
        df_train: pd.DataFrame,
        column: str,
        target_column: str,
        df_test: Optional[pd.DataFrame] = None,
        n_splits: int = 5,
        smoothing: float = 10.0,
        drop_original: bool = False
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Anti-Leakage Target Encoding:
        - Train set: Out-of-Fold cross-fitting with K-Fold partitions and m-estimate smoothing:
          S_c = (n_c * mean_c + m * global_mean) / (n_c + m)
        - Test set: Encoded using full train category smoothed conditional means.
        - Test target is NEVER accessed or used during encoding.
        """
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset d'entraînement.")
        if target_column not in df_train.columns:
            raise ValueError(f"La colonne cible '{target_column}' n'existe pas dans le dataset d'entraînement.")
        if column == target_column:
            raise ValueError("La variable à encoder ne peut pas être la variable cible elle-même.")

        df_train_out = df_train.copy()
        y_train = pd.to_numeric(df_train_out[target_column], errors="coerce")
        if y_train.isna().all():
            raise ValueError("La variable cible doit contenir des valeurs numériques exploitables pour le Target Encoding.")

        global_mean = float(y_train.mean())
        new_col = f"{column}_target_encoded" if not drop_original else column

        # 1. Out-of-fold computation on Train
        df_train_out[new_col] = global_mean

        actual_splits = min(max(2, n_splits), len(df_train_out))
        kf = KFold(n_splits=actual_splits, shuffle=True, random_state=42)

        for train_idx, val_idx in kf.split(df_train_out):
            fold_train = df_train_out.iloc[train_idx]
            fold_y = y_train.iloc[train_idx]
            fold_cat = fold_train[column].astype(str)

            stats = pd.DataFrame({"cat": fold_cat, "y": fold_y}).groupby("cat")["y"].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
            fold_map = smoothed.to_dict()

            val_cats = df_train_out.iloc[val_idx][column].astype(str)
            df_train_out.iloc[val_idx, df_train_out.columns.get_loc(new_col)] = val_cats.map(fold_map).fillna(global_mean).values

        if drop_original and new_col != column:
            df_train_out.drop(columns=[column], inplace=True)

        # 2. Global mapping computed on full train to transform test
        full_cat = df_train[column].astype(str)
        full_stats = pd.DataFrame({"cat": full_cat, "y": y_train}).groupby("cat")["y"].agg(["count", "mean"])
        full_smoothed = (full_stats["count"] * full_stats["mean"] + smoothing * global_mean) / (full_stats["count"] + smoothing)
        global_cat_map = full_smoothed.to_dict()

        # 3. Transform Test set (without ever seeing y_test)
        test_transformed = None
        if df_test is not None:
            df_test_out = df_test.copy()
            test_cats = df_test_out[column].astype(str)
            df_test_out[new_col] = test_cats.map(global_cat_map).fillna(global_mean)
            if drop_original and new_col != column:
                df_test_out.drop(columns=[column], inplace=True)
            test_transformed = df_test_out

        meta = {
            "method": "TARGET",
            "source_column": column,
            "target_column": target_column,
            "created_column": new_col,
            "n_splits": actual_splits,
            "smoothing": smoothing,
            "global_mean": round(global_mean, 5),
            "leakage_protection": "K-Fold Out-of-fold Cross-Fitting & M-Estimate Smoothing",
            "new_columns_generated": [new_col] if not drop_original else []
        }
        return df_train_out, test_transformed, meta

    # =========================================================================
    # 6. FEATURE HASHING ENCODING (The Hash Trick)
    # =========================================================================
    @classmethod
    def fit_transform_hashing(
        cls,
        df_train: pd.DataFrame,
        column: str,
        df_test: Optional[pd.DataFrame] = None,
        n_features: int = 8,
        alternate_sign: bool = True,
        drop_original: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Feature Hashing (Hash Trick):
        Maps category strings into a fixed number of buckets modulo n_features using deterministic hashing.
        Alternate sign (Weinberger et al.) gives unbiased gradient estimates.
        """
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset.")
        if n_features < 2 or n_features > 512:
            raise ValueError("Le nombre de buckets de hashing (n_features) doit être compris entre 2 et 512.")

        hash_col_names = [f"{column}_hash_{i}" for i in range(n_features)]

        def _hash_token(val_str: str) -> Tuple[int, int]:
            # Deterministic MD5 hash to 64-bit int
            h = int(hashlib.md5(val_str.encode("utf-8")).hexdigest(), 16)
            bucket = h % n_features
            sign = 1 if ((h >> 16) & 1 == 0) or not alternate_sign else -1
            return bucket, sign

        def _encode_df(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            s = df_out[column].astype(str).values
            n_samples = len(s)
            matrix = np.zeros((n_samples, n_features), dtype=int)

            for i, val in enumerate(s):
                b, sign = _hash_token(val)
                matrix[i, b] += sign

            hashing_df = pd.DataFrame(matrix, columns=hash_col_names, index=df_out.index)
            if drop_original:
                df_out.drop(columns=[column], inplace=True)
            return pd.concat([df_out, hashing_df], axis=1)

        train_transformed = _encode_df(df_train)
        test_transformed = _encode_df(df_test) if df_test is not None else None

        meta = {
            "method": "HASHING",
            "source_column": column,
            "n_features": n_features,
            "alternate_sign": alternate_sign,
            "new_columns_generated": hash_col_names,
            "drop_original": drop_original
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # 7. RARE LABEL ENCODING (Top-K / Infrequent Category Grouping)
    # =========================================================================
    @classmethod
    def fit_transform_rare_label(
        cls,
        df_train: pd.DataFrame,
        column: str,
        df_test: Optional[pd.DataFrame] = None,
        mode: str = "frequency",  # 'frequency' or 'top_k'
        threshold: float = 0.02,  # Categories with freq < 2% grouped into 'Rare'
        top_k: int = 10,
        rare_label: str = "Rare"
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Rare Label Encoding:
        Identifies infrequent modalities on train and replaces them with a single label 'Rare'.
        On test, any modality not in frequent train categories is automatically mapped to 'Rare'.
        """
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset.")

        s_train = df_train[column].astype(str)
        counts = s_train.value_counts(normalize=True)

        if mode == "top_k":
            frequent_cats = set(counts.head(top_k).index.tolist())
        else:
            frequent_cats = set(counts[counts >= threshold].index.tolist())

        # If all categories or no category qualify, ensure at least the top category is retained
        if not frequent_cats:
            frequent_cats = {counts.index[0]}

        def _apply(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            df_out[column] = df_out[column].astype(str).map(
                lambda val: val if val in frequent_cats else rare_label
            )
            return df_out

        train_transformed = _apply(df_train)
        test_transformed = _apply(df_test) if df_test is not None else None

        rare_count_train = int((train_transformed[column] == rare_label).sum())
        meta = {
            "method": "RARE_LABEL",
            "source_column": column,
            "mode": mode,
            "threshold": threshold,
            "top_k": top_k,
            "rare_label": rare_label,
            "frequent_categories_count": len(frequent_cats),
            "rare_observations_train": rare_count_train,
            "rare_ratio_train": round(rare_count_train / len(df_train), 4),
            "new_columns_generated": []
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # 8. LEAVE-ONE-OUT ENCODING (LOO with Gaussian noise & smoothing)
    # =========================================================================
    @classmethod
    def fit_transform_leave_one_out(
        cls,
        df_train: pd.DataFrame,
        column: str,
        target_column: str,
        df_test: Optional[pd.DataFrame] = None,
        noise_level: float = 0.02,
        smoothing: float = 1.0,
        drop_original: bool = False
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Leave-One-Out Encoding (LOO):
        For row i in train: y_loo_i = (sum_{j in c, j != i}(y_j) + m * global_mean) / (n_c - 1 + m) + N(0, sigma)
        Prevents single-sample target memorization.
        On test: uses full category mean with smoothing.
        """
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset d'entraînement.")
        if target_column not in df_train.columns:
            raise ValueError(f"La colonne cible '{target_column}' n'existe pas dans le dataset d'entraînement.")
        if column == target_column:
            raise ValueError("La variable à encoder ne peut pas être la variable cible elle-même.")

        df_train_out = df_train.copy()
        y_train = pd.to_numeric(df_train_out[target_column], errors="coerce")
        if y_train.isna().all():
            raise ValueError("La variable cible doit contenir des valeurs numériques exploitables pour le Leave-One-Out.")

        global_mean = float(y_train.mean())
        y_std = float(y_train.std()) if len(y_train) > 1 and not np.isnan(y_train.std()) else 1.0
        new_col = f"{column}_loo_encoded" if not drop_original else column

        # Precompute sum and count per category on train
        cat_series = df_train_out[column].astype(str)
        stats = pd.DataFrame({"cat": cat_series, "y": y_train}).groupby("cat")["y"].agg(["count", "sum", "mean"])
        cat_sum = stats["sum"].to_dict()
        cat_count = stats["count"].to_dict()
        cat_mean = stats["mean"].to_dict()

        # Vectorized or row-wise LOO on train
        n_rows = len(df_train_out)
        encoded_vals = np.zeros(n_rows, dtype=float)

        np.random.seed(42)
        noise = np.random.normal(0, noise_level * y_std, size=n_rows) if noise_level > 0 else np.zeros(n_rows)

        cats_array = cat_series.values
        y_array = y_train.values

        for i in range(n_rows):
            cat = cats_array[i]
            y_i = y_array[i]
            c_cnt = cat_count.get(cat, 1)
            c_sum = cat_sum.get(cat, global_mean)

            if c_cnt > 1:
                loo_sum = c_sum - y_i
                loo_cnt = c_cnt - 1
                val = (loo_sum + smoothing * global_mean) / (loo_cnt + smoothing)
            else:
                # Single sample category -> fallback to global mean
                val = global_mean

            encoded_vals[i] = val + noise[i]

        df_train_out[new_col] = encoded_vals
        if drop_original and new_col != column:
            df_train_out.drop(columns=[column], inplace=True)

        # On test: uses smoothed full category mean (without LOO subtraction)
        test_transformed = None
        if df_test is not None:
            df_test_out = df_test.copy()
            test_cats = df_test_out[column].astype(str)
            test_smoothed = {
                cat: (cat_sum[cat] + smoothing * global_mean) / (cat_count[cat] + smoothing)
                for cat in cat_count
            }
            df_test_out[new_col] = test_cats.map(test_smoothed).fillna(global_mean)
            if drop_original and new_col != column:
                df_test_out.drop(columns=[column], inplace=True)
            test_transformed = df_test_out

        meta = {
            "method": "LEAVE_ONE_OUT",
            "source_column": column,
            "target_column": target_column,
            "created_column": new_col,
            "noise_level": noise_level,
            "smoothing": smoothing,
            "global_mean": round(global_mean, 5),
            "new_columns_generated": [new_col] if not drop_original else []
        }
        return df_train_out, test_transformed, meta

    # =========================================================================
    # 9. LABEL ENCODING (Strict Target vs Feature Distinction)
    # =========================================================================
    @classmethod
    def fit_transform_label(
        cls,
        df_train: pd.DataFrame,
        column: str,
        df_test: Optional[pd.DataFrame] = None,
        is_target: bool = False,
        drop_original: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Label Encoding:
        - If is_target=True: Encodes target labels (y) to integers 0, 1, ..., C-1.
          Does NOT create spurious feature columns; preserves target integrity.
        - If is_target=False: Encodes a predictor feature (X) to arbitrary integers.
          Logs explicit warning that linear models will assume an artificial metric distance.
        """
        if column not in df_train.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset.")

        s_train = df_train[column].astype(str)
        unique_labels = sorted(s_train.unique().tolist())
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}

        new_col = column if (drop_original or is_target) else f"{column}_label_encoded"

        def _apply(df: pd.DataFrame) -> pd.DataFrame:
            df_out = df.copy()
            df_out[new_col] = df_out[column].astype(str).map(lambda v: label_to_idx.get(v, -1)).astype(int)
            if drop_original and new_col != column:
                df_out.drop(columns=[column], inplace=True)
            return df_out

        train_transformed = _apply(df_train)
        test_transformed = _apply(df_test) if df_test is not None else None

        meta = {
            "method": "LABEL",
            "source_column": column,
            "is_target": is_target,
            "classes_mapping": label_to_idx,
            "n_classes": len(unique_labels),
            "created_column": new_col,
            "new_columns_generated": [new_col] if new_col != column else [],
            "warning": (
                "Encodage de variable explicative (Feature) : attribue des entiers arbitraires. "
                "Recommandé pour les modèles d'arbres (GBDT, Random Forest), mais déconseillé pour les modèles linéaires et réseaux."
                if not is_target else
                "Encodage de la Cible (Target y) : conforme aux standards scikit-learn (classes normalisées de 0 à C-1)."
            )
        }
        return train_transformed, test_transformed, meta

    # =========================================================================
    # INTELLIGENT METHOD RECOMMENDATION ANALYZER
    # =========================================================================
    @classmethod
    def recommend_encoding(
        cls,
        df: pd.DataFrame,
        column: str,
        target_column: Optional[str] = None,
        problem_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyzes column characteristics, cardinality, rare modalities, and problem context
        to recommend the optimal encoding method without forcing it.
        """
        if column not in df.columns:
            raise ValueError(f"La colonne '{column}' n'existe pas dans le dataset.")

        n_rows = len(df)
        s = df[column].dropna().astype(str)
        n_unique = s.nunique()
        cardinality_ratio = round(n_unique / max(1, n_rows), 4)

        # Value counts & rare categories (< 2% and < 5%)
        val_counts = s.value_counts(normalize=True)
        rare_2pct = (val_counts < 0.02).sum()
        rare_5pct = (val_counts < 0.05).sum()
        rare_2pct_ratio = round(float(val_counts[val_counts < 0.02].sum()), 4)

        has_target = bool(target_column and target_column in df.columns and target_column != column)
        is_target_col = bool(target_column and column == target_column)

        # Analyze each method
        assessment: Dict[str, Dict[str, Any]] = {}

        # 1. One-Hot
        if n_unique <= 2:
            ohe_status = "RECOMMENDED"
            ohe_reason = f"Excellente adéquation : binaire ({n_unique} modalités). Génère 1 ou 2 colonnes sans explosion de dimension."
        elif n_unique <= 10:
            ohe_status = "RECOMMENDED"
            ohe_reason = f"Idéal pour faible cardinalité ({n_unique} modalités). Évite d'introduire un ordre artificiel non fondé."
        elif n_unique <= 25:
            ohe_status = "ACCEPTABLE"
            ohe_reason = f"Acceptable mais commence à gonfler l'espace ({n_unique} colonnes). Envisager drop_first=True."
        else:
            ohe_status = "NOT_RECOMMENDED"
            ohe_reason = f"Déconseillé : forte cardinalité ({n_unique} modalités). Risque d'explosion dimensionnelle (curse of dimensionality) et matrice ultra-creuse."

        assessment["ONE_HOT"] = {
            "title": "One-Hot Encoding",
            "status": ohe_status,
            "generated_columns_estimate": n_unique,
            "reason": ohe_reason
        }

        # 2. Ordinal
        assessment["ORDINAL"] = {
            "title": "Ordinal Encoding",
            "status": "ACCEPTABLE" if not is_target_col else "FORBIDDEN",
            "generated_columns_estimate": 0,
            "reason": "Compact (1 seule colonne). À réserver aux variables possédant un ordre intrinsèque (ex: Faible, Moyen, Élevé). Ne jamais appliquer sans ordre réel."
        }

        # 3. Binary
        n_bits = math.ceil(math.log2(n_unique + 1)) if n_unique > 0 else 1
        if n_unique > 10 and n_unique <= 500:
            bin_status = "RECOMMENDED"
            bin_reason = f"Très recommandé pour moyenne/forte cardinalité ({n_unique} modalités). Compresse les catégories en seulement {n_bits} colonnes binaires sans supposer d'ordre."
        elif n_unique > 500:
            bin_status = "ACCEPTABLE"
            bin_reason = f"Compresse {n_unique} modalités en {n_bits} colonnes binaires. Très économe en mémoire."
        else:
            bin_status = "ACCEPTABLE"
            bin_reason = f"Fonctionnel ({n_bits} colonnes), mais One-Hot est plus interprétable pour {n_unique} modalités."

        assessment["BINARY"] = {
            "title": "Binary Encoding",
            "status": bin_status,
            "generated_columns_estimate": n_bits,
            "reason": bin_reason
        }

        # 4. Frequency
        if n_unique > 10:
            freq_status = "RECOMMENDED"
            freq_reason = f"Recommandé : remplace chaque modalité par sa popularité relative. Capture un fort signal prédictif pour {n_unique} modalités sans augmenter la dimension."
        else:
            freq_status = "ACCEPTABLE"
            freq_reason = f"Applicable, mais avec {n_unique} modalités, le One-Hot conserve une séparation plus nette."

        assessment["FREQUENCY"] = {
            "title": "Frequency / Count Encoding",
            "status": freq_status,
            "generated_columns_estimate": 1,
            "reason": freq_reason
        }

        # 5. Target Encoding
        if is_target_col:
            tgt_status = "FORBIDDEN"
            tgt_reason = "Impossible : la variable cible ne peut pas s'encoder elle-même."
        elif not has_target:
            tgt_status = "NOT_RECOMMENDED"
            tgt_reason = "Nécessite une variable cible supervisée (Target) définie dans le dataset."
        elif n_unique > 8:
            tgt_status = "RECOMMENDED"
            tgt_reason = f"Recommandé en apprentissage supervisé ({n_unique} modalités). Encode la relation conditionnelle avec la cible en 1 seule colonne via K-Fold Out-of-fold."
        else:
            tgt_status = "ACCEPTABLE"
            tgt_reason = "Applicable avec K-Fold, mais One-Hot est suffisant et évite tout risque de sur-apprentissage pour faible cardinalité."

        assessment["TARGET"] = {
            "title": "Target / Mean Encoding (Out-of-Fold)",
            "status": tgt_status,
            "generated_columns_estimate": 1,
            "reason": tgt_reason
        }

        # 6. Feature Hashing
        if n_unique > 50:
            hash_status = "RECOMMENDED"
            hash_reason = f"Idéal pour très forte cardinalité ({n_unique} modalités) ou flux de données ouverts. Projette dans un nombre fixe de buckets (ex: 8 ou 16) sans dictionnaire en mémoire."
        else:
            hash_status = "ACCEPTABLE"
            hash_reason = "Applicable, mais risque de collisions inutiles vu la faible cardinalité."

        assessment["HASHING"] = {
            "title": "Feature Hashing (Hash Trick)",
            "status": hash_status,
            "generated_columns_estimate": 8,
            "reason": hash_reason
        }

        # 7. Rare Label Encoding
        if rare_2pct >= 3 and rare_2pct_ratio >= 0.05:
            rare_status = "RECOMMENDED"
            rare_reason = f"Fortement recommandé en pré-traitement : {rare_2pct} catégories représentent moins de 2% chacune (total {round(rare_2pct_ratio*100, 1)}% des données). Les regrouper dans 'Rare' stabilise les modèles."
        else:
            rare_status = "ACCEPTABLE"
            rare_reason = f"Peu de catégories très rares détectées ({rare_2pct} modalités < 2%). Utile si de nouvelles catégories inconnues apparaissent en production."

        assessment["RARE_LABEL"] = {
            "title": "Rare Label Encoding",
            "status": rare_status,
            "generated_columns_estimate": 0,
            "reason": rare_reason
        }

        # 8. Leave-One-Out
        if is_target_col or not has_target:
            loo_status = "FORBIDDEN" if is_target_col else "NOT_RECOMMENDED"
            loo_reason = "Nécessite une variable cible supervisée."
        elif n_unique > 15:
            loo_status = "RECOMMENDED"
            loo_reason = f"Excellente alternative au Target Encoding pour {n_unique} modalités : exclut l'observation courante et ajoute du bruit gaussien régulateur."
        else:
            loo_status = "ACCEPTABLE"
            loo_reason = "Applicable avec cible supervisée."

        assessment["LEAVE_ONE_OUT"] = {
            "title": "Leave-One-Out Encoding",
            "status": loo_status,
            "generated_columns_estimate": 1,
            "reason": loo_reason
        }

        # 9. Label Encoding
        if is_target_col:
            lbl_status = "RECOMMENDED"
            lbl_reason = "Recommandé pour la Cible (Target) : normalise les classes qualitatives en entiers [0, C-1] requis par les classifieurs."
        else:
            lbl_status = "ACCEPTABLE"
            lbl_reason = "Applicable pour les modèles d'arbres (XGBoost, LightGBM, Random Forest). Déconseillé pour régression linéaire et réseaux de neurones."

        assessment["LABEL"] = {
            "title": "Label Encoding",
            "status": lbl_status,
            "generated_columns_estimate": 0,
            "reason": lbl_reason
        }

        # Overall recommendation decision
        if is_target_col:
            best_method = "LABEL"
            best_rationale = assessment["LABEL"]["reason"]
        elif rare_2pct >= 5 and rare_2pct_ratio > 0.10:
            best_method = "RARE_LABEL"
            best_rationale = (
                f"Présence majeure de catégories rares ({rare_2pct} classes représentent {round(rare_2pct_ratio*100, 1)}% du dataset). "
                f"Il est recommandé de regrouper les classes marginales avant tout autre encodage."
            )
        elif n_unique <= 10:
            best_method = "ONE_HOT"
            best_rationale = f"Faible cardinalité ({n_unique} modalités). Le One-Hot Encoding est optimal et mathématiquement neutre (aucune fausse métrique d'ordre)."
        elif has_target and n_unique > 15:
            best_method = "TARGET"
            best_rationale = f"Cardinalité significative ({n_unique} modalités) et variable cible supervisée disponible. Le Target Encoding out-of-fold capture le signal prédictif en 1 seule feature sans explosion de dimension."
        elif n_unique > 50:
            best_method = "BINARY"
            best_rationale = f"Haute cardinalité ({n_unique} modalités). Le Binary Encoding compresse l'information en {n_bits} colonnes sans imposer d'ordre artificiel."
        else:
            best_method = "FREQUENCY"
            best_rationale = f"Cardinalité intermédiaire ({n_unique} modalités). Le Frequency Encoding offre une représentation compacte et hautement informative."

        top_cats = val_counts.head(8).to_dict()

        return {
            "column": column,
            "n_unique": n_unique,
            "cardinality_ratio": cardinality_ratio,
            "has_target": has_target,
            "is_target_column": is_target_col,
            "rare_categories_count_2pct": int(rare_2pct),
            "rare_categories_count_5pct": int(rare_5pct),
            "rare_ratio_2pct": rare_2pct_ratio,
            "top_categories": top_cats,
            "recommended_method": best_method,
            "recommendation_rationale": best_rationale,
            "methods_assessment": assessment
        }

    # =========================================================================
    # PREVIEW GENERATOR (Non-destructive)
    # =========================================================================
    @classmethod
    def preview_encoding(
        cls,
        df: pd.DataFrame,
        column: str,
        method: str,
        params: Dict[str, Any],
        target_column: Optional[str] = None,
        n_preview_rows: int = 6
    ) -> Dict[str, Any]:
        """Generates a non-destructive Before / After preview on a sample of the data."""
        sample_df = df.head(min(100, len(df))).copy()

        method_upper = method.upper()

        if method_upper == "ONE_HOT":
            drop_first = params.get("drop_first", False)
            transformed, _, meta = cls.fit_transform_one_hot(
                sample_df, columns=[column], drop_first=drop_first
            )
        elif method_upper == "ORDINAL":
            order = params.get("categories_order", None)
            transformed, _, meta = cls.fit_transform_ordinal(
                sample_df, column=column, categories_order=order
            )
        elif method_upper == "BINARY":
            drop_orig = params.get("drop_original", True)
            transformed, _, meta = cls.fit_transform_binary(
                sample_df, column=column, drop_original=drop_orig
            )
        elif method_upper == "FREQUENCY":
            normalize = params.get("normalize", True)
            drop_orig = params.get("drop_original", False)
            transformed, _, meta = cls.fit_transform_frequency(
                sample_df, columns=[column], normalize=normalize, drop_original=drop_orig
            )
        elif method_upper == "TARGET":
            tgt = params.get("target_column") or target_column
            n_splits = params.get("n_splits", 3)
            smoothing = params.get("smoothing", 10.0)
            drop_orig = params.get("drop_original", False)
            transformed, _, meta = cls.fit_transform_target(
                sample_df, column=column, target_column=tgt, n_splits=n_splits, smoothing=smoothing, drop_original=drop_orig
            )
        elif method_upper == "HASHING":
            n_feats = params.get("n_features", 8)
            alt_sign = params.get("alternate_sign", True)
            drop_orig = params.get("drop_original", True)
            transformed, _, meta = cls.fit_transform_hashing(
                sample_df, column=column, n_features=n_feats, alternate_sign=alt_sign, drop_original=drop_orig
            )
        elif method_upper == "RARE_LABEL":
            mode = params.get("mode", "frequency")
            thresh = params.get("threshold", 0.05)
            top_k = params.get("top_k", 5)
            rare_label = params.get("rare_label", "Rare")
            transformed, _, meta = cls.fit_transform_rare_label(
                sample_df, column=column, mode=mode, threshold=thresh, top_k=top_k, rare_label=rare_label
            )
        elif method_upper == "LEAVE_ONE_OUT":
            tgt = params.get("target_column") or target_column
            noise = params.get("noise_level", 0.0)  # zero noise for preview stability
            smoothing = params.get("smoothing", 1.0)
            drop_orig = params.get("drop_original", False)
            transformed, _, meta = cls.fit_transform_leave_one_out(
                sample_df, column=column, target_column=tgt, noise_level=noise, smoothing=smoothing, drop_original=drop_orig
            )
        elif method_upper == "LABEL":
            is_tgt = params.get("is_target", False)
            drop_orig = params.get("drop_original", True)
            transformed, _, meta = cls.fit_transform_label(
                sample_df, column=column, is_target=is_tgt, drop_original=drop_orig
            )
        else:
            raise ValueError(f"Méthode d'encodage inconnue : '{method}'.")

        # Extract preview slice
        preview_before = sample_df[[column]].head(n_preview_rows).to_dict(orient="records")

        # Determine which columns are new or modified
        new_cols = [c for c in transformed.columns if c not in sample_df.columns]
        relevant_cols = new_cols if new_cols else [column]
        preview_after = transformed[relevant_cols].head(n_preview_rows).to_dict(orient="records")

        return {
            "method": method_upper,
            "column": column,
            "meta": meta,
            "n_columns_before": len(sample_df.columns),
            "n_columns_after": len(transformed.columns),
            "delta_columns": len(transformed.columns) - len(sample_df.columns),
            "new_columns_generated": new_cols,
            "preview_before": preview_before,
            "preview_after": preview_after,
            "sample_rows_count": min(n_preview_rows, len(sample_df))
        }

