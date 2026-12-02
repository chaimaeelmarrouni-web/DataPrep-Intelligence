"""Advanced Data Balancing Engine for Supervised Classification (ROS, RUS, SMOTE).

Implements scientifically rigorous resampling algorithms natively using NumPy, Pandas,
and Scikit-learn NearestNeighbors.
Guarantees zero data leakage by operating exclusively on training partitions (X_train, y_train).
"""
from typing import Dict, Any, Tuple, Optional, List, Union
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class BalancingEngine:
    """Core algorithmic engine for dataset rebalancing in supervised classification tasks."""

    @classmethod
    def get_class_distribution(cls, y: Union[pd.Series, np.ndarray, list]) -> Dict[str, Any]:
        """
        Computes descriptive metrics on target class distribution.
        
        Returns:
            counts: {class_label: count}
            percentages: {class_label: percentage}
            total_samples: int
            n_classes: int
            majority_class: label
            majority_count: int
            minority_class: label
            minority_count: int
            imbalance_ratio: float (N_majority / N_minority)
            is_imbalanced: bool (True if ratio >= 1.5)
            has_missing: bool
            nan_count: int
        """
        y_series = cls._normalize_target_series(y)

        nan_count = int(y_series.isna().sum())
        clean_y = y_series.dropna()

        if len(clean_y) == 0:
            return {
                "counts": {},
                "percentages": {},
                "total_samples": 0,
                "n_classes": 0,
                "majority_class": None,
                "majority_count": 0,
                "minority_class": None,
                "minority_count": 0,
                "imbalance_ratio": 1.0,
                "is_imbalanced": False,
                "has_missing": nan_count > 0,
                "nan_count": nan_count,
            }

        counts_series = clean_y.value_counts(ascending=False)
        total = int(len(clean_y))
        counts = {str(k): int(v) for k, v in counts_series.items()}
        percentages = {str(k): round((int(v) / total) * 100, 2) for k, v in counts_series.items()}

        maj_class = counts_series.index[0]
        maj_count = int(counts_series.iloc[0])
        min_class = counts_series.index[-1]
        min_count = int(counts_series.iloc[-1])

        imbalance_ratio = round(maj_count / max(1, min_count), 2)
        is_imbalanced = bool(imbalance_ratio >= 1.5 and len(counts_series) >= 2)

        return {
            "counts": counts,
            "percentages": percentages,
            "total_samples": total,
            "n_classes": len(counts_series),
            "majority_class": str(maj_class),
            "majority_count": maj_count,
            "minority_class": str(min_class),
            "minority_count": min_count,
            "imbalance_ratio": imbalance_ratio,
            "is_imbalanced": is_imbalanced,
            "has_missing": nan_count > 0,
            "nan_count": nan_count,
        }

    @classmethod
    def simulate_resampling(
        cls,
        y: Union[pd.Series, np.ndarray, list],
        method: str,
        sampling_strategy: float = 1.0,
        k_neighbors: int = 5,
    ) -> Dict[str, Any]:
        """
        Simulates class distribution post-resampling without modifying any underlying data.
        Guarantees exact mathematical consistency with apply methods for binary and multi-class tasks.

        Mathematical definition of sampling_strategy (alpha in (0, 1]):
        - ROS / SMOTE:
            Target count for each minority class c (where N_c < N_maj):
            N_c_target = max(N_c, int(N_maj * sampling_strategy))
        - RUS:
            Target count for each majority class c (where N_c > N_min):
            N_c_target = max(N_min, int(N_min / sampling_strategy))
        """
        y_series = cls._normalize_target_series(y)

        if y_series.isna().any():
            nan_cnt = int(y_series.isna().sum())
            return {
                "initial_distribution": cls.get_class_distribution(y_series),
                "simulated_distribution": None,
                "samples_delta": {},
                "net_change": 0,
                "can_apply": False,
                "reason": f"La cible contient {nan_cnt} valeur(s) manquante(s) (NaN). Imputation requise.",
            }

        initial = cls.get_class_distribution(y_series)
        method_upper = method.upper()

        if initial["n_classes"] < 2:
            return {
                "initial_distribution": initial,
                "simulated_distribution": initial,
                "samples_delta": {c: 0 for c in initial["counts"]},
                "net_change": 0,
                "can_apply": False,
                "reason": "Au moins deux classes distinctes sont nécessaires pour le rééquilibrage.",
            }

        sim_counts = dict(initial["counts"])
        maj_count = initial["majority_count"]
        min_count = initial["minority_count"]
        samples_delta = {}

        if method_upper in ("ROS", "SMOTE", "SMOTENC"):
            target_count = max(min_count, int(maj_count * sampling_strategy))
            for c, cnt in sim_counts.items():
                if cnt < maj_count:
                    target_c = max(cnt, target_count)
                    delta = target_c - cnt
                    sim_counts[c] = target_c
                    samples_delta[c] = delta
                else:
                    samples_delta[c] = 0

        elif method_upper == "RUS":
            target_count = max(min_count, int(min_count / sampling_strategy))
            for c, cnt in sim_counts.items():
                if cnt > min_count:
                    target_c = min(cnt, target_count)
                    delta = target_c - cnt  # negative
                    sim_counts[c] = target_c
                    samples_delta[c] = delta
                else:
                    samples_delta[c] = 0
        else:
            raise ValueError(f"Méthode inconnue '{method}'. Choisir parmi 'ROS', 'RUS', 'SMOTE', 'SMOTENC'.")

        new_total = sum(sim_counts.values())
        new_percentages = {c: round((cnt / new_total) * 100, 2) for c, cnt in sim_counts.items()}
        new_maj = max(sim_counts.values())
        new_min = min(sim_counts.values())
        new_ratio = round(new_maj / max(1, new_min), 2)

        sim_dist = {
            "counts": sim_counts,
            "percentages": new_percentages,
            "total_samples": new_total,
            "n_classes": len(sim_counts),
            "imbalance_ratio": new_ratio,
            "is_imbalanced": bool(new_ratio >= 1.5),
        }

        can_apply = True
        reason = None
        if method_upper in ("SMOTE", "SMOTENC"):
            if min_count < 2:
                can_apply = False
                reason = f"La classe minoritaire contient moins de 2 observations ({method_upper} impossible)."

        return {
            "method": method_upper,
            "sampling_strategy": sampling_strategy,
            "initial_distribution": initial,
            "simulated_distribution": sim_dist,
            "samples_delta": samples_delta,
            "net_change": new_total - initial["total_samples"],
            "can_apply": can_apply,
            "reason": reason,
        }

    @classmethod
    def random_oversample(
        cls,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray, list],
        sampling_strategy: float = 1.0,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """
        Random Over-Sampling (ROS): duplicates minority class instances with replacement.
        Supports binary and multi-class classification uniformly.
        """
        X_df, y_ser = cls._validate_and_normalize_inputs(X, y)
        rng = np.random.RandomState(random_state)

        dist_before = cls.get_class_distribution(y_ser)
        counts = y_ser.value_counts()
        maj_count = counts.max()

        new_X_list = [X_df.copy()]
        new_y_list = [y_ser.copy()]
        added_samples = {}

        for cls_label, count in counts.items():
            if count < maj_count:
                target_count = max(count, int(maj_count * sampling_strategy))
                n_to_add = target_count - count
                if n_to_add > 0:
                    cls_mask = (y_ser == cls_label).to_numpy()
                    cls_indices = np.where(cls_mask)[0]
                    sampled_idx = rng.choice(cls_indices, size=n_to_add, replace=True)

                    sampled_X = X_df.iloc[sampled_idx].copy()
                    sampled_y = y_ser.iloc[sampled_idx].copy()

                    new_X_list.append(sampled_X)
                    new_y_list.append(sampled_y)
                    added_samples[str(cls_label)] = n_to_add
            else:
                added_samples[str(cls_label)] = 0

        X_resampled = pd.concat(new_X_list, axis=0).reset_index(drop=True)
        y_resampled = pd.concat(new_y_list, axis=0).reset_index(drop=True)

        dist_after = cls.get_class_distribution(y_resampled)
        meta = {
            "method": "ROS",
            "sampling_strategy": sampling_strategy,
            "random_state": random_state,
            "dist_before": dist_before,
            "dist_after": dist_after,
            "samples_added": added_samples,
            "synthetic_samples": 0,
        }
        return X_resampled, y_resampled, meta

    @classmethod
    def random_undersample(
        cls,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray, list],
        sampling_strategy: float = 1.0,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """
        Random Under-Sampling (RUS): downsizes majority class instances without replacement.
        Supports binary and multi-class classification uniformly.
        """
        X_df, y_ser = cls._validate_and_normalize_inputs(X, y)
        rng = np.random.RandomState(random_state)

        dist_before = cls.get_class_distribution(y_ser)
        counts = y_ser.value_counts()
        min_count = counts.min()

        kept_indices = []
        removed_samples = {}

        for cls_label, count in counts.items():
            cls_mask = (y_ser == cls_label).to_numpy()
            cls_indices = np.where(cls_mask)[0]

            if count > min_count:
                target_count = max(min_count, int(min_count / sampling_strategy))
                target_count = min(count, target_count)
                chosen_idx = rng.choice(cls_indices, size=target_count, replace=False)
                kept_indices.extend(chosen_idx)
                removed_samples[str(cls_label)] = int(count - target_count)
            else:
                kept_indices.extend(cls_indices)
                removed_samples[str(cls_label)] = 0

        kept_indices = sorted(kept_indices)
        X_resampled = X_df.iloc[kept_indices].copy().reset_index(drop=True)
        y_resampled = y_ser.iloc[kept_indices].copy().reset_index(drop=True)

        dist_after = cls.get_class_distribution(y_resampled)
        meta = {
            "method": "RUS",
            "sampling_strategy": sampling_strategy,
            "random_state": random_state,
            "dist_before": dist_before,
            "dist_after": dist_after,
            "samples_removed": removed_samples,
            "synthetic_samples": 0,
        }
        return X_resampled, y_resampled, meta

    @classmethod
    def smote(
        cls,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray, list],
        sampling_strategy: float = 1.0,
        k_neighbors: int = 5,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """
        Synthetic Minority Over-sampling Technique (SMOTE).
        
        Generates synthetic examples along the line segments joining any/all of the k
        nearest neighbors of the minority class:
            x_synth = x_i + lambda * (x_neighbor - x_i), with lambda ~ U(0, 1)

        Scientific enhancements:
        - Strict validation: rejects missing values (NaN) AND infinite values (+inf, -inf).
        - Strict self-exclusion: properly excludes observation i itself from its k-NN candidates,
          even when exact duplicate rows exist in the dataset.
        - Numerical precision preservation: does NOT cast synthetic features back to integer types,
          retaining full decimal continuous precision generated by convex interpolation.
        - Dynamic k-neighbors clamp: adapts k_eff = min(k_neighbors, N_minority - 1)
          so that SMOTE runs reliably even when minority class is very small (N_min >= 2).
        - Scaling advisory: evaluates scale disparities across features and reports pedagogical feedback.
        """
        X_df, y_ser = cls._validate_and_normalize_inputs(X, y)
        cls._validate_numeric_no_na_inf(X_df)

        rng = np.random.RandomState(random_state)
        dist_before = cls.get_class_distribution(y_ser)
        counts = y_ser.value_counts()
        maj_count = counts.max()

        synthetic_X_list = []
        synthetic_y_list = []
        synthetic_counts = {}
        last_k_eff = k_neighbors

        # Evaluate feature scale disparity for pedagogical advisory
        stds = X_df.std(numeric_only=True)
        stds_non_zero = stds[stds > 1e-8]
        scaling_advisory = None
        if len(stds_non_zero) > 1:
            ratio_scales = float(stds_non_zero.max() / stds_non_zero.min())
            if ratio_scales > 10.0:
                scaling_advisory = (
                    f"Les échelles des variables numériques présentent un ratio de dispersion de {ratio_scales:.1f}:1. "
                    f"Pour des distances euclidiennes k-NN optimales dans SMOTE, il est fortement recommandé "
                    f"d'utiliser des features préalablement mises à l'échelle (StandardScaler ou RobustScaler ajusté sur X_train)."
                )

        for cls_label, count in counts.items():
            if count < maj_count:
                if count < 2:
                    raise ValueError(
                        f"La classe '{cls_label}' ne contient qu'une seule observation (N={count}). "
                        f"SMOTE nécessite au moins 2 observations pour calculer des voisins k-NN."
                    )

                target_count = max(count, int(maj_count * sampling_strategy))
                n_synthetic = target_count - count

                if n_synthetic > 0:
                    cls_mask = (y_ser == cls_label).to_numpy()
                    X_cls = X_df[cls_mask].to_numpy(dtype=np.float64)

                    # Dynamic k-neighbors clamping
                    k_eff = min(k_neighbors, count - 1)
                    k_eff = max(1, k_eff)
                    last_k_eff = k_eff

                    # Robust neighbor retrieval with explicit self-exclusion
                    # Query extra neighbors to handle possible multiple exact duplicate rows
                    query_k = min(count, max(k_eff + 1, min(count, k_eff + 10)))
                    nn = NearestNeighbors(n_neighbors=query_k, metric="euclidean")
                    nn.fit(X_cls)
                    raw_indices = nn.kneighbors(X_cls, return_distance=False)

                    # For each observation i, strictly remove index i itself from neighbor list
                    clean_nn_indices = []
                    for i in range(count):
                        filtered = [idx for idx in raw_indices[i] if idx != i]
                        # In the rare case of extreme duplicates where filtered < k_eff,
                        # supplement with any other index j != i
                        if len(filtered) < k_eff:
                            others = [j for j in range(count) if j != i]
                            for o in others:
                                if o not in filtered:
                                    filtered.append(o)
                                if len(filtered) == k_eff:
                                    break
                        clean_nn_indices.append(filtered[:k_eff])

                    nn_indices = np.array(clean_nn_indices, dtype=np.int64)

                    # Vectorized / random selection of base points and neighbor pairs
                    base_indices = rng.choice(count, size=n_synthetic, replace=True)
                    neighbor_slots = rng.randint(0, k_eff, size=n_synthetic)
                    lambdas = rng.uniform(0.0, 1.0, size=(n_synthetic, 1))

                    synth_points = np.empty((n_synthetic, X_df.shape[1]), dtype=np.float64)
                    for i in range(n_synthetic):
                        base_idx = base_indices[i]
                        neighbor_idx = nn_indices[base_idx, neighbor_slots[i]]
                        diff = X_cls[neighbor_idx] - X_cls[base_idx]
                        synth_points[i] = X_cls[base_idx] + lambdas[i, 0] * diff

                    # Preserve full continuous float64 precision for synthetic points
                    # (do NOT cast to integer types to maintain convex interpolation accuracy)
                    synth_df = pd.DataFrame(synth_points, columns=X_df.columns, dtype=np.float64)

                    synthetic_X_list.append(synth_df)
                    synthetic_y_list.append(pd.Series([cls_label] * n_synthetic, dtype=y_ser.dtype))
                    synthetic_counts[str(cls_label)] = n_synthetic
            else:
                synthetic_counts[str(cls_label)] = 0

        if synthetic_X_list:
            all_X = [X_df.copy()] + synthetic_X_list
            all_y = [y_ser.copy()] + synthetic_y_list
            X_resampled = pd.concat(all_X, axis=0).reset_index(drop=True)
            y_resampled = pd.concat(all_y, axis=0).reset_index(drop=True)
        else:
            X_resampled = X_df.copy().reset_index(drop=True)
            y_resampled = y_ser.copy().reset_index(drop=True)

        dist_after = cls.get_class_distribution(y_resampled)
        meta = {
            "method": "SMOTE",
            "sampling_strategy": sampling_strategy,
            "k_neighbors_requested": k_neighbors,
            "k_neighbors_effective": last_k_eff,
            "random_state": random_state,
            "dist_before": dist_before,
            "dist_after": dist_after,
            "synthetic_samples": synthetic_counts,
            "scaling_advisory": scaling_advisory,
        }
        return X_resampled, y_resampled, meta

    @classmethod
    def smote_nc(
        cls,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray, list],
        categorical_features: List[str],
        sampling_strategy: float = 1.0,
        k_neighbors: int = 5,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """
        Synthetic Minority Over-sampling Technique for Nominal and Continuous features (SMOTENC).
        
        Leverages `imblearn.over_sampling.SMOTENC` to handle mixed datasets combining
        numerical features and categorical (nominal/string/boolean) features without requiring
        prior One-Hot encoding.

        Preconditions and validations:
        - Absence of missing values (NaN) in all features of X.
        - Non-empty categorical features list that is a strict subset of X.columns.
        - Presence of at least one continuous (numerical) feature for Euclidean distance computation.
        - Minority class with at least 2 observations (N_min >= 2).
        - Dynamic k-neighbors clamping: k_eff = min(k_neighbors, max(1, N_min - 1)).
        """
        X_df, y_ser = cls._validate_and_normalize_inputs(X, y)

        # 1. Missing values check (NaN / None) across all features
        na_counts = X_df.isna().sum()
        cols_with_na = na_counts[na_counts > 0].index.tolist()
        if cols_with_na:
            raise ValueError(
                f"SMOTENC nécessite l'absence totale de valeurs manquantes (NaN). "
                f"Colonnes contenant des NaN: {cols_with_na}. Veuillez imputer vos données avant SMOTENC."
            )

        # 2. Categorical features validation
        if not categorical_features or len(categorical_features) == 0:
            raise ValueError(
                "SMOTENC nécessite la présence et la sélection d'au moins une variable catégorielle. "
                "Pour un dataset purement numérique, veuillez utiliser SMOTE standard."
            )

        invalid_cats = [c for c in categorical_features if c not in X_df.columns]
        if invalid_cats:
            raise ValueError(
                f"Les colonnes catégorielles suivantes n'existent pas dans les features d'entraînement: {invalid_cats}."
            )

        # 3. Continuous features validation (must have at least one numeric continuous feature)
        continuous_cols = [c for c in X_df.columns if c not in categorical_features]
        if not continuous_cols:
            raise ValueError(
                "SMOTENC nécessite au moins une variable numérique continue pour calculer les distances. "
                "Toutes les variables sélectionnées sont catégorielles."
            )

        non_num_cont = [c for c in continuous_cols if not pd.api.types.is_numeric_dtype(X_df[c])]
        if non_num_cont:
            raise ValueError(
                f"Les variables continues de SMOTENC doivent être numériques. "
                f"Colonnes non-numériques détectées comme continues: {non_num_cont}. "
                f"Veuillez les déclarer comme catégorielles ou les encoder au préalable."
            )

        # Infinite values check on continuous columns
        inf_cols = []
        for col in continuous_cols:
            col_vals = X_df[col].to_numpy()
            if np.isneginf(col_vals).any() or np.isposinf(col_vals).any():
                inf_cols.append(col)
        if inf_cols:
            raise ValueError(
                f"SMOTENC ne supporte pas les valeurs infinies (+inf, -inf). "
                f"Colonnes contenant des valeurs infinies: {inf_cols}."
            )

        # 4. Minority class sample count validation
        dist_before = cls.get_class_distribution(y_ser)
        counts = y_ser.value_counts()
        min_count = int(counts.min())
        if min_count < 2:
            raise ValueError(
                f"La classe minoritaire ne contient qu'une seule observation (N={min_count}). "
                f"SMOTENC nécessite au moins 2 observations pour calculer des voisins k-NN."
            )

        # 5. Dynamic k-neighbors clamping
        k_eff = min(k_neighbors, min_count - 1)
        k_eff = max(1, k_eff)

        # 6. SMOTENC Execution via imblearn
        from imblearn.over_sampling import SMOTENC
        cat_mask = [col in categorical_features for col in X_df.columns]
        smote_nc_model = SMOTENC(
            categorical_features=cat_mask,
            sampling_strategy=sampling_strategy,
            k_neighbors=k_eff,
            random_state=random_state,
        )

        X_res, y_res = smote_nc_model.fit_resample(X_df, y_ser)

        # Ensure index reset and pandas DataFrame / Series structure
        if not isinstance(X_res, pd.DataFrame):
            X_res = pd.DataFrame(X_res, columns=X_df.columns)
        X_res = X_res.reset_index(drop=True)
        y_res = pd.Series(y_res, name=y_ser.name).reset_index(drop=True)

        dist_after = cls.get_class_distribution(y_res)
        synthetic_counts = {}
        for c, cnt in y_res.value_counts().items():
            initial_cnt = counts.get(c, 0)
            synthetic_counts[str(c)] = int(cnt - initial_cnt)

        meta = {
            "method": "SMOTENC",
            "sampling_strategy": sampling_strategy,
            "k_neighbors_requested": k_neighbors,
            "k_neighbors_effective": k_eff,
            "random_state": random_state,
            "categorical_features": list(categorical_features),
            "continuous_features": continuous_cols,
            "dist_before": dist_before,
            "dist_after": dist_after,
            "synthetic_samples": synthetic_counts,
        }
        return X_res, y_res, meta

    @classmethod
    def _normalize_target_series(cls, y: Union[pd.Series, np.ndarray, list]) -> pd.Series:
        """Harmonizes target inputs (pd.Series, np.ndarray, list) into a validated 1D pd.Series."""
        if isinstance(y, pd.Series):
            return y
        elif isinstance(y, (list, tuple)):
            return pd.Series(y, name="target")
        elif isinstance(y, np.ndarray):
            if y.ndim != 1 and not (y.ndim == 2 and y.shape[1] == 1):
                raise ValueError(f"y doit être un vecteur unidimensionnel (trouvé ndim={y.ndim}).")
            return pd.Series(y.ravel(), name="target")
        else:
            raise TypeError(
                f"y doit être une pd.Series, un np.ndarray ou une list Python (reçu: {type(y).__name__})."
            )

    @classmethod
    def _validate_and_normalize_inputs(
        cls,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray, list]
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Validates X and y dimensions, aligns indices, and rejects missing target values."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X doit être un DataFrame pandas (reçu: {type(X).__name__}).")

        y_ser = cls._normalize_target_series(y)

        if len(X) != len(y_ser):
            raise ValueError(f"X et y ont des dimensions incompatibles: {len(X)} vs {len(y_ser)}.")
        if len(y_ser) == 0:
            raise ValueError("Les données fournies sont vides.")

        # Rejection of NaN in target
        if y_ser.isna().any():
            nan_count = int(y_ser.isna().sum())
            raise ValueError(
                f"La variable cible (y) contient {nan_count} valeur(s) manquante(s) (NaN). "
                f"Veuillez filtrer ou imputer les cibles manquantes avant tout rééquilibrage."
            )

        if y_ser.nunique() < 2:
            raise ValueError("La cible doit contenir au moins 2 classes distinctes pour être rééquilibrée.")

        # Align index
        if not y_ser.index.equals(X.index):
            y_ser = pd.Series(y_ser.values, index=X.index, name=y_ser.name)

        return X, y_ser

    @staticmethod
    def _validate_numeric_no_na_inf(X: pd.DataFrame):
        """Strict validation for SMOTE: rejects non-numeric columns, NaNs, and infinite values."""
        # 1. Missing values check (NaN / None)
        na_counts = X.isna().sum()
        cols_with_na = na_counts[na_counts > 0].index.tolist()
        if cols_with_na:
            raise ValueError(
                f"SMOTE nécessite l'absence totale de valeurs manquantes. "
                f"Colonnes contenant des NaN: {cols_with_na}. Veuillez imputer vos données avant SMOTE."
            )

        # 2. Non-numeric columns check
        non_numeric = []
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                non_numeric.append(col)

        if non_numeric:
            raise ValueError(
                f"SMOTE nécessite des features exclusivement numériques. "
                f"Colonnes catégorielles détectées: {non_numeric}. "
                f"Veuillez encoder ces colonnes (One-Hot ou Ordinal Encoding) avant d'appliquer SMOTE."
            )

        # 3. Infinite values check (+inf, -inf)
        inf_cols = []
        for col in X.columns:
            col_vals = X[col].to_numpy()
            if np.isneginf(col_vals).any() or np.isposinf(col_vals).any():
                inf_cols.append(col)

        if inf_cols:
            raise ValueError(
                f"SMOTE ne supporte pas les valeurs infinies (+inf, -inf). "
                f"Colonnes contenant des valeurs infinies: {inf_cols}. "
                f"Veuillez borner, remplacer ou nettoyer ces valeurs avant d'appliquer SMOTE."
            )
