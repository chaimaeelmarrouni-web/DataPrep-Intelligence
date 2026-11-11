"""DataPrep Intelligence — Advanced Scientific Feature Analysis Engine.

Provides deep univariate, bivariate, multivariate, and feature importance analyses:
1. Univariate:
   - Numerical: Histogram, Gaussian KDE, Boxplot, Violin density, 8 summary moments,
     Quantiles, IQR, Tukey & Z-Score outliers, Skewness/Kurtosis diagnostics.
   - Categorical: Frequencies, Pareto cumulative percentages, Shannon entropy, cardinality.
   - Binary & Datetime: Adaptive profiles.
2. Bivariate:
   - Numeric vs Numeric: Pearson r (linear), Spearman rho (monotonic), OLS regression line (slope, R²).
   - Categorical vs Categorical: Chi-square test, Cramér's V association metric, contingency table.
   - Numeric vs Categorical: One-Way ANOVA F-test, Correlation Ratio (Eta-squared η²), grouped stats.
   - Automatic target relationship profiling.
3. Multivariate:
   - Correlation Heatmaps (Pearson & Spearman).
   - Multicollinearity & Variance Inflation Factor (VIF).
   - Principal Component Analysis (PCA): Scree plot, cumulative variance, 2D projection colored by target, loadings.
4. Feature Importance & Selection:
   - Supervised: Mutual Information, ANOVA F-test, Chi-square (non-negative check), correlation with target.
   - Unsupervised: Variance, maximum inter-correlation, PCA component loadings.
"""
from typing import Dict, Any, List, Optional, Tuple
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import (
    mutual_info_classif,
    mutual_info_regression,
    f_classif,
    f_regression,
    chi2,
)


class AdvancedFeatureAnalysisEngine:
    """Scientific Feature Analysis Engine with real mathematical computations."""

    # =========================================================================
    # 1. UNIVARIATE ANALYSIS
    # =========================================================================
    @classmethod
    def univariate_analysis(cls, df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Deep univariate distribution analysis adapted to column data type."""
        if column not in df.columns:
            raise ValueError(f"Variable '{column}' absente du dataset.")

        s = df[column]
        n_total = len(s)
        n_missing = int(s.isna().sum())
        missing_pct = round((n_missing / n_total) * 100, 2) if n_total > 0 else 0.0

        clean_s = s.dropna()
        n_clean = len(clean_s)
        n_unique = int(clean_s.nunique())
        unique_pct = round((n_unique / n_clean) * 100, 2) if n_clean > 0 else 0.0

        is_numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        is_bool = pd.api.types.is_bool_dtype(s) or (n_unique == 2 and not is_numeric)
        is_datetime = pd.api.types.is_datetime64_any_dtype(s)

        res: Dict[str, Any] = {
            "column": column,
            "dtype": str(s.dtype),
            "variable_type": (
                "NUMERICAL" if is_numeric else
                "DATETIME" if is_datetime else
                "BINARY" if is_bool else
                "CATEGORICAL"
            ),
            "total_count": n_total,
            "missing_count": n_missing,
            "missing_pct": missing_pct,
            "unique_count": n_unique,
            "unique_pct": unique_pct,
        }

        # --- Numerical Variables ---
        if is_numeric and n_clean > 0:
            clean_num = clean_s.astype(float)
            mean_val = float(clean_num.mean())
            std_val = float(clean_num.std(ddof=1)) if n_clean > 1 else 0.0
            variance_val = float(clean_num.var(ddof=1)) if n_clean > 1 else 0.0
            median_val = float(clean_num.median())
            min_val = float(clean_num.min())
            max_val = float(clean_num.max())
            q25_val = float(clean_num.quantile(0.25))
            q75_val = float(clean_num.quantile(0.75))
            iqr_val = float(q75_val - q25_val)

            # Skewness & Kurtosis (Fisher-Pearson)
            skew_val = float(stats.skew(clean_num, bias=False)) if n_clean > 2 else 0.0
            kurt_val = float(stats.kurtosis(clean_num, bias=False)) if n_clean > 3 else 0.0

            # Skewness diagnostic
            if abs(skew_val) <= 0.5:
                skew_diag = "Distribution approximativement symétrique (|skew| <= 0.5)."
            elif skew_val > 0.5:
                skew_diag = f"Asymétrie positive marquée (queue étalée à droite, skew = {skew_val:.2f})."
            else:
                skew_diag = f"Asymétrie négative marquée (queue étalée à gauche, skew = {skew_val:.2f})."

            # Outliers: Tukey IQR fences
            lower_fence = q25_val - 1.5 * iqr_val
            upper_fence = q75_val + 1.5 * iqr_val
            iqr_outliers_count = int(((clean_num < lower_fence) | (clean_num > upper_fence)).sum())
            iqr_outliers_pct = round((iqr_outliers_count / n_clean) * 100, 2)

            # Outliers: Z-Score (|z| > 3)
            if std_val > 0:
                z_scores = np.abs((clean_num - mean_val) / std_val)
                z_outliers_count = int((z_scores > 3.0).sum())
                z_outliers_pct = round((z_outliers_count / n_clean) * 100, 2)
            else:
                z_outliers_count = 0
                z_outliers_pct = 0.0

            # Histogram bins (up to 20 bins)
            bins_count = min(20, max(5, n_unique))
            counts, bin_edges = np.histogram(clean_num, bins=bins_count)
            histogram = []
            for i in range(len(counts)):
                histogram.append({
                    "bin_start": round(float(bin_edges[i]), 3),
                    "bin_end": round(float(bin_edges[i + 1]), 3),
                    "count": int(counts[i]),
                })

            # Gaussian KDE (50 points)
            kde_points = []
            if n_clean >= 4 and std_val > 1e-6:
                try:
                    kde = stats.gaussian_kde(clean_num)
                    eval_x = np.linspace(min_val, max_val, 50)
                    eval_y = kde.evaluate(eval_x)
                    for x_pt, y_pt in zip(eval_x, eval_y):
                        kde_points.append({
                            "x": round(float(x_pt), 3),
                            "density": round(float(y_pt), 6),
                        })
                except Exception:
                    kde_points = []

            # Boxplot & Violin statistics
            boxplot = {
                "min": round(min_val, 4),
                "q25": round(q25_val, 4),
                "median": round(median_val, 4),
                "q75": round(q75_val, 4),
                "max": round(max_val, 4),
                "lower_fence": round(max(min_val, lower_fence), 4),
                "upper_fence": round(min(max_val, upper_fence), 4),
                "iqr": round(iqr_val, 4),
            }

            res["numerical_analysis"] = {
                "mean": round(mean_val, 4),
                "std": round(std_val, 4),
                "variance": round(variance_val, 4),
                "median": round(median_val, 4),
                "min": round(min_val, 4),
                "max": round(max_val, 4),
                "q25": round(q25_val, 4),
                "q75": round(q75_val, 4),
                "iqr": round(iqr_val, 4),
                "skewness": round(skew_val, 4),
                "kurtosis": round(kurt_val, 4),
                "skewness_diagnostic": skew_diag,
                "tukey_outliers_count": iqr_outliers_count,
                "tukey_outliers_pct": iqr_outliers_pct,
                "z_score_outliers_count": z_outliers_count,
                "z_score_outliers_pct": z_outliers_pct,
                "histogram": histogram,
                "kde": kde_points,
                "boxplot": boxplot,
            }

        # --- Categorical / String Variables ---
        elif not is_datetime and n_clean > 0:
            val_counts = clean_s.astype(str).value_counts()
            cum_pct = 0.0
            categories = []
            for val, cnt in val_counts.head(15).items():
                pct = round((cnt / n_clean) * 100, 2)
                cum_pct = round(cum_pct + pct, 2)
                categories.append({
                    "category": str(val),
                    "count": int(cnt),
                    "pct": pct,
                    "cumulative_pct": min(100.0, cum_pct),
                })

            # Shannon Entropy: H = - sum(p * log2(p))
            probs = val_counts / n_clean
            shannon_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
            max_entropy = math.log2(n_unique) if n_unique > 1 else 1.0
            entropy_ratio = round(shannon_entropy / max_entropy, 3) if max_entropy > 0 else 0.0

            res["categorical_analysis"] = {
                "categories": categories,
                "mode": str(val_counts.index[0]) if not val_counts.empty else None,
                "mode_count": int(val_counts.iloc[0]) if not val_counts.empty else 0,
                "shannon_entropy": round(shannon_entropy, 3),
                "normalized_diversity": entropy_ratio,
                "has_rare_categories": any(c["pct"] < 2.0 for c in categories),
            }

        return res

    # =========================================================================
    # 2. BIVARIATE ANALYSIS
    # =========================================================================
    @classmethod
    def bivariate_analysis(
        cls,
        df: pd.DataFrame,
        col_a: str,
        col_b: str,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """Computes appropriate bivariate statistical relations based on feature pair types."""
        if col_a not in df.columns or col_b not in df.columns:
            raise ValueError(f"Colonnes invalides : '{col_a}' ou '{col_b}'.")

        s_a = df[col_a]
        s_b = df[col_b]

        is_num_a = pd.api.types.is_numeric_dtype(s_a) and not pd.api.types.is_bool_dtype(s_a)
        is_num_b = pd.api.types.is_numeric_dtype(s_b) and not pd.api.types.is_bool_dtype(s_b)

        valid_pair = df[[col_a, col_b]].dropna()
        n_valid = len(valid_pair)

        bivariate_res: Dict[str, Any] = {
            "col_a": col_a,
            "col_b": col_b,
            "is_target_relation": (col_b == target_column or col_a == target_column),
            "valid_samples": n_valid,
            "type_combination": f"{'NUM' if is_num_a else 'CAT'}_x_{'NUM' if is_num_b else 'CAT'}",
        }

        # --- Case 1: Numeric vs Numeric ---
        if is_num_a and is_num_b:
            x = valid_pair[col_a].astype(float)
            y = valid_pair[col_b].astype(float)

            if n_valid > 2 and x.nunique() > 1 and y.nunique() > 1:
                # Pearson linear correlation
                pearson_r, pearson_p = stats.pearsonr(x, y)
                # Spearman rank correlation
                spearman_rho, spearman_p = stats.spearmanr(x, y)

                # Linear regression trendline (OLS)
                slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)

                # Sample up to 200 scatter points for high-performance rendering
                if n_valid > 200:
                    sample_df = valid_pair.sample(n=200, random_state=42)
                else:
                    sample_df = valid_pair

                scatter_points = [
                    {"x": round(float(row[col_a]), 3), "y": round(float(row[col_b]), 3)}
                    for _, row in sample_df.iterrows()
                ]

                # Interpretation
                strength = (
                    "quasi-parfaite" if abs(pearson_r) >= 0.90 else
                    "forte" if abs(pearson_r) >= 0.70 else
                    "modérée" if abs(pearson_r) >= 0.40 else
                    "faible ou négligeable"
                )
                direction = "positive (concomitante)" if pearson_r > 0 else "négative (inverse)"

                bivariate_res["metric_type"] = "CORRELATION_PEARSON_SPEARMAN"
                bivariate_res["pearson"] = {
                    "r": round(float(pearson_r), 4),
                    "p_value": float(f"{pearson_p:.4e}"),
                    "is_significant_5pct": bool(pearson_p < 0.05),
                }
                bivariate_res["spearman"] = {
                    "rho": round(float(spearman_rho), 4),
                    "p_value": float(f"{spearman_p:.4e}"),
                    "is_significant_5pct": bool(spearman_p < 0.05),
                }
                bivariate_res["trendline"] = {
                    "slope": round(float(slope), 4),
                    "intercept": round(float(intercept), 4),
                    "r_squared": round(float(r_val ** 2), 4),
                }
                bivariate_res["scatter_sample"] = scatter_points
                bivariate_res["scientific_interpretation"] = (
                    f"Association linéaire {strength} et {direction} (Pearson r = {pearson_r:.3f}, p = {pearson_p:.2e}). "
                    f"La corrélation de rang de Spearman est de {spearman_rho:.3f}, mesurant la monotonicité globale."
                )

        # --- Case 2: Categorical vs Categorical ---
        elif not is_num_a and not is_num_b:
            contingency = pd.crosstab(valid_pair[col_a].astype(str), valid_pair[col_b].astype(str))
            chi2_stat, p_val, dof, _ = stats.chi2_contingency(contingency)

            n = contingency.sum().sum()
            min_dim = min(contingency.shape) - 1
            cramers_v = math.sqrt(chi2_stat / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0

            bivariate_res["metric_type"] = "CRAMERS_V_CHI2"
            bivariate_res["cramers_v"] = round(cramers_v, 4)
            bivariate_res["chi2"] = {
                "statistic": round(float(chi2_stat), 3),
                "p_value": float(f"{p_val:.4e}"),
                "dof": int(dof),
                "is_significant_5pct": bool(p_val < 0.05),
            }
            bivariate_res["scientific_interpretation"] = (
                f"Test d'indépendance du Chi-2 : Chi2 = {chi2_stat:.2f} (dof = {dof}, p = {p_val:.2e}). "
                f"V de Cramér = {cramers_v:.3f} mesurant la force d'association qualitative [0, 1]."
            )

        # --- Case 3: Numeric vs Categorical ---
        else:
            num_c = col_a if is_num_a else col_b
            cat_c = col_b if is_num_a else col_a

            groups = [group[num_c].values for _, group in valid_pair.groupby(cat_c)]
            # Filter groups with at least 2 points
            valid_groups = [g for g in groups if len(g) >= 2]

            if len(valid_groups) >= 2:
                f_stat, anova_p = stats.f_oneway(*valid_groups)

                # Correlation Ratio (Eta-squared η²)
                overall_mean = valid_pair[num_c].mean()
                ss_total = ((valid_pair[num_c] - overall_mean) ** 2).sum()
                ss_between = sum(len(g) * ((g.mean() - overall_mean) ** 2) for g in valid_groups)
                eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0

                # Grouped stats for comparative visualization
                grouped_summary = []
                for cat_val, grp in valid_pair.groupby(cat_c):
                    vals = grp[num_c].dropna()
                    if len(vals) > 0:
                        grouped_summary.append({
                            "category": str(cat_val),
                            "count": len(vals),
                            "mean": round(float(vals.mean()), 3),
                            "median": round(float(vals.median()), 3),
                            "std": round(float(vals.std(ddof=1)), 3) if len(vals) > 1 else 0.0,
                            "q25": round(float(vals.quantile(0.25)), 3),
                            "q75": round(float(vals.quantile(0.75)), 3),
                        })

                bivariate_res["metric_type"] = "ANOVA_ETA_SQUARED"
                bivariate_res["anova"] = {
                    "f_statistic": round(float(f_stat), 3),
                    "p_value": float(f"{anova_p:.4e}"),
                    "eta_squared": round(eta_squared, 4),
                    "variance_explained_pct": round(eta_squared * 100, 1),
                }
                bivariate_res["grouped_stats"] = grouped_summary[:10]
                bivariate_res["scientific_interpretation"] = (
                    f"Analyse de variance (ANOVA à un facteur) : F = {f_stat:.2f} (p = {anova_p:.2e}). "
                    f"Rapport de corrélation (Eta-carré η²) = {eta_squared:.3f} : la variable qualitative '{cat_c}' "
                    f"explique {eta_squared * 100:.1f}% de la dispersion de la variable numérique '{num_c}'."
                )

        return bivariate_res

    # =========================================================================
    # 3. MULTIVARIATE ANALYSIS
    # =========================================================================
    @classmethod
    def multivariate_analysis(
        cls,
        df: pd.DataFrame,
        method: str = "PEARSON",
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """Calculates multivariate matrix correlations, VIF multicollinearity, and PCA."""
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target_column]

        res: Dict[str, Any] = {
            "numeric_columns": num_cols,
        }

        if len(num_cols) < 2:
            return res

        clean_num_df = df[num_cols].dropna()
        if len(clean_num_df) < 5:
            clean_num_df = df[num_cols].fillna(df[num_cols].median())

        # 1. Correlation Matrix
        if method.upper() == "SPEARMAN":
            corr_matrix = clean_num_df.corr(method="spearman")
        else:
            corr_matrix = clean_num_df.corr(method="pearson")

        res["correlation_matrix"] = {
            "method": method.upper(),
            "columns": num_cols,
            "values": [[round(float(corr_matrix.iloc[i, j]), 4) for j in range(len(num_cols))] for i in range(len(num_cols))],
        }

        # 2. Multicollinearity & Variance Inflation Factor (VIF)
        vif_results = []
        if len(num_cols) >= 2 and len(clean_num_df) > len(num_cols):
            try:
                for i, col in enumerate(num_cols):
                    y_i = clean_num_df[col]
                    x_i = clean_num_df.drop(columns=[col])

                    model = LinearRegression().fit(x_i, y_i)
                    r_sq = model.score(x_i, y_i)
                    if r_sq >= 0.9999:
                        vif = 999.0
                    else:
                        vif = float(1.0 / (1.0 - r_sq))

                    status = "SAIN" if vif < 5.0 else "MODÉRÉ" if vif < 10.0 else "CRITIQUE"
                    vif_results.append({
                        "feature": col,
                        "vif": round(vif, 2),
                        "r_squared_with_others": round(r_sq, 4),
                        "status": status,
                    })
                vif_results.sort(key=lambda x: x["vif"], reverse=True)
            except Exception:
                pass
        res["vif_analysis"] = vif_results

        # 3. Principal Component Analysis (PCA)
        if len(num_cols) >= 2 and len(clean_num_df) >= 3:
            try:
                n_comp = min(len(num_cols), 8)
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(clean_num_df)

                pca = PCA(n_components=n_comp, random_state=42)
                pca_trans = pca.fit_transform(X_scaled)

                exp_var = [round(float(v), 4) for v in pca.explained_variance_ratio_]
                cum_var = [round(float(v), 4) for v in np.cumsum(pca.explained_variance_ratio_)]

                scree = [
                    {"component": f"PC{i+1}", "explained_variance": exp_var[i], "cumulative_variance": cum_var[i]}
                    for i in range(n_comp)
                ]

                # 2D projection scatter (sample up to 250 points)
                n_pts = min(250, len(pca_trans))
                sample_idx = np.random.RandomState(42).choice(len(pca_trans), n_pts, replace=False)

                projection_2d = []
                for idx in sample_idx:
                    pt_dict: Dict[str, Any] = {
                        "pc1": round(float(pca_trans[idx, 0]), 3),
                        "pc2": round(float(pca_trans[idx, 1]), 3),
                    }
                    if target_column and target_column in df.columns:
                        pt_dict["target"] = str(df.iloc[idx][target_column])
                    projection_2d.append(pt_dict)

                # Feature loadings for PC1 and PC2
                loadings = []
                for j, col in enumerate(num_cols):
                    loadings.append({
                        "feature": col,
                        "pc1_loading": round(float(pca.components_[0, j]), 4),
                        "pc2_loading": round(float(pca.components_[1, j]), 4),
                    })

                res["pca"] = {
                    "n_components": n_comp,
                    "scree_plot": scree,
                    "variance_pc1_pct": round(exp_var[0] * 100, 1),
                    "variance_pc2_pct": round(exp_var[1] * 100, 1),
                    "total_variance_2d_pct": round((exp_var[0] + exp_var[1]) * 100, 1),
                    "projection_2d": projection_2d,
                    "loadings": loadings,
                }
            except Exception:
                pass

        return res

    # =========================================================================
    # 4. FEATURE IMPORTANCE & SELECTION
    # =========================================================================
    @classmethod
    def feature_importance_analysis(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        problem_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """Calculates supervised or unsupervised feature importance without inventing target values."""
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != target_column]
        is_supervised = bool(target_column and target_column in df.columns)

        res: Dict[str, Any] = {
            "mode": "SUPERVISED" if is_supervised else "UNSUPERVISED",
            "target_column": target_column,
            "problem_type": problem_type,
            "features": [],
        }

        # --- Supervised Feature Importance ---
        if is_supervised and len(num_cols) > 0:
            valid_df = df.dropna(subset=[target_column])
            candidate_cols = [c for c in num_cols if c in valid_df.columns]
            if len(candidate_cols) > 0 and len(valid_df) > 10:
                X = valid_df[candidate_cols].fillna(valid_df[candidate_cols].median())
                y = valid_df[target_column]

                is_classification = bool(problem_type and "CLASSIFICATION" in problem_type.upper())
                if not problem_type:
                    is_classification = (not pd.api.types.is_float_dtype(y) or y.nunique() <= 10)

                # 1. Mutual Information
                try:
                    if is_classification:
                        mi_scores = mutual_info_classif(X, y, random_state=42)
                    else:
                        mi_scores = mutual_info_regression(X, y, random_state=42)
                except Exception:
                    mi_scores = np.zeros(len(candidate_cols))

                # 2. ANOVA F-Score
                try:
                    if is_classification:
                        f_scores, f_pvals = f_classif(X, y)
                    else:
                        f_scores, f_pvals = f_regression(X, y)
                except Exception:
                    f_scores = np.zeros(len(candidate_cols))
                    f_pvals = np.ones(len(candidate_cols))

                # 3. Chi-square (only for strictly non-negative features and classification)
                chi2_scores = [None] * len(candidate_cols)
                if is_classification:
                    non_neg_cols = [i for i, c in enumerate(candidate_cols) if (X[c] >= 0).all()]
                    if non_neg_cols:
                        try:
                            ch_res, _ = chi2(X.iloc[:, non_neg_cols], y)
                            for idx, col_idx in enumerate(non_neg_cols):
                                chi2_scores[col_idx] = round(float(ch_res[idx]), 3)
                        except Exception:
                            pass

                # Build items
                items = []
                max_mi = max(mi_scores) if max(mi_scores) > 0 else 1.0
                for i, col in enumerate(candidate_cols):
                    var_val = float(X[col].var())
                    # Correlation with target if target numeric
                    target_corr = None
                    if pd.api.types.is_numeric_dtype(y):
                        pair_corr = float(X[col].corr(y.astype(float)))
                        target_corr = round(pair_corr, 4) if not np.isnan(pair_corr) else 0.0

                    mi_val = round(float(mi_scores[i]), 4)
                    f_val = round(float(f_scores[i]), 3) if not np.isnan(f_scores[i]) else 0.0
                    f_p = float(f"{f_pvals[i]:.4e}") if not np.isnan(f_pvals[i]) else 1.0

                    items.append({
                        "feature": col,
                        "variance": round(var_val, 4),
                        "mutual_info": mi_val,
                        "relative_importance_pct": round((mi_val / max_mi) * 100, 1),
                        "f_statistic": f_val,
                        "f_pvalue": f_p,
                        "chi2_statistic": chi2_scores[i],
                        "target_correlation": target_corr,
                        "status": "INFORMATIF" if mi_val > 0.02 else "FAIBLE_PERTINENCE",
                    })

                items.sort(key=lambda x: x["mutual_info"], reverse=True)
                res["features"] = items

        # --- Unsupervised Feature Evaluation ---
        else:
            items = []
            for col in num_cols:
                s = df[col].dropna()
                var_val = float(s.var()) if len(s) > 1 else 0.0
                items.append({
                    "feature": col,
                    "variance": round(var_val, 4),
                    "unique_count": int(s.nunique()),
                    "missing_pct": round((df[col].isna().sum() / len(df)) * 100, 2),
                    "status": "VARIANCE_SUFFISANTE" if var_val > 0.01 else "VARIANCE_QUASI_NULLE",
                })
            items.sort(key=lambda x: x["variance"], reverse=True)
            res["features"] = items

        return res

