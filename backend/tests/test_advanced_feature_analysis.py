"""Tests for Advanced Feature Analysis Engine & Transformation Extensions."""
import pytest
import numpy as np
import pandas as pd
from app.core.advanced_feature_analysis_engine import AdvancedFeatureAnalysisEngine
from app.core.transformation_engine import TransformationEngine


@pytest.fixture
def analysis_dataset():
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "age": np.random.randint(20, 60, size=n),
        "income": np.random.exponential(scale=30000, size=n) + 10000,
        "education": np.random.choice(["HighSchool", "Bachelor", "Master", "PhD"], size=n),
        "gender": np.random.choice(["M", "F"], size=n),
        "month": np.random.randint(1, 13, size=n),
        "is_fraud": np.random.choice([0, 1], size=n, p=[0.8, 0.2]),
    })
    # Correlated feature
    df["spending"] = df["income"] * 0.7 + np.random.normal(0, 1000, size=n)
    return df


def test_univariate_numerical_analysis(analysis_dataset):
    """Verifies complete numerical profiling: moments, quantiles, KDE, boxplot."""
    res = AdvancedFeatureAnalysisEngine.univariate_analysis(analysis_dataset, "income")

    assert res["variable_type"] == "NUMERICAL"
    assert "numerical_analysis" in res
    num = res["numerical_analysis"]
    assert num["mean"] > 10000
    assert num["std"] > 0
    assert num["skewness"] is not None
    assert num["kurtosis"] is not None
    assert "histogram" in num and len(num["histogram"]) > 0
    assert "kde" in num and len(num["kde"]) == 50
    assert "boxplot" in num
    assert num["boxplot"]["q25"] <= num["boxplot"]["median"] <= num["boxplot"]["q75"]


def test_univariate_categorical_analysis(analysis_dataset):
    """Verifies categorical analysis: frequency table and Shannon entropy."""
    res = AdvancedFeatureAnalysisEngine.univariate_analysis(analysis_dataset, "education")

    assert res["variable_type"] == "CATEGORICAL"
    assert "categorical_analysis" in res
    cat = res["categorical_analysis"]
    assert len(cat["categories"]) == 4
    assert cat["shannon_entropy"] > 0.0
    assert 0.0 <= cat["normalized_diversity"] <= 1.0


def test_bivariate_numeric_vs_numeric(analysis_dataset):
    """Verifies Pearson, Spearman, and OLS regression between correlated continuous variables."""
    res = AdvancedFeatureAnalysisEngine.bivariate_analysis(analysis_dataset, "income", "spending")

    assert res["type_combination"] == "NUM_x_NUM"
    assert "pearson" in res
    assert res["pearson"]["r"] > 0.80
    assert "spearman" in res
    assert res["spearman"]["rho"] > 0.80
    assert "trendline" in res
    assert res["trendline"]["r_squared"] > 0.60
    assert len(res["scatter_sample"]) <= 200


def test_bivariate_categorical_vs_categorical(analysis_dataset):
    """Verifies Chi-square test and Cramér's V on categorical pairs."""
    res = AdvancedFeatureAnalysisEngine.bivariate_analysis(analysis_dataset, "education", "gender")

    assert res["type_combination"] == "CAT_x_CAT"
    assert "cramers_v" in res
    assert 0.0 <= res["cramers_v"] <= 1.0
    assert "chi2" in res
    assert res["chi2"]["dof"] == 3


def test_bivariate_numeric_vs_categorical(analysis_dataset):
    """Verifies one-way ANOVA F-statistic and Correlation Ratio (Eta-squared)."""
    res = AdvancedFeatureAnalysisEngine.bivariate_analysis(analysis_dataset, "income", "education")

    assert "ANOVA_ETA_SQUARED" in res.get("metric_type", "")
    assert "anova" in res
    assert res["anova"]["f_statistic"] >= 0.0
    assert 0.0 <= res["anova"]["eta_squared"] <= 1.0
    assert len(res["grouped_stats"]) == 4


def test_multivariate_correlation_vif_pca(analysis_dataset):
    """Verifies correlation matrix, VIF calculation, and PCA scree plot / 2D projection."""
    res = AdvancedFeatureAnalysisEngine.multivariate_analysis(analysis_dataset, method="PEARSON", target_column="is_fraud")

    assert "correlation_matrix" in res
    assert len(res["correlation_matrix"]["columns"]) >= 3

    assert "vif_analysis" in res
    assert len(res["vif_analysis"]) >= 2
    for item in res["vif_analysis"]:
        assert item["vif"] >= 1.0

    assert "pca" in res
    pca = res["pca"]
    assert "scree_plot" in pca and len(pca["scree_plot"]) >= 2
    assert "projection_2d" in pca and len(pca["projection_2d"]) > 0
    assert "loadings" in pca


def test_feature_importance_supervised_and_unsupervised(analysis_dataset):
    """Verifies Mutual Information and ANOVA F-scoring on supervised dataset."""
    sup = AdvancedFeatureAnalysisEngine.feature_importance_analysis(
        analysis_dataset, target_column="is_fraud", problem_type="BINARY_CLASSIFICATION"
    )
    assert sup["mode"] == "SUPERVISED"
    assert len(sup["features"]) > 0
    assert "mutual_info" in sup["features"][0]
    assert "f_statistic" in sup["features"][0]

    unsup = AdvancedFeatureAnalysisEngine.feature_importance_analysis(
        analysis_dataset, target_column=None
    )
    assert unsup["mode"] == "UNSUPERVISED"
    assert len(unsup["features"]) > 0
    assert "variance" in unsup["features"][0]


def test_cyclical_encoding(analysis_dataset):
    """Verifies sine and cosine periodic transformation on month feature."""
    df_new, info = TransformationEngine.cyclical_encode(analysis_dataset, "month", period=12.0)

    assert "month_sin" in df_new.columns
    assert "month_cos" in df_new.columns
    # Check that sin^2 + cos^2 is approximately 1
    trig_identity = (df_new["month_sin"] ** 2 + df_new["month_cos"] ** 2).round(4)
    assert (trig_identity == 1.0).all()


def test_target_encode_kfold(analysis_dataset):
    """Verifies out-of-fold target encoding without NaN and without direct target leakage."""
    df_new, info = TransformationEngine.target_encode_kfold(
        analysis_dataset, column="education", target_column="is_fraud", n_splits=3, smoothing=5.0
    )

    assert "education_target_encoded" in df_new.columns
    assert not df_new["education_target_encoded"].isna().any()
    # Encoded values should be bounded between 0 and 1 (probabilities)
    assert df_new["education_target_encoded"].min() >= 0.0
    assert df_new["education_target_encoded"].max() <= 1.0


def test_polynomial_features(analysis_dataset):
    """Verifies degree-2 polynomial and interaction features creation."""
    cols = ["age", "spending"]
    df_new, info = TransformationEngine.create_polynomial_features(
        analysis_dataset, columns=cols, degree=2, interaction_only=False
    )

    assert "age_x_spending" in df_new.columns or "age_spending" in df_new.columns or any("age" in c and "spending" in c for c in df_new.columns)
    assert info["n_new_features"] >= 3

