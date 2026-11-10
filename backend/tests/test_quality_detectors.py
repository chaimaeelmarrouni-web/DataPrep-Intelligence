"""Unit tests for advanced data quality detectors (Multicollinearity, Mixed-Type, Class Imbalance).
All tests run offline with synthetic data.
"""
import pytest
import pandas as pd
import numpy as np

from app.core.quality_detectors import QualityDetectors
from app.core.semantic_classifier import SemanticType

def test_multicollinearity_detection_basic():
    """Verify detection of highly correlated numeric features (r >= 0.85)."""
    np.random.seed(42)
    x = np.linspace(10, 100, 100)
    # y is almost identical to x (r > 0.99)
    y = x * 2.5 + np.random.normal(0, 1, 100)
    # z is weakly correlated with x
    z = np.random.normal(50, 15, 100)

    df = pd.DataFrame({"feat_a": x, "feat_b": y, "feat_c": z})
    issues = QualityDetectors.detect_multicollinearity(df, threshold=0.85)

    assert len(issues) == 1
    issue = issues[0]
    assert issue["category"] == "Multicollinearity"
    assert issue["severity"] == "WARNING"
    assert issue["suggested_action"] == "DROP_ONE_OR_PCA"
    assert "feat_a" in issue["column"] and "feat_b" in issue["column"]
    assert issue["details"]["correlation"] > 0.95
    assert issue["details"]["threshold"] == 0.85

def test_multicollinearity_excludes_target_and_identifiers():
    """Verify target column and identifier columns are excluded from correlation checks."""
    np.random.seed(42)
    x = np.linspace(10, 100, 100)
    y = x * 2.0  # perfect correlation

    df = pd.DataFrame({
        "customer_id": np.arange(1000, 1100),
        "feat_x": x,
        "target_label": y
    })

    classifs = {
        "customer_id": {"semantic_type": SemanticType.IDENTIFIER.value},
        "target_label": {"semantic_type": SemanticType.NUMERICAL_CONTINUOUS.value}
    }

    # If target_label is specified as target_column, it shouldn't be paired with feat_x
    issues = QualityDetectors.detect_multicollinearity(
        df,
        classifications=classifs,
        target_column="target_label",
        threshold=0.85
    )
    assert len(issues) == 0

def test_multicollinearity_configurable_threshold():
    """Verify threshold parameter alters sensitivity."""
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    y = np.array([1.1, 1.9, 3.2, 3.8, 5.1, 5.9, 7.2, 7.9, 9.1, 9.8], dtype=float)
    # correlation is approx 0.999
    df = pd.DataFrame({"c1": x, "c2": y})

    # Very high threshold
    issues_strict = QualityDetectors.detect_multicollinearity(df, threshold=0.99999)
    assert len(issues_strict) == 0

    issues_normal = QualityDetectors.detect_multicollinearity(df, threshold=0.85)
    assert len(issues_normal) == 1

def test_mixed_types_detection_and_severity():
    """Verify mixed types detection, reporting of counts/percentages/examples, and 0.3 severity threshold."""
    # Column A: 60% strings, 40% ints -> non-dominant ratio 0.40 >= 0.3 -> WARNING
    col_a_vals = ["valid_code"] * 60 + [12345] * 40
    # Column B: 95% strings, 5% ints -> non-dominant ratio 0.05 < 0.3 -> INFO
    col_b_vals = ["user_comment"] * 95 + [999] * 5
    # Column C: homogeneous ints
    col_c_vals = list(range(100))

    df = pd.DataFrame({
        "mixed_warn": col_a_vals,
        "mixed_info": col_b_vals,
        "clean_num": col_c_vals
    })

    issues = QualityDetectors.detect_mixed_types(df, threshold=0.3)
    issue_cols = {i["column"]: i for i in issues}

    assert "mixed_warn" in issue_cols
    assert issue_cols["mixed_warn"]["severity"] == "WARNING"
    assert issue_cols["mixed_warn"]["details"]["non_dominant_ratio"] == 0.4
    assert "str" in issue_cols["mixed_warn"]["details"]["types"]
    assert "int" in issue_cols["mixed_warn"]["details"]["types"]
    assert issue_cols["mixed_warn"]["details"]["types"]["int"]["count"] == 40

    assert "mixed_info" in issue_cols
    assert issue_cols["mixed_info"]["severity"] == "INFO"
    assert issue_cols["mixed_info"]["details"]["non_dominant_ratio"] == 0.05

    assert "clean_num" not in issue_cols

def test_class_imbalance_detection_classification():
    """Verify class imbalance detection on classification target (severe ratio -> CRITICAL)."""
    # 95 benign (0), 5 fraud (1) -> ratio 19:1
    targets = [0] * 95 + [1] * 5
    df = pd.DataFrame({
        "feature_1": np.random.randn(100),
        "is_fraud": targets
    })

    classifs = {
        "is_fraud": {"semantic_type": SemanticType.BINARY.value}
    }

    issues = QualityDetectors.detect_class_imbalance(
        df,
        target_column="is_fraud",
        classifications=classifs,
        imbalance_ratio_threshold=3.0
    )

    assert len(issues) == 1
    issue = issues[0]
    assert issue["category"] == "Class Imbalance"
    assert issue["severity"] == "CRITICAL"
    assert issue["details"]["majority_class"] == "0"
    assert issue["details"]["minority_class"] == "1"
    assert issue["details"]["imbalance_ratio"] == 19.0
    assert issue["details"]["minority_count"] == 5

def test_class_imbalance_skips_regression_and_none():
    """Verify class imbalance skips regression targets and when target_column is None."""
    # Continuous float target (regression)
    df = pd.DataFrame({
        "feature_1": np.random.randn(100),
        "salary": np.random.normal(50000, 10000, 100)
    })

    classifs = {
        "salary": {"semantic_type": SemanticType.NUMERICAL_CONTINUOUS.value}
    }

    # When target is continuous regression
    issues_reg = QualityDetectors.detect_class_imbalance(
        df,
        target_column="salary",
        classifications=classifs
    )
    assert len(issues_reg) == 0

    # When target_column is None
    issues_none = QualityDetectors.detect_class_imbalance(
        df,
        target_column=None,
        classifications=classifs
    )
    assert len(issues_none) == 0

def test_detect_issues_integration_and_backwards_compat():
    """Verify detect_issues calls new detectors and remains backwards compatible."""
    df = pd.DataFrame({
        "c1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "c2": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0], # perfectly collinear
        "mixed": [1, 2, "three", 4, "five", 6, 7, 8, 9, 10], # mixed types
        "target": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1] # imbalanced
    })

    # Call with classifications=None, target_column=None (backward compatibility)
    res_default = QualityDetectors.detect_issues(df)
    assert "summary" in res_default
    assert res_default["summary"]["total_issues"] > 0
    categories_default = [i["category"] for i in res_default["issues"]]
    assert "Multicollinearity" in categories_default
    assert "Mixed Data Types" in categories_default
    # target_column not provided -> Class Imbalance not triggered
    assert "Class Imbalance" not in categories_default

    # Call with target_column specified
    res_with_target = QualityDetectors.detect_issues(df, target_column="target")
    categories_target = [i["category"] for i in res_with_target["issues"]]
    assert "Class Imbalance" in categories_target

def test_mixed_types_string_numbers_regression():
    """Verify mixed types detection on real-world text columns containing mixed numbers and strings."""
    s = ["123", "45.6", "client_comment", "100", "another_text"]
    df = pd.DataFrame({"notes_col": s})
    issues = QualityDetectors.detect_mixed_types(df, threshold=0.3)
    assert len(issues) == 1
    assert issues[0]["category"] == "Mixed Data Types"
    assert issues[0]["severity"] == "WARNING"
    assert "numeric_string" in issues[0]["details"]["types"]
    assert "text_string" in issues[0]["details"]["types"]

def test_leakage_safe_preprocessor_regression():
    """Verify build_leakage_safe_preprocessor fits strictly on X_train and transforms X_test without leakage."""
    from app.core.ml_prep_engine import MLPrepEngine

    df = pd.DataFrame({
        "num1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "cat1": ["A", "B", "A", "B", "C", "A", "B", "A", "B", "C"],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })

    split = MLPrepEngine.prepare_split(df, target_column="target", test_size=0.3, random_state=42)
    X_train = split["datasets"]["X_train"]
    X_test = split["datasets"]["X_test"]

    preprocessor, X_train_tr = MLPrepEngine.build_leakage_safe_preprocessor(X_train)
    assert X_train_tr.isna().sum().sum() == 0
    assert X_train_tr.shape[0] == len(X_train)

    X_test_arr = preprocessor.transform(X_test)
    assert not np.isnan(X_test_arr).any()
    assert X_test_arr.shape[0] == len(X_test)
    assert X_test_arr.shape[1] == X_train_tr.shape[1]
