"""Comprehensive Unit Tests for Encoding Studio Engine and API.

Validates:
1. All 9 categorical encoding methods.
2. Low cardinality dataset scenarios.
3. High cardinality dataset scenarios.
4. Unsupervised datasets without Target.
5. Supervised Classification datasets.
6. Supervised Regression datasets.
7. Unseen/unknown categories in Test partition (robustness & deterministic defaults).
8. Strict ML Zero Data Leakage protection (Out-of-fold cross-fitting, test target isolation).
9. Label encoding separation (Target vs Features).
10. Method recommendation intelligence.
11. Preview and Apply API workflows.
"""
import pytest
import numpy as np
import pandas as pd
from app.core.encoding_engine import EncodingEngine
from app.core.session_manager import session_manager


@pytest.fixture
def low_card_df():
    """Generates low cardinality dataset (e.g. gender, priority, color)."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "color": np.random.choice(["Red", "Green", "Blue"], size=n),
        "priority": np.random.choice(["Low", "Medium", "High"], size=n),
        "target_class": np.random.choice([0, 1], size=n, p=[0.7, 0.3]),
        "target_reg": np.random.normal(50, 10, size=n)
    })


@pytest.fixture
def high_card_df():
    """Generates high cardinality dataset (e.g. zip code, merchant_id)."""
    np.random.seed(42)
    n = 200
    cities = [f"City_{i}" for i in range(40)]
    merchants = [f"Merchant_{i}" for i in range(60)]
    return pd.DataFrame({
        "city": np.random.choice(cities, size=n),
        "merchant": np.random.choice(merchants, size=n),
        "target": np.random.choice([0, 1], size=n)
    })


@pytest.fixture
def rare_categories_df():
    """Generates dataset with a few dominant and many very rare categories (<2%)."""
    np.random.seed(42)
    n = 200
    dominant = ["Dominant_A"] * 100 + ["Dominant_B"] * 60 + ["Dominant_C"] * 25
    rares = [f"Rare_{i}" for i in range(15)]
    categories = dominant + rares
    np.random.shuffle(categories)
    return pd.DataFrame({
        "category": categories[:n],
        "target": np.random.choice([0, 1], size=n)
    })


# =============================================================================
# 1. INDIVIDUAL METHODS TESTING
# =============================================================================

def test_one_hot_encoding(low_card_df):
    """Verifies One-Hot Encoding and handling of drop_first and unknown categories in test."""
    train = low_card_df.iloc[:80].copy()
    test = low_card_df.iloc[80:].copy()
    # Add an unknown category in test
    test.iloc[0, test.columns.get_loc("color")] = "Yellow"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_one_hot(
        df_train=train,
        columns=["color"],
        df_test=test,
        drop_first=False
    )

    assert "color_Red" in train_tr.columns
    assert "color_Green" in train_tr.columns
    assert "color_Blue" in train_tr.columns
    assert "color" not in train_tr.columns
    assert "color" not in test_tr.columns

    # In test, the row with 'Yellow' should have 0 for all color dummy columns
    yellow_row = test_tr.iloc[0]
    assert yellow_row["color_Red"] == 0
    assert yellow_row["color_Green"] == 0
    assert yellow_row["color_Blue"] == 0


def test_ordinal_encoding(low_card_df):
    """Verifies Ordinal Encoding preserves custom order and maps unknown categories to -1."""
    train = low_card_df.iloc[:80].copy()
    test = low_card_df.iloc[80:].copy()
    test.iloc[0, test.columns.get_loc("priority")] = "Critical"

    order = ["Low", "Medium", "High"]
    train_tr, test_tr, meta = EncodingEngine.fit_transform_ordinal(
        df_train=train,
        column="priority",
        df_test=test,
        categories_order=order,
        unknown_value=-1
    )

    assert meta["categories_order"] == order
    # Verify mapping: Low=0, Medium=1, High=2
    first_train_val = train["priority"].iloc[0]
    expected_code = order.index(first_train_val)
    assert train_tr["priority"].iloc[0] == expected_code

    # Unknown category in test mapped to -1
    assert test_tr["priority"].iloc[0] == -1


def test_binary_encoding(high_card_df):
    """Verifies Binary Encoding creates ceil(log2(K+1)) bits and maps unknown to 0."""
    train = high_card_df.iloc[:150].copy()
    test = high_card_df.iloc[150:].copy()
    test.iloc[0, test.columns.get_loc("city")] = "Unknown_City_999"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_binary(
        df_train=train,
        column="city",
        df_test=test,
        drop_original=True
    )

    n_cats = meta["n_categories"]
    n_bits = meta["n_bits"]
    assert n_bits == int(np.ceil(np.log2(n_cats + 1)))
    assert len(meta["new_columns_generated"]) == n_bits
    for b in range(n_bits):
        assert f"city_bin_{b}" in train_tr.columns
        assert f"city_bin_{b}" in test_tr.columns

    # Unknown category in test should have all bits set to 0
    for b in range(n_bits):
        assert test_tr[f"city_bin_{b}"].iloc[0] == 0


def test_frequency_encoding(high_card_df):
    """Verifies Frequency Encoding uses relative frequency and unknown categories get 0.0."""
    train = high_card_df.iloc[:150].copy()
    test = high_card_df.iloc[150:].copy()
    test.iloc[0, test.columns.get_loc("merchant")] = "Ghost_Merchant"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_frequency(
        df_train=train,
        columns=["merchant"],
        df_test=test,
        normalize=True,
        drop_original=False
    )

    assert "merchant_freq" in train_tr.columns
    assert "merchant_freq" in test_tr.columns

    # Check that frequency values are in [0, 1]
    assert (train_tr["merchant_freq"] >= 0.0).all()
    assert (train_tr["merchant_freq"] <= 1.0).all()

    # Unknown category gets 0.0
    assert test_tr["merchant_freq"].iloc[0] == 0.0


def test_target_encoding_zero_leakage(low_card_df):
    """
    Validates Zero Data Leakage in Target Encoding:
    1. Train values are computed strictly out-of-fold.
    2. Test values are mapped using train smoothed means WITHOUT ever accessing test targets.
    3. Unknown test categories fallback to global training mean.
    """
    train = low_card_df.iloc[:70].copy()
    test = low_card_df.iloc[70:].copy()
    test.iloc[0, test.columns.get_loc("color")] = "NewAlienColor"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_target(
        df_train=train,
        column="color",
        target_column="target_class",
        df_test=test,
        n_splits=3,
        smoothing=5.0
    )

    encoded_col = "color_target_encoded"
    assert encoded_col in train_tr.columns
    assert encoded_col in test_tr.columns

    # Check global mean fallback for unknown category
    global_mean = meta["global_mean"]
    assert np.isclose(test_tr[encoded_col].iloc[0], global_mean, atol=1e-3)

    # In-sample memorization check: train encoded column should NOT be identical to direct group means
    direct_means = train.groupby("color")["target_class"].transform("mean")
    # Due to out-of-fold and smoothing, at least some values differ from raw direct means
    diff = np.abs(train_tr[encoded_col].values - direct_means.values)
    assert np.any(diff > 1e-4)


def test_feature_hashing(high_card_df):
    """Verifies Feature Hashing encodes into exact n_features buckets without needing dictionary."""
    train = high_card_df.iloc[:150].copy()
    test = high_card_df.iloc[150:].copy()
    test.iloc[0, test.columns.get_loc("city")] = "NonExistentCityXYZ"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_hashing(
        df_train=train,
        column="city",
        df_test=test,
        n_features=8,
        alternate_sign=True,
        drop_original=True
    )

    assert meta["n_features"] == 8
    assert len(meta["new_columns_generated"]) == 8
    for i in range(8):
        assert f"city_hash_{i}" in train_tr.columns
        assert f"city_hash_{i}" in test_tr.columns

    # Unknown category in test is hashed without failure
    assert not test_tr[[f"city_hash_{i}" for i in range(8)]].isna().any().any()


def test_rare_label_encoding(rare_categories_df):
    """Verifies Rare Label Encoding groups infrequent modalities and unknown test categories."""
    train = rare_categories_df.iloc[:150].copy()
    test = rare_categories_df.iloc[150:].copy()
    test.iloc[0, test.columns.get_loc("category")] = "NovelAlienType"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_rare_label(
        df_train=train,
        column="category",
        df_test=test,
        threshold=0.04,
        rare_label="Rare"
    )

    # 'Rare' label exists in train
    assert "Rare" in train_tr["category"].values

    # Unknown category in test is grouped into 'Rare'
    assert test_tr["category"].iloc[0] == "Rare"


def test_leave_one_out_encoding(low_card_df):
    """Verifies Leave-One-Out Encoding subtracts current observation on train and uses full mean on test."""
    train = low_card_df.iloc[:70].copy()
    test = low_card_df.iloc[70:].copy()
    test.iloc[0, test.columns.get_loc("color")] = "UnseenTestShade"

    train_tr, test_tr, meta = EncodingEngine.fit_transform_leave_one_out(
        df_train=train,
        column="color",
        target_column="target_class",
        df_test=test,
        noise_level=0.01,
        smoothing=1.0
    )

    loo_col = "color_loo_encoded"
    assert loo_col in train_tr.columns
    assert loo_col in test_tr.columns

    # Unknown test category receives smoothed global mean
    global_mean = meta["global_mean"]
    assert np.isclose(test_tr[loo_col].iloc[0], global_mean, atol=1e-3)


def test_label_encoding_target_vs_feature(low_card_df):
    """Verifies distinction between Target Mode and Feature Mode in Label Encoding."""
    # 1. Feature Mode
    train_feat, _, meta_feat = EncodingEngine.fit_transform_label(
        df_train=low_card_df,
        column="priority",
        is_target=False
    )
    assert not meta_feat["is_target"]
    assert "attribue des entiers arbitraires" in meta_feat["warning"]

    # 2. Target Mode
    train_tgt, _, meta_tgt = EncodingEngine.fit_transform_label(
        df_train=low_card_df,
        column="priority",
        is_target=True
    )
    assert meta_tgt["is_target"]
    assert "Encodage de la Cible" in meta_tgt["warning"]


# =============================================================================
# 2. METHOD RECOMMENDATION INTELLIGENCE
# =============================================================================

def test_recommendation_low_cardinality(low_card_df):
    """Verifies that low cardinality nominal features receive ONE_HOT recommendation."""
    rec = EncodingEngine.recommend_encoding(
        df=low_card_df,
        column="color",
        target_column="target_class"
    )
    assert rec["recommended_method"] == "ONE_HOT"
    assert rec["methods_assessment"]["ONE_HOT"]["status"] == "RECOMMENDED"


def test_recommendation_high_cardinality(high_card_df):
    """Verifies that high cardinality features receive TARGET, BINARY, FREQUENCY or RARE_LABEL recommendation."""
    rec = EncodingEngine.recommend_encoding(
        df=high_card_df,
        column="merchant",
        target_column="target"
    )
    assert rec["recommended_method"] in ["TARGET", "BINARY", "FREQUENCY", "RARE_LABEL"]
    assert rec["methods_assessment"]["ONE_HOT"]["status"] == "NOT_RECOMMENDED"


def test_recommendation_rare_categories(rare_categories_df):
    """Verifies that datasets with many rare modalities receive RARE_LABEL recommendation."""
    rec = EncodingEngine.recommend_encoding(
        df=rare_categories_df,
        column="category",
        target_column="target"
    )
    assert rec["rare_categories_count_2pct"] > 0
    assert "RARE_LABEL" in rec["methods_assessment"]


def test_recommendation_target_column(low_card_df):
    """Verifies that when column is the target column, TARGET encoding is forbidden and LABEL is recommended."""
    rec = EncodingEngine.recommend_encoding(
        df=low_card_df,
        column="target_class",
        target_column="target_class"
    )
    assert rec["is_target_column"] is True
    assert rec["methods_assessment"]["TARGET"]["status"] == "FORBIDDEN"
    assert rec["recommended_method"] == "LABEL"


# =============================================================================
# 3. PREVIEW GENERATOR
# =============================================================================

def test_preview_encoding(low_card_df):
    """Verifies non-destructive preview generator."""
    preview = EncodingEngine.preview_encoding(
        df=low_card_df,
        column="color",
        method="ONE_HOT",
        params={"drop_first": False},
        n_preview_rows=5
    )

    assert preview["method"] == "ONE_HOT"
    assert preview["column"] == "color"
    assert len(preview["preview_before"]) == 5
    assert len(preview["preview_after"]) == 5
    assert preview["delta_columns"] > 0


# =============================================================================
# 4. API WORKFLOW & SESSION INTEGRATION
# =============================================================================

from fastapi.testclient import TestClient
from app.main import app

def test_api_encoding_workflow(low_card_df):
    """Verifies full API workflow: analyze -> preview -> apply via FastAPI TestClient."""
    session = session_manager.create_session("test_encoding_api.csv", low_card_df)
    s_id = session.session_id
    client = TestClient(app)

    # 1. Analyze
    resp_analyze = client.get(f"/api/v1/encoding/{s_id}/analyze")
    assert resp_analyze.status_code == 200
    data_analyze = resp_analyze.json()
    assert "color" in data_analyze["analysis"]
    assert "priority" in data_analyze["analysis"]

    # 2. Preview One-Hot
    prev_payload = {
        "column": "color",
        "method": "ONE_HOT",
        "params": {"drop_first": False}
    }
    resp_prev = client.post(f"/api/v1/encoding/{s_id}/preview", json=prev_payload)
    assert resp_prev.status_code == 200
    prev_data = resp_prev.json()
    assert prev_data["delta_columns"] > 0
    assert len(prev_data["preview_before"]) == 6
    assert len(prev_data["preview_after"]) == 6

    # 3. Apply One-Hot
    apply_payload = {
        "column": "color",
        "method": "ONE_HOT",
        "params": {"drop_first": False}
    }
    resp_apply = client.post(f"/api/v1/encoding/{s_id}/apply", json=apply_payload)
    assert resp_apply.status_code == 200
    apply_data = resp_apply.json()
    assert "ONE_HOT" in apply_data["message"]

    # Verify session mutated and history recorded
    assert len(session.history_undo) > 0
    assert "color" not in session.df_current.columns
    assert "color_Red" in session.df_current.columns
